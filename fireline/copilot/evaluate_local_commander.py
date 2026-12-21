"""Compare the local Adaption commander with the template on held-out optimiser rows."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any

from fireline.copilot.commander import template_sitrep
from fireline.copilot.local_commander import LocalCommander


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = Path(__file__).resolve().parent / ".heldout_rows.csv"
DEFAULT_ADAPTER = ROOT / "runs" / "commander_lora"
INSTRUCTIONS = (
    "Return only a valid JSON object with an assignments array. Each assignment must have "
    "unit, action, target_xy (two numbers), and reason. Use the exact supplied situation; "
    "do not invent units or targets. Return an empty array when there is no assignment."
)


def _assignment_map(value: Any) -> dict[str, tuple[str, tuple[float, float]]]:
    if not isinstance(value, dict) or not isinstance(value.get("assignments"), list):
        return {}
    mapped: dict[str, tuple[str, tuple[float, float]]] = {}
    for assignment in value["assignments"]:
        if not isinstance(assignment, dict):
            continue
        target = assignment.get("target_xy", assignment.get("target_cell"))
        unit, action = assignment.get("unit"), assignment.get("action")
        if (isinstance(unit, str) and isinstance(action, str)
                and isinstance(target, list) and len(target) == 2
                and all(isinstance(item, (int, float)) for item in target)):
            mapped[unit] = (action, (float(target[0]), float(target[1])))
    return mapped


def _unit_decisions(prompt: dict[str, Any], truth: dict[str, Any],
                    prediction: dict[str, Any]) -> tuple[int, int]:
    expected = _assignment_map(truth)
    actual = _assignment_map(prediction)
    units = {item.get("id") for item in prompt.get("units", [])
             if isinstance(item, dict) and isinstance(item.get("id"), str)}
    units.update(expected)
    units.update(actual)
    correct = sum(expected.get(unit) == actual.get(unit) for unit in units)
    return correct, len(units)


def deployment_breakdown(truth: dict[str, Any], prediction: dict[str, Any]) -> dict[str, int]:
    """Score only the optimiser's real deployments (no-action units dominate all-unit agreement).

    expected: deployments the optimiser made; exact: same action and target cell;
    attempted: unit given any assignment; right_action: attempted with the optimiser's action;
    idle: expected unit left unassigned; invented: assignment for a unit the optimiser left idle.
    """
    expected, actual = _assignment_map(truth), _assignment_map(prediction)
    return {
        "expected": len(expected),
        "exact": sum(actual.get(u) == v for u, v in expected.items()),
        "attempted": sum(u in actual for u in expected),
        "right_action": sum(u in actual and actual[u][0] == v[0] for u, v in expected.items()),
        "idle": sum(u not in actual for u in expected),
        "invented": sum(u not in expected for u in actual),
    }


INSTRUCTIONS_R3 = (
    "Return only a valid JSON object with an assignments array. Each assignment must have "
    "unit, action and target_cell (two integers). Use the exact supplied situation; "
    "do not invent units or targets. Return an empty array when there is no assignment."
)


def evaluate(rows_path: Path = DEFAULT_ROWS, adapter_dir: Path = DEFAULT_ADAPTER,
             n_rows: int = 50, instructions: str = INSTRUCTIONS) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the requested local commander evaluation")
    with rows_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))[:n_rows]
    if len(rows) != n_rows:
        raise ValueError(f"Expected {n_rows} held-out rows; found {len(rows)}")

    commander = LocalCommander(lora_dir=adapter_dir)
    load_started = time.perf_counter()
    if not commander._load():
        raise RuntimeError("Could not load the local base model and LoRA checkpoint")
    if commander._device != "cuda":
        raise RuntimeError(f"Expected CUDA inference, got {commander._device}")
    load_seconds = time.perf_counter() - load_started

    commander_valid = 0
    commander_correct = commander_decisions = 0
    commander_latencies: list[float] = []
    template_correct = template_decisions = 0
    template_latencies: list[float] = []
    fallback_count = 0
    breakdown = dict.fromkeys(
        ("expected", "exact", "attempted", "right_action", "idle", "invented"), 0)
    seed_values: set[str] = set()
    for row in rows:
        prompt = json.loads(row["prompt"])
        truth = json.loads(row["completion"])
        seed_values.add(row["seed"])

        started = time.perf_counter()
        raw_output, generated = commander.generate_with_diagnostics(
            row["prompt"], instructions, max_new_tokens=256)
        commander_latencies.append(time.perf_counter() - started)
        predicted: dict[str, Any] = {}
        if raw_output is not None:
            try:
                json.loads(raw_output)
                commander_valid += 1
            except json.JSONDecodeError:
                pass
        if generated is not None:
            try:
                parsed = json.loads(generated)
                if isinstance(parsed, dict) and isinstance(parsed.get("assignments"), list):
                    predicted = parsed
            except json.JSONDecodeError:
                pass
        if not predicted:
            fallback_count += 1
        for key, value in deployment_breakdown(truth, predicted).items():
            breakdown[key] += value
        correct, decisions = _unit_decisions(prompt, truth, predicted)
        commander_correct += correct
        commander_decisions += decisions

        started = time.perf_counter()
        template_sitrep(prompt)
        template_latencies.append(time.perf_counter() - started)
        correct, decisions = _unit_decisions(prompt, truth, {})
        template_correct += correct
        template_decisions += decisions

        if (len(commander_latencies) % 5) == 0:
            print(f"evaluated {len(commander_latencies)}/{len(rows)} held-out rows", flush=True)

    seed_overlap = sorted(seed_values.intersection(map(str, range(8))))
    if seed_overlap:
        raise ValueError(f"Held-out rows overlap the recorded training seed range: {seed_overlap}")

    return {
        "rows": len(rows),
        "held_out_seeds": sorted(seed_values),
        "training_seeds": list(range(8)),
        "seed_overlap": seed_overlap,
        "load_seconds": load_seconds,
        "base_model": commander.base_model,
        "adapter_dir": str(adapter_dir),
        "device": commander._device,
        "dtype": str(commander._dtype),
        "commander": {
            "valid_json_rate_percent": 100 * commander_valid / len(rows),
            "unit_assignment_agreement_percent": (
                100 * commander_correct / commander_decisions if commander_decisions else 100.0),
            "unit_decisions": commander_decisions,
            "mean_latency_ms": 1000 * sum(commander_latencies) / len(commander_latencies),
            "fallback_rows": fallback_count,
            "deployments": breakdown,
        },
        "template": {
            "valid_json_rate_percent": 0.0,
            "unit_assignment_agreement_percent": (
                100 * template_correct / template_decisions if template_decisions else 100.0),
            "unit_decisions": template_decisions,
            "mean_latency_ms": 1000 * sum(template_latencies) / len(template_latencies),
            "fallback_rows": len(rows),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--run", action="store_true",
                        help="run inference; without this flag, only print a smoke message")
    parser.add_argument("--schema", choices=("r2", "r3"), default="r2",
                        help="r3 asks for target_cell (strict JSON) instead of target_xy+reason")
    args = parser.parse_args()
    if not args.run:
        print("local commander evaluation smoke ok; pass --run to execute GPU inference")
        return
    instructions = INSTRUCTIONS_R3 if args.schema == "r3" else INSTRUCTIONS
    print(json.dumps(evaluate(args.rows, args.adapter, args.count, instructions), indent=2))


if __name__ == "__main__":
    main()
