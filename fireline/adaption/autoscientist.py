"""Explicitly gated AutoScientist launcher for the prepared local plan."""
from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any
import zipfile

from fireline.adaption.client import AdaptionGateway


TERMINAL_STATUSES = {"succeeded", "failed", "cancelled", "completed", "error"}


def _value(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _status(run: Any) -> str:
    value = _value(run, "status", "unknown")
    return str(getattr(value, "value", value)).lower()


def _append_log(root: Path, line: str) -> None:
    with (root / "log.txt").open("a", encoding="utf-8") as handle:
        handle.write(line.rstrip() + "\n")


def _safe_extract(archive_path: Path, destination: Path) -> None:
    root = destination.resolve()
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                target = (destination / item.filename).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("AutoScientist zip contains a path outside the LoRA folder")
            archive.extractall(destination)
        return
    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as archive:
            members = archive.getmembers()
            for item in members:
                target = (destination / item.name).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("AutoScientist archive contains a path outside the LoRA folder")
            archive.extractall(destination, members=members, filter="data")


def _download_artifact(client: Any, run_id: str, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    response = client.autoscientist.download(run_id)
    disposition = str(_value(response, "headers", {}).get("content-disposition", ""))
    match = re.search(r"filename\*?=(?:UTF-8''|\")?([^;\"]+)", disposition, re.I)
    filename = Path(match.group(1).strip().strip('"')).name if match else f"{run_id}.zip"
    artifact = destination / filename
    if hasattr(response, "write_to_file"):
        response.write_to_file(artifact)
    elif hasattr(response, "read"):
        artifact.write_bytes(response.read())
    else:
        raise RuntimeError("AutoScientist returned an unsupported download response")
    _safe_extract(artifact, destination)
    return artifact


def _load_plan(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("dataset_id", "model", "training_method", "data_format",
                "column_mapping", "max_iterations", "target_win_rate",
                "hyperparams", "augmentation_domain_rows",
                "augmentation_general_rows", "idempotency_key")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError("AutoScientist plan is missing: " + ", ".join(missing))
    if data["augmentation_domain_rows"] != 0 or data["augmentation_general_rows"] != 0:
        raise ValueError("This Fireline plan must set both augmentation row counts to zero")
    return data


def launch_and_watch(plan_path: Path, root: Path) -> int:
    plan = _load_plan(plan_path)
    gateway = AdaptionGateway(root)
    client = gateway.sdk_client(timeout_s=30.0)
    if client is None:
        raise RuntimeError("Adaption client is unavailable; set ADAPTION_API_KEY and disable offline mode")

    run = client.autoscientist.create(
        dataset_id=plan["dataset_id"],
        model=plan["model"],
        training_method=plan["training_method"],
        data_format=plan["data_format"],
        column_mapping=plan["column_mapping"],
        hyperparams=plan["hyperparams"],
        max_iterations=plan["max_iterations"],
        target_win_rate=plan["target_win_rate"],
        augmentation_domain_rows=0,
        augmentation_general_rows=0,
        idempotency_key=plan["idempotency_key"],
    )
    run_id = str(_value(run, "id") or _value(run, "run_id") or "")
    if not run_id:
        raise RuntimeError("AutoScientist launch response did not include a run id")
    job = f"autoscientist-{plan['model'].replace('/', '-')}-r2"
    state = _status(run)
    _append_log(root, f"[ADAPTION] launched {job}: run_id={run_id} status={state} "
                      f"dataset={plan['dataset_id']} max_iterations={plan['max_iterations']} "
                      "augmentation=0/0 confirmation=--confirm")
    print(f"AutoScientist run {run_id}: {state}", flush=True)

    while state not in TERMINAL_STATUSES:
        time.sleep(60)
        run = client.autoscientist.get(run_id)
        state = _status(run)
        print(f"AutoScientist run {run_id}: {state}", flush=True)

    credits = next((_value(run, field) for field in
                    ("credits_consumed", "credits_spent", "credits_charged")
                    if _value(run, field) is not None), None)
    if credits is None:
        _append_log(root, f"[ADAPTION] charged {job}: unreported ({state}, AutoScientist run response)")
    else:
        _append_log(root, f"[ADAPTION] charged {job}: {float(credits):g} credits "
                          f"({state}, AutoScientist run response)")
    if state != "succeeded":
        return 1

    artifact_path = _download_artifact(
        client, run_id, root / "runs" / "commander_lora")
    _append_log(root, f"[ADAPTION] downloaded {job}: {artifact_path}")
    print(f"Downloaded LoRA artifact to {artifact_path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if not arguments:
        print("AutoScientist launcher smoke ok; launching requires --plan and --confirm")
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--confirm", action="store_true",
                        help="confirm the price reviewed in the Adaption web app and launch")
    args = parser.parse_args(arguments)
    if not args.confirm:
        parser.error("refusing to launch without --confirm after reviewing the web app price")

    root = Path(__file__).resolve().parents[2]
    plan_path = args.plan if args.plan.is_absolute() else root / args.plan
    try:
        return launch_and_watch(plan_path, root)
    except Exception as exc:
        print(f"AutoScientist launcher error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
