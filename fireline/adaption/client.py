"""Small, cached boundary around Adaption's online API.

The wildfire simulator never imports this module. UI handlers may use it for
on-demand explanations; failures return the supplied local fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

# Adaption's public Responses API rates, credits per million tokens. Unknown
# models remain unpriced instead of silently writing a made-up credit total.
RESPONSE_CREDIT_RATES = {
    "qwen3.5-397b": {"input": 0.55, "cached_input": 0.23, "output": 3.50},
    "gemma-4-31b-it": {"input": 0.09, "cached_input": 0.05, "output": 0.34},
}


def _offline() -> bool:
    return os.environ.get("FIRELINE_OFFLINE") == "1"


def response_credit_usage(model: str, usage: Any) -> float | None:
    """Price a completed inference from its reported token counts and model rate."""
    rates = RESPONSE_CREDIT_RATES.get(model)
    if rates is None or usage is None:
        return None
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    if input_tokens is None or output_tokens is None:
        return None
    details = getattr(usage, "input_tokens_details", None) or {}
    cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    try:
        cached_tokens = max(0, min(int(input_tokens), int(cached or 0)))
    except (TypeError, ValueError):
        cached_tokens = 0
    regular_tokens = int(input_tokens) - cached_tokens
    credits = (regular_tokens * rates["input"] + cached_tokens * rates["cached_input"]
               + int(output_tokens) * rates["output"]) / 1_000_000
    return round(credits, 12)


def load_api_key(root: Path | None = None) -> str | None:
    """Load ADAPTION_API_KEY from the process or a local .env without printing it."""
    if _offline():
        return None
    if os.environ.get("ADAPTION_API_KEY"):
        return os.environ["ADAPTION_API_KEY"]
    root = root or Path(__file__).resolve().parents[2]
    env_file = root / ".env"
    if not env_file.is_file():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        name, sep, value = stripped.removeprefix("export ").partition("=")
        if sep and name.strip() == "ADAPTION_API_KEY":
            value = value.strip().strip("\"'")
            if value:
                os.environ["ADAPTION_API_KEY"] = value
                return value
    return None


class AdaptionGateway:
    """Online Responses API with deterministic disk cache and offline fallback."""

    def __init__(self, root: Path | None = None, model: str | None = None,
                 timeout_s: float = 45.0):
        self.root = root or Path(__file__).resolve().parents[2]
        self.model = model or os.environ.get("FIRELINE_ADAPTION_MODEL", "gemma-4-31b-it")
        self.timeout_s = timeout_s
        self.cache_dir = self.root / "runs" / "adaption_cache"
        self.usage_file = self.root / "runs" / "adaption_usage.json"
        self._client: Any = None
        self._client_checked = False
        self._lock = threading.Lock()

    def sdk_client(self, timeout_s: float | None = None) -> Any | None:
        """Return the SDK client to the Adaptive Data orchestration module."""
        if _offline():
            self._client_checked = True
            self._client = None
            return None
        if self._client_checked:
            return self._client
        self._client_checked = True
        key = load_api_key(self.root)
        if not key:
            return None
        try:
            from adaption import Adaption
            self._client = Adaption(api_key=key, timeout=timeout_s or self.timeout_s,
                                    max_retries=0)
        except Exception:
            self._client = None
        return self._client

    def upload_dataset_file(self, path: Path) -> Any:
        client = self.sdk_client(timeout_s=30.0)
        if client is None:
            raise RuntimeError("ADAPTION_API_KEY is not set or the Adaption SDK is unavailable")
        return client.datasets.upload_file(str(path))

    def estimate_dataset_adaptation(self, dataset_id: str,
                                    column_mapping: dict[str, Any],
                                    job_specification: dict[str, Any],
                                    job: str = "adaptive-data") -> tuple[Any, float]:
        client = self.sdk_client(timeout_s=30.0)
        if client is None:
            raise RuntimeError("ADAPTION_API_KEY is not set or the Adaption SDK is unavailable")
        estimate = client.datasets.adapt(
            dataset_id,
            column_mapping=column_mapping,
            training_type="instruction_dataset",
            job_specification=job_specification,
            estimate=True,
        )
        credits = float(estimate.estimated_credits_consumed or 0)
        self.record_credit_estimate(job, credits)
        with (self.root / "log.txt").open("a", encoding="utf-8") as handle:
            handle.write(f"[ADAPTION] estimate {job}: {credits:g} credits\n")
        return estimate, credits

    def start_dataset_adaptation(self, dataset_id: str,
                                 column_mapping: dict[str, Any],
                                 job_specification: dict[str, Any],
                                 max_credits: float = 100.0,
                                 job: str = "adaptive-data") -> tuple[Any, Any | None, float]:
        estimate, credits = self.estimate_dataset_adaptation(
            dataset_id, column_mapping, job_specification, job)
        if credits > max_credits:
            return estimate, None, credits
        client = self.sdk_client(timeout_s=30.0)
        if client is None:
            raise RuntimeError("ADAPTION_API_KEY is not set or the Adaption SDK is unavailable")
        run = client.datasets.adapt(
            dataset_id,
            column_mapping=column_mapping,
            training_type="instruction_dataset",
            job_specification=job_specification,
        )
        actual = getattr(run, "credits_consumed", None)
        if actual is not None:
            self.record_credits_spent(job, float(actual), getattr(run, "run_id", None))
            with (self.root / "log.txt").open("a", encoding="utf-8") as handle:
                handle.write(f"[ADAPTION] spent {job}: {float(actual):g} credits\n")
        return estimate, run, credits

    def get_dataset_status(self, dataset_id: str) -> Any:
        client = self.sdk_client(timeout_s=30.0)
        if client is None:
            raise RuntimeError("ADAPTION_API_KEY is not set or the Adaption SDK is unavailable")
        response = client.datasets.with_raw_response.get_status(dataset_id)
        payload = response.http_response.json()
        parsed = response.parse()
        values = parsed.model_dump()
        if isinstance(payload, dict):
            for name, value in payload.items():
                snake_name = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
                values.setdefault(snake_name, value)
        return SimpleNamespace(**values)

    def wait_dataset_completion(self, dataset_id: str,
                                timeout_s: float = 1800.0) -> Any:
        client = self.sdk_client(timeout_s=30.0)
        if client is None:
            raise RuntimeError("ADAPTION_API_KEY is not set or the Adaption SDK is unavailable")
        client.datasets.wait_for_completion(dataset_id, timeout=timeout_s)
        return self.get_dataset_status(dataset_id)

    def get_dataset_evaluation(self, dataset_id: str) -> Any:
        client = self.sdk_client(timeout_s=30.0)
        if client is None:
            raise RuntimeError("ADAPTION_API_KEY is not set or the Adaption SDK is unavailable")
        return client.datasets.get_evaluation(dataset_id)

    def record_reported_dataset_spend(self, status: Any, job: str,
                                     run_id: str | None = None) -> float | None:
        credits = getattr(status, "credits_consumed", None)
        if credits is None:
            return None
        credits = float(credits)
        self.record_credits_spent(job, credits, run_id)
        with (self.root / "log.txt").open("a", encoding="utf-8") as handle:
            handle.write(f"[ADAPTION] spent {job}: {credits:g} credits\n")
        return credits

    def _cache_path(self, model: str, instructions: str, prompt: str) -> Path:
        payload = json.dumps([model, instructions, prompt], ensure_ascii=False,
                             separators=(",", ":"))
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _record(self, event: dict[str, Any]) -> None:
        self.usage_file.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            try:
                entries = json.loads(self.usage_file.read_text(encoding="utf-8"))
                if not isinstance(entries, list):
                    entries = []
            except (OSError, json.JSONDecodeError):
                entries = []
            entries.append(event)
            self.usage_file.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    def record_credit_estimate(self, job: str, credits: float) -> None:
        """Persist an estimate before a credit-bearing data or training job."""
        self._record({"kind": "estimate", "job": job, "credits": float(credits)})

    def record_credits_spent(self, job: str, credits: float,
                             run_id: str | None = None) -> None:
        """Persist actual platform credits reported after a job completes."""
        self._record({"kind": "credits_spent", "job": job,
                      "credits": float(credits), "run_id": run_id})

    def record_credit_reserve(self, job: str, credits: float,
                              run_id: str | None = None) -> None:
        self._record({"kind": "credits_reserved", "job": job,
                      "credits": float(credits), "run_id": run_id})

    def _read_cached(self, path: Path) -> str | None:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("text"), str):
                return cached["text"]
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def generate_with_source(
            self, prompt: str, instructions: str, fallback: str,
            max_output_tokens: int = 700,
            offline_fallback: Callable[[str, str, int], str | None] | None = None
    ) -> tuple[str, str]:
        """Try online, then the local commander, cache, and finally the template."""
        model = self.model
        path = self._cache_path(model, instructions, prompt)
        if not _offline():
            client = self.sdk_client()
            if client is not None:
                try:
                    response = client.responses.create(
                        model=model,
                        instructions=instructions,
                        input=prompt,
                        max_output_tokens=max_output_tokens,
                        temperature=0.2,
                    )
                    output = str(response.output_text or "").strip()
                    usage = getattr(response, "usage", None)
                    credits = response_credit_usage(model, usage)
                    self._record({
                        "kind": "response", "model": model,
                        "response_id": getattr(response, "id", None),
                        "status": getattr(response, "status", None),
                        "error_code": getattr(getattr(response, "error", None), "code", None),
                        "input_tokens": getattr(usage, "input_tokens", None),
                        "output_tokens": getattr(usage, "output_tokens", None),
                        "reported_cost_usd": getattr(usage, "cost", None),
                        "credits_spent": credits,
                        "credit_measurement": "reported tokens x published model rates",
                    })
                    if credits is not None:
                        with (self.root / "log.txt").open("a", encoding="utf-8") as handle:
                            handle.write(f"[ADAPTION] spent copilot-inference: {credits:g} credits\n")
                    if output:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps({"text": output}, ensure_ascii=False),
                                        encoding="utf-8")
                        return output, "online"
                except Exception as exc:
                    try:
                        self._record({"kind": "response_fallback", "model": model,
                                      "error_type": type(exc).__name__})
                    except Exception:
                        pass

        if offline_fallback is not None:
            try:
                local_output = offline_fallback(prompt, instructions, max_output_tokens)
            except Exception:
                local_output = None
            if isinstance(local_output, str) and local_output.strip():
                return local_output.strip(), "offline_commander"

        cached_output = self._read_cached(path) if path.is_file() else None
        if cached_output:
            return cached_output, "cache"
        return fallback, "template"

    def generate(self, prompt: str, instructions: str, fallback: str,
                 max_output_tokens: int = 700) -> str:
        """Backward-compatible text-only generation entry point."""
        return self.generate_with_source(prompt, instructions, fallback,
                                         max_output_tokens)[0]


def main() -> None:
    print("Adaption offline fallback ready.")


if __name__ == "__main__":
    main()
