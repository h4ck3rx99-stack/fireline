"""FastAPI endpoint for the Adaptive Data quality panel."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from fireline.adaption.client import AdaptionGateway


DATASETS = (
    {"dataset_id": "13c2a1a4-267e-466f-b11f-deead5c7efd0",
     "name": "wildfire_unit_assignments", "source": "toy_optimizer_traces",
     "fallback_row_count": 1200},
    {"dataset_id": "75328751-9854-4c0b-a7fc-55711aedd64d",
     "name": "wildfire_real_optimiser_assignments", "source": "raw_optimized_runs",
     "fallback_row_count": 1632},
    {"dataset_id": "9a2d09fe-561c-4d6a-af84-6a8beab0baf2",
     "name": "wildfire_real_optimiser_assignments_r2", "source": "raw_optimized_runs_r2",
     "fallback_row_count": 1632},
)
CACHE_NAME = "adaption_quality_cache.json"


def _cache_path(root: Path) -> Path:
    return root / "runs" / CACHE_NAME


def _read_cache(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict) and isinstance(value.get("datasets"), list):
            return value
    except (OSError, json.JSONDecodeError):
        pass
    return None


def _legacy_manifest_cache(root: Path) -> dict[str, Any] | None:
    """Read the earlier manifest format as a cache during offline migration."""
    path = root / "runs" / "adaption_dataset.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cached_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    except (OSError, json.JSONDecodeError):
        return None
    records = []
    for item in [data, *(data.get("history") or [])]:
        quality = item.get("quality") or {}
        if not quality and not item.get("dataset_id"):
            continue
        records.append({
            "dataset_id": item.get("dataset_id"),
            "name": item.get("source", "legacy_adaption_run"),
            "source": item.get("source", "legacy_adaption_run"),
            "status": item.get("status", "unknown"),
            "row_count": item.get("source_rows", item.get("row_count")),
            "progress": item.get("progress"),
            "evaluation_status": item.get("evaluation_status"),
            "score_before": quality.get("score_before"),
            "score_after": quality.get("score_after"),
            "grade_before": quality.get("grade_before"),
            "grade_after": quality.get("grade_after"),
            "improvement_percent": quality.get("improvement_percent"),
        })
    return {"cached_at": cached_at, "datasets": records} if records else None


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _platform_record(gateway: Any, config: dict[str, Any]) -> dict[str, Any]:
    status = gateway.get_dataset_status(config["dataset_id"])
    # Evaluation is fetched independently of run status: the platform can publish an
    # evaluation summary while the dataset status endpoint still reports "running".
    evaluation = gateway.get_dataset_evaluation(config["dataset_id"])
    quality = _field(evaluation, "quality")
    return {
        "dataset_id": config["dataset_id"],
        "name": config["name"],
        "source": config["source"],
        "status": _field(status, "status", "unknown"),
        "row_count": _field(status, "row_count") or config["fallback_row_count"],
        "progress": _jsonable(_field(status, "progress")),
        "evaluation_status": _field(evaluation, "status"),
        "score_before": _field(quality, "score_before"),
        "score_after": _field(quality, "score_after"),
        "grade_before": _field(quality, "grade_before"),
        "grade_after": _field(quality, "grade_after"),
        "improvement_percent": _field(quality, "improvement_percent"),
    }


def _public_quality(cache: dict[str, Any] | None, data_source: str,
                    refresh_error: str | None = None) -> dict[str, Any]:
    datasets = list(cache.get("datasets", [])) if cache else []
    cached_at = cache.get("cached_at") if cache else None
    # Keep the legacy scalar fields for the dashboard while exposing every dataset.
    featured = next((item for item in datasets if item.get("score_after") is not None),
                    datasets[0] if datasets else {})
    result = {
        "status": featured.get("status", "not_started"),
        "dataset_id": featured.get("dataset_id"),
        "source": featured.get("name", featured.get("source")),
        "row_count": featured.get("row_count"),
        "progress": featured.get("progress"),
        "evaluation_status": featured.get("evaluation_status"),
        "score_before": featured.get("score_before"),
        "score_after": featured.get("score_after"),
        "grade_before": featured.get("grade_before"),
        "grade_after": featured.get("grade_after"),
        "improvement_percent": featured.get("improvement_percent"),
        "datasets": datasets,
        "history": [item for item in datasets
                    if item.get("dataset_id") != featured.get("dataset_id")],
        "cached_at": cached_at,
        "data_source": data_source,
    }
    if refresh_error:
        result["refresh_error"] = refresh_error
    return result


def read_quality(root: Path | None = None) -> dict[str, Any]:
    """Refresh both known evaluations online and serve a timestamped cache offline."""
    root = root or Path(__file__).resolve().parents[2]
    cache_path = _cache_path(root)
    cached = _read_cache(cache_path)
    if cached is None:
        cached = _legacy_manifest_cache(root)
    if os.environ.get("FIRELINE_OFFLINE") == "1":
        return _public_quality(cached, "cache")

    gateway = AdaptionGateway(root)
    if gateway.sdk_client(timeout_s=20.0) is None:
        return _public_quality(cached, "cache", "platform_client_unavailable")

    previous = {item.get("dataset_id"): item for item in (cached or {}).get("datasets", [])}
    refreshed: list[dict[str, Any]] = []
    refresh_errors: list[str] = []
    refreshed_any = False
    for config in DATASETS:
        try:
            record = _platform_record(gateway, config)
            refreshed.append(record)
            refreshed_any = True
        except Exception as exc:
            refresh_errors.append(type(exc).__name__)
            if config["dataset_id"] in previous:
                refreshed.append(previous[config["dataset_id"]])
            else:
                refreshed.append({**config, "status": "unavailable",
                                  "row_count": config["fallback_row_count"],
                                  "evaluation_status": None, "score_before": None,
                                  "score_after": None, "grade_before": None,
                                  "grade_after": None, "improvement_percent": None})

    if refreshed_any:
        updated_cache = {"cached_at": datetime.now(timezone.utc).isoformat(),
                         "datasets": refreshed}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        temp_path.write_text(json.dumps(updated_cache, indent=2), encoding="utf-8")
        temp_path.replace(cache_path)
        cached = updated_cache

    return _public_quality(cached, "platform" if refreshed_any else "cache",
                           ",".join(refresh_errors) if refresh_errors else None)


def create_router(root: Path | None = None):
    """Create GET /adaption/quality; the API owner mounts the returned router."""
    from fastapi import APIRouter
    router = APIRouter()

    @router.get("/adaption/quality")
    def get_quality() -> dict[str, Any]:
        return read_quality(root)

    return router


def main() -> None:
    print("adaption quality endpoint smoke ok:", read_quality().get("status"))


if __name__ == "__main__":
    main()
