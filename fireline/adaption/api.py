"""FastAPI endpoint for the Adaptive Data quality panel."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_quality(root: Path | None = None) -> dict[str, Any]:
    root = root or Path(__file__).resolve().parents[2]
    manifest = root / "runs" / "adaption_dataset.json"
    if not manifest.is_file():
        return {"status": "not_started", "source": None, "score_before": None,
                "score_after": None, "grade_before": None, "grade_after": None}
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "unavailable", "source": None, "score_before": None,
                "score_after": None, "grade_before": None, "grade_after": None}
    quality = data.get("quality") or {}
    history = []
    for run in data.get("history") or []:
        run_quality = run.get("quality") or {}
        history.append({"dataset_id": run.get("dataset_id"),
                        "status": run.get("status"),
                        "row_count": run.get("source_rows", run.get("row_count")),
                        "evaluation_status": run.get("evaluation_status"),
                        "actual_credits_spent": run.get("actual_credits_spent"),
                        "score_before": run_quality.get("score_before"),
                        "score_after": run_quality.get("score_after"),
                        "grade_before": run_quality.get("grade_before"),
                        "grade_after": run_quality.get("grade_after")})
    return {"status": data.get("status", "uploaded"),
            "source": data.get("source", "unknown"),
            "row_count": data.get("source_rows"),
            "progress": data.get("progress"),
            "estimated_credits": data.get("estimated_credits"),
            "evaluation_status": data.get("evaluation_status"),
            "actual_credits_spent": data.get("actual_credits_spent"),
            "score_before": quality.get("score_before"),
            "score_after": quality.get("score_after"),
            "grade_before": quality.get("grade_before"),
            "grade_after": quality.get("grade_after"),
            "improvement_percent": quality.get("improvement_percent"),
            "history": history}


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
