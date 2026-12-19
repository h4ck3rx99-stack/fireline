from __future__ import annotations

import json

from fireline.adaption.api import create_router, read_quality


def test_quality_route_exposes_adaptation_results(tmp_path):
    assert read_quality(tmp_path)["status"] == "not_started"
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    (run_dir / "adaption_dataset.json").write_text(json.dumps({
        "status": "succeeded", "source": "testworld_proxy", "source_rows": 1200,
        "evaluation_status": "succeeded", "actual_credits_spent": 12.0,
        "progress": {"percent": 100, "processed_rows": 1200, "total_rows": 1200},
        "estimated_credits": 12.0,
        "quality": {"score_before": 4.0, "score_after": 7.5,
                    "grade_before": "C", "grade_after": "A",
                    "improvement_percent": 87.5},
        "history": [{"dataset_id": "prior", "status": "succeeded",
                     "source_rows": 1200, "evaluation_status": "succeeded",
                     "actual_credits_spent": 12.0,
                     "quality": {"score_before": 3.0, "score_after": 6.0,
                                 "grade_before": "D", "grade_after": "B"}}],
    }), encoding="utf-8")
    quality = read_quality(tmp_path)
    assert quality["score_before"] == 4.0
    assert quality["score_after"] == 7.5
    assert quality["actual_credits_spent"] == 12.0
    assert quality["progress"]["percent"] == 100
    assert quality["estimated_credits"] == 12.0
    assert quality["history"][0]["score_before"] == 3.0
    assert quality["history"][0]["score_after"] == 6.0
    router = create_router(tmp_path)
    assert any(route.path == "/adaption/quality" for route in router.routes)
