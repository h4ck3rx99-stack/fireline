from __future__ import annotations

import json
from types import SimpleNamespace

import fireline.adaption.api as api
from fireline.adaption.api import CACHE_NAME, DATASETS, create_router, read_quality


def test_online_refresh_persists_both_datasets_and_running_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRELINE_OFFLINE", "0")
    calls = []

    class FakeGateway:
        def __init__(self, root):
            self.root = root

        def sdk_client(self, timeout_s=None):
            return object()

        def get_dataset_status(self, dataset_id):
            calls.append(("status", dataset_id))
            if dataset_id == DATASETS[0]["dataset_id"]:
                return SimpleNamespace(status="running", row_count=1200,
                                       progress={"percent": 83, "processed_rows": 1000})
            return SimpleNamespace(status="running", row_count=1632,
                                   progress={"percent": 0, "processed_rows": 0})

        def get_dataset_evaluation(self, dataset_id):
            calls.append(("evaluation", dataset_id))
            if dataset_id == DATASETS[0]["dataset_id"]:
                return SimpleNamespace(status="succeeded", quality=SimpleNamespace(
                    score_before=9.0, score_after=9.3, grade_before="A", grade_after="A",
                    improvement_percent=3.3))
            return SimpleNamespace(status=None, quality=None)

    monkeypatch.setattr(api, "AdaptionGateway", FakeGateway, raising=False)
    result = read_quality(tmp_path)
    assert result["data_source"] == "platform"
    assert result["dataset_id"] == DATASETS[0]["dataset_id"]
    assert result["status"] == "running"
    assert result["score_before"] == 9.0 and result["score_after"] == 9.3
    assert result["grade_before"] == result["grade_after"] == "A"
    assert result["improvement_percent"] == 3.3
    assert len(result["datasets"]) == 3
    assert [item["row_count"] for item in result["datasets"]] == [1200, 1632, 1632]
    assert calls == [(kind, config["dataset_id"])
                     for config in DATASETS for kind in ("status", "evaluation")]
    cached = json.loads((tmp_path / "runs" / CACHE_NAME).read_text(encoding="utf-8"))
    assert cached["cached_at"] == result["cached_at"]
    assert cached["datasets"][0]["score_after"] == 9.3


def test_offline_quality_uses_timestamped_cache_without_platform_access(tmp_path, monkeypatch):
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    (run_dir / CACHE_NAME).write_text(json.dumps({
        "cached_at": "2026-12-19T12:30:00+00:00",
        "datasets": [{"dataset_id": DATASETS[0]["dataset_id"],
                      "name": "wildfire_unit_assignments", "status": "running",
                      "row_count": 1200, "evaluation_status": "succeeded",
                      "score_before": 9.0, "score_after": 9.3,
                      "grade_before": "A", "grade_after": "A",
                      "improvement_percent": 3.3}]}, indent=2), encoding="utf-8")
    monkeypatch.setenv("FIRELINE_OFFLINE", "1")
    monkeypatch.setattr(api, "AdaptionGateway",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("offline endpoint must not create a client")),
                        raising=False)

    result = read_quality(tmp_path)
    assert result["data_source"] == "cache"
    assert result["cached_at"] == "2026-12-19T12:30:00+00:00"
    assert result["score_before"] == 9.0 and result["score_after"] == 9.3
    assert result["datasets"][0]["grade_after"] == "A"


def test_quality_route_and_empty_cache(tmp_path):
    assert read_quality(tmp_path)["status"] == "not_started"
    router = create_router(tmp_path)
    assert any(route.path == "/adaption/quality" for route in router.routes)
