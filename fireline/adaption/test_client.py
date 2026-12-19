from __future__ import annotations

import json
from types import SimpleNamespace

from fireline.adaption.client import (
    AdaptionGateway, load_api_key, response_credit_usage,
)


def test_load_api_key_sets_process_environment_without_echo(tmp_path, monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    monkeypatch.delenv("FIRELINE_OFFLINE", raising=False)
    (tmp_path / ".env").write_text("ADAPTION_API_KEY='sample-secret'\n", encoding="utf-8")
    assert load_api_key(tmp_path) == "sample-secret"
    assert __import__("os").environ["ADAPTION_API_KEY"] == "sample-secret"


def test_offline_mode_skips_environment_file_and_sdk(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRELINE_OFFLINE", "1")
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    (tmp_path / ".env").write_text("ADAPTION_API_KEY='must-not-be-read'\n", encoding="utf-8")
    assert load_api_key(tmp_path) is None
    gateway = AdaptionGateway(tmp_path)
    assert gateway.sdk_client() is None
    assert gateway.generate("prompt", "rules", "offline template") == "offline template"
    assert not (tmp_path / "runs" / "adaption_cache").exists()


def test_gateway_uses_template_when_sdk_key_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    gateway = AdaptionGateway(tmp_path)
    assert gateway.generate("same", "rules", "local answer") == "local answer"
    assert not (tmp_path / "runs" / "adaption_cache").exists()


def test_gateway_serves_persisted_response_without_constructing_sdk(tmp_path, monkeypatch):
    gateway = AdaptionGateway(tmp_path)
    path = gateway._cache_path("gemma-4-31b-it", "rules", "cached prompt")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"text": "cached answer"}), encoding="utf-8")

    def should_not_create_client(timeout_s=None):
        raise AssertionError("cache hit must avoid the online SDK")

    monkeypatch.setattr(gateway, "sdk_client", should_not_create_client)
    assert gateway.generate("cached prompt", "rules", "offline template") == "cached answer"


def test_offline_commander_precedes_cache_and_template(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRELINE_OFFLINE", "1")
    gateway = AdaptionGateway(tmp_path)
    path = gateway._cache_path(gateway.model, "rules", "prompt")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"text": "cached answer"}), encoding="utf-8")
    text, source = gateway.generate_with_source(
        "prompt", "rules", "template answer", offline_fallback=lambda *_: "local answer")
    assert (text, source) == ("local answer", "offline_commander")


def test_cache_precedes_template_when_local_commander_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("FIRELINE_OFFLINE", "1")
    gateway = AdaptionGateway(tmp_path)
    path = gateway._cache_path(gateway.model, "rules", "prompt")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"text": "cached answer"}), encoding="utf-8")
    text, source = gateway.generate_with_source(
        "prompt", "rules", "template answer", offline_fallback=lambda *_: None)
    assert (text, source) == ("cached answer", "cache")


def test_online_response_precedes_local_commander_and_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("FIRELINE_OFFLINE", raising=False)
    gateway = AdaptionGateway(tmp_path)
    path = gateway._cache_path(gateway.model, "rules", "prompt")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"text": "cached answer"}), encoding="utf-8")

    class Responses:
        @staticmethod
        def create(**kwargs):
            return SimpleNamespace(output_text="online answer", usage=None, id="response-1")

    monkeypatch.setattr(gateway, "sdk_client", lambda: SimpleNamespace(responses=Responses()))
    text, source = gateway.generate_with_source(
        "prompt", "rules", "template answer", offline_fallback=lambda *_: "local answer")
    assert (text, source) == ("online answer", "online")


def test_credit_events_are_saved_as_json(tmp_path):
    gateway = AdaptionGateway(tmp_path)
    gateway.record_credit_estimate("adaptive-data", 4)
    gateway.record_credits_spent("adaptive-data", 3, "run-1")
    events = json.loads((tmp_path / "runs" / "adaption_usage.json").read_text(encoding="utf-8"))
    assert [event["kind"] for event in events] == ["estimate", "credits_spent"]
    assert events[-1]["credits"] == 3


def test_start_guard_estimates_and_refuses_jobs_over_100(tmp_path, monkeypatch):
    class FakeDatasets:
        def __init__(self):
            self.calls = []

        def adapt(self, dataset_id, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(estimated_credits_consumed=101,
                                   estimated_minutes=4, run_id=None, dataset_id=None)

    fake = SimpleNamespace(datasets=FakeDatasets())
    gateway = AdaptionGateway(tmp_path)
    monkeypatch.setattr(gateway, "sdk_client", lambda timeout_s=None: fake)
    estimate, run, credits = gateway.start_dataset_adaptation(
        "dataset", {"prompt": "instruction"}, {"max_rows": 100})
    assert estimate.estimated_credits_consumed == 101
    assert run is None and credits == 101
    assert [call.get("estimate") for call in fake.datasets.calls] == [True]
    assert (tmp_path / "log.txt").read_text(encoding="utf-8").endswith(
        "[ADAPTION] estimate adaptive-data: 101 credits\n")


def test_response_credits_use_reported_tokens_and_cached_input_rate():
    usage = SimpleNamespace(input_tokens=10, output_tokens=5,
                            input_tokens_details={"cached_tokens": 2})
    assert response_credit_usage("qwen3.5-397b", usage) == 0.00002236
    assert response_credit_usage("unknown-model", usage) is None
