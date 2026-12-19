from __future__ import annotations

import json
import zipfile

import pytest

import fireline.adaption.autoscientist as autoscientist


def test_no_argument_smoke_does_not_launch():
    assert autoscientist.main([]) == 0


def test_launcher_refuses_without_confirm_before_constructing_client(monkeypatch, tmp_path):
    monkeypatch.setattr(
        autoscientist, "AdaptionGateway",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("the launch guard must run before client setup")))
    plan = tmp_path / "plan.json"
    plan.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as raised:
        autoscientist.main(["--plan", str(plan)])
    assert raised.value.code == 2


def test_plan_requires_zero_augmentation_rows(tmp_path):
    plan = {
        "dataset_id": "dataset",
        "model": "Qwen/Qwen3.5-2B",
        "training_method": "instruction",
        "data_format": "instruction",
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
        "max_iterations": 1,
        "target_win_rate": 0.7,
        "hyperparams": {"training_type": "lora"},
        "augmentation_domain_rows": 1,
        "augmentation_general_rows": 0,
        "idempotency_key": "key",
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="zero"):
        autoscientist._load_plan(path)


def test_artifact_extraction_rejects_paths_outside_lora_folder(tmp_path):
    archive_path = tmp_path / "artifact.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escaped.txt", "not extracted")
    destination = tmp_path / "commander_lora"
    destination.mkdir()
    with pytest.raises(ValueError, match="outside"):
        autoscientist._safe_extract(archive_path, destination)
    assert not (tmp_path / "escaped.txt").exists()
