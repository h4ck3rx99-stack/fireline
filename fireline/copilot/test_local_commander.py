from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from fireline.copilot.local_commander import DEFAULT_BASE_MODEL, LocalCommander


@pytest.mark.parametrize(("cuda_available", "bf16_supported", "expected_device", "expected_dtype"),
                         [(True, True, "cuda", "bfloat16"),
                          (True, False, "cuda", "float16"),
                          (False, False, "cpu", "float32")])
def test_loader_selects_cuda_or_cpu_and_loads_optional_lora(
        monkeypatch, tmp_path, cuda_available, bf16_supported, expected_device, expected_dtype):
    monkeypatch.setenv("FIRELINE_OFFLINE", "1")
    adapter_dir = tmp_path / "lora"
    adapter_dir.mkdir()
    calls = {}

    class Model:
        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            calls["eval"] = True
            return self

    model = Model()

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls["tokenizer"] = (name, kwargs)
            return object()

    class AutoModel:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls["model"] = (name, kwargs)
            return model

    class PeftModel:
        @staticmethod
        def from_pretrained(base, path, **kwargs):
            calls["adapter"] = (base, path, kwargs)
            return base

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: cuda_available,
                                  is_bf16_supported=lambda: bf16_supported)
    torch.float16 = "float16"
    torch.bfloat16 = "bfloat16"
    torch.float32 = "float32"
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModelForCausalLM = AutoModel
    transformers.AutoModelForImageTextToText = AutoModel
    peft = ModuleType("peft")
    peft.PeftModel = PeftModel
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", peft)

    commander = LocalCommander(base_model="local-model", lora_dir=adapter_dir)
    assert commander._load()
    assert calls["device"] == expected_device
    assert calls["tokenizer"] == ("local-model", {"local_files_only": True})
    assert calls["model"] == ("local-model", {
        "local_files_only": True,
        "dtype": expected_dtype,
    })
    assert calls["adapter"][1] == str(adapter_dir)
    assert calls["eval"]


def test_loader_uses_small_default_model(monkeypatch):
    assert DEFAULT_BASE_MODEL == "Qwen/Qwen3.5-2B"
    monkeypatch.setenv("FIRELINE_COMMANDER_BASE_MODEL", DEFAULT_BASE_MODEL)
    assert LocalCommander().base_model == DEFAULT_BASE_MODEL


def test_unusable_local_output_is_rejected_for_cache_or_template_fallback():
    assert LocalCommander._usable_output("{not valid json}", "situation") is None
    assert LocalCommander._usable_output("", "situation") is None
    assert LocalCommander._usable_output('{"assignments": []}', "situation") == '{"assignments": []}'
    assert LocalCommander._usable_output('{"answer": "unrelated"}', "situation") is None
    assert LocalCommander._usable_output(
        '{"assignments": [{"unit": "bad", "action": "move", '
        '"target_xy": [1, 2], "reason": "test"}]}',
        '{"units": [{"id": "engine_0"}]}') is None


def test_loader_uses_conditional_generation_architecture_for_qwen35(tmp_path, monkeypatch):
    import json

    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3_5ForConditionalGeneration"]
    }), encoding="utf-8")
    calls = []

    class Model:
        def to(self, _device):
            return self

        def eval(self):
            return self

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(_name, **_kwargs):
            return object()

    class AutoModel:
        @staticmethod
        def from_pretrained(_name, **_kwargs):
            calls.append("causal")
            return Model()

    class AutoImageText:
        @staticmethod
        def from_pretrained(_name, **_kwargs):
            calls.append("image_text")
            return Model()

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.float32 = "float32"
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModelForCausalLM = AutoModel
    transformers.AutoModelForImageTextToText = AutoImageText
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    assert LocalCommander(base_model=str(base), lora_dir=tmp_path / "no-lora")._load()
    assert calls == ["image_text"]


def _gpu_checkpoint_available() -> bool:
    model_dir = os.environ.get("FIRELINE_TEST_COMMANDER_MODEL_DIR")
    if not model_dir or not (Path(model_dir) / "config.json").is_file():
        return False
    if importlib.util.find_spec("torch") is None:
        return False
    import torch
    return bool(torch.cuda.is_available())


@pytest.mark.skipif(not _gpu_checkpoint_available(),
                    reason="requires a local commander checkpoint and CUDA")
def test_local_commander_gpu_checkpoint_smoke():
    model_dir = os.environ["FIRELINE_TEST_COMMANDER_MODEL_DIR"]
    text = LocalCommander(base_model=model_dir).generate(
        '{"fire":{"burning_cells":0}}', "Use only supplied facts.", 32)
    assert text
