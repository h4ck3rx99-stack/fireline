from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from fireline.copilot.local_commander import DEFAULT_BASE_MODEL, LocalCommander


@pytest.mark.parametrize(("cuda_available", "expected_device"),
                         [(True, "cuda"), (False, "cpu")])
def test_loader_selects_cuda_or_cpu_and_loads_optional_lora(
        monkeypatch, tmp_path, cuda_available, expected_device):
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
    torch.cuda = SimpleNamespace(is_available=lambda: cuda_available)
    torch.float16 = "float16"
    torch.float32 = "float32"
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModelForCausalLM = AutoModel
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
        "torch_dtype": "float16" if cuda_available else "float32",
    })
    assert calls["adapter"][1] == str(adapter_dir)
    assert calls["eval"]


def test_loader_uses_small_default_model():
    assert DEFAULT_BASE_MODEL == "Qwen/Qwen3.5-0.8B"
    assert LocalCommander().base_model == DEFAULT_BASE_MODEL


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
