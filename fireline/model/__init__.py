"""FIRELINE ML worker: spatial ignition + temporal danger + spread-risk maps.

Imports are lazy so `python -m fireline.model.train` does not double-import the
train submodule through the package __init__.
"""
from __future__ import annotations

__all__ = ["predict", "train", "load_model", "clear_model_cache", "predict_meta"]


def __getattr__(name: str):  # PEP 562
    if name in ("predict", "load_model", "clear_model_cache", "predict_meta"):
        from fireline.model import inference

        return getattr(inference, name)
    if name == "train":
        from fireline.model.train import train as _train

        return _train
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
