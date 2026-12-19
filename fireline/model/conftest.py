"""Shared fixtures keep the model test suite independent of local datasets."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def use_testworld_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force synthetic inputs and clear caches that may hold real local data."""
    monkeypatch.setenv("FIRELINE_MODEL_DATA", "testworld")

    from fireline.model.loader import load_daily, load_training_features
    from fireline.model.yearly import _load_wide_aux

    load_daily.cache_clear()
    load_training_features.cache_clear()
    _load_wide_aux.cache_clear()
