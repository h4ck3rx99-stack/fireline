from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def adaption_tests_are_offline(monkeypatch):
    monkeypatch.setenv("FIRELINE_OFFLINE", "1")
