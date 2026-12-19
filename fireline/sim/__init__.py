"""FIRELINE physics: vectorised cellular-automaton fire spread (OWNER: physics agent).

    from fireline.sim import step, run, load_params
    from fireline.sim.calibrate import calibrate, search, FireEvent
"""
from __future__ import annotations

__all__ = [
    "DEFAULT_PARAMS", "PARAMS_PATH", "load_params", "reload_params", "resolve_params",
    "run", "step",
]


def __getattr__(name: str):
    # Lazy so `python -m fireline.sim.engine` / `... .calibrate` do not double-import.
    if name in __all__:
        from fireline.sim import engine

        return getattr(engine, name)
    raise AttributeError(f"module 'fireline.sim' has no attribute {name!r}")
