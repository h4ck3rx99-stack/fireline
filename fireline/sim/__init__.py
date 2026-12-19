"""FIRELINE physics: vectorised cellular-automaton fire spread (OWNER: physics agent)."""
from fireline.sim.engine import (
    DEFAULT_PARAMS, PARAMS_PATH, load_params, reload_params, resolve_params, run, step,
)

__all__ = [
    "DEFAULT_PARAMS", "PARAMS_PATH", "load_params", "reload_params", "resolve_params",
    "run", "step",
]
