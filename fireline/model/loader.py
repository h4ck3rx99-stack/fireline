"""Switchable data loader for the ML worker.

Everything is built/tested against ``fireline.testworld`` (make_grid / make_fires /
make_features) but the public functions prefer REAL processed data when it lands:

  1. ``fireline.data.features.load_wide_features()`` or ``data/processed/wide_features.csv``
     for the wide-box per-cell feature table.
  2. ``data/processed/fires.csv`` for canonical FIRMS detections.
  3. ``data/processed/daily_weather.csv`` for the temporal daily table.

If none of those exist we fall back to the synthetic stand-in. No dataset column
names appear here: only canonical names from ``contracts.py`` and the
model-internal canonical DAILY_* names defined below.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts import CELL_M, FEATURE_COLUMNS, FIRE_COLUMNS, GridState

# ---------------------------------------------------------------- canonical model tables
# Columns the temporal model expects. The data agent can emit a processed CSV with
# exactly these names; otherwise loader.synthesize_daily() supplies a stand-in.
DAILY_DATE = "date"
DAILY_TARGET = "fire_day"
DAILY_FEATURES: tuple[str, ...] = (
    "temp_c", "rh_pct", "vpd_kpa", "wind_speed_ms", "wind_dir_deg",
    "rain_mm", "soil_moisture", "days_since_rain", "doy_sin", "doy_cos",
)
DAILY_COLUMNS: tuple[str, ...] = (DAILY_DATE,) + DAILY_FEATURES + (DAILY_TARGET,)

PROCESSED = Path("data/processed")
WIDE_FEATURES_CSV = PROCESSED / "wide_features.csv"
FIRES_CSV = PROCESSED / "fires.csv"
DAILY_CSV = PROCESSED / "daily_weather.csv"


@dataclass
class FeatureBundle:
    df: pd.DataFrame
    source: str
    block_size: int          # spatial CV block edge in cells (80 = 8 km wide box, 16 = stand-in)
    fires: pd.DataFrame | None = None
    note: str = ""


# ---------------------------------------------------------------- helpers
def _ensure_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"feature table missing canonical columns: {missing}")
    out = df.copy()
    for c in FEATURE_COLUMNS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _labels_from_wide_fires(df: pd.DataFrame, fires: pd.DataFrame, buffer_cells: int = 4) -> pd.Series:
    """Label = cell within FIRMS 375 m footprint (~4 cells) of a cleaned wide detection.

    Uses ``wide_row``/``wide_col`` from the canonical fires table (emitted by fireline.data).
    """
    nr = int(df["row"].max()) + 1
    nc = int(df["col"].max()) + 1
    counts = np.zeros((nr, nc), dtype=np.int32)
    if {"wide_row", "wide_col"}.issubset(fires.columns):
        wr = fires["wide_row"].to_numpy(dtype=int, na_value=-1)
        wc = fires["wide_col"].to_numpy(dtype=int, na_value=-1)
    else:  # fall back to grid row/col if the wide indices are absent
        wr = fires["row"].to_numpy(dtype=int, na_value=-1)
        wc = fires["col"].to_numpy(dtype=int, na_value=-1)
    ok = (wr >= 0) & (wc >= 0) & (wr < nr) & (wc < nc)
    wr, wc = wr[ok], wc[ok]
    for dr in range(-buffer_cells, buffer_cells + 1):
        for dc in range(-buffer_cells, buffer_cells + 1):
            r = np.clip(wr + dr, 0, nr - 1)
            c = np.clip(wc + dc, 0, nc - 1)
            np.add.at(counts, (r, c), 1)
    rows = df["row"].to_numpy(dtype=int)
    cols = df["col"].to_numpy(dtype=int)
    return pd.Series((counts[rows, cols] > 0).astype(np.int8), index=df.index)


# ---------------------------------------------------------------- fires
def load_fires(seed: int = 0, *, grid: GridState | None = None) -> tuple[pd.DataFrame, str]:
    """Canonical FIRMS table. Real processed fires.csv wins; testworld otherwise."""
    if FIRES_CSV.exists():
        try:
            df = pd.read_csv(FIRES_CSV)
            missing = [c for c in FIRE_COLUMNS if c not in df.columns]
            if not missing:
                df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")
                return df[list(FIRE_COLUMNS)], f"processed:{FIRES_CSV}"
        except Exception:  # pragma: no cover - defensive against half-written files
            pass
    try:
        from fireline.data.ingest import load_fires as real_load_fires  # type: ignore

        df = real_load_fires(PROCESSED)
        if isinstance(df, pd.DataFrame) and set(FIRE_COLUMNS).issubset(df.columns):
            return df[list(FIRE_COLUMNS)], "fireline.data.ingest"
    except Exception:
        pass
    from fireline.testworld import make_fires, make_grid

    g = grid if grid is not None else make_grid(seed)
    return make_fires(g, seed=seed), "testworld"


# ---------------------------------------------------------------- spatial features
def load_training_features(seed: int = 0) -> FeatureBundle:
    """Wide-box feature table with a binary `label`; real data first, testworld fallback."""
    df: pd.DataFrame | None = None
    source = ""
    note = ""

    try:
        from fireline.data.features import load_wide_features  # type: ignore

        candidate = load_wide_features()
        if isinstance(candidate, pd.DataFrame) and set(FEATURE_COLUMNS).issubset(candidate.columns):
            df = candidate
            source = "wide:fireline.data.features"
    except Exception as exc:  # module may not exist yet
        note = f"load_wide_features unavailable ({type(exc).__name__})"

    if df is None and WIDE_FEATURES_CSV.exists():
        try:
            candidate = pd.read_csv(WIDE_FEATURES_CSV)
            if set(FEATURE_COLUMNS).issubset(candidate.columns):
                df = candidate
                source = f"wide_csv:{WIDE_FEATURES_CSV}"
        except Exception:
            pass

    fires: pd.DataFrame | None = None
    if df is not None:
        df = _ensure_features(df)
        if "label" not in df.columns:
            fires, _ = load_fires(seed)
            df["label"] = _labels_from_wide_fires(df, fires).to_numpy()
        df["label"] = df["label"].astype(np.int8).clip(0, 1)
    else:
        from fireline.testworld import make_features, make_fires, make_grid

        grid = make_grid(seed)
        fires = make_fires(grid, seed=seed)
        df = _ensure_features(make_features(grid, fires))
        source = "testworld"
        note = (note + " | using fireline.testworld.make_features/make_fires").strip(" |")

    block = 80 if source.startswith("wide") else 16
    return FeatureBundle(df=df, source=source, block_size=block, fires=fires, note=note)


# ---------------------------------------------------------------- grid -> feature frame
def feature_frame_from_grid(grid: GridState) -> pd.DataFrame:
    """Build the same FEATURE_COLUMNS frame for a 64x64 GridState at prediction time.

    History features come from ``grid.meta`` when the data agent attaches them;
    otherwise neutral defaults are used (documented as a known gap in HANDOFF.md).
    """
    n = grid.shape[0]
    rr, cc = np.mgrid[0:n, 0:n]
    meta = grid.meta or {}
    dist_fire = np.asarray(meta.get("dist_to_past_fire_m", np.full((n, n), 1e4)), dtype=np.float32)
    hist = np.asarray(meta.get("hist_burn_freq", np.zeros((n, n))), dtype=np.float32)
    # distance to nearest non-burnable cell (water/built), in metres
    water = ~grid.burnable
    dist_water = np.full((n, n), 1e4, dtype=np.float32)
    if water.any():
        wy, wx = np.argwhere(water)[:, 0], np.argwhere(water)[:, 1]
        d = np.full((n, n), np.inf)
        for y, x in zip(wy, wx):
            d = np.minimum(d, np.hypot(rr - y, cc - x))
        dist_water = np.minimum(d * CELL_M, 1e4).astype(np.float32)
    asp = np.radians(grid.aspect_deg)
    upslope = (grid.aspect_deg + 180.0) % 360.0
    return pd.DataFrame({
        "row": rr.ravel(), "col": cc.ravel(),
        "elevation_m": grid.elevation_m.ravel(), "slope_deg": grid.slope_deg.ravel(),
        "aspect_sin": np.sin(asp).ravel(), "aspect_cos": np.cos(asp).ravel(),
        "fuel_class": np.asarray(grid.fuel_class).ravel(),
        "fuel_density": grid.fuel_density.ravel(), "fuel_moisture": grid.fuel_moisture.ravel(),
        "dryness_index": (1.0 - grid.fuel_moisture).ravel(),
        "wind_upslope_align": np.cos(np.radians(upslope - 90.0)).ravel(),
        "dist_to_past_fire_m": dist_fire.ravel(), "hist_burn_freq": hist.ravel(),
        "dist_to_water_m": dist_water.ravel(),
    })


# ---------------------------------------------------------------- daily table
def _vpd(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    es = 0.6108 * np.exp(17.27 * np.asarray(temp_c) / (np.asarray(temp_c) + 237.3))
    return np.clip(es * (1.0 - np.asarray(rh_pct) / 100.0), 0.0, 10.0)


def load_daily(seed: int = 0) -> pd.DataFrame:
    """Daily fire-danger table. Real processed CSV wins; synthetic stand-in otherwise."""
    if DAILY_CSV.exists():
        try:
            df = pd.read_csv(DAILY_CSV)
            if set(DAILY_COLUMNS).issubset(df.columns):
                df[DAILY_DATE] = pd.to_datetime(df[DAILY_DATE])
                return df[list(DAILY_COLUMNS)].sort_values(DAILY_DATE).reset_index(drop=True)
        except Exception:
            pass
    fires, fsource = load_fires(seed)
    return synthesize_daily(fires, seed=seed, source=fsource)


def synthesize_daily(fires: pd.DataFrame, seed: int = 0, source: str = "testworld") -> pd.DataFrame:
    """Deterministic daily weather + FIRMS day labels for 2018-01-01 .. 2026-06-30.

    Seasonal signal: hot/dry Feb-May (fire season), rain Jun-Sep, soil moisture and
    days-since-rain carry over. Used only when real daily weather has not landed.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", "2026-06-30", freq="D")
    doy = dates.day_of_year.to_numpy()
    season = -np.cos(2 * np.pi * (doy - 105) / 365.25)  # peaks ~mid-April
    temp = 21.0 + 7.0 * season + rng.normal(0, 1.2, len(dates))
    rh = np.clip(52.0 - 22.0 * season + rng.normal(0, 4, len(dates)), 8, 100)
    rain = np.zeros(len(dates))
    monsoon = (doy >= 150) & (doy <= 265)
    rain[monsoon] = rng.gamma(1.2, 6.0, monsoon.sum())
    extra_mask = rng.random(len(dates)) < 0.04
    rain[extra_mask] += rng.gamma(1.0, 3.0, extra_mask.sum())
    ws = np.clip(3.0 + 2.5 * season + rng.normal(0, 0.5, len(dates)), 0, 20)
    wd = (215.0 + 25.0 * season + rng.normal(0, 12, len(dates))) % 360

    soil = np.empty(len(dates))
    s = 0.35
    for i, r in enumerate(rain):
        s = np.clip(0.97 * s + 0.004 * r, 0.02, 1.0)
        soil[i] = s
    days_since = np.empty(len(dates), dtype=int)
    count = 0
    for i, r in enumerate(rain):
        count = 0 if r > 0.5 else count + 1
        days_since[i] = count

    t = pd.to_datetime(fires["time_utc"], utc=True, errors="coerce")
    fire_days = set(t.dt.strftime("%Y-%m-%d").dropna().tolist())
    label = np.array([d.strftime("%Y-%m-%d") in fire_days for d in dates], dtype=np.int8)

    return pd.DataFrame({
        DAILY_DATE: dates,
        "temp_c": temp.astype(np.float32), "rh_pct": rh.astype(np.float32),
        "vpd_kpa": _vpd(temp, rh).astype(np.float32),
        "wind_speed_ms": ws.astype(np.float32), "wind_dir_deg": wd.astype(np.float32),
        "rain_mm": rain.astype(np.float32), "soil_moisture": soil.astype(np.float32),
        "days_since_rain": days_since.astype(np.float32),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25).astype(np.float32),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25).astype(np.float32),
        DAILY_TARGET: label,
    })


if __name__ == "__main__":  # smoke run (<20 s)
    fb = load_training_features(0)
    fires, fsrc = load_fires(0)
    daily = load_daily(0)
    g = None
    try:
        from fireline.testworld import make_grid

        g = make_grid(0)
    except Exception:
        pass
    print(f"loader ok: features={fb.df.shape} source={fb.source} block={fb.block_size}, "
          f"fires={len(fires)} ({fsrc}), daily={daily.shape}, "
          f"pos={int(fb.df['label'].sum())}")
