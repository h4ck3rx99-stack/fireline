"""TWIST.md rehearsal: build a messy copy of data/raw in data/raw_twist.

    python tools/make_fake_twist.py --src data/raw --dst data/raw_twist --seed 7

Every CSV: every column renamed, 10% rows dropped, 5% duplicated, rows shuffled.
Units changed on two columns: weather temperature degC -> degF, weather wind km/h -> m/s.
Binary/JSON layers (wide raster, grid_meta.json) are copied unchanged.
Also writes data/raw_twist/RENAMES.json (old -> new) so the rehearsal can be scored; the person
editing schema.yaml at 00:00 should work from `python -m fireline.data.profile` output, not this.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def mess(df: pd.DataFrame, rng: np.random.Generator, prefix: str) -> tuple[pd.DataFrame, dict]:
    keep = rng.random(len(df)) >= 0.10
    df = df[keep]
    dup = df.sample(frac=0.05, random_state=int(rng.integers(1 << 31)))
    df = pd.concat([df, dup]).sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    ren = {c: f"{prefix}_{i:02d}_{c[::-1][:6]}" for i, c in enumerate(df.columns)}
    return df.rename(columns=ren).reset_index(drop=True), ren


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw")
    ap.add_argument("--dst", default="data/raw_twist")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    rng = np.random.default_rng(a.seed)
    renames: dict[str, dict] = {}
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        out = dst / rel
        if f.is_dir():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix.lower() != ".csv":
            shutil.copy2(f, out)
            continue
        df = pd.read_csv(f, dtype=str)
        if f.name.startswith("weather"):
            t = pd.to_numeric(df["temperature_2m"], errors="coerce")
            df["temperature_2m"] = (t * 9 / 5 + 32).round(2).astype(str)
            for c in ("wind_speed_10m", "wind_gusts_10m"):
                df[c] = (pd.to_numeric(df[c], errors="coerce") / 3.6).round(3).astype(str)
        prefix = "w" if f.name.startswith("weather") else "g" if f.name.startswith("grid") else "f"
        n0 = len(df)
        df, ren = mess(df, rng, prefix)
        df.to_csv(out, index=False)
        renames[str(rel)] = {"rows_in": n0, "rows_out": len(df), "columns": ren}
        print(f"{rel}: {n0} -> {len(df)} rows, {len(ren)} columns renamed")
    (dst / "RENAMES.json").write_text(json.dumps(renames, indent=1))
    print(f"fake twist written to {dst} (units: temperature degF, wind m/s)")


if __name__ == "__main__":
    main()
