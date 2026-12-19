"""Lightweight EDA report for every file under data/raw."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.data.clean import read_schema


def _unit_hints(columns: list[str], schema: dict | None = None) -> list[str]:
    names = " ".join(columns).lower()
    hints = []
    schema = schema or read_schema()
    weather_columns = schema.get("weather", {}).get("columns", {})
    if weather_columns.get("wind_kmh") in columns:
        hints.append("wind appears to be km/h per config/schema.yaml (divide by 3.6 for m/s)")
    if weather_columns.get("temp_c") in columns:
        hints.append("temperature appears to be Celsius per config/schema.yaml")
    if weather_columns.get("rh_pct") in columns:
        hints.append("relative humidity appears to be percent per config/schema.yaml")
    if any(x in names for x in ("fahrenheit", "temp_f", "degf")):
        hints.append("temperature appears to be Fahrenheit (convert to degC)")
    elif any(x in names for x in ("temperature_2m", "temp_c", "degc")):
        hints.append("temperature appears to be Celsius")
    if any(x in names for x in ("kmh", "km_h", "km/h")):
        hints.append("wind appears to be km/h (divide by 3.6 for m/s)")
    elif any(x in names for x in ("wind_speed_ms", "wind_speed_m_s")):
        hints.append("wind appears to be m/s")
    if "relative_humidity" in names or "rh_pct" in names:
        hints.append("relative humidity appears to be percent")
    elif "moisture" in names:
        hints.append("moisture likely uses a 0-1 fraction; inspect source metadata")
    if any(x in names for x in ("elevation_ft", "height_ft", "feet")):
        hints.append("elevation appears to be feet (multiply by 0.3048 for metres)")
    elif any(x in names for x in ("elevation_m", "height_m")):
        hints.append("elevation appears to be metres")
    if any(x in names for x in ("lat", "latitude")) and any(x in names for x in ("lon", "longitude")):
        hints.append("geographic coordinate columns detected; expected degrees")
    return hints


def profile(raw_dir: str | Path = "data/raw", out_path: str | Path = "runs/profile.md",
            schema_path: str | Path | None = None) -> str:
    raw = Path(raw_dir)
    schema = read_schema(schema_path)
    sections = ["# Raw data profile", "", f"Input directory: `{raw}`", ""]
    files = sorted(p for p in raw.rglob("*") if p.is_file())
    for path in files:
        rel = path.relative_to(raw).as_posix()
        sections.extend([f"## `{rel}`", ""])
        try:
            if path.suffix.lower() == ".csv":
                frame = pd.read_csv(path)
                missing = (frame.isna().mean() * 100).rename("missing_pct").rename_axis("column").reset_index()
                dtypes = frame.dtypes.astype(str).rename("dtype").rename_axis("column").reset_index()
                summary = dtypes.merge(missing, on="column")
                sections.extend([f"Shape: `{frame.shape}`  ",
                                 f"Duplicate rows: `{int(frame.duplicated().sum())}`", "",
                                 "| Column | Dtype | Missing % |", "|---|---:|---:|"])
                sections.extend(f"| `{row.column}` | `{row.dtype}` | {row.missing_pct:.3f} |"
                                for row in summary.itertuples(index=False))
                hints = _unit_hints([str(c) for c in frame.columns], schema)
                if hints:
                    sections.extend(["", "Unit and coordinate hints:", *[f"- {x}" for x in hints]])
                coord_cols = [c for c in frame.columns if str(c).lower() in
                              {"lat", "latitude", "lon", "longitude", "elevation_m", "elevation_ft"}]
                if coord_cols:
                    sections.extend(["", "Coordinate/value ranges:"])
                    for col in coord_cols:
                        series = pd.to_numeric(frame[col], errors="coerce")
                        sections.append(f"- `{col}`: {series.min()} to {series.max()}")
            elif path.suffix.lower() == ".npz":
                with np.load(path) as archive:
                    sections.append(f"Arrays: `{len(archive.files)}`")
                    sections.extend(["", "| Array | Shape | Dtype | Missing % | Range |", "|---|---:|---|---:|---|"])
                    for name in archive.files:
                        array = archive[name]
                        missing = float(np.isnan(array).mean() * 100) if np.issubdtype(array.dtype, np.number) else 0
                        value_range = (f"{np.nanmin(array)} to {np.nanmax(array)}"
                                       if np.issubdtype(array.dtype, np.number) and array.size else "—")
                        sections.append(f"| `{name}` | `{array.shape}` | `{array.dtype}` | {missing:.3f} | {value_range} |")
            elif path.suffix.lower() == ".json":
                obj: Any = json.loads(path.read_text(encoding="utf-8"))
                sections.append(f"JSON root type: `{type(obj).__name__}`; top-level keys: `{list(obj) if isinstance(obj, dict) else len(obj)}`")
                if isinstance(obj, dict):
                    spatial = {key: value for key, value in obj.items()
                               if any(token in str(key).lower() for token in ("bbox", "bound", "lat", "lon", "center"))}
                    if spatial:
                        sections.extend(["", "Spatial metadata:", "```json", json.dumps(spatial, indent=2), "```"])
            else:
                sections.append(f"File size: `{path.stat().st_size}` bytes (unsupported tabular format)")
        except Exception as exc:
            sections.append(f"Could not profile file: `{type(exc).__name__}: {exc}`")
        sections.append("")
    result = "\n".join(sections)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(result, encoding="utf-8")
    print(result)
    print(f"saved profile to {target}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("runs/profile.md"))
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print("profile smoke ok")
    else:
        profile(args.raw, args.out, args.schema)


if __name__ == "__main__":
    main()
