"""Lightweight EDA report for every file under data/raw."""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from fireline.data.clean import read_schema


def _table_mappings(schema: dict) -> dict[str, dict[str, str]]:
    result = {}
    for table, spec in schema.items():
        if not isinstance(spec, dict) or "columns" not in spec:
            continue
        mapping = {str(raw): str(canonical) for canonical, raw in spec["columns"].items()
                   if canonical != "fractions_prefix"}
        mapping.update({str(raw): str(canonical) for canonical, raw in spec.get("fraction_columns", {}).items()})
        result[table] = mapping
    return result


def _classify_table(path: Path, columns: list[str], schema: dict,
                    frame: pd.DataFrame | None = None) -> tuple[str | None, dict[str, str], float]:
    mappings = _table_mappings(schema)
    best: tuple[str | None, dict[str, str], float] = (None, {}, 0.0)
    for table, mapping in mappings.items():
        spec = schema[table]
        hits = {raw: canonical for raw, canonical in mapping.items() if raw in columns}
        expected_count = max(len(mapping), 1)
        score = len(hits) / expected_count
        if table == "terrain" and not spec.get("fraction_columns"):
            prefix = spec.get("columns", {}).get("fractions_prefix", "")
            if prefix:
                dynamic = {col: col for col in columns if col.startswith(prefix)}
                hits.update(dynamic)
                score = min(1.0, len(hits) / max(len(mapping) + len(dynamic), 1))
        if spec.get("file") == path.name:
            score = max(score, 1.0)
        else:
            # A twist may rename every header and the file itself. Compare
            # column guesses against each table's own canonical vocabulary
            # so the report can still identify the likely schema section.
            evidence = []
            for column in columns:
                series = frame[column] if frame is not None else pd.Series(dtype=float)
                canonical, basis = _candidate_canonical(column, series, table, {}, schema)
                if canonical in mapping.values():
                    evidence.append(1.0 if basis in {"schema column mapping", "range heuristic"}
                                    else 0.7 if basis == "name similarity" else 0.25)
                else:
                    evidence.append(0.0)
            if evidence:
                score = max(score, 0.85 * float(np.mean(evidence)))
        if score > best[2]:
            best = (table, hits, score)
    return best


def _candidate_canonical(raw_column: str, series: pd.Series, table: str | None,
                         exact_mappings: dict[str, str], schema: dict) -> tuple[str, str]:
    if raw_column in exact_mappings:
        return exact_mappings[raw_column], "schema column mapping"
    candidates = []
    raw_lower = raw_column.lower()
    tables = [table] if table else list(_table_mappings(schema))
    for table_name in tables:
        for raw_name, canonical in _table_mappings(schema).get(table_name, {}).items():
            name_score = max(SequenceMatcher(None, raw_column.lower(), raw_name.lower()).ratio(),
                             SequenceMatcher(None, raw_column.lower(), canonical.lower()).ratio())
            candidates.append((name_score, canonical, "name similarity"))
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric):
        lo, hi = float(numeric.min()), float(numeric.max())
        # Range checks act as strong evidence for renamed headers. Keep the
        # name component in the score so a matching semantic name still wins
        # when ranges alone are ambiguous (for example RH vs soil moisture).
        name_terms = {
            "temp_c": ("temp", "temperature", "thermal"),
            "wind_speed_ms": ("wind", "speed", "gust"),
            "wind_gust_ms": ("gust",),
            "rh_pct": ("humid", "rh"),
            "soil_moisture": ("moisture", "soil", "water"),
            "elevation_m": ("elevation", "altitude", "height", "dem"),
        }
        def named(canonical: str) -> bool:
            return any(term in raw_lower for term in name_terms.get(canonical, ()))

        canonical_order = ("temp_c", "wind_speed_ms", "wind_gust_ms", "rh_pct", "soil_moisture",
                           "elevation_m", "lat", "lon", "frp", "confidence")
        for canonical in canonical_order:
            range_score = 0.0
            if canonical == "temp_c" and -80 <= lo <= 120 and -40 <= hi <= 150:
                range_score = 0.28 + (0.25 if named(canonical) else 0.0)
            elif canonical in {"wind_speed_ms", "wind_gust_ms"} and 0 <= lo and hi <= 200:
                # 20..120 is characteristic of km/h source data and is
                # especially useful when the twist renames the column.
                range_score = (0.48 if hi >= 20 else 0.24) + (0.25 if named(canonical) else 0.0)
            elif canonical == "rh_pct" and 0 <= lo and hi <= 100:
                range_score = 0.28 + (0.25 if named(canonical) else 0.0)
            elif canonical == "soil_moisture" and 0 <= lo and hi <= 1:
                range_score = 0.28 + (0.25 if named(canonical) else 0.0)
            elif canonical == "elevation_m" and -500 <= lo and hi <= 12_000 and (named(canonical) or hi > 3000):
                range_score = 0.28 + (0.45 if named(canonical) and hi > 3000 else
                                       0.25 if named(canonical) else 0.35)
            elif canonical == "lat" and -90 <= lo and hi <= 90 and any(
                    token in raw_lower for token in ("lat", "latitude")):
                range_score = 0.2
            elif canonical == "lon" and -180 <= lo and hi <= 180 and any(
                    token in raw_lower for token in ("lon", "longitude")):
                range_score = 0.2
            elif canonical == "frp" and lo >= 0:
                range_score = 0.12
            # Avoid leaving a misleading name-only candidate when its values
            # are physically incompatible with that field.
            if range_score:
                candidates.append((range_score, canonical, "range heuristic"))
    if not candidates:
        return "unknown", "no close name/range match"
    score, canonical, basis = max(candidates, key=lambda candidate: candidate[0])
    return canonical, basis if score >= 0.18 else "weak name/range match"


def _numeric_unit_hint(raw_column: str, canonical: str, values: pd.Series,
                       table: str | None, schema: dict) -> str:
    spec = schema.get(table, {}) if table else {}
    transforms = spec.get("transforms", {})
    raw_mapping = spec.get("columns", {}).get(canonical)
    if raw_mapping is None:
        raw_mapping = spec.get("fraction_columns", {}).get(canonical)
    column_is_configured = raw_mapping == raw_column
    transform = transforms.get(canonical) if column_is_configured else None
    units = spec.get("units", {}).get(canonical) if column_is_configured else None
    if transform in {"fahrenheit_to_celsius", "kelvin_to_celsius", "kmh_to_ms", "mph_to_ms", "knots_to_ms"}:
        return {"fahrenheit_to_celsius": "degF source", "kelvin_to_celsius": "K source",
                "kmh_to_ms": "km/h? (schema conversion configured)", "mph_to_ms": "mph source",
                "knots_to_ms": "knots source"}[transform]
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if not len(vals):
        return "not inferable"
    lo, hi = float(vals.min()), float(vals.max())
    name = f"{raw_column} {canonical}".lower()
    if canonical == "temp_c" or "temp" in name or "temperature" in name:
        if 30 <= lo and hi <= 120:
            return f"degF? (schema says {units})" if units else "degF?"
        if -60 <= lo and hi <= 65:
            if transform == "fahrenheit_to_celsius":
                return "degF source"
            if units and units not in {"fixture", "identifier"}:
                return str(units)
            return "degC?"
    if canonical in {"wind_speed_ms", "wind_gust_ms"} or "wind" in name or "gust" in name:
        p99 = float(vals.quantile(0.99))
        if 0 <= lo and p99 < 15:
            if units and ("m/s" in str(units) or "ms" in str(units)):
                return str(units)
            return "m/s?"
        if 20 <= p99 <= 120:
            return f"km/h? (schema says {units})" if units else "km/h?"
    if canonical in {"rh_pct", "soil_moisture"} or "humid" in name or "moisture" in name:
        if 0 <= lo and hi <= 1:
            if transform == "fraction_to_percent":
                return "0-1 fraction source"
            return "0-1 fraction?"
        if 0 <= lo and hi <= 100:
            if transform == "percent_to_fraction":
                return "% source"
            if units and units not in {"fixture", "identifier"}:
                return str(units)
            return "%?"
    if canonical == "elevation_m" or any(token in name for token in ("elevation", "altitude", "height")):
        return "feet?" if hi > 3000 else "metres?"
    if units and units not in {"fixture", "identifier"}:
        return str(units)
    if 0 <= lo and hi <= 1:
        return "0-1 fraction?"
    if 0 <= lo and hi <= 100:
        return "%?"
    return "not inferable from range"


def _unit_hints(columns: list[str], schema: dict | None = None) -> list[str]:
    names = " ".join(columns).lower()
    hints = []
    schema = schema or read_schema()
    weather_columns = schema.get("weather", {}).get("columns", {})
    transforms = schema.get("weather", {}).get("transforms", {})
    wind_column = weather_columns.get("wind_speed_ms")
    if wind_column in columns and transforms.get("wind_speed_ms") in {"kmh_to_ms", "divide_by_3.6"}:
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
                table, exact_mappings, table_score = _classify_table(
                    path, [str(col) for col in frame.columns], schema, frame)
                sections.extend([f"Shape: `{frame.shape}`  ",
                                 f"Duplicate rows: `{int(frame.duplicated().sum())}`", "",
                                 f"Likely schema table: `{table or 'unknown'}` (schema match {table_score:.0%})",
                                 "", "| Column | Dtype | Missing % | Min | Median | Max | Unit hint |",
                                 "|---|---|---:|---:|---:|---:|---|"])
                for row in summary.to_dict(orient="records"):
                    col = row["column"]
                    values = frame[col]
                    if pd.api.types.is_numeric_dtype(values):
                        numeric = pd.to_numeric(values, errors="coerce")
                        lo, median, hi = numeric.min(), numeric.median(), numeric.max()
                        canonical, _ = _candidate_canonical(col, values, table, exact_mappings, schema)
                        lo, median, hi = (f"{x:.6g}" if pd.notna(x) else "—" for x in (lo, median, hi))
                    else:
                        lo = median = hi = unit_hint = "—"
                    if pd.api.types.is_numeric_dtype(values):
                        unit_hint = _numeric_unit_hint(col, canonical, values, table, schema)
                    sections.append(f"| `{col}` | `{row['dtype']}` | {row['missing_pct']:.3f} | "
                                    f"{lo} | {median} | {hi} | {unit_hint} |")
                sections.extend(["", "Likely canonical columns:", "",
                                 "| Raw column | Canonical column | Match basis |", "|---|---|---|"])
                for col in frame.columns:
                    canonical, basis = _candidate_canonical(str(col), frame[col], table, exact_mappings, schema)
                    sections.append(f"| `{col}` | `{canonical}` | {basis} |")
                hints = _unit_hints([str(c) for c in frame.columns], schema)
                if hints:
                    sections.extend(["", "Unit and coordinate hints:", *[f"- {x}" for x in hints]])
                coord_cols = [c for c in frame.columns if str(c).lower() in
                              {"lat", "latitude", "lon", "longitude", "elevation_m", "elevation_ft"} or
                              exact_mappings.get(str(c)) in {"lat", "lon", "elevation_m"}]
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
