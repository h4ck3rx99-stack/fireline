"""Exposure / vulnerability zones and the model report written to runs/model_report/.

No plotting dependency is available (allowed: numpy, pandas, scikit-learn,
lightgbm), so the "SHAP-style summary plot" is a self-contained SVG bar chart of
gain-based importance plus a CSV ranking. Everything is deterministic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts import GridState

REPORT_DIR = Path("runs/model_report")


def vulnerability(burn_prob: np.ndarray, value: np.ndarray | None = None) -> np.ndarray:
    if value is None:
        value = np.ones_like(burn_prob)
    return np.clip(np.asarray(burn_prob, dtype=np.float32) * np.asarray(value, dtype=np.float32), 0, 1)


def top_zones(vuln: np.ndarray, grid: GridState, k: int = 5, radius: int = 3) -> list[dict[str, Any]]:
    """Greedy non-max suppression: top-K exposed cells, at least `radius` apart."""
    a = np.nan_to_num(vuln, nan=0.0).astype(np.float64)
    zones: list[dict[str, Any]] = []
    order = np.argsort(a.ravel())[::-1]
    for idx in order:
        if len(zones) >= k:
            break
        score = float(a.ravel()[idx])
        if score <= 0:
            break
        y, x = divmod(int(idx), a.shape[1])
        if any(max(abs(x - z["col"]), abs(y - z["row"])) <= radius for z in zones):
            continue
        zones.append({"row": y, "col": x, "radius": int(radius),
                      "score": round(score, 4),
                      "value": round(float(np.asarray(grid.value)[y, x]), 3)})
    return zones


def _importance_frame(importance: dict[str, list[float]], names: Sequence[str]) -> pd.DataFrame:
    gain = np.asarray(importance.get("gain", []), dtype=np.float64)
    split = np.asarray(importance.get("split", []), dtype=np.float64)
    if len(gain) != len(names):
        gain = np.zeros(len(names))
    if len(split) != len(names):
        split = np.zeros(len(names))
    df = pd.DataFrame({"feature": list(names), "gain": gain, "split": split})
    df["gain_share"] = df["gain"] / max(df["gain"].sum(), 1e-12)
    return df.sort_values("gain", ascending=False).reset_index(drop=True)


def _md_table(df: pd.DataFrame) -> str:
    """Markdown table without requiring `tabulate` (not an allowed dependency)."""
    cols = list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
                              for v in rec) + " |"
            for rec in df.itertuples(index=False, name=None)]
    return "\n".join([head, sep] + rows)


def _svg_bars(df: pd.DataFrame, title: str) -> str:
    n = len(df)
    if n == 0:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'></svg>"
    row_h, left, right, top = 26, 210, 60, 34
    w, h = left + right + 360, top + row_h * n + 20
    mx = float(df["gain"].max()) or 1.0
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
             "<rect width='100%' height='100%' fill='#0f1419'/>",
             f"<text x='16' y='22' fill='#e6edf3' font-family='sans-serif' font-size='15'>{title}</text>"]
    for i, row in df.iterrows():
        y = top + i * row_h
        bw = 360.0 * float(row["gain"]) / mx
        parts.append(f"<text x='{left - 8}' y='{y + 16}' fill='#c9d1d9' font-family='sans-serif' "
                     f"font-size='12' text-anchor='end'>{row['feature']}</text>")
        parts.append(f"<rect x='{left}' y='{y + 3}' width='{max(bw, 1):.1f}' height='16' fill='#f0883e'/>")
        parts.append(f"<text x='{left + max(bw, 1) + 6}' y='{y + 16}' fill='#8b949e' "
                     f"font-family='sans-serif' font-size='11'>{float(row['gain']):.0f}</text>")
    parts.append("</svg>")
    return "\n".join(parts)


def write_report(
    ignition_metrics: dict[str, Any], temporal_metrics: dict[str, Any],
    ign_importance: dict[str, list[float]], ign_names: Sequence[str],
    temp_importance: dict[str, list[float]], temp_names: Sequence[str],
    meta: dict[str, Any], *, out_dir: Path = REPORT_DIR,
    calibration_curve: list[dict[str, float]] | None = None,
    rows: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Write the metrics table. `rows` lets callers report label variants + baselines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    if rows is None:
        rows = [
            {"model": "spatial_ignition", **ignition_metrics},
            {"model": "temporal_danger", **temporal_metrics},
        ]
    table = pd.DataFrame([{k: v for k, v in r.items() if isinstance(v, (int, float, str))}
                          for r in rows])
    paths["metrics_csv"] = out_dir / "metrics.csv"
    table.to_csv(paths["metrics_csv"], index=False)

    paths["metrics_json"] = out_dir / "metrics.json"
    paths["metrics_json"].write_text(json.dumps(
        {"meta": meta, "models": rows, "spatial_ignition": ignition_metrics,
         "temporal_danger": temporal_metrics,
         "calibration_curve": calibration_curve or []}, indent=2, default=str))

    ig = _importance_frame(ign_importance, ign_names)
    tg = _importance_frame(temp_importance, temp_names)
    paths["ign_importance_csv"] = out_dir / "ignition_feature_importance.csv"
    paths["temp_importance_csv"] = out_dir / "temporal_feature_importance.csv"
    ig.to_csv(paths["ign_importance_csv"], index=False)
    tg.to_csv(paths["temp_importance_csv"], index=False)

    # "SHAP-style" gain ranking summary plot, no external plotting dep.
    paths["ign_importance_svg"] = out_dir / "ignition_importance.svg"
    paths["temp_importance_svg"] = out_dir / "temporal_importance.svg"
    paths["ign_importance_svg"].write_text(_svg_bars(ig, "Ignition model - gain importance (SHAP-style ranking)"))
    paths["temp_importance_svg"].write_text(_svg_bars(tg, "Temporal model - gain importance (SHAP-style ranking)"))

    lines = ["# FIRELINE model report", "", f"Source: {meta.get('source', 'unknown')}", "",
             "## Ignition serving decision", "",
             f"Served estimator: {meta.get('serve_model', 'unspecified')} on {meta.get('serve_feature_set', 'unspecified')} features.",
             f"Rule: {meta.get('serve_rule', 'not supplied')}",
             f"Previous pooled reference: {meta.get('current_pooled_reference', {})}", "",
             "## Validation metrics", "", _md_table(table), "",
             "## Top ignition features (gain)", "", _md_table(ig.head(10)), "",
             "## Top temporal features (gain)", "", _md_table(tg.head(10)), ""]
    paths["summary_md"] = out_dir / "summary.md"
    paths["summary_md"].write_text("\n".join(lines))
    return paths


if __name__ == "__main__":  # smoke run (<20 s)
    names = ["slope_deg", "fuel_density", "dryness_index"]
    p = write_report({"roc_auc": 0.8}, {"roc_auc": 0.7},
                     {"gain": [3.0, 2.0, 1.0], "split": [30, 20, 10]}, names,
                     {"gain": [1.0, 0.5], "split": [10, 5]}, names[:2],
                     {"source": "smoke"}, out_dir=Path("runs/model_report_smoke"))
    print(f"report ok: wrote {len(p)} files to {p['summary_md'].parent}")
