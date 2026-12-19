"""One-command training: `python -m fireline.model.train`.

Re-runs unchanged on the new dataset: the loader prefers real processed data and
falls back to fireline.testworld, so no code edits are needed at midnight.
Reports the detection-centre (default) and 3x3 label variants side by side, each
with a four-feature logistic-regression baseline, using the same spatial 8x8 km
block CV.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fireline.model.bundle import ARTIFACT_DIR, ModelBundle, save_bundle
from fireline.model.ignition import train_baseline, train_ignition
from fireline.model.loader import DAILY_TARGET, load_daily, load_training_features
from fireline.model.report import REPORT_DIR, write_report
from fireline.model.temporal import DAILY_FEATURES, train_temporal


def _sample(df, max_cells: int | None, seed: int):
    if max_cells is not None and len(df) > max_cells:
        return df.sample(n=max_cells, random_state=seed).reset_index(drop=True)
    return df


def _row(model: str, m: dict[str, Any], *, positives: int | None = None,
         negatives: int | None = None) -> dict[str, Any]:
    out = {"model": model,
           "roc_auc": m.get("roc_auc"), "pr_auc": m.get("pr_auc"), "brier": m.get("brier"),
           "prevalence": m.get("prevalence"), "oof_cells": m.get("oof_cells")}
    if positives is not None:
        out.update(positives=positives, negatives=negatives)
    return out


def train(*, seed: int = 0, out_dir: Path = ARTIFACT_DIR,
          report_dir: Path = REPORT_DIR, max_cells: int | None = None,
          label_mode: str = "cell", compare_labels: bool = True) -> dict[str, Any]:
    """Train both label variants + baselines + temporal model; persist the default one."""
    modes = ["cell", "3x3"] if compare_labels else [label_mode]
    if label_mode not in modes:
        modes = [label_mode] + modes
    rows: list[dict[str, Any]] = []
    primary = None
    primary_fb = None
    primary_ign = None
    for mode in modes:
        fb = load_training_features(seed, mode)
        df = _sample(fb.df, max_cells, seed)
        ign = train_ignition(df, seed=seed, block=fb.block_size)
        base = train_baseline(df, seed=seed, block=fb.block_size)
        rows.append(_row(f"lightgbm[{mode}]", ign.metrics,
                         positives=ign.neg_ratio_log.get("positives", 0),
                         negatives=ign.neg_ratio_log.get("negatives", 0)))
        rows.append(_row(f"logreg[fuel+slope+elevation+dist_to_water;{mode}]", base,
                         positives=int(base["positives"]), negatives=int(base["negatives"])))
        if mode == label_mode:
            primary, primary_fb, primary_ign = ign, fb, ign

    assert primary is not None and primary_fb is not None and primary_ign is not None
    daily = load_daily(seed)
    tmp = train_temporal(daily, seed=seed)
    rows.append(_row("temporal_danger",
                     {**tmp.metrics, "prevalence": tmp.metrics.get("fire_day_rate")},
                     positives=int(daily[DAILY_TARGET].sum()),
                     negatives=int(len(daily) - daily[DAILY_TARGET].sum())))

    bundle = ModelBundle(
        ignition=primary, temporal=tmp,
        meta=dict(seed=seed, source=primary_fb.source, note=primary_fb.note,
                  rows=len(_sample(primary_fb.df, max_cells, seed)),
                  daily_rows=len(daily), block_size=primary_fb.block_size,
                  label_mode=label_mode,
                  variants=[r["model"] for r in rows]),
    )
    path = save_bundle(bundle, out_dir)

    ign_report = {**primary.metrics,
                  "positives": primary.neg_ratio_log.get("positives", 0),
                  "negatives": primary.neg_ratio_log.get("negatives", 0),
                  "neg_per_pos_trained": primary.neg_per_pos or 0.0}
    tmp_report = {**tmp.metrics, "fire_days": int(daily[DAILY_TARGET].sum()),
                  "mean_daily_danger": tmp.mean_daily_danger}
    paths = write_report(
        ign_report, tmp_report, primary.importance, primary.feature_cols,
        tmp.importance, DAILY_FEATURES,
        {**bundle.meta, "artifact": str(path)}, out_dir=report_dir,
        calibration_curve=primary.calibration_curve, rows=rows,
    )
    return {"ignition": primary.metrics, "temporal": tmp.metrics, "rows": rows,
            "artifact": str(path), "report": str(paths["summary_md"]),
            "source": primary_fb.source, "neg_ratio_log": primary.neg_ratio_log,
            "temporal_folds": tmp.folds, "label_mode": label_mode,
            "mean_daily_danger": tmp.mean_daily_danger}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train FIRELINE ignition + temporal models")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--report", type=Path, default=REPORT_DIR)
    ap.add_argument("--max-cells", type=int, default=None,
                    help="cap training cells (smoke tests / speed)")
    ap.add_argument("--label-mode", choices=["cell", "3x3", "375m"], default="cell")
    ap.add_argument("--single-label", action="store_true", help="skip the variant comparison")
    a = ap.parse_args()
    m = train(seed=a.seed, out_dir=a.out, report_dir=a.report, max_cells=a.max_cells,
              label_mode=a.label_mode, compare_labels=not a.single_label)
    print(f"train ok [{m['source']}]: label={m['label_mode']}, artifact={m['artifact']}")
    for r in m["rows"]:
        print(f"  {r['model']:34s} AUC={r['roc_auc']:.3f} PR={r['pr_auc']:.3f} "
              f"Brier={r['brier']:.3f} preval={r['prevalence']:.3f} "
              f"pos={r.get('positives', '-')}")


if __name__ == "__main__":
    main()
