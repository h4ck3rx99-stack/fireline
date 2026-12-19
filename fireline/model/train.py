"""One-command training: `python -m fireline.model.train`.

Re-runs unchanged on the new dataset: the loader prefers real processed data and
falls back to fireline.testworld, so no code edits are needed at midnight.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fireline.model.bundle import ARTIFACT_DIR, ModelBundle, save_bundle
from fireline.model.ignition import train_ignition
from fireline.model.loader import DAILY_TARGET, load_daily, load_training_features
from fireline.model.report import REPORT_DIR, write_report
from fireline.model.temporal import DAILY_FEATURES, train_temporal


def train(*, seed: int = 0, out_dir: Path = ARTIFACT_DIR,
          report_dir: Path = REPORT_DIR, max_cells: int | None = None) -> dict[str, Any]:
    """Train both models, persist the bundle, write the report. Returns metrics."""
    fb = load_training_features(seed)
    df = fb.df
    if max_cells is not None and len(df) > max_cells:
        df = df.sample(n=max_cells, random_state=seed).reset_index(drop=True)

    ign = train_ignition(df, seed=seed, block=fb.block_size)
    daily = load_daily(seed)
    tmp = train_temporal(daily, seed=seed)
    bundle = ModelBundle(
        ignition=ign, temporal=tmp,
        meta=dict(seed=seed, source=fb.source, note=fb.note,
                  rows=len(df), daily_rows=len(daily), block_size=fb.block_size),
    )
    path = save_bundle(bundle, out_dir)

    ign_report = {**ign.metrics,
                  "positives": ign.neg_ratio_log.get("positives", 0),
                  "negatives": ign.neg_ratio_log.get("negatives", 0),
                  "neg_per_pos_trained": ign.neg_per_pos or 0.0}
    tmp_report = {**tmp.metrics, "fire_days": int(daily[DAILY_TARGET].sum())}
    paths = write_report(
        ign_report, tmp_report, ign.importance, ign.feature_cols,
        tmp.importance, DAILY_FEATURES,
        {**bundle.meta, "artifact": str(path)}, out_dir=report_dir,
        calibration_curve=ign.calibration_curve,
    )
    return {"ignition": ign.metrics, "temporal": tmp.metrics,
            "artifact": str(path), "report": str(paths["summary_md"]),
            "source": fb.source, "neg_ratio_log": ign.neg_ratio_log,
            "temporal_folds": tmp.folds}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train FIRELINE ignition + temporal models")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--report", type=Path, default=REPORT_DIR)
    ap.add_argument("--max-cells", type=int, default=None,
                    help="cap training cells (smoke tests / speed)")
    a = ap.parse_args()
    m = train(seed=a.seed, out_dir=a.out, report_dir=a.report, max_cells=a.max_cells)
    print(f"train ok [{m['source']}]: ignition AUC={m['ignition']['roc_auc']:.3f} "
          f"PR={m['ignition']['pr_auc']:.3f} Brier={m['ignition']['brier']:.3f} | "
          f"temporal AUC={m['temporal']['roc_auc']:.3f} "
          f"PR={m['temporal']['pr_auc']:.3f} | artifact={m['artifact']}")


if __name__ == "__main__":
    main()
