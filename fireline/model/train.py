"""One-command year-aware ignition and temporal-danger training."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fireline.model.bundle import ARTIFACT_DIR, ModelBundle, save_bundle
from fireline.model.ignition import IgnitionBundle
from fireline.model.loader import DAILY_TARGET, load_daily
from fireline.model.report import REPORT_DIR, write_report
from fireline.model.temporal import DAILY_FEATURES, train_temporal
from fireline.model.yearly import (
    as_bundle_model, choose_served_model, evaluate_feature_sets, fit_candidate_full,
    load_yearly_month_samples,
)


def train(*, seed: int = 0, out_dir: Path = ARTIFACT_DIR,
          report_dir: Path = REPORT_DIR, max_cells: int | None = None,
          n_splits: int = 4) -> dict[str, Any]:
    """Compare old/new features under year-aware monthly labels and persist the winner."""
    fb, yearly = load_yearly_month_samples(seed=seed, max_rows=max_cells)
    comparison = evaluate_feature_sets(yearly, seed=seed, n_splits=n_splits)
    selected = fit_candidate_full(yearly, choose_served_model(comparison), seed=seed)
    served: IgnitionBundle = as_bundle_model(selected, yearly)
    rows: list[dict[str, Any]] = [
        {"feature_set": "previous_pooled_reference", "estimator": "lightgbm",
         "model": "legacy_pooled_lightgbm", "roc_auc": 0.6366, "pr_auc": 0.01176,
         "brier": 0.007335, "prevalence": 0.007403, "oof_rows": 978524},
        {"feature_set": "previous_pooled_reference", "estimator": "logistic",
         "model": "legacy_pooled_logistic_4_features", "roc_auc": 0.6412,
         "pr_auc": 0.01156, "brier": 0.007340, "prevalence": 0.007403,
         "oof_rows": 978524},
    ]
    for key, fit in comparison.items():
        rows.append({"feature_set": "old" if key.startswith("old_") else "new",
                     "estimator": fit.model_type, "model": key, **fit.metrics})

    daily = load_daily(seed)
    tmp = train_temporal(daily, seed=seed)
    rows.append({"feature_set": "temporal", "estimator": "lightgbm", "model": "temporal_danger",
                 "roc_auc": tmp.metrics.get("roc_auc"), "pr_auc": tmp.metrics.get("pr_auc"),
                 "brier": tmp.metrics.get("brier"), "prevalence": tmp.metrics.get("fire_day_rate"),
                 "oof_rows": tmp.metrics.get("oof_days")})

    pooled_reference = {
        "lightgbm": {"roc_auc": 0.6366, "pr_auc": 0.01176,
                     "brier": 0.007335, "prevalence": 0.007403},
        "logistic_4_features": {"roc_auc": 0.6412, "pr_auc": 0.01156,
                                "brier": 0.007340, "prevalence": 0.007403},
    }
    serve_rule = "Serve LightGBM only if new-feature ROC-AUC and PR-AUC both exceed logistic"
    bundle = ModelBundle(
        ignition=served, temporal=tmp,
        meta=dict(seed=seed, source=fb.source, note=yearly.note,
                  rows=len(yearly.rows), block_size=yearly.block_size,
                  daily_rows=len(daily), label_years=yearly.label_years,
                  label_unit="cell-month", serve_model=selected.model_type,
                  serve_feature_set="new", serve_rule=serve_rule,
                  current_pooled_reference=pooled_reference),
    )
    path = save_bundle(bundle, out_dir)

    ign_report = {**selected.metrics, "serve_model": selected.model_type,
                  "serve_rule": serve_rule, "current_pooled_reference": pooled_reference}
    tmp_report = {**tmp.metrics, "fire_days": int(daily[DAILY_TARGET].sum()),
                  "mean_daily_danger": tmp.mean_daily_danger}
    paths = write_report(
        ign_report, tmp_report, selected.importance, selected.feature_cols,
        tmp.importance, DAILY_FEATURES,
        {**bundle.meta, "artifact": str(path)}, out_dir=report_dir,
        calibration_curve=selected.calibration_curve or [], rows=rows,
    )
    return {"ignition": selected.metrics, "temporal": tmp.metrics, "rows": rows,
            "artifact": str(path), "report": str(paths["summary_md"]),
            "source": fb.source, "comparison": comparison,
            "serve_model": selected.model_type, "serve_feature_set": "new",
            "label_years": yearly.label_years, "temporal_folds": tmp.folds,
            "mean_daily_danger": tmp.mean_daily_danger}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train FIRELINE year-aware ignition + temporal models")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    ap.add_argument("--report", type=Path, default=REPORT_DIR)
    ap.add_argument("--max-cells", type=int, default=None,
                    help="cap sampled cell-month rows (smoke tests / speed)")
    ap.add_argument("--folds", type=int, default=4, help="spatial block CV folds")
    a = ap.parse_args()
    m = train(seed=a.seed, out_dir=a.out, report_dir=a.report,
              max_cells=a.max_cells, n_splits=a.folds)
    print(f"train ok [{m['source']}]: served={m['serve_model']} on new features, artifact={m['artifact']}")
    for row in m["rows"]:
        print(f"  {row['model']:24s} AUC={row['roc_auc']:.3f} PR={row['pr_auc']:.3f} "
              f"Brier={row['brier']:.3f} preval={row['prevalence']:.6f}")


if __name__ == "__main__":
    main()
