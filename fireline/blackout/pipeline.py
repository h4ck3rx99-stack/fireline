"""THE BLACKOUT end-to-end: clean -> fit -> filter -> forecast -> calibrate -> score -> outputs.

CAL01 is scored leave-one-checkpoint-out (LOCO): to score cutoff k, the sensor model is fitted
without truth at k, and the calibrator is fitted on raw predictions at the OTHER cutoffs only.
BLIND01/02 use a sensor model fitted on all CAL01 checkpoints and a calibrator fitted on CAL01.
Every packet access goes through contract.available(scenario, cutoff).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from fireline.blackout import baselines, score
from fireline.blackout.contract import (BURNING, BURNT, PREDICTION_COLS, TARGETS, BlackoutData,
                                        N, available, cell_id)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "blackout"


@dataclass
class Config:
    n_particles: int = 300
    seed: int = 0
    horizons: tuple[int, int] = (3, 6)
    pf_kwargs: dict[str, Any] = field(default_factory=dict)
    baseline_members: int = 48
    burn_grid: tuple[float, ...] = (4.0, 6.0, 8.0, 10.0)   # burn_mean_steps candidates


def _with_burn(cfg: Config, burn: float) -> Config:
    return Config(cfg.n_particles, cfg.seed, cfg.horizons,
                  {**cfg.pf_kwargs, "burn_mean_steps": burn}, cfg.baseline_members, cfg.burn_grid)


def _total_brier(pred: dict, truth: dict, mask: np.ndarray) -> float:
    return float(sum(s["brier"] for s in score.score_checkpoint(pred, truth, mask).values()))


def choose_burn(raw_by_burn: dict[float, dict[int, dict]], truths: dict[int, dict],
                cuts: list[int], mask: np.ndarray) -> float:
    """Burn duration with the lowest raw Brier (sum over targets) on the given cutoffs only."""
    return min(raw_by_burn, key=lambda b: np.mean([_total_brier(raw_by_burn[b][c], truths[c],
                                                                mask) for c in cuts]))


# ----------------------------------------------------------------------------- components
def load(raw_dir: str) -> BlackoutData:
    from fireline.data.blackout import load_blackout
    return load_blackout(raw_dir)


def fit_kernel(data: BlackoutData):
    from fireline.model.blackout_ml import SpreadKernel
    return SpreadKernel().fit(data.transitions)


def fit_sensor(data: BlackoutData, exclude: tuple[int, ...]):
    from fireline.model.blackout_ml import SensorModel
    return SensorModel().fit(data, exclude_cutoffs=exclude)


def make_calibrator():
    from fireline.model.blackout_ml import Calibrator
    return Calibrator()


def wind_fn_for(weather_avail: pd.DataFrame) -> Callable[[int], Any]:
    from fireline.data.blackout import wind_field
    cache: dict[int, Any] = {}

    def fn(step: int):
        if step not in cache:
            cache[step] = wind_field(weather_avail, step)
        return cache[step]
    return fn


def ignition_xy(data: BlackoutData, scenario: str) -> tuple[int, int]:
    row = data.catalog[data.catalog["scenario_id"] == scenario].iloc[0]
    return tuple(int(v) for v in row["ignition_xy"])


def cutoffs_for(data: BlackoutData, scenario: str) -> list[int]:
    cp = data.checkpoints
    return sorted(int(c) for c in cp[cp["scenario_id"] == scenario]["cutoff_step"])


# ----------------------------------------------------------------------------- one checkpoint
def filter_predict(data: BlackoutData, scenario: str, cutoff: int, kernel, sensor,
                   cfg: Config) -> tuple[dict[str, np.ndarray], Any]:
    """Raw particle-filter forecast at one cutoff. ONLY available packets are passed on."""
    from fireline.sim.particle_filter import ParticleFilter
    th = available(data.thermal, scenario, cutoff)
    we = available(data.weather, scenario, cutoff)
    pf = ParticleFilter(data.terrain, kernel, sensor, ignition_xy(data, scenario),
                        n_particles=cfg.n_particles, seed=cfg.seed, wind_fn=wind_fn_for(we),
                        **cfg.pf_kwargs)
    post = pf.run(th, we, cutoff)
    pred = pf.forecast(post, we, horizons=cfg.horizons, seed=cfg.seed)
    return {t: np.asarray(pred[t], np.float32) for t in TARGETS}, post


def baseline_b(data: BlackoutData, scenario: str, cutoff: int, cfg: Config):
    we = available(data.weather, scenario, cutoff)
    return baselines.original_sim(data.terrain, ignition_xy(data, scenario), cutoff,
                                  wind_fn_for(we), n_members=cfg.baseline_members,
                                  seed=cfg.seed, horizons=cfg.horizons)


def _stack(preds: list[dict[str, np.ndarray]], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {t: np.concatenate([p[t][mask] for p in preds]) for t in TARGETS}


def _calibrate(raw_train: list[dict], truth_train: list[dict], raw_apply: dict,
               mask: np.ndarray) -> dict[str, np.ndarray]:
    cal = make_calibrator().fit(_stack(raw_train, mask), _stack(truth_train, mask))
    flat = cal.apply({t: raw_apply[t][mask] for t in TARGETS})
    out = {}
    for t in TARGETS:
        g = np.zeros((N, N), np.float32)
        g[mask] = flat[t]
        out[t] = g
    return out


# ----------------------------------------------------------------------------- CAL01 LOCO
def run_calibration(data: BlackoutData, kernel, cfg: Config, log=print) -> dict[str, Any]:
    scen = "CAL01"
    cuts = cutoffs_for(data, scen)
    mask = data.terrain.burnable.astype(bool)
    truths = {c: score.truth_grids(data.truth, c) for c in cuts}
    rows: list[dict[str, Any]] = []
    calibrated_preds: dict[int, dict[str, np.ndarray]] = {}
    chosen_burn: dict[int, float] = {}
    stage_preds: dict[int, dict[str, np.ndarray]] = {}
    caps: dict[int, Any] = {}
    calcap_preds: dict[int, dict[str, np.ndarray]] = {}
    for k in cuts:
        t0 = time.time()
        sensor_k = fit_sensor(data, exclude=(k,))
        others = [c for c in cuts if c != k]
        raw_by_burn = {b: {c: filter_predict(data, scen, c, kernel, sensor_k,
                                             _with_burn(cfg, b))[0] for c in cuts}
                       for b in cfg.burn_grid}
        burn_k = choose_burn(raw_by_burn, truths, others, mask)   # never looks at truth at k
        raw = raw_by_burn[burn_k]
        chosen_burn[k] = burn_k
        cal_k = _calibrate([raw[c] for c in others], [truths[c] for c in others], raw[k], mask)
        calibrated_preds[k] = cal_k
        from fireline.blackout.stagecal import StageCalibrator
        sc_k = StageCalibrator().fit([raw[c] for c in others], [truths[c] for c in others], mask)
        stage_k = sc_k.apply(raw[k], mask)
        from fireline.blackout.stagecal import TailCap
        cap_k = TailCap().fit([sc_k.apply(raw[c], mask) for c in others],
                              [truths[c] for c in others], mask)
        stage_k = cap_k.apply(stage_k)          # LOCO: cap fitted on the other checkpoints only
        stage_preds[k] = stage_k
        caps[k] = cap_k.params
        cal_others = [_calibrate([raw[c2] for c2 in others], [truths[c2] for c2 in others],
                                 raw[c], mask) for c in others]
        capo_k = TailCap().fit(cal_others, [truths[c] for c in others], mask)
        calcap_k = capo_k.apply(cal_k)
        calcap_preds[k] = calcap_k
        a_params = baselines.fit_latest_reading(data, scen, others)
        pred_a = baselines.latest_reading(available(data.thermal, scen, k), a_params,
                                          data.terrain.burnable)
        pred_b = baseline_b(data, scen, k, cfg)
        for name, pred in (("filter_calibrated", cal_k), ("filter_stagecal_capped", stage_k),
                           ("filter_calibrated_capped", calcap_k),
                           ("filter_raw", raw[k]),
                           ("baseline_a_latest_reading", pred_a),
                           ("baseline_b_original_sim", pred_b)):
            for t, s in score.score_checkpoint(pred, truths[k], mask).items():
                rows.append({"model": name, "cutoff": k, "target": t, **s})
        log(f"[blackout] CAL01 LOCO cutoff {k}: burn_mean_steps={burn_k} "
            f"({time.time() - t0:.0f}s)")
    return {"scores": pd.DataFrame(rows), "preds": calibrated_preds, "burn": chosen_burn,
            "stage_preds": stage_preds, "caps": caps, "calcap_preds": calcap_preds}


# ----------------------------------------------------------------------------- BLIND
def fit_blind_components(data: BlackoutData, kernel, cfg: Config) -> dict[str, Any]:
    """Sensor fitted on ALL CAL01 checkpoints + CAL01 raw predictions for the calibrator."""
    cal_cuts = cutoffs_for(data, "CAL01")
    mask = data.terrain.burnable.astype(bool)
    sensor = fit_sensor(data, exclude=())
    truths = {c: score.truth_grids(data.truth, c) for c in cal_cuts}
    raw_by_burn = {b: {c: filter_predict(data, "CAL01", c, kernel, sensor,
                                         _with_burn(cfg, b))[0] for c in cal_cuts}
                   for b in cfg.burn_grid}
    burn = choose_burn(raw_by_burn, truths, cal_cuts, mask)
    return {"sensor": sensor, "burn": burn, "cfg": _with_burn(cfg, burn),
            "cal_raw": [raw_by_burn[burn][c] for c in cal_cuts],
            "cal_truth": [truths[c] for c in cal_cuts]}


def run_blind(data: BlackoutData, kernel, scenario: str, cfg: Config, comp: dict[str, Any],
              log=print) -> dict[int, tuple[dict[str, np.ndarray], Any]]:
    mask = data.terrain.burnable.astype(bool)
    sensor, cal_raw, cal_truth = comp["sensor"], comp["cal_raw"], comp["cal_truth"]
    out = {}
    for c in cutoffs_for(data, scenario):
        raw, post = filter_predict(data, scenario, c, kernel, sensor, comp["cfg"])
        out[c] = (_calibrate(cal_raw, cal_truth, raw, mask), post, raw)
        log(f"[blackout] {scenario} cutoff {c} done")
    return out


def predictions_frame(scenario: str, preds: dict[int, dict[str, np.ndarray]]) -> pd.DataFrame:
    ys, xs = np.mgrid[0:N, 0:N]
    ids = [cell_id(int(x), int(y)) for x, y in zip(xs.ravel(), ys.ravel())]
    frames = []
    for c, p in sorted(preds.items()):
        frames.append(pd.DataFrame({"scenario_id": scenario, "cutoff_step": c, "cell_id": ids,
                                    **{t: np.round(p[t].ravel(), 5) for t in TARGETS}}))
    return pd.concat(frames, ignore_index=True)[PREDICTION_COLS]


def write_predictions(df: pd.DataFrame, scenario: str, out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"predictions_{scenario}.csv"
    df.to_csv(path, index=False)
    return path


def summarise_scores(scores: pd.DataFrame) -> pd.DataFrame:
    return (scores.groupby(["model", "target"])[["brier", "logloss", "auc"]].mean()
            .reset_index().sort_values(["target", "brier"]))


def run_all(raw_dir: str = "data/raw_twist", cfg: Config | None = None,
            out_dir: Path = OUT_DIR, log=print) -> dict[str, Any]:
    cfg = cfg or Config()
    t0 = time.time()
    data = load(raw_dir)
    kernel = fit_kernel(data)
    calib = run_calibration(data, kernel, cfg, log)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib["scores"].to_csv(out_dir / "scores_CAL01_loco.csv", index=False)
    write_predictions(predictions_frame("CAL01", calib["preds"]), "CAL01", out_dir)
    write_predictions(predictions_frame("CAL01", calib["stage_preds"]), "CAL01_stagecal", out_dir)
    write_predictions(predictions_frame("CAL01", calib["calcap_preds"]), "CAL01_calcap", out_dir)
    blind = {}
    comp = fit_blind_components(data, kernel, cfg)
    for scen in ("BLIND01", "BLIND02"):
        blind[scen] = run_blind(data, kernel, scen, cfg, comp, log)
        from fireline.blackout.stagecal import StageCalibrator, TailCap
        m = data.terrain.burnable.astype(bool)
        sc = StageCalibrator().fit(comp["cal_raw"], comp["cal_truth"], m)
        cap = TailCap().fit([sc.apply(r, m) for r in comp["cal_raw"]], comp["cal_truth"], m)
        stage_blind = {c: cap.apply(sc.apply(v[2], m)) for c, v in blind[scen].items()}
        capo = TailCap().fit([_calibrate(comp["cal_raw"], comp["cal_truth"], r, m)
                              for r in comp["cal_raw"]], comp["cal_truth"], m)
        orig_blind = {c: capo.apply(v[0]) for c, v in blind[scen].items()}
        # Official choice rule (fixed before results): the lower mean CAL01 LOCO log loss over
        # the 4 targets of original+cap vs stage+cap (ties -> stage+cap).
        ll = calib["scores"].groupby("model")["logloss"].mean()
        use_stage = (ll.get("filter_stagecal_capped", np.inf)
                     <= ll.get("filter_calibrated_capped", np.inf))
        official, alt = (stage_blind, orig_blind) if use_stage else (orig_blind, stage_blind)
        calib["official_calibrator"] = "stagecal_capped" if use_stage else "original_capped"
        write_predictions(predictions_frame(scen, alt),
                          f"{scen}_{'original_capped' if use_stage else 'stagecal_capped'}", out_dir)
        for c in blind[scen]:
            blind[scen][c] = (official[c], blind[scen][c][1], blind[scen][c][2])
        write_predictions(predictions_frame(scen, {c: v[0] for c, v in blind[scen].items()}),
                          scen, out_dir)
    summary = summarise_scores(calib["scores"])
    log(summary.to_string(index=False))
    log(f"[blackout] done in {time.time() - t0:.0f}s -> {out_dir}")
    return {"data": data, "calib": calib, "blind": blind, "summary": summary,
            "kernel": kernel, "comp": comp}
