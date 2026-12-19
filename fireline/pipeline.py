"""One command, end to end (the midnight twist entry point):

    python -m fireline.pipeline --raw data/raw --run real [--n-seeds 30] [--world raw|test]

ingest -> train/predict risk -> (calibrate) -> Monte Carlo eval (steady + wind shift) -> replay.
Every stage is optional-import: a stage whose module has not landed is skipped and logged, so the
pipeline always produces a replay (on the synthetic world if the data stage is missing).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path


def _stage(name: str, fn, log: list) -> object:
    t0 = time.time()
    try:
        out = fn()
        log.append({"stage": name, "ok": True, "seconds": round(time.time() - t0, 1)})
        print(f"[pipeline] {name}: ok ({time.time() - t0:.1f} s)", flush=True)
        return out
    except Exception as e:  # noqa: BLE001
        log.append({"stage": name, "ok": False, "error": f"{type(e).__name__}: {e}"})
        print(f"[pipeline] {name}: SKIPPED ({type(e).__name__}: {e})", flush=True)
        traceback.print_exc(limit=1)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--run", default="real")
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--world", default="raw", choices=["raw", "test"])
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--allow-test-fallback", action="store_true",
                    help="if ingest fails, continue on the SYNTHETIC test world (default: stop)")
    ap.add_argument("--apply-calibration", action="store_true",
                    help="write calibrated params into config/physics.yaml (default: report only)")
    a = ap.parse_args()
    log: list = []
    run_dir = Path("runs") / a.run
    run_dir.mkdir(parents=True, exist_ok=True)

    world = a.world
    if world == "raw":
        def ingest():
            import subprocess, sys
            r = subprocess.run([sys.executable, "-m", "fireline.data.ingest", "--raw", a.raw, "--out", a.out])
            if r.returncode:
                raise RuntimeError(f"ingest exit {r.returncode}")
        if _stage("ingest", ingest, log) is None and not log[-1]["ok"]:
            if not a.allow_test_fallback:
                (run_dir / "pipeline_log.json").write_text(json.dumps({"world": "none", "stages": log}, indent=2))
                print("[pipeline] STOPPED: ingest failed on real data. Fix schema.yaml / data, or pass "
                      "--allow-test-fallback to run on the SYNTHETIC world (results would NOT be real).")
                raise SystemExit(2)
            world = "test"
            print("[pipeline] WARNING: continuing on the SYNTHETIC test world; results are NOT real data")
    if not a.skip_train:
        def train():
            import subprocess, sys
            r = subprocess.run([sys.executable, "-m", "fireline.model.train"])
            if r.returncode:
                raise RuntimeError(f"train exit {r.returncode}")
        _stage("train", train, log)
        def calibrate():
            import subprocess, sys
            r = subprocess.run([sys.executable, "-m", "fireline.sim.calibrate", "--raw", a.raw,
                                "--fires", str(Path(a.out) / "fires.csv"),
                                "--write" if a.apply_calibration else "--no-write"])
            if r.returncode:
                raise RuntimeError(f"calibrate exit {r.returncode}")
        _stage("calibrate", calibrate, log)

    from fireline.eval import runner
    s1 = _stage("eval_steady", lambda: runner.evaluate(world, a.raw, a.n_seeds, a.run), log)
    s2 = _stage("eval_wind_shift", lambda: runner.evaluate(world, a.raw, a.n_seeds, a.run, shift=True), log)
    from fireline.eval import report
    _stage("report", lambda: report.build(a.run), log)
    for s in (s1, s2):
        if s:
            print(runner.format_table(s))
    (run_dir / "pipeline_log.json").write_text(json.dumps({"world": world, "stages": log}, indent=2))
    print(f"[pipeline] done -> {run_dir}")


if __name__ == "__main__":
    main()
