"""CLI entry point for fireline.api.

Default mode runs a fast offline smoke check (< 20 s).
Use `--serve` to launch the FastAPI server with uvicorn.
"""
from __future__ import annotations

import argparse

from fastapi.testclient import TestClient

from fireline.api.app import create_app


def _smoke() -> None:
    app = create_app()
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200, h.text
    runs = client.get("/runs")
    assert runs.status_code == 200, runs.text
    sim = client.post("/simulate", json={
        "scenario": "baseline_greedy",
        "seed": 0,
        "save": False,
        "overrides": {"n_steps": 12, "wind_speed_ms": 6.5, "wind_dir_deg": 250},
    })
    assert sim.status_code == 200, sim.text
    data = sim.json()
    assert set(data["replay"].keys()) == {"meta", "grid_static", "frames", "metrics"}
    res = client.get("/results")
    assert res.status_code == 200, res.text
    cr = client.get("/cleaning-report")
    assert cr.status_code == 200, cr.text
    aq = client.get("/adaption/quality")
    assert aq.status_code == 200, aq.text
    st = client.get("/copilot/sitrep")
    assert st.status_code == 200, st.text
    print(
        f"api smoke ok ({data['backend']}): {runs.json()['count']} run(s), "
        f"simulated {len(data['replay']['frames'])} frames, "
        f"burned={data['metrics']['burned_area_ha']} ha"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="FIRELINE FastAPI server & smoke check")
    ap.add_argument("--serve", action="store_true", help="Start uvicorn HTTP server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.serve:
        import uvicorn

        # Warm imports and the replay-summary cache now, so the first SITREP is fast.
        try:
            from fireline.api.context import CopilotContextStore
            CopilotContextStore().get_summary()
        except Exception as e:  # noqa: BLE001 - never block startup (e.g. no runs yet)
            print(f"[api] warm-up skipped: {type(e).__name__}: {e}")
        uvicorn.run("fireline.api.app:app", host=args.host, port=args.port, reload=False)
    else:
        _smoke()


if __name__ == "__main__":
    main()
