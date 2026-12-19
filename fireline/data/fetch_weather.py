"""Refresh the hourly Open-Meteo history for the Ooty simulation point."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = ("temperature_2m", "relative_humidity_2m", "precipitation",
             "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
             "soil_moisture_0_to_7cm", "vapour_pressure_deficit")


def _latest_available(session: requests.Session, today: date) -> date:
    # The archive trails the live day. Probe backwards so the cutoff adapts to
    # the provider's current publication delay instead of hard-coding one.
    for lag in range(46):
        candidate = today - timedelta(days=lag)
        params = {"latitude": 11.42, "longitude": 76.64,
                  "start_date": candidate.isoformat(), "end_date": candidate.isoformat(),
                  "hourly": "temperature_2m", "timezone": "Asia/Kolkata"}
        response = session.get(URL, params=params, timeout=90)
        if response.ok:
            body = response.json()
            if body.get("hourly", {}).get("time"):
                return candidate
    raise RuntimeError("Could not find an available archive date within the previous 45 days")


def _csv_range(path: Path) -> tuple[str | None, str | None]:
    if not path.exists():
        return None, None
    first = last = None
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            stamp = row.get("time")
            if stamp:
                first = first or stamp
                last = stamp
    return first, last


def fetch(out: Path, report_path: Path) -> dict:
    weather_path = out / "weather_hourly_ooty.csv"
    old_range = _csv_range(weather_path)
    session = requests.Session()
    latest = _latest_available(session, datetime.now(timezone.utc).date())
    params = {"latitude": 11.42, "longitude": 76.64,
              "start_date": "2018-01-01", "end_date": latest.isoformat(),
              "hourly": ",".join(VARIABLES), "wind_speed_unit": "kmh",
              "timezone": "Asia/Kolkata"}
    response = session.get(URL, params=params, timeout=180)
    response.raise_for_status()
    hourly = response.json()["hourly"]
    out.mkdir(parents=True, exist_ok=True)
    # Stream rows to avoid bringing in pandas just to save this response.
    columns = list(hourly)
    with weather_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*(hourly[c] for c in columns)))
    new_range = (hourly["time"][0], hourly["time"][-1])
    entry = {"source": URL, "start_date": "2018-01-01", "latest_available_date": latest.isoformat(),
             "timezone": "Asia/Kolkata", "wind_speed_unit": "km/h", "hourly_rows": len(hourly["time"]),
             "old_range_before_refresh": list(old_range), "new_range": list(new_range),
             "fetched_at_utc": datetime.now(timezone.utc).isoformat()}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report.setdefault("fetches", {})["weather_2018_refresh"] = entry
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {weather_path}: {len(hourly['time'])} hourly rows, {new_range[0]} through {new_range[1]}")
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--report", type=Path, default=Path("runs/cleaning_report.json"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return
    fetch(args.raw, args.report)


def smoke() -> None:
    print("fetch_weather smoke ok")


if __name__ == "__main__":
    main()
