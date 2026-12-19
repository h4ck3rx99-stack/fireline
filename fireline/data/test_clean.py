import json

import pandas as pd

from fireline.data.clean import _cross_satellite_dedupe, _report_read, _report_write


def test_cross_satellite_cluster_keeps_best_confidence_and_provenance():
    frame = pd.DataFrame({
        "time_utc": pd.to_datetime(["2024-02-01T12:00:00Z", "2024-02-01T12:35:00Z",
                                    "2024-02-01T14:10:00Z"]),
        "lat": [11.4, 11.4001, 11.4], "lon": [76.6, 76.6001, 76.6],
        "satellite": ["N20", "N21", "N20"], "confidence": [0.6, 0.9, 0.6],
        "frp": [7.0, 8.0, 9.0], "source": ["N20", "N21", "N20"],
    })
    result, removed = _cross_satellite_dedupe(frame)
    assert removed == 1
    assert len(result) == 2  # repeated same-satellite detections are retained
    cluster = result[result["source"] == "N20|N21"].iloc[0]
    assert cluster["satellite"] == "N21"
    assert cluster["confidence"] == 0.9


def test_clean_report_helpers_tolerate_invalid_json_and_write_valid_json_atomically(tmp_path):
    report_path = tmp_path / "cleaning_report.json"
    assert _report_read(report_path) == {}
    report_path.write_text('{"partial":', encoding="utf-8")
    assert _report_read(report_path) == {}

    expected = {"weather_cleaning": {"rows": 12}}
    _report_write(report_path, expected)
    assert json.loads(report_path.read_text(encoding="utf-8")) == expected
    assert list(tmp_path.glob(".cleaning_report.json.*.tmp")) == []
