from fireline.data.profile import profile


def test_profile_writes_shape_units_and_missing_report(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "weather.csv").write_text(
        "time,temperature_2m,wind_speed_10m,relative_humidity_2m\n"
        "2024-01-01,20,36,50\n2024-01-02,,18,60\n", encoding="utf-8")
    output = tmp_path / "runs" / "profile.md"
    content = profile(raw, output)
    assert output.exists()
    assert "Shape: `(2, 4)`" in content
    assert "km/h" in content and "Celsius" in content and "Missing %" in content
