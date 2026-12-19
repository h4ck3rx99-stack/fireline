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
    assert "Min | Median | Max | Unit hint" in content
    assert "Likely schema table: `weather`" in content
    assert "`temperature_2m` | `temp_c` | schema column mapping" in content


def test_profile_guesses_units_and_canonical_fields_from_ranges(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "renamed.csv").write_text(
        "temp_signal,wind_channel,moisture_prop,height_unknown\n"
        "80,24,0.2,3600\n90,80,0.8,4200\n", encoding="utf-8")
    content = profile(raw, tmp_path / "profile.md")
    assert "degF?" in content
    assert "km/h?" in content
    assert "0-1 fraction?" in content
    assert "feet?" in content
    assert "temp_signal` | `temp_c`" in content
    assert "wind_channel` | `wind_speed_ms`" in content


def test_profile_uses_wind_p99_for_unit_hint(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    values = [5.0] * 99 + [100.0]
    (raw / "renamed.csv").write_text(
        "wind_signal\n" + "\n".join(map(str, values)) + "\n", encoding="utf-8")
    content = profile(raw, tmp_path / "profile.md")
    assert "m/s?" in content
