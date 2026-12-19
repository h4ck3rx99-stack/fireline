from fireline.data.fetch_wide import smoke
from fireline.data.fetch_weather import smoke as weather_smoke


def test_wide_fetch_smoke_creates_npz(tmp_path):
    smoke(tmp_path)
    assert (tmp_path / "wide_terrain.npz").exists()
    assert (tmp_path / "wide_meta.json").exists()


def test_weather_fetch_smoke_does_not_need_network():
    weather_smoke()
