import numpy as np
import pandas as pd

from fireline.contracts import FEATURE_COLUMNS
from fireline.data.features import build_features, load_wide_features
from fireline.testworld import make_fires, make_grid


def test_features_match_shared_contract():
    grid = make_grid(seed=2)
    fires = make_fires(grid, seed=2, n=30)
    features = build_features(grid, fires)
    assert list(features.columns[:len(FEATURE_COLUMNS)]) == list(FEATURE_COLUMNS)
    assert features.shape[0] == 64 * 64
    assert np.isfinite(features[list(FEATURE_COLUMNS)].select_dtypes(include=["number"])).all().all()


def test_wide_features_share_canonical_feature_columns(tmp_path):
    elevation = np.arange(48, dtype=np.float32).reshape(6, 8) + 2100
    cover = np.full((6, 8), 30, dtype=np.uint8)
    cover[0, 0] = 80
    path = tmp_path / "wide.npz"
    np.savez_compressed(path, elevation_m=elevation, landcover_class=cover)
    fires = pd.DataFrame({"wide_row": [2], "wide_col": [3], "time_utc": ["2021-01-01T00:00Z"]})
    features = load_wide_features(path, fires)
    assert list(features.columns[:len(FEATURE_COLUMNS)]) == list(FEATURE_COLUMNS)
    assert len(features) == 48
    assert features.loc[2 * 8 + 3, "label"] == 1
    assert features.loc[0, "dist_to_water_m"] == 0
