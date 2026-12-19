"""Fetch terrain for the full FIRMS box and write a compact training raster.

Network/geospatial dependencies are deliberately isolated to this fetch utility;
the offline ingestion pipeline reads only the resulting NPZ/CSV files.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile
from urllib.parse import urljoin

import numpy as np
import requests

BOX = (11.0, 11.8, 76.2, 77.2)  # south, north, west, east
DEM_BASE = "https://copernicus-dem-30m.s3.amazonaws.com/"
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_N09E075_Map.tif"
)
CLASSES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)


def smoke(out_dir: Path) -> None:
    """Create a tiny deterministic artifact for the required offline smoke run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = (8, 10)
    z = np.full(shape, 2200, dtype=np.float32)
    classes = np.full(shape, 30, dtype=np.uint8)
    arrays = {f"frac_wc{c}": (classes == c).astype(np.float32) for c in CLASSES}
    np.savez_compressed(out_dir / "wide_terrain.npz", elevation_m=z,
                        landcover_class=classes, lat=np.zeros(shape, np.float32),
                        lon=np.zeros(shape, np.float32), transform=np.array([0, 100, 0, 800, 0, -100]),
                        crs=np.array("EPSG:32643"), **arrays)
    (out_dir / "wide_meta.json").write_text(json.dumps({"smoke": True, "shape": shape}))


def fetch(out_dir: Path) -> dict:
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import from_origin
        from rasterio.warp import reproject, transform_bounds
        from pyproj import Transformer
    except ImportError as exc:
        raise SystemExit("fetch_wide requires rasterio and pyproj in the fetch environment") from exc

    south, north, west_lon, east_lon = BOX
    dst_crs = "EPSG:32643"
    bounds = transform_bounds("EPSG:4326", dst_crs, west_lon, south, east_lon, north,
                              densify_pts=41)
    west, south_m, east, north_m = bounds
    cell = 100.0
    width, height = math.ceil((east - west) / cell), math.ceil((north_m - south_m) / cell)
    transform = from_origin(west, north_m, cell, cell)
    shape = (height, width)
    dem = np.full(shape, np.nan, dtype=np.float32)

    def download(url: str, path: Path) -> Path:
        print("Downloading", url)
        with requests.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with path.open("wb") as target:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        target.write(chunk)
        return path

    dem_urls = []
    with tempfile.TemporaryDirectory(prefix="fireline-wide-") as temp_name:
        temp = Path(temp_name)
        for lat_deg in (11,):
            for lon_deg in (76, 77):
                tile = f"Copernicus_DSM_COG_10_N{lat_deg:02d}_00_E{lon_deg:03d}_00_DEM"
                url = urljoin(DEM_BASE, f"{tile}/{tile}.tif")
                dem_urls.append(url)
                local = download(url, temp / f"{tile}.tif")
                print("Warping DEM tile", tile)
                warped = np.full(shape, np.nan, dtype=np.float32)
                with rasterio.open(local) as src:
                    src_nodata = src.nodata
                    reproject(source=rasterio.band(src, 1), destination=warped,
                              src_transform=src.transform, src_crs=src.crs,
                              src_nodata=src_nodata, dst_transform=transform, dst_crs=dst_crs,
                              dst_nodata=np.nan, resampling=Resampling.bilinear,
                              init_dest_nodata=True)
                take = np.isfinite(warped) & (warped > 0) & ~np.isfinite(dem)
                dem[take] = warped[take]

    invalid = ~np.isfinite(dem) | (dem <= 0)
    void_count = int(invalid.sum())
    if void_count:
        # KDTree computes exact nearest-neighbour fill in projected metres.
        from sklearn.neighbors import KDTree
        good_rc = np.argwhere(~invalid)
        if not len(good_rc):
            raise RuntimeError("DEM tiles contain no valid elevations in the requested box")
        tree = KDTree(good_rc.astype(np.float64))
        missing_rc = np.argwhere(invalid)
        nearest = tree.query(missing_rc.astype(np.float64), k=1, return_distance=False).ravel()
        dem[invalid] = dem[tuple(good_rc[nearest].T)]

    # Sample the 10 m land-cover tile on a 10 m target lattice, then aggregate
    # exact 10x10 blocks into dominant classes and per-class fractions.
    fine_transform = from_origin(west, north_m, 10.0, 10.0)
    fine = np.zeros((height * 10, width * 10), dtype=np.uint8)
    print("Warping WorldCover tile")
    wc_local = download(WORLDCOVER_URL, Path(tempfile.gettempdir()) / "ESA_WorldCover_10m_2021_v200_N09E075_Map.tif")
    try:
      with rasterio.open(wc_local) as src:
        reproject(source=rasterio.band(src, 1), destination=fine,
                  src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
                  dst_transform=fine_transform, dst_crs=dst_crs, dst_nodata=0,
                  resampling=Resampling.nearest)
    finally:
      wc_local.unlink(missing_ok=True)
    blocks = fine.reshape(height, 10, width, 10).transpose(0, 2, 1, 3).reshape(height, width, 100)
    class_counts = np.stack([(blocks == c).sum(axis=2) for c in CLASSES], axis=0)
    dominant = np.asarray(CLASSES, dtype=np.uint8)[class_counts.argmax(axis=0)]
    fractions = {f"frac_wc{c}": (class_counts[i] / 100.0).astype(np.float32)
                 for i, c in enumerate(CLASSES)}

    rr, cc = np.mgrid[0:height, 0:width]
    xx = west + (cc + 0.5) * cell
    yy = north_m - (rr + 0.5) * cell
    inverse = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)
    lon, lat = inverse.transform(xx, yy)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / "wide_terrain.npz"
    np.savez_compressed(npz, elevation_m=dem, landcover_class=dominant,
                        lat=np.asarray(lat, dtype=np.float32), lon=np.asarray(lon, dtype=np.float32),
                        transform=np.asarray(transform)[:6], crs=np.array(dst_crs), **fractions)
    meta = {"bbox_wgs84": {"south": south, "north": north, "west": west_lon, "east": east_lon},
            "projected_bounds_m": [west, south_m, east, north_m], "crs": dst_crs,
            "cell_m": cell, "shape": [height, width], "dem_tiles": dem_urls,
            "dem_resampling": "bilinear", "dem_void_fill": "nearest neighbour",
            "dem_void_cells_filled": void_count, "worldcover_url": WORLDCOVER_URL,
            "worldcover_year": 2021, "worldcover_resampling": "nearest",
            "class_fraction_block": "10x10 samples per 100m cell",
            "npz_bytes": npz.stat().st_size}
    (out_dir / "wide_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {npz} shape={shape}, voids filled={void_count}, bytes={npz.stat().st_size}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw/wide"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke(args.out)
        print("fetch_wide smoke ok")
    else:
        fetch(args.out)


if __name__ == "__main__":
    main()
