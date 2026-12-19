"""
FIRELINE - build our own dataset: a real 64x64 grid (100 m cells) in the Nilgiris, around Ooty.
Run on your laptop (needs internet once):  python fetch_data.py
Needs: pip install rasterio numpy pandas requests pyproj

Sources (all free):
  Elevation  : Copernicus DEM GLO-30 (AWS open data, no login)
  Vegetation : ESA WorldCover 10 m v200 (AWS open data, no login)
  Weather    : Open-Meteo historical archive (ERA5 / ERA5-Land, no key), hourly
  Fires      : NASA FIRMS VIIRS 375 m - download by hand (see README_DATA.md), put CSV in data/raw/firms/
Outputs go to data/raw/ as raw-ish files. Cleaning/gridding is the data agent's job.
"""
import io, json, math, os, sys
import numpy as np
import requests

CENTER_LAT, CENTER_LON = 11.42, 76.64     # Wenlock Downs / Parsons Valley side of Ooty. Change freely.
N, CELL = 64, 100.0                        # 64 x 64 cells, 100 m
WEATHER_START, WEATHER_END = "2024-01-01", "2026-06-30"   # fire seasons Feb-May
OUT = os.path.join("data", "raw")
os.makedirs(OUT, exist_ok=True)

try:
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    from pyproj import Transformer
except ImportError:
    sys.exit("pip install rasterio pyproj numpy pandas requests")

# --- target grid in UTM 43N (metres) ---
DST_CRS = "EPSG:32643"
to_utm = Transformer.from_crs("EPSG:4326", DST_CRS, always_xy=True)
cx, cy = to_utm.transform(CENTER_LON, CENTER_LAT)
half = N * CELL / 2
west, north = cx - half, cy + half
dst_transform = from_origin(west, north, CELL, CELL)

def warp(url, n, transform, resampling, dtype):
    out = np.zeros((n, n), dtype=dtype)
    with rasterio.open(url) as src:
        reproject(rasterio.band(src, 1), out, dst_transform=transform, dst_crs=DST_CRS, resampling=resampling)
    return out

# --- 1. Elevation (Copernicus GLO-30 tile, 1x1 degree, named by SW corner) ---
lat0, lon0 = math.floor(CENTER_LAT), math.floor(CENTER_LON)
tile = f"Copernicus_DSM_COG_10_N{lat0:02d}_00_E{lon0:03d}_00_DEM"
dem_url = f"https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"
print("DEM:", dem_url)
dem = warp(dem_url, N, dst_transform, Resampling.bilinear, "float32")

# --- 2. Vegetation (ESA WorldCover 2021 v200, 3x3 degree tiles named by SW corner) ---
wlat, wlon = 3 * math.floor(CENTER_LAT / 3), 3 * math.floor(CENTER_LON / 3)
wc_url = (f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          f"ESA_WorldCover_10m_2021_v200_N{wlat:02d}E{wlon:03d}_Map.tif")
print("WorldCover:", wc_url)
fine = warp(wc_url, N * 10, from_origin(west, north, CELL / 10, CELL / 10), Resampling.nearest, "uint8")
blocks = fine.reshape(N, 10, N, 10).swapaxes(1, 2).reshape(N, N, 100)
classes = [10, 20, 30, 40, 50, 60, 80, 90, 95, 100]
frac = {c: (blocks == c).mean(axis=2) for c in classes}
dominant = np.array(classes)[np.argmax(np.stack([frac[c] for c in classes]), axis=0)]

# --- save terrain + landcover as a flat CSV (one row per cell) ---
import pandas as pd
rows, cols = np.mgrid[0:N, 0:N]
xs = west + (cols + 0.5) * CELL
ys = north - (rows + 0.5) * CELL
lon, lat = Transformer.from_crs(DST_CRS, "EPSG:4326", always_xy=True).transform(xs, ys)
grid = pd.DataFrame({
    "row": rows.ravel(), "col": cols.ravel(), "lat": lat.ravel(), "lon": lon.ravel(),
    "elevation_m": dem.ravel(), "landcover_class": dominant.ravel(),
    **{f"frac_wc{c}": frac[c].ravel() for c in classes},
})
grid.to_csv(os.path.join(OUT, "grid_terrain_landcover.csv"), index=False)
print("wrote grid_terrain_landcover.csv", grid.shape)

# --- 3. Weather (Open-Meteo archive, hourly, local time) ---
params = {
    "latitude": CENTER_LAT, "longitude": CENTER_LON,
    "start_date": WEATHER_START, "end_date": WEATHER_END,
    "hourly": ",".join([
        "temperature_2m", "relative_humidity_2m", "precipitation",
        "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
        "soil_moisture_0_to_7cm", "vapour_pressure_deficit",
    ]),
    "wind_speed_unit": "kmh",          # deliberately km/h: the data agent converts to m/s
    "timezone": "Asia/Kolkata",
}
r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=120)
r.raise_for_status()
h = r.json()["hourly"]
pd.DataFrame(h).to_csv(os.path.join(OUT, "weather_hourly_ooty.csv"), index=False)
print("wrote weather_hourly_ooty.csv", len(h["time"]), "rows")

meta = {"center": [CENTER_LAT, CENTER_LON], "crs": DST_CRS, "west": west, "north": north,
        "cell_m": CELL, "n": N, "dem": dem_url, "worldcover": wc_url,
        "weather": "open-meteo archive", "firms": "manual, see README_DATA.md"}
json.dump(meta, open(os.path.join(OUT, "grid_meta.json"), "w"), indent=2)
print("done. Now add FIRMS CSVs to data/raw/firms/ and the Kaggle set to data/raw/ndws/")
