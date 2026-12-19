# Our own dataset (before the 00:00 twist)

The sim box is a real 6.4 km x 6.4 km patch of the Nilgiris near Ooty, the hackathon's own hills (recurring Feb–May grassland and shola fires).

| Layer | Source | How |
|---|---|---|
| Elevation -> slope, aspect | Copernicus DEM GLO-30 | `python fetch_data.py` (auto) |
| Fuel type + density | ESA WorldCover 10 m 2021 | auto |
| Weather (temp, RH, rain, wind, gusts, soil moisture, VPD), hourly | Open-Meteo archive | auto |
| Historical fires (ignition labels + spread validation) | NASA FIRMS VIIRS 375 m | manual, below |
| Large spread benchmark (64x64 patches) | Google "Next Day Wildfire Spread" (Kaggle) | manual, below |

## FIRMS (10 min)
1. Open https://firms.modaps.eosdis.nasa.gov/download/ and sign in with the email code.
2. New request: VIIRS S-NPP 375 m (and NOAA-20 if offered), CSV, custom area around Nilgiris: lat 11.0 to 11.8, lon 76.2 to 77.2, dates 2012-01-20 to today.
3. Put the CSVs in `data/raw/firms/`. Faster fallback: the yearly India CSVs from https://firms.modaps.eosdis.nasa.gov/country/ (filter to the box in code).

## Next Day Wildfire Spread (Kaggle)
`kaggle datasets download fantineh/next-day-wildfire-spread -p data/raw/ndws --unzip` (or download from the Kaggle page). TFRecords: 64x64 patches, 12 input channels + next-day fire mask. Use it to train and validate the spread-prediction model at scale, then apply it on the Nilgiris grid.

## Messiness the data agent must handle (and log, judges score it)
- FIRMS: the same fire seen by two satellites = near-duplicates; UTC acq_date/acq_time vs IST weather; low-confidence detections; 375 m points vs 100 m cells.
- Weather: km/h wind (convert to m/s), hourly -> 10-min, gaps, direction wrap-around at 0/360.
- DEM: surface model includes tree canopy height; voids near cliffs.
- WorldCover classes -> fuel: grass 30 = 1.0, shrub 20 = 0.9, tree 10 = 0.8, crop 40 = 0.4, wetland 90 = 0.2, built/bare/water = 0 (non-burnable).
- NDWS: -1 = missing in fire masks, 1 km resolution vs our 100 m.
