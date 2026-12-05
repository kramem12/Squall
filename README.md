# Squall

A radar-first weather app in the spirit of the old Storm app by Weather Underground: a full-screen map, layers you can stack (radar, wind, NWS warnings, earthquakes), and a pull-up forecast panel.

Open it on iPhone in Safari, then tap Share > Add to Home Screen.

Data: NOAA NEXRAD via Iowa Environmental Mesonet, Open-Meteo, National Weather Service, USGS. No API keys.

## 7-day forecast radar

`scripts/build_forecast.py` runs every 3 hours in GitHub Actions (`.github/workflows/publish.yml`) and publishes the whole site with fresh maps in `data/`:

- **0–48 h:** NOAA HRRR 3 km composite reflectivity, hourly, coloured by HRRR precipitation type (rain / snow / ice and mix). Only the needed GRIB messages are downloaded from the NOAA open data bucket on AWS using the `.idx` byte offsets.
- **2–7 days:** ECMWF IFS open data (0.1°, falling back to 0.25°), 3-hourly (6-hourly after day 6), precipitation rate shown as radar-style dBZ, coloured by ECMWF precipitation type. ECMWF data is CC BY 4.0.

Each frame is a palette PNG on one Web Mercator canvas over the lower 48 states; `data/manifest.json` lists them. If the maps are missing the app falls back to WeatherAPI.com tiles and an NWS blend grid.

Pages must be set to **Settings → Pages → Source: GitHub Actions** for this to publish.
