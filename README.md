# ClearSky Texas

ClearSky Texas recommends a park and a two-hour stargazing window across five Texas state and national parks. It combines cloud forecasts from GFS, ECMWF, and ICON with the Moon’s position and illumination and each park’s light-pollution level. Explore the recommendations on an interactive map or run the planner in your terminal.

## How it works

ClearSky averages the three cloud forecasts and compares two-hour windows during astronomical darkness. It keeps windows within 5 percentage points of the clearest forecast, narrows those to the ones with the least moonlight (within 0.05 on its Moon exposure index), and picks the darkest park among the remaining options.

I compared this equal-weight average with weights learned from historical forecast errors. The simple average had lower hourly error on validation, so I kept it for the final park recommendations.

## Results

ClearSky was evaluated on a held-out test year (October 2025–September 2026), using ERA5 reanalysis as the cloud-cover reference.

- **Cloud forecasting:** One day ahead, the equal-weight average of GFS, ECMWF, and ICON had a mean absolute error of **16.90 percentage points** across 12,481 nighttime park-hours, compared with **17.22** for the best individual model (ECMWF) and **33.78** for a historical median by park and month.
- **Stargazing recommendations:** Across 357 eligible nights, ClearSky’s one-day recommendations selected one of the two darkest parks on **56.0% of nights**, versus **42.3%** when choosing by forecast cloud cover alone. That meant **49 more nights at a top-two dark park**, while average ERA5 cloud cover across all recommended sessions rose by just **0.17 percentage points**.

## Quickstart

From the project root on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Launch the interactive map
python -m streamlit run src/app.py

# Or run the terminal planner
python src/clearsky.py
```

Live forecasts require an internet connection. Archived demos also require the locally generated `data/master_with_astronomy.parquet` file.

## Data sources and credits

- **Weather:** [Open-Meteo](https://open-meteo.com/) for access to NOAA GFS, ECMWF IFS, DWD ICON, and ERA5 reanalysis.
- **Light pollution:** [David Lorenz’s Light Pollution Atlas](https://djlorenz.github.io/astronomy/lp/) (2025 data), building on Falchi et al. (2016).
- **Astronomy:** [Skyfield](https://rhodesmill.org/skyfield/) with NASA JPL’s DE421 ephemeris.
- **Map imagery:** Esri World Imagery and NASA EOSDIS GIBS nighttime lights.