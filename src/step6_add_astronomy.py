import pandas as pd
import numpy as np
from skyfield.api import load, wgs84
from skyfield import almanac

# ==============================================================================
# 1. LOAD DATA & ESTABLISH SITE DARKNESS RANKING
# ==============================================================================
df = pd.read_parquet("data/master_training_data.parquet")
sites_df = pd.read_csv("data/sites.csv")

sites_sorted = sites_df.sort_values("sqm_2025", ascending=False).reset_index(drop=True)
sites_sorted["darkness_rank"] = np.arange(1, len(sites_sorted) + 1)

print("=" * 88)
print("STEP 6: SITE DARKNESS RANKING (SOURCE: LORENZ 2025 VIIRS ATLAS, SQM mag/arcsec^2)")
print("=" * 88)
print(sites_sorted[["darkness_rank", "site_id", "name", "sqm_2025", "elevation_m"]].to_string(index=False))

rank_map = sites_sorted.set_index("site_id")["darkness_rank"].to_dict()
lat_map = sites_df.set_index("site_id")["lat"].to_dict()
lon_map = sites_df.set_index("site_id")["lon"].to_dict()

df["darkness_rank"] = df["site_id"].map(rank_map)
df["lat"] = df["site_id"].map(lat_map)
df["lon"] = df["site_id"].map(lon_map)

# ==============================================================================
# 2. VECTORIZED SKYFIELD CALCULATION (NASA JPL DE421 EPHEMERIS)
# ==============================================================================
print("\nLoading NASA JPL DE421 planetary ephemeris via Skyfield...")
ts = load.timescale()

eph = load("de421.bsp")
earth, sun, moon = eph["earth"], eph["sun"], eph["moon"]

site_astronomy_chunks = []

for site_id, grp in df.groupby("site_id", sort=False):
    grp = grp.copy()
    lat = grp["lat"].iloc[0]
    lon = grp["lon"].iloc[0]
    elev_m = float(grp["elevation_m"].iloc[0])

    # WHY: Vectorizing across all timestamps for a given site computes ~9,700 hourly
    # positions in ~0.2 seconds instead of minutes of row-by-row iteration.
    observer = earth + wgs84.latlon(lat, lon, elevation_m=elev_m)
    t_vec = ts.from_datetimes(grp["timestamp_utc"].tolist())

    # Apparent topocentric altitude of Sun and Moon (in degrees above/below horizon)
    sun_app = observer.at(t_vec).observe(sun).apparent()
    sun_alt, _, _ = sun_app.altaz()

    moon_app = observer.at(t_vec).observe(moon).apparent()
    moon_alt, _, _ = moon_app.altaz()

    # Illuminated fraction of lunar disk (0.0 = New Moon, 1.0 = Full Moon)
    moon_illum = almanac.fraction_illuminated(eph, "moon", t_vec)

    grp["sun_alt_deg"] = np.round(sun_alt.degrees, 3)
    grp["moon_alt_deg"] = np.round(moon_alt.degrees, 3)
    grp["moon_illumination"] = np.round(moon_illum, 4)

    # WHY: Ranking heuristic: moon_illumination * max(0, sin(moon_alt_rad)).
    # A bright Moon below the horizon (alt <= 0) yields exactly 0.0 exposure penalty.
    moon_alt_rad = np.radians(grp["moon_alt_deg"])
    grp["moon_exposure"] = np.round(grp["moon_illumination"] * np.maximum(0.0, np.sin(moon_alt_rad)), 4)

    site_astronomy_chunks.append(grp)
    print(f"  ✓ Computed Sun & Moon ephemeris for {site_id:<15} ({len(grp)} night hours)")

full_astro_df = pd.concat(site_astronomy_chunks, ignore_index=True)
full_astro_df = full_astro_df.sort_values(["timestamp_utc", "site_id"]).reset_index(drop=True)

# ==============================================================================
# 3. PHYSICAL SANITY CHECKS & ASTRONOMICAL TWILIGHT AUDIT
# ==============================================================================
# Check 1: Moon exposure must be zero when Moon is at or below the horizon
below_horizon = full_astro_df["moon_alt_deg"] <= 0.0
assert (full_astro_df.loc[below_horizon, "moon_exposure"] == 0.0).all(), "Non-zero moon_exposure below horizon!"
assert full_astro_df["moon_exposure"].between(0.0, 1.0).all(), "moon_exposure outside [0, 1]!"

# Check 2: Audit astronomical twilight.
# In Texas summers, 10 PM local time (22:00 CDT) can still have sunlight scattering
# (Sun > -18 deg), particularly in West Texas due to its western longitude.
twilight_hours = full_astro_df[full_astro_df["sun_alt_deg"] > -18.0]
print("\n" + "=" * 88)
print("ASTRONOMICAL TWILIGHT AUDIT (Hours between 10 PM - 4 AM with Sun > -18.0 deg)")
print("=" * 88)
print(twilight_hours.groupby(["site_id", "local_hour"]).size().unstack(fill_value=0))

output_path = "data/master_with_astronomy.parquet"
full_astro_df.to_parquet(output_path, index=False)
print(f"\n✓ Saved astronomy-enriched dataset ({len(full_astro_df)} rows) to {output_path}")
