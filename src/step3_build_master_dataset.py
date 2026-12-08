import openmeteo_requests
import requests_cache
import pandas as pd
import numpy as np
import time
from retry_requests import retry

# ==============================================================================
# 1. INITIALIZE CACHED CLIENT & VERIFY SITES TABLE
# ==============================================================================
cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=1.0)
openmeteo = openmeteo_requests.Client(session=retry_session)

sites_df = pd.read_csv("data/sites.csv")
assert sites_df["site_id"].is_unique, "Duplicate site_id values found in data/sites.csv!"
print(f"Loaded {len(sites_df)} unique sites from data/sites.csv.")

# Pull the complete available archive: Jan 1, 2024 through Oct 2, 2026 UTC
DATE_CHUNKS = [
    ("2024-01-01", "2024-12-31"),
    ("2025-01-01", "2025-12-31"),
    ("2026-01-01", "2026-10-02"),
]

EXPECTED_UTC_START = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
EXPECTED_UTC_END = pd.Timestamp("2026-10-02 23:00:00", tz="UTC")
EXPECTED_TOTAL_UTC_HOURS = int(((EXPECTED_UTC_END - EXPECTED_UTC_START) / pd.Timedelta(hours=1)) + 1)

FIRST_OBSERVING_NIGHT = "2024-01-05"  # Allows 4-day warm-up for 3-day lead times
LAST_OBSERVING_NIGHT = "2026-09-30"

PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

FORECAST_VARS_1D_AND_3D = [
    "cloud_cover_previous_day1",
    "relative_humidity_2m_previous_day1",
    "temperature_2m_previous_day1",
    "dew_point_2m_previous_day1",
    "surface_pressure_previous_day1",
    "precipitation_previous_day1",
    "cloud_cover_previous_day3",
    "relative_humidity_2m_previous_day3",
    "temperature_2m_previous_day3",
    "dew_point_2m_previous_day3",
    "surface_pressure_previous_day3",
    "precipitation_previous_day3",
]

GLOBAL_MODELS = {
    "gfs": "gfs_global",
    "ecmwf": "ecmwf_ifs025",
    "icon": "icon_global",
}

all_sites_data = []

# ==============================================================================
# 2. INGESTION LOOP ACROSS SITES, ANNUAL CHUNKS, & MODELS
# ==============================================================================
for _, site in sites_df.iterrows():
    print(f"\n==========================================")
    print(f"Site: {site['name']} ({site['site_id']}) | TZ: {site['timezone']}")
    print(f"==========================================")

    site_chunks = []

    for start_date, end_date in DATE_CHUNKS:
        print(f"  Chunk: {start_date} -> {end_date}")

        # Build canonical expected UTC grid so missing records are transparent
        expected_chunk_grid = pd.DataFrame({
            "timestamp_utc": pd.date_range(
                start=f"{start_date} 00:00:00",
                end=f"{end_date} 23:00:00",
                freq="1h",
                tz="UTC",
            )
        })

        # 2A. Pull ERA5 Reference Cloud Cover
        archive_params = {
            "latitude": site["lat"],
            "longitude": site["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ["cloud_cover"],
            "models": "era5",
            "timezone": "UTC",
        }
        a_resp = openmeteo.weather_api(ARCHIVE_URL, params=archive_params)[0]
        a_hourly = a_resp.Hourly()

        era5_df = pd.DataFrame({
            "timestamp_utc": pd.date_range(
                start=pd.to_datetime(a_hourly.Time(), unit="s", utc=True),
                end=pd.to_datetime(a_hourly.TimeEnd(), unit="s", utc=True),
                freq=pd.Timedelta(seconds=a_hourly.Interval()),
                inclusive="left",
            ),
            "era5_cloud_cover": a_hourly.Variables(0).ValuesAsNumpy(),
        })
        assert not era5_df["timestamp_utc"].duplicated().any(), "Duplicate ERA5 timestamps!"
        chunk_df = pd.merge(expected_chunk_grid, era5_df, on="timestamp_utc", how="left", validate="one_to_one")
        time.sleep(1.5)

        # 2B. Pull Forecasts for Each Model
        for model_key, model_code in GLOBAL_MODELS.items():
            forecast_params = {
                "latitude": site["lat"],
                "longitude": site["lon"],
                "start_date": start_date,
                "end_date": end_date,
                "hourly": FORECAST_VARS_1D_AND_3D,
                "models": model_code,
                "timezone": "UTC",
            }
            f_resp = openmeteo.weather_api(PREV_RUNS_URL, params=forecast_params)[0]
            f_hourly = f_resp.Hourly()

            m_dict = {
                "timestamp_utc": pd.date_range(
                    start=pd.to_datetime(f_hourly.Time(), unit="s", utc=True),
                    end=pd.to_datetime(f_hourly.TimeEnd(), unit="s", utc=True),
                    freq=pd.Timedelta(seconds=f_hourly.Interval()),
                    inclusive="left",
                )
            }
            for i, var_name in enumerate(FORECAST_VARS_1D_AND_3D):
                m_dict[f"{model_key}_{var_name}"] = f_hourly.Variables(i).ValuesAsNumpy()

            m_df = pd.DataFrame(m_dict)
            assert not m_df["timestamp_utc"].duplicated().any(), f"Duplicate {model_key} timestamps!"
            chunk_df = pd.merge(chunk_df, m_df, on="timestamp_utc", how="left", validate="one_to_one")

            # 7-second sleep ensures request rate stays well under half the 600/min ceiling
            time.sleep(7.0)

        site_chunks.append(chunk_df)
        print(f"    ✓ Verified 1-to-1 merge for {start_date[:4]} ({len(chunk_df)} hours)")

    # Combine yearly chunks and verify complete grid continuity
    site_full_df = pd.concat(site_chunks, ignore_index=True).sort_values("timestamp_utc").reset_index(drop=True)
    assert site_full_df["timestamp_utc"].iloc[0] == EXPECTED_UTC_START, "Unexpected start timestamp!"
    assert site_full_df["timestamp_utc"].iloc[-1] == EXPECTED_UTC_END, "Unexpected end timestamp!"
    assert len(site_full_df) == EXPECTED_TOTAL_UTC_HOURS, "Unexpected total UTC hour count!"
    assert (site_full_df["timestamp_utc"].diff().dropna() == pd.Timedelta(hours=1)).all(), "Broken hourly grid!"

    # 2C. Compute Fixed-Lead Physical Tendencies BEFORE Filtering Out Daytime Rows
    for m in GLOBAL_MODELS.keys():
        for lead in ["day1", "day3"]:
            p_col = f"{m}_surface_pressure_previous_{lead}"
            t_col = f"{m}_temperature_2m_previous_{lead}"
            dp_col = f"{m}_dew_point_2m_previous_{lead}"

            site_full_df[f"{m}_pressure_change_3h_{lead}"] = site_full_df[p_col] - site_full_df[p_col].shift(3)
            site_full_df[f"{m}_dewpoint_spread_c_{lead}"] = site_full_df[t_col] - site_full_df[dp_col]

    # 2D. Derive Local Time Components per Site (Avoids Mixed-Timezone Concat Bug)
    local_ts = site_full_df["timestamp_utc"].dt.tz_convert(site["timezone"])
    site_full_df["local_hour"] = local_ts.dt.hour
    site_full_df["local_month"] = local_ts.dt.month
    site_full_df["observing_night"] = (local_ts - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    site_full_df["observing_year"] = site_full_df["observing_night"].str.slice(0, 4)
    site_full_df["observing_month"] = site_full_df["observing_night"].str.slice(5, 7).astype(int)

    # 2E. Filter to Nighttime Hours (22:00 to 04:00) and Eligible Observing Nights
    site_night = site_full_df[
        ((site_full_df["local_hour"] >= 22) | (site_full_df["local_hour"] <= 4))
        & (site_full_df["observing_night"] >= FIRST_OBSERVING_NIGHT)
        & (site_full_df["observing_night"] <= LAST_OBSERVING_NIGHT)
    ].copy()

    # 2F. Attach Static Site Attributes
    site_night["site_id"] = site["site_id"]
    site_night["region"] = site["region"]
    site_night["timezone"] = site["timezone"]
    site_night["elevation_m"] = site["elevation_m"]
    site_night["total_mcd_2025"] = site["total_mcd_2025"]
    site_night["sqm_2025"] = site["sqm_2025"]

    all_sites_data.append(site_night)

# ==============================================================================
# 3. CONCATENATE & EXPORT MASTER DATASET
# ==============================================================================
master_df = pd.concat(all_sites_data, ignore_index=True)
master_df = master_df.sort_values(["timestamp_utc", "site_id"]).reset_index(drop=True)

assert not master_df.duplicated(subset=["site_id", "timestamp_utc"]).any(), "Duplicate (site_id, timestamp_utc) keys!"

# Verify physical bounds [0, 100] for cloud cover
cloud_cols = ["era5_cloud_cover"] + [
    f"{m}_cloud_cover_previous_{l}" for m in GLOBAL_MODELS.keys() for l in ["day1", "day3"]
]
# Allow GFS cloud forecasts to exceed the physical bounds by at most 1 pp.
# Stop for larger errors or unexpected out-of-range values in another model.
gfs_cloud_cols = {"gfs_cloud_cover_previous_day1", "gfs_cloud_cover_previous_day3"}

for c in cloud_cols:
    values = master_df[c]
    bad = values.notna() & ~values.between(0, 100)
    if not bad.any():
        continue

    flagged = values[bad]
    if c not in gfs_cloud_cols or not flagged.between(-1, 101).all():
        raise ValueError(
            f"Unexpected cloud values in {c}: "
            f"min={flagged.min()}, max={flagged.max()}"
        )

    print(f"{c}: clipped {len(flagged)} values to [0, 100]")
    master_df.loc[bad, c] = flagged.clip(0, 100)
# Cyclical Day-of-Year encoding
doy = master_df["timestamp_utc"].dt.dayofyear
master_df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
master_df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

# Multi-Model Ensemble Summaries (skipna=False requires all 3 models to be present)
for lead in ["day1", "day3"]:
    cols = [f"{m}_cloud_cover_previous_{lead}" for m in GLOBAL_MODELS.keys()]
    master_df[f"ensemble_mean_{lead}"] = master_df[cols].mean(axis=1, skipna=False)
    master_df[f"ensemble_median_{lead}"] = master_df[cols].median(axis=1, skipna=False)
    master_df[f"ensemble_std_{lead}"] = master_df[cols].std(axis=1, skipna=False)

print("\n" + "=" * 78)
print("MASTER DATASET COVERAGE & MISSINGNESS AUDIT")
print("=" * 78)
print(f"Total Nighttime Rows:   {len(master_df)}")
print(f"Observing Nights Span:  {master_df['observing_night'].min()} to {master_df['observing_night'].max()}")

weather_cols = [c for c in master_df.columns if any(c.startswith(p) for p in ["era5_", "gfs_", "ecmwf_", "icon_"])]
master_df["row_missing_cells"] = master_df[weather_cols].isna().sum(axis=1)
site_year_missing = master_df.groupby(["site_id", "observing_year"])["row_missing_cells"].sum().unstack(fill_value=0)
print("\nMissing Weather Cells by Site x Observing Year:")
print(site_year_missing)
master_df = master_df.drop(columns=["row_missing_cells"])

output_path = "data/master_training_data.parquet"
master_df.to_parquet(output_path, index=False)
print(f"\n✓ Saved master dataset ({master_df.shape[0]} rows, {master_df.shape[1]} cols) to {output_path}")
