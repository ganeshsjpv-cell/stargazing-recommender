from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
from skyfield import almanac
from skyfield.api import load, wgs84


# 1. FROZEN CLEARSKY CONFIGURATION


SITES_PATH = Path("data/sites.csv")
ARCHIVE_PATH = Path("data/master_with_astronomy.parquet")
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

SUN_ALT_LIMIT = -18.0
CLOUD_TOL = 5.0
MOON_TOL = 0.05
MAX_LIVE_DAYS_AHEAD = 6  # Keeps GFS, ECMWF, and ICON in full overnight coverage

LIVE_MODELS = {
    "gfs": "gfs_global",
    "ecmwf": "ecmwf_ifs025",
    "icon": "icon_global",
}



# 2. DATA FETCHERS (LIVE API OR LOCAL ARCHIVE)


def load_sites():
    sites = pd.read_csv(SITES_PATH)
    sites = sites.sort_values("sqm_2025", ascending=False).reset_index(drop=True)
    sites["darkness_rank"] = np.arange(1, len(sites) + 1)
    return sites


def fetch_live_night(target_date_str, sites):
    """Fetch live GFS + ECMWF + ICON cloud cover and Skyfield astronomy for one night."""
    target_d = date.fromisoformat(target_date_str)
    # Pull target date through +2 days UTC so 10 PM - 4 AM local in both TX timezones is complete
    end_d = target_d + timedelta(days=2)

    cache_session = requests_cache.CachedSession(".live_cache", expire_after=1800)
    client = openmeteo_requests.Client(session=retry(cache_session, retries=3, backoff_factor=0.5))

    ts = load.timescale()
    eph = load("de421.bsp")
    earth, sun, moon = eph["earth"], eph["sun"], eph["moon"]

    site_frames = []
    for _, site in sites.iterrows():
        merged = None
        for m_key, m_code in LIVE_MODELS.items():
            params = {
                "latitude": float(site["lat"]),
                "longitude": float(site["lon"]),
                "start_date": target_d.isoformat(),
                "end_date": end_d.isoformat(),
                "hourly": ["cloud_cover"],
                "models": m_code,
                "timezone": "UTC",
            }
            resp = client.weather_api(FORECAST_URL, params=params)[0]
            hourly = resp.Hourly()

            m_df = pd.DataFrame({
                "timestamp_utc": pd.date_range(
                    start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                    end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
                    freq=pd.Timedelta(seconds=hourly.Interval()),
                    inclusive="left",
                ),
                f"{m_key}_cloud": np.clip(hourly.Variables(0).ValuesAsNumpy(), 0.0, 100.0),
            })
            merged = m_df if merged is None else pd.merge(merged, m_df, on="timestamp_utc", how="inner")

        # Equal-weight ensemble mean (frozen default from Step 5)
        merged["pred_cloud"] = merged[["gfs_cloud", "ecmwf_cloud", "icon_cloud"]].mean(axis=1, skipna=False)

        # Assign local observing night (22:00 to 04:00 local time)
        local_ts = merged["timestamp_utc"].dt.tz_convert(site["timezone"])
        merged["local_hour"] = local_ts.dt.hour
        merged["observing_night"] = (local_ts - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")

        night = merged.loc[
            (merged["observing_night"] == target_date_str)
            & ((merged["local_hour"] >= 22) | (merged["local_hour"] <= 4))
        ].copy()

        if night.empty:
            continue

        # Compute Sun/Moon altitudes and Moon illumination via Skyfield
        observer = earth + wgs84.latlon(
            float(site["lat"]), float(site["lon"]), elevation_m=float(site["elevation_m"])
        )
        t_vec = ts.from_datetimes(night["timestamp_utc"].tolist())

        sun_alt, _, _ = observer.at(t_vec).observe(sun).apparent().altaz()
        moon_alt, _, _ = observer.at(t_vec).observe(moon).apparent().altaz()
        illum = almanac.fraction_illuminated(eph, "moon", t_vec)

        night["sun_alt_deg"] = sun_alt.degrees
        night["moon_alt_deg"] = moon_alt.degrees
        night["moon_illumination"] = illum
        night["moon_exposure"] = illum * np.maximum(0.0, np.sin(np.radians(moon_alt.degrees)))

        for col in ["site_id", "name", "timezone", "sqm_2025", "darkness_rank"]:
            night[col] = site[col]

        site_frames.append(night)

    if not site_frames:
        return pd.DataFrame()
    return pd.concat(site_frames, ignore_index=True)


def load_archived_night(target_date_str, sites):
    """Fallback for past dates inside the local parquet dataset (useful for demos)."""
    if not ARCHIVE_PATH.exists():
        return pd.DataFrame()

    df = pd.read_parquet(ARCHIVE_PATH)
    night = df.loc[df["observing_night"] == target_date_str].copy()
    if night.empty:
        return night

    name_map = sites.set_index("site_id")["name"].to_dict()
    night["name"] = night["site_id"].map(name_map)
    night["pred_cloud"] = night["pred_cloud_day1"]
    return night



# 3. BUILD 2-HOUR SESSIONS & RANK ALL 5 PARKS WITH FROZEN CLEARSKY RULE


def build_candidate_sessions(night_df):
    night_df = night_df.sort_values(["site_id", "timestamp_utc"]).reset_index(drop=True).copy()
    groups = night_df.groupby("site_id", sort=False)

    def samples(col):
        return pd.concat([night_df[col], groups[col].shift(-1), groups[col].shift(-2)], axis=1)

    t0 = night_df["timestamp_utc"]
    t1 = groups["timestamp_utc"].shift(-1)
    t2 = groups["timestamp_utc"].shift(-2)
    night_df["end_utc"] = t2

    consecutive = (t1 - t0 == pd.Timedelta(hours=1)) & (t2 - t0 == pd.Timedelta(hours=2))
    sun_block = samples("sun_alt_deg")
    dark = sun_block.notna().all(axis=1) & sun_block.le(SUN_ALT_LIMIT).all(axis=1)

    cloud_block = samples("pred_cloud")
    night_df["cloud_mean"] = cloud_block.mean(axis=1, skipna=False)
    night_df["cloud_worst"] = cloud_block.max(axis=1, skipna=False)

    night_df["moon_mean"] = samples("moon_exposure").mean(axis=1, skipna=False)
    night_df["illum_mean"] = samples("moon_illumination").mean(axis=1, skipna=False)

    moon_alt = samples("moon_alt_deg")
    night_df["moon_alt_min"] = moon_alt.min(axis=1, skipna=False)
    night_df["moon_alt_max"] = moon_alt.max(axis=1, skipna=False)

    req = ["cloud_mean", "cloud_worst", "moon_mean", "darkness_rank"]
    return night_df.loc[consecutive & dark].dropna(subset=req).copy()


def choose_clearsky_winner(pool):
    cloud_limit = pool["cloud_mean"].min() + CLOUD_TOL
    near_clear = pool.loc[pool["cloud_mean"] <= cloud_limit]

    moon_limit = near_clear["moon_mean"].min() + MOON_TOL
    finalists = near_clear.loc[near_clear["moon_mean"] <= moon_limit]

    winner = finalists.sort_values(
        ["darkness_rank", "cloud_mean", "cloud_worst", "moon_mean", "timestamp_utc", "site_id"]
    ).iloc[0]
    return (
        winner,
        len(near_clear["site_id"].unique()),
        len(finalists["site_id"].unique()),
        cloud_limit,
        moon_limit,
    )


def rank_all_parks(sessions):
    """Rank every park from #1 to #5 by iteratively applying the ClearSky rule."""
    remaining = sessions.copy()
    ranked = []
    top_n_cloud_parks, top_n_final_parks = 1, 1
    top_cloud_limit, top_moon_limit = 0.0, 0.0

    while not remaining.empty:
        pick, n_cloud_parks, n_final_parks, cloud_limit, moon_limit = choose_clearsky_winner(remaining)
        if not ranked:
            top_n_cloud_parks = n_cloud_parks
            top_n_final_parks = n_final_parks
            top_cloud_limit = cloud_limit
            top_moon_limit = moon_limit
        ranked.append(pick)
        remaining = remaining.loc[remaining["site_id"] != pick["site_id"]]

    return ranked, top_n_cloud_parks, top_n_final_parks, top_cloud_limit, top_moon_limit



# 4. PLAIN-ENGLISH FORMATTING & ALL-PARKS FORECAST TABLE

def fmt_window(start_utc, end_utc, tz_name):
    s = start_utc.tz_convert(tz_name)
    e = end_utc.tz_convert(tz_name)
    s_str = s.strftime("%I:%M %p").lstrip("0")
    e_str = e.strftime("%I:%M %p").lstrip("0")
    tz_s, tz_e = s.strftime("%Z"), e.strftime("%Z")
    if tz_s == tz_e:
        return f"{s_str} - {e_str} {tz_s}"
    return f"{s_str} {tz_s} - {e_str} {tz_e}"


def describe_sky(cloud_pct):
    if cloud_pct <= 15:
        return f"Clear skies (~{cloud_pct:.0f}% clouds)"
    if cloud_pct <= 35:
        return f"Mostly clear (~{cloud_pct:.0f}% clouds)"
    if cloud_pct <= 55:
        return f"Partly cloudy (~{cloud_pct:.0f}% clouds)"
    return f"Mostly cloudy (~{cloud_pct:.0f}% clouds)"


def describe_moon(row):
    illum_pct = int(round(row["illum_mean"] * 100))
    if row["moon_alt_max"] <= 0:
        return "No moonlight (Moon below the horizon)"
    if row["moon_alt_min"] <= 0:
        return f"Low moonlight (Moon rises/sets mid-window, {illum_pct}% lit)"
    if row["moon_mean"] <= 0.15:
        return f"Minimal moonlight ({illum_pct}% lit, low in the sky)"
    if row["moon_mean"] <= 0.35:
        return f"Moderate moonlight ({illum_pct}% lit)"
    return f"Bright moonlight ({illum_pct}% lit, high in the sky)"


def short_moon(row):
    glare_pct = int(round(row["moon_mean"] * 100))
    if row["moon_alt_max"] <= 0:
        return "None (0%)"
    if row["moon_alt_min"] <= 0:
        return f"Sets/rises ({glare_pct}%)"
    if row["moon_mean"] <= 0.15:
        return f"Low ({glare_pct}%)"
    if row["moon_mean"] <= 0.35:
        return f"Med ({glare_pct}%)"
    return f"Bright ({glare_pct}%)"


def describe_darkness(row, n_sites):
    rank = int(row["darkness_rank"])
    if row["sqm_2025"] >= 21.7:
        tier = "Pristine dark skies"
    elif row["sqm_2025"] >= 21.0:
        tier = "Very dark skies"
    else:
        tier = "Moderate light pollution"
    return f"{tier} (#{rank} darkest of {n_sites} parks)"


def park_note(row, cloud_limit, moon_limit, is_winner):
    if is_winner:
        return "Top pick"
    if row["cloud_mean"] > cloud_limit:
        return "Cloudier"
    if row["moon_mean"] > moon_limit:
        return "Higher Moon"
    return "Less dark"


def build_reason(n_cloud_parks, n_final_parks):
    if n_cloud_parks == 1:
        return "Clearly the least cloudy park in Texas on this night."
    if n_final_parks == 1:
        return "Tied for clearest skies, with the lowest moonlight interference."
    others = n_final_parks - 1
    noun = "park" if others == 1 else "parks"
    return f"Tied with {others} other {noun} on clouds and moonlight, and won on darker skies."


def print_recommendation(
    target_date_str,
    ranked_parks,
    n_sites,
    n_cloud_parks,
    n_final_parks,
    cloud_limit,
    moon_limit,
    is_archive=False,
):
    winner = ranked_parks[0]
    pretty_date = date.fromisoformat(target_date_str).strftime("%b %d, %Y")
    w_window = fmt_window(winner["timestamp_utc"], winner["end_utc"], winner["timezone"])

    width = 96
    print("\n" + "=" * width)
    tag = " (Archived Demo)" if is_archive else ""
    print(f"  CLEARSKY PICK FOR {pretty_date.upper()}{tag}")
    print("=" * width)

    if winner["cloud_mean"] > 50:
        print("  Heads up: Texas looks cloudy tonight—you may want to pick another night.")
        print("  Best available option below:\n")

    print(f"  Park:        {winner['name']}")
    print(f"  Best Window: {w_window}")
    print(f"  Sky:         {describe_sky(winner['cloud_mean'])}")
    print(f"  Moonlight:   {describe_moon(winner)}")
    print(f"  Darkness:    {describe_darkness(winner, n_sites)}")
    print(f"  Why:         {build_reason(n_cloud_parks, n_final_parks)}")

    print("\n" + "-" * width)
    print("  ALL TEXAS PARKS TONIGHT (BEST 2-HOUR WINDOW AT EACH)")
    print("-" * width)
    print(f"  {'#':<3}{'Park':<24}{'Best Window':<24}{'Clouds':<8}{'Moon Glare':<18}{'Dark':<6}{'Note'}")
    for i, row in enumerate(ranked_parks, start=1):
        win_str = fmt_window(row["timestamp_utc"], row["end_utc"], row["timezone"])
        cloud_str = f"~{row['cloud_mean']:.0f}%"
        moon_str = short_moon(row)
        dark_str = f"#{int(row['darkness_rank'])}"
        note_str = park_note(row, cloud_limit, moon_limit, is_winner=(i == 1))
        print(f"  {i:<3}{row['name']:<24}{win_str:<24}{cloud_str:<8}{moon_str:<18}{dark_str:<6}{note_str}")

    print("=" * width + "\n")



# 5. MAIN ENTRY POINT


def main():
    today = date.today()
    max_live = today + timedelta(days=MAX_LIVE_DAYS_AHEAD)

    # Allow passing date as CLI arg (`python src/clearsky.py 2026-12-01`) or interactively
    if len(sys.argv) > 1:
        raw_input = sys.argv[1].strip()
    else:
        print("\nClearSky Texas Stargazing Recommender")
        raw_input = input(f"Enter a date (YYYY-MM-DD) [Enter for tonight, {today.isoformat()}]: ").strip()

    target_date_str = raw_input if raw_input else today.isoformat()

    try:
        target_d = date.fromisoformat(target_date_str)
    except ValueError:
        print("Please enter a valid date in YYYY-MM-DD format (for example, 2026-12-01).")
        return

    sites = load_sites()
    is_archive = False

    if today <= target_d <= max_live:
        print(f"Checking live forecasts for {target_date_str}...")
        night_df = fetch_live_night(target_date_str, sites)
    else:
        night_df = load_archived_night(target_date_str, sites)
        if not night_df.empty:
            is_archive = True
        else:
            print(
                f"Live forecasts are available from {today.isoformat()} through {max_live.isoformat()}."
            )
            return

    sessions = build_candidate_sessions(night_df)
    if sessions.empty:
        print(f"No complete forecast data was available for {target_date_str}.")
        return

    ranked_parks, n_cloud_parks, n_final_parks, cloud_limit, moon_limit = rank_all_parks(sessions)
    print_recommendation(
        target_date_str,
        ranked_parks,
        len(sites),
        n_cloud_parks,
        n_final_parks,
        cloud_limit,
        moon_limit,
        is_archive=is_archive,
    )


if __name__ == "__main__":
    main()