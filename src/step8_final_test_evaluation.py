from pathlib import Path

import numpy as np
import pandas as pd


# ==============================================================================
# 1. FROZEN SETTINGS & HELD-OUT FINAL TEST YEAR (OCT 2025 - SEP 2026)
# ==============================================================================

DATA_PATH = Path("data/master_with_astronomy.parquet")
SITES_PATH = Path("data/sites.csv")
RESULTS_DIR = Path("results")

# Held-out 12-month test period covering all four Texas seasons.
# No thresholds, weights, or rules are tuned on these dates.
TEST_START = "2025-10-01"
TEST_END = "2026-09-30"

# Frozen decision parameters locked during Step 7 validation
SUN_ALT_LIMIT = -18.0
FROZEN_CLOUD_TOL = 5.0        # Percentage points of forecast cloud cover
FROZEN_MOON_TOL = 0.05        # Units of the 0-1 Moon-exposure index

HORIZONS = {
    "1-day": "pred_cloud_day1",
    "3-day": "pred_cloud_day3",
}

ERA5_MEAN = "era5_cloud_cover_mean"

MONTH_TO_SEASON = {
    9: "Fall (SON)", 10: "Fall (SON)", 11: "Fall (SON)",
    12: "Winter (DJF)", 1: "Winter (DJF)", 2: "Winter (DJF)",
    3: "Spring (MAM)", 4: "Spring (MAM)", 5: "Spring (MAM)",
    6: "Summer (JJA)", 7: "Summer (JJA)", 8: "Summer (JJA)",
}
SEASON_ORDER = ["Fall (SON)", "Winter (DJF)", "Spring (MAM)", "Summer (JJA)"]


# ==============================================================================
# 2. BUILD ELIGIBLE TWO-HOUR SESSIONS (IDENTICAL TO STEP 7)
# ==============================================================================

def build_sessions(frame):
    """One candidate per park and start time, sampled at t, t+1h, and t+2h."""
    frame = frame.sort_values(
        ["site_id", "observing_night", "timestamp_utc"]
    ).reset_index(drop=True).copy()

    # Never combine hours from two different parks or two observing nights.
    groups = frame.groupby(["site_id", "observing_night"], sort=False)

    def samples(column):
        return pd.concat(
            [
                frame[column],
                groups[column].shift(-1),
                groups[column].shift(-2),
            ],
            axis=1,
        )

    t0 = frame["timestamp_utc"]
    t1 = groups["timestamp_utc"].shift(-1)
    t2 = groups["timestamp_utc"].shift(-2)
    frame["end_utc"] = t2

    consecutive = (
        (t1 - t0 == pd.Timedelta(hours=1))
        & (t2 - t0 == pd.Timedelta(hours=2))
    )

    # Require astronomical darkness (Sun <= -18 deg) at all three samples.
    sun = samples("sun_alt_deg")
    dark = sun.notna().all(axis=1) & sun.le(SUN_ALT_LIMIT).all(axis=1)

    for column in [*HORIZONS.values(), "era5_cloud_cover"]:
        block = samples(column)
        frame[f"{column}_mean"] = block.mean(axis=1, skipna=False)
        frame[f"{column}_worst"] = block.max(axis=1, skipna=False)

    frame["moon_mean"] = samples("moon_exposure").mean(axis=1, skipna=False)
    frame["illum_mean"] = samples("moon_illumination").mean(axis=1, skipna=False)

    moon_alt = samples("moon_alt_deg")
    frame["moon_alt_min"] = moon_alt.min(axis=1, skipna=False)
    frame["moon_alt_max"] = moon_alt.max(axis=1, skipna=False)

    required = [
        ERA5_MEAN, "pred_cloud_day1_mean", "pred_cloud_day3_mean",
        "moon_mean", "illum_mean", "moon_alt_min", "moon_alt_max",
        "darkness_rank", "sqm_2025", "timezone",
    ]
    return frame.loc[consecutive & dark].dropna(subset=required).copy()


# ==============================================================================
# 3. FROZEN SESSION SELECTION RULE (IDENTICAL TO STEP 7)
# ==============================================================================

def choose_session(pool, cloud_source, strategy, darkest_site_id=None):
    """Select one park and 2-hour session from one night's eligible candidates."""
    if pool.empty:
        raise ValueError("Cannot choose from an empty candidate pool.")

    mean_col = f"{cloud_source}_mean"
    worst_col = f"{cloud_source}_worst"
    tie = ["timestamp_utc", "site_id"]

    if strategy == "always_darkest":
        # Baseline: always go to Texas's darkest park and choose its best
        # 2-hour window using the same ClearSky cloud/Moon priority rule.
        dark_pool = pool.loc[pool["site_id"] == darkest_site_id]
        return choose_session(dark_pool, cloud_source, "clearsky")

    if strategy == "cloud_only":
        return pool.sort_values([mean_col, worst_col, *tie]).iloc[0]

    cloud_limit = pool[mean_col].min() + FROZEN_CLOUD_TOL
    near_clear = pool.loc[pool[mean_col] <= cloud_limit]

    if strategy == "cloud_moon":
        return near_clear.sort_values(
            ["moon_mean", mean_col, worst_col, *tie]
        ).iloc[0]

    if strategy == "clearsky":
        moon_limit = near_clear["moon_mean"].min() + FROZEN_MOON_TOL
        finalists = near_clear.loc[near_clear["moon_mean"] <= moon_limit]
        return finalists.sort_values(
            ["darkness_rank", mean_col, worst_col, "moon_mean", *tie]
        ).iloc[0]

    raise ValueError(f"Unknown strategy: {strategy}")


def pick_each_night(nights, cloud_source, strategy, darkest_site_id=None):
    rows = [
        choose_session(pool, cloud_source, strategy, darkest_site_id=darkest_site_id)
        for _, pool in nights
    ]
    return pd.DataFrame(rows).set_index("observing_night").sort_index()


# ==============================================================================
# 4. DISPLAY AN UNBIASED EXAMPLE CARD FROM THE TEST YEAR
# ==============================================================================

def print_card(night, pool, winner, source, names):
    remaining = pool.loc[pool["site_id"] != winner["site_id"]]
    alternative = choose_session(remaining, source, "clearsky")

    mean_col = f"{source}_mean"
    worst_col = f"{source}_worst"

    cloud_limit = pool[mean_col].min() + FROZEN_CLOUD_TOL
    near_clear = pool.loc[pool[mean_col] <= cloud_limit]
    moon_limit = near_clear["moon_mean"].min() + FROZEN_MOON_TOL
    finalists = near_clear.loc[near_clear["moon_mean"] <= moon_limit]
    n_final_parks = finalists["site_id"].nunique()

    print("\n" + "=" * 84)
    print(f"TEST-YEAR EXAMPLE | NIGHT OF {night} | 1-DAY FORECAST | FROZEN 5 PP RULE")
    print("=" * 84)

    if pool[mean_col].min() > 50:
        print("Note: Even the clearest candidate exceeds 50% forecast cloud cover.")

    for label, row in [("Recommended", winner), ("Alternative", alternative)]:
        start = row["timestamp_utc"].tz_convert(row["timezone"])
        end = row["end_utc"].tz_convert(row["timezone"])

        if row["moon_alt_max"] <= 0:
            moon_status = "below the horizon at all three samples"
        elif row["moon_alt_min"] > 0:
            moon_status = "above the horizon at all three samples"
        else:
            moon_status = "crosses the horizon during the session"

        print(f"\n{label}: {names[row['site_id']]}")
        print(f"  Local time: {start:%b %d %H:%M %Z} to {end:%b %d %H:%M %Z}")
        print(f"  Forecast cloud: {row[mean_col]:.1f}% mean; "
              f"{row[worst_col]:.1f}% at the cloudiest sample")
        print(f"  Moon: {moon_status}; {100 * row['illum_mean']:.0f}% illuminated; "
              f"exposure index {row['moon_mean']:.3f}")
        print(f"  Site darkness: rank {int(row['darkness_rank'])} of {len(names)}; "
              f"SQM {row['sqm_2025']:.2f} mag/arcsec²")
        print(f"  ERA5 reference for retrospective evaluation: {row[ERA5_MEAN]:.1f}%")

    print(f"\nWhy this pick: tonight's cloud cutoff was {cloud_limit:.1f}% "
          f"and the Moon-index cutoff was {moon_limit:.3f}.")
    if n_final_parks == 1:
        print(f"{names[winner['site_id']]} was the only park with a session "
              "that passed both filters.")
    else:
        print(f"{n_final_parks} parks had sessions that passed both filters. "
              f"{names[winner['site_id']]} had the best darkness rank among them.")


# ==============================================================================
# 5. RUN FINAL HELD-OUT TEST EVALUATION & EXPORT TABLES
# ==============================================================================

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    sites = pd.read_csv(SITES_PATH)

    if sites["site_id"].isna().any() or not sites["site_id"].is_unique:
        raise ValueError("sites.csv must have one unique, nonmissing ID per park.")

    site_ids = set(sites["site_id"])
    names = sites.set_index("site_id")["name"].to_dict()
    darkest_site_id = sites.loc[sites["sqm_2025"].idxmax(), "site_id"]
    darkest_site_name = names[darkest_site_id]

    # Derive observing_month cleanly from observing_night (YYYY-MM-DD)
    df["observing_month"] = df["observing_night"].str.slice(5, 7).astype(int)
    df["season"] = df["observing_month"].map(MONTH_TO_SEASON)

    # Strict chronological boundary: pre-test history (< Oct 1, 2025) vs. Final Test Year
    pre_test_df = df.loc[df["observing_night"] < TEST_START].copy()
    test_df = df.loc[df["observing_night"].between(TEST_START, TEST_END)].copy()

    if test_df.empty:
        raise ValueError("No rows found for the final test period.")
    if test_df.duplicated(["site_id", "timestamp_utc"]).any():
        raise ValueError("Duplicate park/timestamp rows in final test data.")

    print("=" * 84)
    print("STEP 8: FROZEN FINAL TEST YEAR EVALUATION (OCT 2025 - SEP 2026)")
    print("=" * 84)
    print(f"Test Period: {TEST_START} through {TEST_END}")
    print(f"Frozen Rule: cloud_tol={FROZEN_CLOUD_TOL:.1f} pp | moon_tol={FROZEN_MOON_TOL:.2f} | sun <= {SUN_ALT_LIMIT:.1f} deg")

    # --------------------------------------------------------------------------
    # PART A: HOURLY CLOUD FORECAST ACCURACY (FULL YEAR & PER SITE)
    # --------------------------------------------------------------------------
    req_cloud_cols = [
        "era5_cloud_cover",
        "gfs_cloud_cover_previous_day1", "ecmwf_cloud_cover_previous_day1", "icon_cloud_cover_previous_day1",
        "gfs_cloud_cover_previous_day3", "ecmwf_cloud_cover_previous_day3", "icon_cloud_cover_previous_day3",
        "pred_cloud_day1", "pred_cloud_day3",
    ]
    hourly_clean = test_df.dropna(subset=req_cloud_cols).copy()
    excl_hrs = len(test_df) - len(hourly_clean)
    excl_pct = 100.0 * excl_hrs / len(test_df)

    # Fit Site x Month climatology strictly on pre-test history 
    pre_clean = pre_test_df.dropna(subset=["era5_cloud_cover"])
    global_med = pre_clean["era5_cloud_cover"].median()
    site_med = pre_clean.groupby("site_id")["era5_cloud_cover"].median()
    site_month_med = pre_clean.groupby(["site_id", "observing_month"])["era5_cloud_cover"].median()

    hourly_clean["clim_site_month"] = (
        hourly_clean.set_index(["site_id", "observing_month"]).index.map(site_month_med).values
    )
    hourly_clean["clim_site_month"] = (
        hourly_clean["clim_site_month"]
        .fillna(hourly_clean["site_id"].map(site_med))
        .fillna(global_med)
    )

    #  confirm canonical pred_cloud matches Equal-Weight Mean locked in Step 5
    for lead in ["day1", "day3"]:
        eq_col = f"ensemble_mean_{lead}"
        if eq_col in hourly_clean.columns:
            assert np.allclose(hourly_clean[f"pred_cloud_{lead}"], hourly_clean[eq_col]), (
                f"pred_cloud_{lead} differs from {eq_col}!"
            )

    y_true = hourly_clean["era5_cloud_cover"]
    hourly_models = [
        ("Site x Month Climatology (Pre-Test)", "clim_site_month", "clim_site_month"),
        ("Raw GFS Global", "gfs_cloud_cover_previous_day1", "gfs_cloud_cover_previous_day3"),
        ("Raw ICON Global", "icon_cloud_cover_previous_day1", "icon_cloud_cover_previous_day3"),
        ("Raw ECMWF IFS", "ecmwf_cloud_cover_previous_day1", "ecmwf_cloud_cover_previous_day3"),
        ("Equal-Weight Ensemble Mean (ClearSky)", "pred_cloud_day1", "pred_cloud_day3"),
    ]
    if "learned_ensemble_day1" in hourly_clean.columns and "learned_ensemble_day3" in hourly_clean.columns:
        hourly_models.append(
            ("Constrained L1 Learned Ensemble (Step 5)", "learned_ensemble_day1", "learned_ensemble_day3")
        )

    hourly_rows = []
    for label, c1, c3 in hourly_models:
        hourly_rows.append({
            "Forecast Model": label,
            "1-Day MAE (pp)": (hourly_clean[c1] - y_true).abs().mean(),
            "3-Day MAE (pp)": (hourly_clean[c3] - y_true).abs().mean(),
        })
    hourly_summary = pd.DataFrame(hourly_rows)

    print(f"\n1. HOURLY CLOUD ACCURACY (MAE vs. ERA5) — Eligible: {len(hourly_clean):,} / {len(test_df):,} hrs (Excluded: {excl_hrs}, {excl_pct:.2f}%)")
    print(hourly_summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # Per-Site 1-Day MAE Breakdown
    site_rows = []
    for site_id, grp in hourly_clean.groupby("site_id", sort=True):
        ys = grp["era5_cloud_cover"]
        site_rows.append({
            "Site ID": site_id,
            "Region": grp["region"].iloc[0],
            "Hours": len(grp),
            "GFS 1d (pp)": (grp["gfs_cloud_cover_previous_day1"] - ys).abs().mean(),
            "ICON 1d (pp)": (grp["icon_cloud_cover_previous_day1"] - ys).abs().mean(),
            "ECMWF 1d (pp)": (grp["ecmwf_cloud_cover_previous_day1"] - ys).abs().mean(),
            "Ensemble 1d (pp)": (grp["pred_cloud_day1"] - ys).abs().mean(),
        })
    per_site_df = pd.DataFrame(site_rows)
    print("\n1B. PER-SITE 1-DAY HOURLY MAE BREAKDOWN (FINAL TEST YEAR)")
    print(per_site_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # --------------------------------------------------------------------------
    # PART B: TWO-HOUR SESSION RECOMMENDATION BACKTEST (1-DAY & 3-DAY)
    # --------------------------------------------------------------------------
    sessions = build_sessions(test_df)

    # Every evaluated night must offer at least one dark 2-hour session at all 5 parks.
    available = sessions.groupby("observing_night")["site_id"].agg(set)
    eligible = available[available.map(lambda ids: ids == site_ids)].index
    sessions = sessions.loc[sessions["observing_night"].isin(eligible)].copy()

    if sessions.empty:
        raise ValueError("No test nights have eligible dark sessions at every park.")

    nights = list(sessions.groupby("observing_night", sort=True))
    expected_nights = len(pd.date_range(TEST_START, TEST_END, freq="D"))
    min_era5 = sessions.groupby("observing_night")[ERA5_MEAN].min()

    print("\n" + "=" * 84)
    print(f"2. TWO-HOUR DARK-SKY SESSION BACKTEST ({TEST_START} through {TEST_END})")
    print("=" * 84)
    print(f"Eligible complete nights (all 5 parks active): {len(nights)} / {expected_nights}")
    print(f"Candidate dark 2-hour sessions evaluated:      {len(sessions):,}")

    hindsight = pick_each_night(nights, "era5_cloud_cover", "clearsky")

    session_summaries = []
    saved_picks = []
    picks_by_horizon = {}

    for horizon, source in HORIZONS.items():
        always_dark = pick_each_night(nights, source, "always_darkest", darkest_site_id=darkest_site_id)
        cloud = pick_each_night(nights, source, "cloud_only")
        moon = pick_each_night(nights, source, "cloud_moon")
        clear = pick_each_night(nights, source, "clearsky")
        picks_by_horizon[horizon] = {"cloud": cloud, "moon": moon, "clear": clear}

        strategies = {
            f"Always {darkest_site_name}": always_dark,
            "Cloud only": cloud,
            "Cloud + Moon": moon,
            "ClearSky (5 pp)": clear,
            "ERA5 hindsight rule": hindsight,
        }

        print(f"\n{horizon.upper()} FORECAST HORIZON")
        report = []
        for label, picks in strategies.items():
            # Regret = realized ERA5 cloud minus the clearest eligible session at ANY park that night
            regret = picks[ERA5_MEAN] - min_era5
            row = {
                "Strategy": label,
                "Nights": len(picks),
                "ERA5 cloud (%)": picks[ERA5_MEAN].mean(),
                "Cloud regret (pp)": regret.mean(),
                "Within 5 pp (%)": 100.0 * regret.le(5.0).mean(),
                "Moon index": picks["moon_mean"].mean(),
                "Mean SQM": picks["sqm_2025"].mean(),
                "Top-2 dark (%)": 100.0 * picks["darkness_rank"].le(2).mean(),
            }
            report.append(row)
            session_summaries.append({"Horizon": horizon, **row})

            log = picks[
                [
                    "site_id", "timestamp_utc", "end_utc", "timezone",
                    "pred_cloud_day1_mean", "pred_cloud_day3_mean",
                    ERA5_MEAN, "moon_mean", "sqm_2025", "darkness_rank",
                    "observing_month", "season",
                ]
            ].copy()
            log["cloud_regret_pp"] = regret
            log["horizon"] = horizon
            log["strategy"] = label
            saved_picks.append(log.reset_index())

        print(pd.DataFrame(report).to_string(
            index=False, float_format=lambda x: f"{x:.3f}"
        ))

        changed_moon = (
            moon["site_id"].ne(cloud["site_id"])
            | moon["timestamp_utc"].ne(cloud["timestamp_utc"])
        )
        print(f"Adding Moon preference changed park or time: "
              f"{int(changed_moon.sum())} / {len(changed_moon)} nights.")
        if changed_moon.any():
            c_delta = (moon[ERA5_MEAN] - cloud[ERA5_MEAN])[changed_moon].mean()
            m_delta = (moon["moon_mean"] - cloud["moon_mean"])[changed_moon].mean()
            print(f"  On changed nights: ERA5 cloud change {c_delta:+.2f} pp; "
                  f"Moon-index change {m_delta:+.3f}.")

        park_changes = int(clear["site_id"].ne(moon["site_id"]).sum())
        print(f"Adding site darkness preference (0.05 Moon tol) changed the park on "
              f"{park_changes} / {len(clear)} nights.")

    # --------------------------------------------------------------------------
    # PART C: FOUR-SEASON BREAKDOWN & PARK SELECTION DISTRIBUTION (1-DAY)
    # --------------------------------------------------------------------------
    clear_1d = picks_by_horizon["1-day"]["clear"].copy()
    cloud_1d = picks_by_horizon["1-day"]["cloud"].copy()
    clear_1d["regret"] = clear_1d[ERA5_MEAN] - min_era5

    seasonal_rows = []
    for s_name in SEASON_ORDER:
        s_picks = clear_1d.loc[clear_1d["season"] == s_name]
        s_hrs = hourly_clean.loc[hourly_clean["season"] == s_name]
        yh = s_hrs["era5_cloud_cover"]

        seasonal_rows.append({
            "Season": s_name,
            "Nights": len(s_picks),
            "GFS 1d MAE": (s_hrs["gfs_cloud_cover_previous_day1"] - yh).abs().mean(),
            "ICON 1d MAE": (s_hrs["icon_cloud_cover_previous_day1"] - yh).abs().mean(),
            "ECMWF 1d MAE": (s_hrs["ecmwf_cloud_cover_previous_day1"] - yh).abs().mean(),
            "Ens 1d MAE": (s_hrs["pred_cloud_day1"] - yh).abs().mean(),
            "ClearSky ERA5 Cloud (%)": s_picks[ERA5_MEAN].mean(),
            "ClearSky Regret (pp)": s_picks["regret"].mean(),
            "ClearSky Moon Index": s_picks["moon_mean"].mean(),
            "ClearSky Mean SQM": s_picks["sqm_2025"].mean(),
            "Top-2 Dark (%)": 100.0 * s_picks["darkness_rank"].le(2).mean(),
        })
    seasonal_df = pd.DataFrame(seasonal_rows)

    print("\n" + "=" * 84)
    print("3. FOUR-SEASON TEST BREAKDOWN (1-DAY HOURLY MAE & CLEARSKY SESSION PICKS)")
    print("=" * 84)
    print(seasonal_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # Compare how often each of the 5 parks is selected: Cloud Only vs. ClearSky (5 pp)
    sites_ranked = sites.sort_values("sqm_2025", ascending=False).reset_index(drop=True)
    sites_ranked["darkness_rank"] = np.arange(1, len(sites_ranked) + 1)
    park_dist_rows = []
    for _, srow in sites_ranked.iterrows():
        sid = srow["site_id"]
        n_cloud = int((cloud_1d["site_id"] == sid).sum())
        n_clear = int((clear_1d["site_id"] == sid).sum())
        park_dist_rows.append({
            "Darkness Rank": int(srow["darkness_rank"]),
            "Park": srow["name"],
            "SQM 2025": srow["sqm_2025"],
            "Cloud Only Picks": n_cloud,
            "Cloud Only (%)": 100.0 * n_cloud / len(cloud_1d),
            "ClearSky Picks": n_clear,
            "ClearSky (%)": 100.0 * n_clear / len(clear_1d),
        })
    park_dist_df = pd.DataFrame(park_dist_rows)

    print("\n3B. PARK SELECTION SHARE ACROSS THE TEST YEAR (1-DAY HORIZON)")
    print(park_dist_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    # --------------------------------------------------------------------------
    # PART D: UNBIASED MIDPOINT EXAMPLE CARD & EXPORT FINAL CSV ARTIFACTS
    # --------------------------------------------------------------------------
    example_night, pool = nights[len(nights) // 2]
    winner = clear_1d.loc[example_night]
    print_card(example_night, pool, winner, HORIZONS["1-day"], names)

    outputs = {
        "step8_test_hourly_mae.csv": hourly_summary,
        "step8_test_per_site_mae.csv": per_site_df,
        "step8_test_session_summary.csv": pd.DataFrame(session_summaries),
        "step8_test_seasonal_breakdown.csv": seasonal_df,
        "step8_test_park_distribution.csv": park_dist_df,
        "step8_test_nightly_picks.csv": pd.concat(saved_picks, ignore_index=True),
    }
    print("")
    for filename, table in outputs.items():
        path = RESULTS_DIR / filename
        table.to_csv(path, index=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()