from pathlib import Path

import numpy as np
import pandas as pd


# ==============================================================================
# 1. SETTINGS
# ==============================================================================

DATA_PATH = Path("data/master_with_astronomy.parquet")
SITES_PATH = Path("data/sites.csv")
RESULTS_DIR = Path("results")

VAL_START = "2025-04-01"
VAL_END = "2025-09-30"

SUN_ALT_LIMIT = -18.0
DEFAULT_CLOUD_TOL = 5.0       # Percentage points of forecast cloud cover
MOON_TOL = 0.05               # Units of the 0–1 Moon-exposure index
TEST_TOLERANCES = (0.0, 5.0, 10.0)

# Reporting threshold only: flags large ERA5 cloud differences between
# recommendations. It does not affect which park or session gets selected.
LARGE_CLOUD_CHANGE_PP = 10.0

HORIZONS = {
    "1-day": "pred_cloud_day1",
    "3-day": "pred_cloud_day3",
}

ERA5_MEAN = "era5_cloud_cover_mean"


# ==============================================================================
# 2. BUILD ELIGIBLE TWO-HOUR SESSIONS
# ==============================================================================

def build_sessions(val):
    """One candidate per park and start time, sampled at t, t+1h, and t+2h."""
    val = val.sort_values(
        ["site_id", "observing_night", "timestamp_utc"]
    ).reset_index(drop=True).copy()

    # Never combine hours from two parks or two observing nights.
    groups = val.groupby(["site_id", "observing_night"], sort=False)

    def samples(column):
        return pd.concat(
            [
                val[column],
                groups[column].shift(-1),
                groups[column].shift(-2),
            ],
            axis=1,
        )

    t0 = val["timestamp_utc"]
    t1 = groups["timestamp_utc"].shift(-1)
    t2 = groups["timestamp_utc"].shift(-2)
    val["end_utc"] = t2

    consecutive = (
        (t1 - t0 == pd.Timedelta(hours=1))
        & (t2 - t0 == pd.Timedelta(hours=2))
    )

    # Require astronomical darkness at all three samples.
    sun = samples("sun_alt_deg")
    dark = sun.notna().all(axis=1) & sun.le(SUN_ALT_LIMIT).all(axis=1)

    # Use the same session definition for ERA5 and both forecasts.
    for column in [*HORIZONS.values(), "era5_cloud_cover"]:
        block = samples(column)
        val[f"{column}_mean"] = block.mean(axis=1, skipna=False)
        val[f"{column}_worst"] = block.max(axis=1, skipna=False)

    val["moon_mean"] = samples("moon_exposure").mean(axis=1, skipna=False)
    val["illum_mean"] = samples("moon_illumination").mean(axis=1, skipna=False)

    moon_alt = samples("moon_alt_deg")
    val["moon_alt_min"] = moon_alt.min(axis=1, skipna=False)
    val["moon_alt_max"] = moon_alt.max(axis=1, skipna=False)

    # ERA5 is required here for retrospective scoring. Only the hindsight
    # strategy gets to use it when selecting a session.
    required = [
        ERA5_MEAN, "pred_cloud_day1_mean", "pred_cloud_day3_mean",
        "moon_mean", "illum_mean", "moon_alt_min", "moon_alt_max",
        "darkness_rank", "sqm_2025", "timezone",
    ]
    return val.loc[consecutive & dark].dropna(subset=required).copy()


# ==============================================================================
# 3. SELECT A SESSION
# ==============================================================================

def choose_session(pool, cloud_source, strategy, cloud_tol=DEFAULT_CLOUD_TOL):
    """Select one park and session from one night's eligible candidates."""
    if pool.empty:
        raise ValueError("Cannot choose from an empty candidate pool.")

    mean_col = f"{cloud_source}_mean"
    worst_col = f"{cloud_source}_worst"
    tie = ["timestamp_utc", "site_id"]

    if strategy == "cloud_only":
        return pool.sort_values([mean_col, worst_col, *tie]).iloc[0]

    # The threshold is relative to the clearest session anywhere that night.
    cloud_limit = pool[mean_col].min() + cloud_tol
    near_clear = pool.loc[pool[mean_col] <= cloud_limit]

    if strategy == "cloud_moon":
        return near_clear.sort_values(
            ["moon_mean", mean_col, worst_col, *tie]
        ).iloc[0]

    if strategy == "clearsky":
        moon_limit = near_clear["moon_mean"].min() + MOON_TOL
        finalists = near_clear.loc[near_clear["moon_mean"] <= moon_limit]

        # Prefer the darkest remaining park. Within that rank, prefer the
        # clearer session, then the lower cloud cover at its worst sample.
        return finalists.sort_values(
            ["darkness_rank", mean_col, worst_col, "moon_mean", *tie]
        ).iloc[0]

    raise ValueError(f"Unknown strategy: {strategy}")


def pick_each_night(nights, cloud_source, strategy, cloud_tol=DEFAULT_CLOUD_TOL):
    rows = [
        choose_session(pool, cloud_source, strategy, cloud_tol)
        for _, pool in nights
    ]
    # Index by observing night so different strategies are compared by date.
    return pd.DataFrame(rows).set_index("observing_night").sort_index()


# ==============================================================================
# 4. COMPARE THE 5 PP AND 10 PP RULES NIGHT BY NIGHT
# ==============================================================================

def compare_tolerances(picks5, picks10, horizon, source):
    """All differences below are the 10 pp pick minus the 5 pp pick."""
    if not picks5.index.equals(picks10.index):
        raise ValueError("5 pp and 10 pp picks do not cover the same nights.")

    fields = [
        "site_id", "timestamp_utc", "end_utc", "timezone",
        f"{source}_mean", ERA5_MEAN, "moon_mean", "sqm_2025",
    ]
    paired = picks5[fields].join(
        picks10[fields],
        lsuffix="_5pp",
        rsuffix="_10pp",
        validate="one_to_one",
    )

    paired["horizon"] = horizon
    paired["park_changed"] = paired["site_id_5pp"].ne(paired["site_id_10pp"])
    paired["session_changed"] = (
        paired["park_changed"]
        | paired["timestamp_utc_5pp"].ne(paired["timestamp_utc_10pp"])
    )
    paired["cloud_change_pp"] = (
        paired[f"{ERA5_MEAN}_10pp"] - paired[f"{ERA5_MEAN}_5pp"]
    )
    paired["moon_change"] = paired["moon_mean_10pp"] - paired["moon_mean_5pp"]
    paired["sqm_change"] = paired["sqm_2025_10pp"] - paired["sqm_2025_5pp"]

    changed = paired.loc[paired["session_changed"]]

    print(f"\n{horizon.upper()}: WHAT CHANGED AT 10 PP VS. 5 PP?")
    print(f"Different park or start time: {len(changed)} / {len(paired)} nights")
    print(f"Different park: {int(paired['park_changed'].sum())} / {len(paired)} nights")

    if not changed.empty:
        delta = changed["cloud_change_pp"]
        print(f"Among the {len(changed)} changed nights:")
        print(f"  Darker park at 10 pp:     {int((changed['sqm_change'] > 0).sum())}")
        print(f"  Lower Moon index at 10 pp: {int((changed['moon_change'] < 0).sum())}")
        print(f"  Mean ERA5 cloud change:   {delta.mean():+.2f} pp")
        print(f"  Median ERA5 cloud change: {delta.median():+.2f} pp")
        print(f"  >10 pp cloudier at 10 pp: {int((delta > LARGE_CLOUD_CHANGE_PP).sum())}")
        print(f"  >10 pp clearer at 10 pp:  {int((delta < -LARGE_CLOUD_CHANGE_PP).sum())}")

    return paired.reset_index()


# ==============================================================================
# 5. DISPLAY A RECOMMENDATION FROM THE ACTUAL BACKTEST
# ==============================================================================

def print_card(night, pool, winner, source, names):
    # Use the actual backtest winner. The alternative is what the same rule
    # would choose if the winning park were unavailable.
    remaining = pool.loc[pool["site_id"] != winner["site_id"]]
    alternative = choose_session(remaining, source, "clearsky")

    mean_col = f"{source}_mean"
    worst_col = f"{source}_worst"

    cloud_limit = pool[mean_col].min() + DEFAULT_CLOUD_TOL
    near_clear = pool.loc[pool[mean_col] <= cloud_limit]
    moon_limit = near_clear["moon_mean"].min() + MOON_TOL
    finalists = near_clear.loc[near_clear["moon_mean"] <= moon_limit]
    n_final_parks = finalists["site_id"].nunique()

    print("\n" + "=" * 78)
    print(f"EXAMPLE | NIGHT OF {night} | 1-DAY FORECAST | 5 PP DEFAULT")
    print("=" * 78)

    if pool[mean_col].min() > 50:
        print("Even the clearest candidate exceeds 50% forecast cloud cover.")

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
    print("Within the winning darkness rank, the rule preferred lower forecast cloud.")


# ==============================================================================
# 6. RUN VALIDATION AND SAVE OUTPUTS
# ==============================================================================

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    sites = pd.read_csv(SITES_PATH)

    if sites["site_id"].isna().any() or not sites["site_id"].is_unique:
        raise ValueError("sites.csv must have one unique, nonmissing ID per park.")

    site_ids = set(sites["site_id"])
    names = sites.set_index("site_id")["name"].to_dict()

    val = df.loc[df["observing_night"].between(VAL_START, VAL_END)].copy()
    if val.empty:
        raise ValueError("No rows found for the validation period.")
    if val.duplicated(["site_id", "timestamp_utc"]).any():
        raise ValueError("Duplicate park/timestamp rows in validation data.")

    sessions = build_sessions(val)

    # Every included night must offer a valid session at all candidate parks.
    available = sessions.groupby("observing_night")["site_id"].agg(set)
    eligible = available[available.map(lambda ids: ids == site_ids)].index
    sessions = sessions.loc[sessions["observing_night"].isin(eligible)].copy()

    if sessions.empty:
        raise ValueError("No validation nights have eligible sessions at every park.")

    nights = list(sessions.groupby("observing_night", sort=True))
    expected_nights = len(pd.date_range(VAL_START, VAL_END, freq="D"))
    min_era5 = sessions.groupby("observing_night")[ERA5_MEAN].min()

    print("=" * 78)
    print("STEP 7: CLEARSKY TWO-HOUR SESSION BACKTEST")
    print("=" * 78)
    print(f"Validation: {VAL_START} through {VAL_END}")
    print(f"Eligible nights: {len(nights)} / {expected_nights}")
    print(f"Candidate sessions across eligible nights: {len(sessions):,}")

    # Same preferences as ClearSky, but using ERA5 cloud with hindsight.
    hindsight = pick_each_night(nights, "era5_cloud_cover", "clearsky")

    summaries = []
    sensitivity_rows = []
    comparisons = []
    saved_picks = []
    default_by_horizon = {}

    for horizon, source in HORIZONS.items():
        cloud = pick_each_night(nights, source, "cloud_only")
        moon = pick_each_night(nights, source, "cloud_moon")

        # Compute each tolerance once; reuse exactly those picks throughout.
        by_tol = {
            tol: pick_each_night(nights, source, "clearsky", cloud_tol=tol)
            for tol in TEST_TOLERANCES
        }
        clear = by_tol[DEFAULT_CLOUD_TOL]
        default_by_horizon[horizon] = clear

        strategies = {
            "Cloud only": cloud,
            "Cloud + Moon": moon,
            "ClearSky (5 pp)": clear,
            "ERA5 hindsight rule": hindsight,
        }

        print(f"\n{horizon.upper()} FORECAST")
        report = []

        for label, picks in strategies.items():
            regret = picks[ERA5_MEAN] - min_era5
            row = {
                "Strategy": label,
                "Nights": len(picks),
                "ERA5 cloud (%)": picks[ERA5_MEAN].mean(),
                "Cloud regret (pp)": regret.mean(),
                "Moon index": picks["moon_mean"].mean(),
                "Mean SQM": picks["sqm_2025"].mean(),
                "Top-2 dark (%)": 100 * picks["darkness_rank"].le(2).mean(),
            }
            report.append(row)
            summaries.append({"Horizon": horizon, **row})

            log = picks[
                [
                    "site_id", "timestamp_utc", "end_utc", "timezone",
                    "pred_cloud_day1_mean", "pred_cloud_day3_mean",
                    ERA5_MEAN, "moon_mean", "sqm_2025", "darkness_rank",
                ]
            ].copy()
            log["cloud_regret_pp"] = regret
            log["horizon"] = horizon
            log["strategy"] = label
            saved_picks.append(log.reset_index())

        print(pd.DataFrame(report).to_string(
            index=False, float_format=lambda x: f"{x:.3f}"
        ))

        changed = (
            moon["site_id"].ne(cloud["site_id"])
            | moon["timestamp_utc"].ne(cloud["timestamp_utc"])
        )
        print(f"Adding Moon preference changed park or time: "
              f"{int(changed.sum())} / {len(changed)} nights.")
        if changed.any():
            cloud_delta = (moon[ERA5_MEAN] - cloud[ERA5_MEAN])[changed].mean()
            moon_delta = (moon["moon_mean"] - cloud["moon_mean"])[changed].mean()
            print(f"  On changed nights: ERA5 cloud change {cloud_delta:+.2f} pp; "
                  f"Moon-index change {moon_delta:+.3f}.")

        park_changes = clear["site_id"].ne(moon["site_id"]).sum()
        print(f"Allowing a {MOON_TOL:.2f} Moon-index tolerance and preferring "
              f"darker parks changed the park on {park_changes} / {len(clear)} nights.")

        strict = by_tol[0.0]
        for tol, picks in by_tol.items():
            sensitivity_rows.append({
                "Horizon": horizon,
                "Cloud tolerance (pp)": tol,
                "ERA5 cloud (%)": picks[ERA5_MEAN].mean(),
                "Moon index": picks["moon_mean"].mean(),
                "Mean SQM": picks["sqm_2025"].mean(),
                "Park changed vs 0 pp (%)":
                    100 * picks["site_id"].ne(strict["site_id"]).mean(),
            })

        comparisons.append(compare_tolerances(
            by_tol[5.0], by_tol[10.0], horizon, source
        ))

    sensitivity = pd.DataFrame(sensitivity_rows)
    print("\nCLOUD-TOLERANCE SENSITIVITY")
    print(sensitivity.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Example chosen by date, without looking at how well ClearSky performed.
    example_night, pool = nights[len(nights) // 2]
    winner = default_by_horizon["1-day"].loc[example_night]
    print_card(example_night, pool, winner, HORIZONS["1-day"], names)

    outputs = {
        "step7_validation_summary.csv": pd.DataFrame(summaries),
        "step7_validation_sensitivity.csv": sensitivity,
        "step7_validation_picks.csv": pd.concat(saved_picks, ignore_index=True),
        "step7_validation_5pp_vs_10pp.csv": pd.concat(comparisons, ignore_index=True),
    }
    for filename, table in outputs.items():
        path = RESULTS_DIR / filename
        table.to_csv(path, index=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()