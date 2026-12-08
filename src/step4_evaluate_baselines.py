import pandas as pd
import numpy as np

# ==============================================================================
# 1. LOAD DATASET & DEFINE VALIDATION SPLIT (FINAL TEST YEAR REMAINS FROZEN)
# ==============================================================================
df = pd.read_parquet("data/master_training_data.parquet")
sites_df = pd.read_csv("data/sites.csv")
assert sites_df["site_id"].is_unique, "Duplicate site_id values in data/sites.csv!"
n_expected_sites = len(sites_df)

df["observing_month"] = df["observing_night"].str.slice(5, 7).astype(int)

def get_season(month):
    if month in [12, 1, 2]:
        return "Winter (DJF)"
    elif month in [3, 4, 5]:
        return "Spring (MAM)"
    elif month in [6, 7, 8]:
        return "Summer (JJA)"
    return "Fall (SON)"

df["season"] = df["observing_month"].map(get_season)

# EXPERIMENTAL PROTOCOL:
# Fit baselines on pre-April 2025 data, evaluate on April-September 2025 (Validation).
# October 2025 - September 2026 remains frozen as the untouched Final Test Year.
VAL_START_NIGHT = "2025-04-01"
VAL_END_NIGHT = "2025-09-30"

train_df = df[df["observing_night"] < VAL_START_NIGHT].copy()
eval_df = df[(df["observing_night"] >= VAL_START_NIGHT) & (df["observing_night"] <= VAL_END_NIGHT)].copy()

print("=" * 92)
print("DAY 2 PROTOCOL: EVALUATION ON VALIDATION WINDOW (FINAL TEST SET FROZEN)")
print("=" * 92)
print(f"Fit Partition (Train):   {train_df['observing_night'].min()} -> {train_df['observing_night'].max()} ({len(train_df)} hours)")
print(f"Eval Partition (Val):     {eval_df['observing_night'].min()} -> {eval_df['observing_night'].max()} ({len(eval_df)} hours)")
print(f"Frozen Final Test Year:   2025-10-01 -> 2026-09-30 (Held out for Day 3 final scoring)\n")

# Shared cloud eligibility mask
req_cols = [
    "era5_cloud_cover",
    "gfs_cloud_cover_previous_day1", "ecmwf_cloud_cover_previous_day1", "icon_cloud_cover_previous_day1",
    "gfs_cloud_cover_previous_day3", "ecmwf_cloud_cover_previous_day3", "icon_cloud_cover_previous_day3",
]
train_clean = train_df.dropna(subset=req_cols).copy()
eval_clean = eval_df.dropna(subset=req_cols).copy()

assert not train_clean.empty, "Eligible training dataset is empty!"
assert not eval_clean.empty, "Eligible validation dataset is empty!"

excl_hours = len(eval_df) - len(eval_clean)
excl_pct = (excl_hours / len(eval_df)) * 100
print(f"Eligible Validation Hours: {len(eval_clean)} / {len(eval_df)} (Excluded: {excl_hours} hours, {excl_pct:.2f}%)")

# ==============================================================================
# 2. LEARN BASELINES ON PRE-VAL TRAINING DATA ONLY
# ==============================================================================
train_global_median = train_clean["era5_cloud_cover"].median()
site_medians = train_clean.groupby("site_id")["era5_cloud_cover"].median()
site_month_medians = train_clean.groupby(["site_id", "observing_month"])["era5_cloud_cover"].median()

eval_clean["clim_site_month_median"] = (
    eval_clean.set_index(["site_id", "observing_month"]).index.map(site_month_medians).values
)
eval_clean["clim_site_month_median"] = (
    eval_clean["clim_site_month_median"]
    .fillna(eval_clean["site_id"].map(site_medians))
    .fillna(train_global_median)
)

models = ["gfs", "ecmwf", "icon"]
for m in models:
    for lead in ["day1", "day3"]:
        col = f"{m}_cloud_cover_previous_{lead}"
        residuals = train_clean[col] - train_clean["era5_cloud_cover"]
        mean_offset = residuals.mean()
        median_offset = residuals.median()

        eval_clean[f"{m}_mean_debiased_{lead}"] = (eval_clean[col] - mean_offset).clip(0, 100)
        eval_clean[f"{m}_median_debiased_{lead}"] = (eval_clean[col] - median_offset).clip(0, 100)

# ==============================================================================
# 3. HOURLY CLOUD COVER BENCHMARK LADDER (ON VALIDATION SET)
# ==============================================================================
y_val = eval_clean["era5_cloud_cover"]

ladder = [
    ("Baseline 0a: Global Train Median", np.full(len(y_val), train_global_median), np.full(len(y_val), train_global_median)),
    ("Baseline 0b: Site x Month Climatology Median", eval_clean["clim_site_month_median"], eval_clean["clim_site_month_median"]),
    ("Raw GFS Global", eval_clean["gfs_cloud_cover_previous_day1"], eval_clean["gfs_cloud_cover_previous_day3"]),
    ("Raw ICON Global", eval_clean["icon_cloud_cover_previous_day1"], eval_clean["icon_cloud_cover_previous_day3"]),
    ("Raw ECMWF IFS", eval_clean["ecmwf_cloud_cover_previous_day1"], eval_clean["ecmwf_cloud_cover_previous_day3"]),
    ("Mean-Debiased GFS", eval_clean["gfs_mean_debiased_day1"], eval_clean["gfs_mean_debiased_day3"]),
    ("Mean-Debiased ICON", eval_clean["icon_mean_debiased_day1"], eval_clean["icon_mean_debiased_day3"]),
    ("Mean-Debiased ECMWF", eval_clean["ecmwf_mean_debiased_day1"], eval_clean["ecmwf_mean_debiased_day3"]),
    ("Median-Debiased GFS", eval_clean["gfs_median_debiased_day1"], eval_clean["gfs_median_debiased_day3"]),
    ("Median-Debiased ICON", eval_clean["icon_median_debiased_day1"], eval_clean["icon_median_debiased_day3"]),
    ("Median-Debiased ECMWF", eval_clean["ecmwf_median_debiased_day1"], eval_clean["ecmwf_median_debiased_day3"]),
    ("Equal-Weight Ensemble MEAN", eval_clean["ensemble_mean_day1"], eval_clean["ensemble_mean_day3"]),
    ("Equal-Weight Ensemble MEDIAN", eval_clean["ensemble_median_day1"], eval_clean["ensemble_median_day3"]),
]

print("\n" + "=" * 92)
print("1. HOURLY CLOUD COVER BENCHMARK LADDER (VALIDATION SET: MAE IN pp vs. ERA5)")
print("=" * 92)
print(f"{'Method':<44} | {'1-Day MAE (pp)':<16} | {'3-Day MAE (pp)':<16}")
print("-" * 92)
for label, p1, p3 in ladder:
    mae1 = np.mean(np.abs(p1 - y_val))
    mae3 = np.mean(np.abs(p3 - y_val))
    print(f"{label:<44} | {mae1:10.2f} pp    | {mae3:10.2f} pp")

# ==============================================================================
# 4. PER-SITE 1-DAY MAE BREAKDOWN (VALIDATION SET)
# ==============================================================================
print("\n" + "=" * 92)
print("2. PER-SITE 1-DAY MAE BREAKDOWN (VALIDATION SET)")
print("=" * 92)
print(f"{'Site ID':<15} | {'Region':<14} | {'n_hrs':<6} | {'GFS 1d':<9} | {'ICON 1d':<9} | {'ECMWF 1d':<9} | {'Ens Mean':<9} | {'Ens Med':<9}")
print("-" * 92)
for site_id, grp in eval_clean.groupby("site_id"):
    reg = grp["region"].iloc[0]
    ys = grp["era5_cloud_cover"]
    g = (grp["gfs_cloud_cover_previous_day1"] - ys).abs().mean()
    i = (grp["icon_cloud_cover_previous_day1"] - ys).abs().mean()
    e = (grp["ecmwf_cloud_cover_previous_day1"] - ys).abs().mean()
    em = (grp["ensemble_mean_day1"] - ys).abs().mean()
    emd = (grp["ensemble_median_day1"] - ys).abs().mean()
    print(f"{site_id:<15} | {reg:<14} | {len(grp):<6d} | {g:6.2f} pp | {i:6.2f} pp | {e:6.2f} pp | {em:6.2f} pp | {emd:6.2f} pp")

# ==============================================================================
# 5. RETROSPECTIVE NIGHTLY PARK-SELECTION PERFORMANCE (VALIDATION SET)
# ==============================================================================
train_clearest_overall = train_clean.groupby("site_id")["era5_cloud_cover"].mean().idxmin()
train_month_site_means = train_clean.groupby(["observing_month", "site_id"])["era5_cloud_cover"].mean().unstack()
train_clearest_by_month = train_month_site_means.idxmin(axis=1).to_dict()

# DST-safe expected hours calculation
expected_night_counts = (
    eval_df.groupby(["observing_night", "site_id"]).size().rename("expected_hours").reset_index()
)

nightly_df = eval_clean.groupby(["observing_night", "site_id"], as_index=False).agg(
    n_hours=("era5_cloud_cover", "count"),
    observing_month=("observing_month", "first"),
    era5_cloud_cover=("era5_cloud_cover", "mean"),
    gfs_1d=("gfs_cloud_cover_previous_day1", "mean"),
    icon_1d=("icon_cloud_cover_previous_day1", "mean"),
    ecmwf_1d=("ecmwf_cloud_cover_previous_day1", "mean"),
    ens_mean_1d=("ensemble_mean_day1", "mean"),
    ens_med_1d=("ensemble_median_day1", "mean"),
    gfs_3d=("gfs_cloud_cover_previous_day3", "mean"),
    icon_3d=("icon_cloud_cover_previous_day3", "mean"),
    ecmwf_3d=("ecmwf_cloud_cover_previous_day3", "mean"),
    ens_mean_3d=("ensemble_mean_day3", "mean"),
    ens_med_3d=("ensemble_median_day3", "mean"),
)

nightly_df = pd.merge(nightly_df, expected_night_counts, on=["observing_night", "site_id"], how="inner")
complete_site_nights = nightly_df[nightly_df["n_hours"] == nightly_df["expected_hours"]].copy()

night_site_counts = complete_site_nights.groupby("observing_night")["site_id"].count()
eligible_nights = night_site_counts[night_site_counts == n_expected_sites].index
total_eval_nights = eval_df["observing_night"].nunique()

eval_nights_df = complete_site_nights[complete_site_nights["observing_night"].isin(eligible_nights)].copy()
assert not eval_nights_df.empty, "No eligible complete observing nights found on validation set!"

best_per_night = eval_nights_df.groupby("observing_night")["era5_cloud_cover"].min().rename("min_era5_cloud")
eval_nights_df = pd.merge(eval_nights_df, best_per_night, on="observing_night")

print("\n" + "=" * 92)
print("3. RETROSPECTIVE NIGHTLY PARK-SELECTION (VALIDATION SET: 183 NIGHTS)")
print("=" * 92)
print(f"Eligible Complete Nights: {len(eligible_nights)} / {total_eval_nights} (Excluded: {total_eval_nights - len(eligible_nights)})")
print(f"Training Climatology Champion: {train_clearest_overall}\n")

rec_strategies = [
    (f"Static Climatology (Always {train_clearest_overall})", "static_clim"),
    ("Monthly Climatology Champion", "monthly_clim"),
    ("1-Day: Raw GFS Pick", "gfs_1d"),
    ("1-Day: Raw ICON Pick", "icon_1d"),
    ("1-Day: Raw ECMWF Pick", "ecmwf_1d"),
    ("1-Day: Ensemble Mean Pick", "ens_mean_1d"),
    ("1-Day: Ensemble Median Pick", "ens_med_1d"),
    ("3-Day: Raw GFS Pick", "gfs_3d"),
    ("3-Day: Raw ICON Pick", "icon_3d"),
    ("3-Day: Raw ECMWF Pick", "ecmwf_3d"),
    ("3-Day: Ensemble Mean Pick", "ens_mean_3d"),
    ("3-Day: Ensemble Median Pick", "ens_med_3d"),
]

print(f"{'Selection Strategy':<38} | {'Mean Cloud at Pick':<20} | {'Mean Regret':<14} | {'Within-5-pp Rate'}")
print("-" * 92)

for label, mode in rec_strategies:
    if mode == "static_clim":
        picks = eval_nights_df[eval_nights_df["site_id"] == train_clearest_overall]
    elif mode == "monthly_clim":
        target_sites = eval_nights_df["observing_month"].map(train_clearest_by_month).fillna(train_clearest_overall)
        picks = eval_nights_df[eval_nights_df["site_id"] == target_sites]
    else:
        idx = eval_nights_df.groupby("observing_night")[mode].idxmin()
        picks = eval_nights_df.loc[idx]

    regret = picks["era5_cloud_cover"] - picks["min_era5_cloud"]
    mean_cloud = picks["era5_cloud_cover"].mean()
    mean_regret = regret.mean()
    within_5pp = np.mean(regret <= 5.0) * 100
    print(f"{label:<38} | {mean_cloud:15.2f}%    | {mean_regret:8.2f} pp    | {within_5pp:12.1f}%")

print("=" * 92)
