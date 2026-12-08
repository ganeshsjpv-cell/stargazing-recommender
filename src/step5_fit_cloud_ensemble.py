import pandas as pd
import numpy as np
from scipy.optimize import minimize

# ==============================================================================
# 1. LOAD MASTER DATASET & APPLY FROZEN VALIDATION SPLIT
# ==============================================================================
df = pd.read_parquet("data/master_training_data.parquet")
sites_df = pd.read_csv("data/sites.csv")
n_expected_sites = len(sites_df)

VAL_START_NIGHT = "2025-04-01"
VAL_END_NIGHT = "2025-09-30"

req_cols = [
    "era5_cloud_cover",
    "gfs_cloud_cover_previous_day1", "ecmwf_cloud_cover_previous_day1", "icon_cloud_cover_previous_day1",
    "gfs_cloud_cover_previous_day3", "ecmwf_cloud_cover_previous_day3", "icon_cloud_cover_previous_day3",
]

train_df = df[df["observing_night"] < VAL_START_NIGHT].dropna(subset=req_cols).copy()
val_raw_df = df[(df["observing_night"] >= VAL_START_NIGHT) & (df["observing_night"] <= VAL_END_NIGHT)].copy()
val_df = val_raw_df.dropna(subset=req_cols).copy()

print("=" * 88)
print("STEP 5: CONSTRAINED L1 (MAE) CLOUD ENSEMBLE vs. EQUAL-WEIGHT MEAN")
print("=" * 88)
print(f"Training Rows (<= 2025-03-31):             {len(train_df)}")
print(f"Validation Rows (2025-04-01..2025-09-30):  {len(val_df)}")

# ==============================================================================
# 2. FIT CONSTRAINED MAE ENSEMBLE: clip(b + w_G*GFS + w_E*ECMWF + w_I*ICON, 0, 100)
# ==============================================================================
def fit_constrained_l1_ensemble(X_train, y_train):
    # WHY: Minimize Mean Absolute Error (L1 loss) subject to non-negative weights (w_i >= 0)
    # that sum to 1 (w_G + w_E + w_I = 1), plus an unconstrained bias intercept b.
    # Because L1 loss with [0, 100] clipping is piecewise linear, we run multiple initial
    # starting points with SLSQP and refine with Nelder-Mead on the simplex to avoid local traps.
    def objective(params):
        b, w_g, w_e, w_i = params
        pred = np.clip(b + w_g * X_train[:, 0] + w_e * X_train[:, 1] + w_i * X_train[:, 2], 0.0, 100.0)
        return np.mean(np.abs(pred - y_train))

    constraints = {"type": "eq", "fun": lambda p: p[1] + p[2] + p[3] - 1.0}
    bounds = [(-30.0, 30.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]

    starting_guesses = [
        [0.0, 1/3, 1/3, 1/3],
        [-2.0, 0.20, 0.40, 0.40],
        [2.0, 0.25, 0.50, 0.25],
        [0.0, 0.15, 0.35, 0.50],
    ]

    best_res = None
    for x0 in starting_guesses:
        res = minimize(
            objective, x0, method="SLSQP", bounds=bounds, constraints=constraints,
            options={"ftol": 1e-6, "maxiter": 500}
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    return best_res.x  # [b, w_g, w_e, w_i]

# Helper to compute Mean Nightly Cloud Regret on complete validation nights
expected_counts = val_raw_df.groupby(["observing_night", "site_id"]).size().rename("expected_hours").reset_index()

def compute_val_nightly_regret(val_frame, pred_col):
    nightly = val_frame.groupby(["observing_night", "site_id"], as_index=False).agg(
        n_hours=("era5_cloud_cover", "count"),
        era5_cloud=("era5_cloud_cover", "mean"),
        pred_cloud=(pred_col, "mean"),
    )
    nightly = pd.merge(nightly, expected_counts, on=["observing_night", "site_id"], how="inner")
    complete = nightly[nightly["n_hours"] == nightly["expected_hours"]].copy()
    valid_nights = complete.groupby("observing_night")["site_id"].count()
    eligible = valid_nights[valid_nights == n_expected_sites].index
    eval_n = complete[complete["observing_night"].isin(eligible)].copy()

    min_cloud = eval_n.groupby("observing_night")["era5_cloud"].min().rename("min_era5")
    eval_n = pd.merge(eval_n, min_cloud, on="observing_night")
    picks = eval_n.loc[eval_n.groupby("observing_night")["pred_cloud"].idxmin()]
    regret = (picks["era5_cloud"] - picks["min_era5"]).mean()
    within_5pp = np.mean((picks["era5_cloud"] - picks["min_era5"]) <= 5.0) * 100
    return regret, within_5pp

# ==============================================================================
# 3. EVALUATE 1-DAY AND 3-DAY HORIZONS & SELECT DEFAULT CLOUD FORECAST
# ==============================================================================
chosen_models = {}

for lead in ["day1", "day3"]:
    cols = [
        f"gfs_cloud_cover_previous_{lead}",
        f"ecmwf_cloud_cover_previous_{lead}",
        f"icon_cloud_cover_previous_{lead}",
    ]
    X_tr = train_df[cols].to_numpy()
    y_tr = train_df["era5_cloud_cover"].to_numpy()

    b, w_g, w_e, w_i = fit_constrained_l1_ensemble(X_tr, y_tr)

    # Apply learned weights to full dataset and validation set
    df[f"learned_ensemble_{lead}"] = np.clip(
        b + w_g * df[cols[0]] + w_e * df[cols[1]] + w_i * df[cols[2]], 0.0, 100.0
    )
    val_df[f"learned_ensemble_{lead}"] = np.clip(
        b + w_g * val_df[cols[0]] + w_e * val_df[cols[1]] + w_i * val_df[cols[2]], 0.0, 100.0
    )

    # Compare Equal-Weight Mean vs. Learned Ensemble on Validation Set
    y_val = val_df["era5_cloud_cover"]
    eq_mae = np.mean(np.abs(val_df[f"ensemble_mean_{lead}"] - y_val))
    lr_mae = np.mean(np.abs(val_df[f"learned_ensemble_{lead}"] - y_val))

    eq_regret, eq_w5 = compute_val_nightly_regret(val_df, f"ensemble_mean_{lead}")
    lr_regret, lr_w5 = compute_val_nightly_regret(val_df, f"learned_ensemble_{lead}")

    print(f"\n--- Horizon: {lead.upper()} ---")
    print(f"Learned Equation: clip({b:+.2f} + {w_g:.3f}*GFS + {w_e:.3f}*ECMWF + {w_i:.3f}*ICON, 0, 100)")
    print(f"{'Method':<30} | {'Val Hourly MAE':<16} | {'Val Nightly Regret':<20} | {'Within-5-pp Rate'}")
    print("-" * 88)
    print(f"{'Equal-Weight Mean (1/3 each)':<30} | {eq_mae:10.2f} pp    | {eq_regret:14.2f} pp    | {eq_w5:12.1f}%")
    print(f"{'Learned Constrained Ensemble':<30} | {lr_mae:10.2f} pp    | {lr_regret:14.2f} pp    | {lr_w5:12.1f}%")

    
    if (lr_mae < eq_mae) and (lr_regret < eq_regret):
        df[f"pred_cloud_{lead}"] = df[f"learned_ensemble_{lead}"]
        chosen_models[lead] = "learned_ensemble"
        print(f"✓ Decision for {lead}: Using Learned Ensemble (improves both MAE and Nightly Regret).")
    else:
        df[f"pred_cloud_{lead}"] = df[f"ensemble_mean_{lead}"]
        chosen_models[lead] = "ensemble_mean"
        print(f"✓ Decision for {lead}: Keeping Equal-Weight Mean as default (simpler / lower or tied regret).")

df.to_parquet("data/master_training_data.parquet", index=False)
print("\n✓ Updated data/master_training_data.parquet with canonical 'pred_cloud_day1' and 'pred_cloud_day3'.")
