import pandas as pd
import numpy as np


sites_df = pd.read_csv("data/sites.csv")


sites_df = sites_df.rename(columns={
    "artificial_brightness_mcd": "artificial_mcd_2015",
    "total_brightness_mcd": "total_mcd_2015"
})

# Convert Lorenz LP index to mcd/m^2 using the 0.174 mcd/m^2 natural sky baseline
sites_df["artificial_mcd_2025"] = (sites_df["lp_index_2025"] * 0.174).round(4)


sites_df["total_mcd_2025"] = (sites_df["artificial_mcd_2025"] + 0.174).round(4)


sites_df["brightness_change_10yr_pct"] = (
    ((sites_df["total_mcd_2025"] - sites_df["total_mcd_2015"]) / sites_df["total_mcd_2015"]) * 100
).round(1)

sites_df.to_csv("data/sites.csv", index=False)

print("Updated data/sites.csv with 2015 vs 2025 comparison:")
cols_to_display = ["site_id", "total_mcd_2015", "total_mcd_2025", "brightness_change_10yr_pct", "sqm_2025"]
print(sites_df[cols_to_display].to_string(index=False))