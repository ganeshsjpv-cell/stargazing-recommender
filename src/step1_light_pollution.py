import pandas as pd
import rasterio


sites_df = pd.read_csv("data/sites.csv")



# Sample simulated artificial zenith brightness (mcd/m^2) at each park's (lon, lat)
with rasterio.open("data/World_Atlas_2015.tif") as src:
    
    coord_pairs = list(zip(sites_df["lon"], sites_df["lat"]))
    
    
    artificial_mcd = [pixel[0] for pixel in src.sample(coord_pairs)]


sites_df["artificial_brightness_mcd"] = artificial_mcd


sites_df["total_brightness_mcd"] = sites_df["artificial_brightness_mcd"] + 0.174


sites_df.to_csv("data/sites.csv", index=False)
print("Successfully extracted satellite brightness:")
print(sites_df[["site_id", "name", "artificial_brightness_mcd", "total_brightness_mcd"]])