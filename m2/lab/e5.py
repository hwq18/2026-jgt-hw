import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from scipy import ndimage

with rasterio.open("raster/dem_20m.tif") as src:
    dem = src.read(1, masked=True).astype("float64").filled(np.nan)
    grid = (src.shape, src.transform, src.crs)
    pixel_ha = src.res[0] * src.res[1] / 10000

valid = np.isfinite(dem)
bands = {
    "Low": valid & (dem < 1.5),
    "Medium": valid & (dem >= 1.5) & (dem < 3.0),
    "High": valid & (dem >= 3.0),
}
print("\nE5-1: class, pixels, area_ha, valid_pct")
for label, cells in bands.items():
    n = cells.sum()
    print(label, n, round(n * pixel_ha, 2), round(n / valid.sum() * 100, 2))

print("Valid area (ha):", round(valid.sum() * pixel_ha, 2))
with rasterio.open("raster/s2_20m.tif") as src:
    assert (src.shape, src.transform, src.crs) == grid
    b4, b8 = src.read([3, 4], masked=True).astype("float64").filled(np.nan)

with rasterio.open("raster/landcover_20m.tif") as src:
    assert (src.shape, src.transform, src.crs) == grid
    land = src.read(1, masked=True).astype("float64").filled(np.nan)

denom = b8 + b4
ndvi = np.full(dem.shape, np.nan)
np.divide(b8 - b4, denom, out=ndvi, where=np.isfinite(denom) & (denom != 0))

print("\nE5-2: class_code, mean_ndvi")
for code in np.unique(land[np.isfinite(land)]):
    print(int(code), round(np.nanmean(ndvi[land == code]), 4))
def smooth(size):
    heights = ndimage.uniform_filter(np.where(valid, dem, 0.0), size=size)
    weights = ndimage.uniform_filter(valid.astype(float), size=size)
    output = np.full(dem.shape, np.nan)
    return np.divide(heights, weights, out=output, where=valid & (weights > 0))

def max_neighbor_diff(arr):
    dx = np.abs(np.diff(arr, axis=1))
    dy = np.abs(np.diff(arr, axis=0))
    return max(np.nanmax(dx), np.nanmax(dy))

print("\nE5-3: grid, mean, std, max_neighbor_diff, max_change, changed_pct")
for label, arr in [("Original", dem), ("3x3", smooth(3)), ("9x9", smooth(9))]:
    change = np.abs(arr - dem)[valid]
    print(label, round(np.nanmean(arr), 4), round(np.nanstd(arr), 4),
          round(max_neighbor_diff(arr), 4), round(change.max(), 4),
          round((change > 1e-6).mean() * 100, 2))
catch = gpd.read_file("vector/catchments.gpkg")
mang = gpd.read_file("vector/mangrove.geojson")
assert catch.crs == mang.crs == grid[2]

def inside(shapes):
    return geometry_mask(shapes, out_shape=grid[0], transform=grid[1], invert=True)

def area_mean(arr, cells):
    values = arr[cells & np.isfinite(arr)]
    return round(values.mean(), 4) if values.size else np.nan

in_mangrove = inside(mang.geometry)
rows = []
for cid, geom in zip(catch["cid"], catch.geometry):
    zone = inside([geom])
    rows.append([cid, area_mean(dem, zone), area_mean(ndvi, zone),
                 area_mean(ndvi, zone & in_mangrove)])

print("\nE5-4:")
print(pd.DataFrame(rows, columns=[
    "cid", "mean_elevation_m", "all_ndvi", "mangrove_ndvi"
]).to_string(index=False))