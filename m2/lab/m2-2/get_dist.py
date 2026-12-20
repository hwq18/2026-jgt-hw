"""补取 E4 的 12 行排口—最近敏感受体距离表。"""
import os
os.environ["PROJ_LIB"] = r"C:\Users\l\.workbuddy\binaries\python\versions\3.14.3\Lib\site-packages\rasterio\proj_data"
from pathlib import Path
import geopandas as gpd, pandas as pd
from shapely.geometry import Point
HERE = Path(__file__).resolve().parent
V = HERE / "vector"
outf = gpd.read_file(V / "outfalls.shp")
sens = pd.read_csv(V / "sensitive.csv", encoding="utf-8-sig")
sens_g = gpd.GeoDataFrame(sens, geometry=[Point(x, y) for x, y in zip(sens.lon, sens.lat)], crs="EPSG:4326").to_crs(4548)
for _, o in outf.iterrows():
    d = sens_g.distance(o.geometry)
    print(o["oid"], round(d.min(), 1), sens_g.loc[d.idxmin(), "name"])
