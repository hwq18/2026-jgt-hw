"""M2-2 下午实验：一块红树林，从矢量做到栅格（E1—E6）。

运行：python lab.py
输出：E1—E6 全部结果打印到终端，并写入 out/results.txt
"""

import os
# PROJ_LIB 指向 rasterio 自带 proj_data，避免 PostgreSQL 旧 proj.db 报 LAYOUT.VERSION.MINOR
os.environ["PROJ_LIB"] = r"C:\Users\l\.workbuddy\binaries\python\versions\3.14.3\Lib\site-packages\rasterio\proj_data"

from pathlib import Path
import contextlib, io

import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import Point, shape

HERE = Path(__file__).resolve().parent
V = HERE / "vector"
R = HERE / "raster"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

buf = io.StringIO()

def say(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    buf.write(s + "\n")


# ── E1 数据体检 ──────────────────────────────────────────────
say("=" * 60, "\nE1 数据体检")
files = ["project_area.geojson", "mangrove.geojson", "catchments.gpkg", "rivers.gpkg",
         "outfalls.shp", "redline.geojson", "footprint.geojson"]
gdfs = {}
for f in files:
    g = gpd.read_file(V / f)
    gdfs[f] = g
    say(f, "|", ",".join(map(str, g.geom_type.unique())), "|", g.crs, "|", len(g))
sens = pd.read_csv(V / "sensitive.csv", encoding="utf-8-sig")
sens_g = gpd.GeoDataFrame(sens, geometry=[Point(x, y) for x, y in zip(sens.lon, sens.lat)], crs="EPSG:4326").to_crs(4548)
say("sensitive.csv | Point | EPSG:4326→4548 |", len(sens), "(无 CRS 字段，按经纬度判为 4326)")

# ── E2 面积与拓扑 ────────────────────────────────────────────
say("\n" + "=" * 60, "\nE2 面积与拓扑")
mang = gdfs["mangrove.geojson"]
parts = list(mang.geometry.iloc[0].geoms)
areas = sorted(p.area for p in parts)
say("总面积 ha:", round(mang.area.sum() / 1e4, 2), "要素数:", len(mang), "面数:", len(parts))
say("最小斑块 m2:", round(min(areas), 2), "小于 400 m2 的碎斑:", sum(a < 400 for a in areas))

# ── E3 栅格四要素 ────────────────────────────────────────────
say("\n" + "=" * 60, "\nE3 栅格四要素")
with rasterio.open(R / "dem_20m.tif") as d20, rasterio.open(R / "dem_60m.tif") as d60:
    say("dem_20m:", d20.shape, d20.res, d20.crs, "nodata", d20.nodata)
    say("dem_60m:", d60.shape, d60.res, d60.crs, "nodata", d60.nodata)
    z20, z60 = d20.read(1).astype(float), d60.read(1).astype(float)
say("20m 直接 mean:", round(z20.mean(), 2), "掩膜后 mean:", round(z20[z20 > -9000].mean(), 3))
say("60m 直接 mean:", round(z60.mean(), 2), "掩膜后 mean:", round(z60[z60 > -9000].mean(), 3))
say("NoData 占比 %:", round((z20 <= -9000).mean() * 100, 2))
zm20 = np.where(z20 > -9000, z20, np.nan)
zm60 = np.where(z60 > -9000, z60, np.nan)
say("20m 掩膜均值/极值:", round(np.nanmean(zm20), 3), np.nanmin(zm20), np.nanmax(zm20))
say("60m 掩膜均值/极值:", round(np.nanmean(zm60), 3), np.nanmin(zm60), np.nanmax(zm60))

# ── E4 矢量分析四连 ─────────────────────────────────────────
say("\n" + "=" * 60, "\nE4 矢量分析")
outf, catch = gdfs["outfalls.shp"], gdfs["catchments.gpkg"]
red, foot = gdfs["redline.geojson"], gdfs["footprint.geojson"]
for radius in (300, 500):
    b = outf.copy()
    b["geometry"] = b.geometry.buffer(radius)
    hit = gpd.sjoin(b, sens_g, how="inner", predicate="intersects")
    say(f"{radius}m 命中对数:", len(hit))
i_red = foot.geometry[0].intersection(red.union_all())
i_mg = foot.geometry[0].intersection(mang.union_all())
say("工程占地 ha:", round(foot.area.sum() / 1e4, 2),
    "∩红线 ha:", round(i_red.area / 1e4, 2), f"({i_red.area / foot.area.sum() * 100:.1f}%)",
    "∩红树林 ha:", round(i_mg.area / 1e4, 2))
j = gpd.sjoin(outf, catch[["cid", "geometry"]], how="left", predicate="intersects")
say("排口归汇水区（intersects）NaN 数:", int(j.cid.isna().sum()))
say("各区排口数:", j.cid.value_counts().sort_index().to_dict())
rows = []
for _, o in outf.iterrows():
    d = sens_g.distance(o.geometry)
    rows.append((o["oid"], round(d.min(), 1), sens_g.loc[d.idxmin(), "name"]))
say("最近受体距离（前3）:", rows[:3])

# ── E5 栅格分析四连 ─────────────────────────────────────────
say("\n" + "=" * 60, "\nE5 栅格分析")
for thr in (1.5, 3.0):
    pass
low = int((zm20 < 1.5).sum()); mid = int(((zm20 >= 1.5) & (zm20 < 3.0)).sum()); high = int((zm20 >= 3.0).sum())
for name, n in [("低<1.5", low), ("中1.5-3.0", mid), ("高>=3.0", high)]:
    say(name, "像元", n, "面积 ha", round(n * 400 / 1e4, 2), "占比 %", round(n / np.isfinite(zm20).sum() * 100, 1))
with rasterio.open(R / "s2_20m.tif") as ds, rasterio.open(R / "landcover_20m.tif") as dl:
    s2, lc = ds.read().astype("float32"), dl.read(1)
b2, b3, b4, b8 = s2
ndvi = (b8 - b4) / (b8 + b4)
ndvi = np.where(np.isfinite(ndvi), ndvi, np.nan)
say("NDVI 全域均值:", round(float(np.nanmean(ndvi)), 4))
for code, name in [(1, "红树林"), (2, "水体"), (3, "滩涂"), (4, "建设用地"), (5, "农田"), (6, "草地")]:
    say(f"  {name} NDVI 均值:", round(float(np.nanmean(ndvi[lc == code])), 4))
sm3 = ndimage.uniform_filter(zm20, size=3)
sm9 = ndimage.uniform_filter(zm20, size=9)
say("原始/3x3/9x9 均值:", round(np.nanmean(zm20), 3), round(np.nanmean(sm3), 3), round(np.nanmean(sm9), 3))
say("9x9 单格最大改动 m:", round(float(np.nanmax(np.abs(sm9 - zm20))), 3))
say("9x9 被改动格占比 %:", round(float(np.nanmean(np.abs(sm9 - zm20) > 0.01) * 100), 1))

# 分区统计
with rasterio.open(R / "dem_20m.tif") as d:
    for _, c in catch.iterrows():
        zv, _ = mask(d, [c.geometry], crop=True)
        zv = zv[0].astype(float)
        zv = np.where(zv > -9000, zv, np.nan)
        # NDVI 用同样范围（几何一致，直接取掩膜）
        nv, _ = mask(rasterio.open(R / "s2_20m.tif"), [c.geometry], crop=True)
        bb2, bb3, bb4, bb8 = nv.astype("float32")
        nd = (bb8 - bb4) / (bb8 + bb4)
        # 红树林内：用 mangrove 与该汇水区相交
        mg = mang.union_all().intersection(c.geometry)
        if not mg.is_empty:
            mv, _ = mask(rasterio.open(R / "s2_20m.tif"), [mg], crop=True)
            mb2, mb3, mb4, mb8 = mv.astype("float32")
            mnd = (mb8 - mb4) / (mb8 + mb4)
            mnd = float(np.nanmean(mnd))
        else:
            mnd = float("nan")
        say(f"  {c['cid']} {c['name']} 平均高程 {np.nanmean(zv):.2f} 全域NDVI {np.nanmean(nd):.3f} 红树林内NDVI {mnd:.3f}")

# ── E6 矢栅转换 ─────────────────────────────────────────────
say("\n" + "=" * 60, "\nE6 矢栅转换")
say("矢量真值 ha:", round(mang.area.sum() / 1e4, 2))
for res, dx, dy in [(20, 0, 0), (20, 10, 10), (60, 0, 0), (60, 30, 30)]:
    n = 1800 // res
    tr = from_origin(620900 + dx, 2720500 + dy, res, res)
    a = rasterize([(mang.union_all(), 1)], out_shape=(n, n), transform=tr, fill=0, dtype="uint8")
    cells = int(a.sum())
    _, nblk = ndimage.label(a)
    area = cells * res * res
    say(f"({res},{dx},{dy}) 像元 {cells} 面积 ha {area / 1e4:.2f} 偏差 {(area / mang.area.sum() - 1) * 100:+.1f}% 连通块 {nblk}")
# 再矢量化
n = 90
tr = from_origin(620900, 2720500, 20, 20)
a = rasterize([(mang.union_all(), 1)], out_shape=(n, n), transform=tr, fill=0, dtype="uint8")
back = [shape(s) for s, v in shapes(a, mask=(a == 1), transform=tr)]
say("再矢量化 要素数:", len(back), "顶点数:", sum(len(b.exterior.coords) for b in back),
    "栅格连通块:", ndimage.label(a)[1])

OUT.joinpath("results.txt").write_text(buf.getvalue(), encoding="utf-8")
say("\n已写出 out/results.txt")
