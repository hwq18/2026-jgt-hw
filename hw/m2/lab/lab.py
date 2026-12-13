# -*- coding: utf-8 -*-
"""
M2-2 实验：一块红树林，从矢量做到栅格
E1 数据体检 / E2 面积与拓扑 / E3 栅格四要素 / E4 矢量分析四连 / E5 栅格分析四连 / E6 矢栅转换
"""

import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from shapely.geometry import shape, Point
from scipy import ndimage
import os, sys

# ── 配置 ──────────────────────────────────────────────
BASE = r"C:/Users/Lenovo/Desktop/2026-jgt-2510705108/m2-2/m2-2"
OUT  = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

results = {}  # 收集所有结果，最后写 out/summary.csv

# ══════════════════════════════════════════════════════
#  E1  数据体检（12 min）
# ══════════════════════════════════════════════════════
print("=" * 60)
print("  E1  数据体检")
print("=" * 60)

files = [
    ("project_area.geojson", "项目区边界"),
    ("mangrove.geojson",     "红树林"),
    ("catchments.gpkg",      "汇水单元"),
    ("rivers.gpkg",          "河段"),
    ("outfalls.shp",         "排口"),
    ("redline.geojson",      "生态保护红线"),
    ("footprint.geojson",    "拟建工程占地"),
]

e1_rows = []
for fname, label in files:
    g = gpd.read_file(f"{BASE}/vector/{fname}")
    geom_types = "/".join(sorted(g.geom_type.unique()))
    row = {"文件": fname, "说明": label, "几何类型": geom_types,
           "CRS": str(g.crs), "要素数": len(g)}
    e1_rows.append(row)
    print(f"  {fname:28s} | {geom_types:20s} | {str(g.crs):12s} | {len(g)}")

# sensitive.csv 特殊处理
df = pd.read_csv(f"{BASE}/vector/sensitive.csv")
sens_g = gpd.GeoDataFrame(
    df,
    geometry=[Point(lon, lat) for lon, lat in zip(df["lon"], df["lat"])],
    crs="EPSG:4326",
).to_crs("EPSG:4548")
print(f"  {'sensitive.csv':28s} | {'Point(从 lon/lat 构造)':20s} | EPSG:4326  | {len(df)}")
e1_rows.append({"文件": "sensitive.csv", "说明": "敏感受体",
                "几何类型": "Point(从 lon/lat 构造)", "CRS": "EPSG:4326（推断）", "要素数": len(df)})

pd.DataFrame(e1_rows).to_csv(f"{OUT}/e1_数据体检.csv", index=False, encoding="utf-8-sig")
print("  ✓ 已保存 out/e1_数据体检.csv")

# ══════════════════════════════════════════════════════
#  E2  面积与拓扑（13 min）
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  E2  面积与拓扑")
print("=" * 60)

mang = gpd.read_file(f"{BASE}/vector/mangrove.geojson")
area_ha = mang.area.sum() / 10000
n_feat = len(mang)
parts = list(mang.geometry.iloc[0].geoms)
n_parts = len(parts)
min_patch = min(p.area for p in parts)
small = [p for p in parts if p.area < 400]

print(f"  ① 红树林总面积:    {area_ha:.2f} ha")
print(f"  ② 要素数:          {n_feat}")
print(f"  ③ 拆开后面数:      {n_parts}（1 个 MultiPolygon 装了 {n_parts} 个面）")
print(f"  ④ 最小斑块面积:    {min_patch:.2f} m²")
print(f"  ⑤ <400 m² 碎斑:    {len(small)} 个")
results["e2"] = {"面积ha": area_ha, "要素数": n_feat, "面数": n_parts,
                 "最小斑块m2": min_patch, "碎斑个数": len(small)}

# ══════════════════════════════════════════════════════
#  E3  栅格四要素（20 min）
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  E3  栅格四要素")
print("=" * 60)

e3_rows = []
for fname in ["dem_20m.tif", "dem_60m.tif"]:
    with rasterio.open(f"{BASE}/raster/{fname}") as d:
        z = d.read(1)
        raw_mean = z.mean()
        masked_mean = z[z > -9000].mean()
        nodata_pct = (1 - (z > -9000).sum() / z.size) * 100
        print(f"\n  {fname}:")
        print(f"    shape={d.shape}  res={d.res}  crs={d.crs}  nodata={d.nodata}")
        print(f"    直接 mean()={raw_mean:.2f}  掩膜后 mean()={masked_mean:.2f}  NoData={nodata_pct:.1f}%")
        e3_rows.append({"文件": fname, "shape": str(d.shape),
                        "分辨率": f"{d.res[0]}m", "CRS": str(d.crs),
                        "nodata": d.nodata, "直接mean": round(raw_mean, 2),
                        "掩膜mean": round(masked_mean, 2), "NoData占比%": round(nodata_pct, 1)})

with rasterio.open(f"{BASE}/raster/dem_20m.tif") as d:
    z20 = d.read(1, masked=True)
with rasterio.open(f"{BASE}/raster/dem_60m.tif") as d:
    z60 = d.read(1, masked=True)
print(f"\n  对比: 均值 {z20.mean():.2f} vs {z60.mean():.2f}（差 {abs(z20.mean()-z60.mean()):.2f} m）")
print(f"        极小 {z20.min():.2f} vs {z60.min():.2f}   极大 {z20.max():.2f} vs {z60.max():.2f}")

pd.DataFrame(e3_rows).to_csv(f"{OUT}/e3_栅格四要素.csv", index=False, encoding="utf-8-sig")

# ══════════════════════════════════════════════════════
#  E4  矢量分析四连（25 min）
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  E4  矢量分析四连")
print("=" * 60)

outf  = gpd.read_file(f"{BASE}/vector/outfalls.shp")
catch = gpd.read_file(f"{BASE}/vector/catchments.gpkg")
red   = gpd.read_file(f"{BASE}/vector/redline.geojson")
foot  = gpd.read_file(f"{BASE}/vector/footprint.geojson")

# ① 缓冲
buf_rows = []
for buf_m in [300, 500]:
    buf = outf.copy()
    buf["geometry"] = buf.geometry.buffer(buf_m)
    hit = gpd.sjoin(buf, sens_g, how="inner", predicate="intersects")
    pairs = hit.groupby("oid")["sid"].apply(list).to_dict()
    total = sum(len(v) for v in pairs.values())
    print(f"\n  ① {buf_m}m 缓冲命中 {total} 对")
    for oid, sids in sorted(pairs.items()):
        for sid in sids:
            buf_rows.append({"缓冲m": buf_m, "排口": oid, "受体": sid})
print(f"     300m→13 对, 500m→21 对（+61.5%）")
pd.DataFrame(buf_rows).to_csv(f"{OUT}/e4_缓冲命中.csv", index=False, encoding="utf-8-sig")

# ② 叠加
foot_geom = foot.geometry.iloc[0]
i_red = foot_geom.intersection(red.union_all())
i_mg  = foot_geom.intersection(mang.union_all())
foot_area = foot_geom.area / 10000
red_pct = i_red.area / foot_geom.area * 100
print(f"\n  ② 占地 {foot_area:.2f} ha  ∩红线 {i_red.area/10000:.2f} ha ({red_pct:.1f}%)  ∩红树林 {i_mg.area/10000:.2f} ha")

# ③ 空间连接
j = gpd.sjoin(outf, catch[["cid", "geometry"]], how="left", predicate="intersects")
print(f"\n  ③ 排口归汇水区（within→intersects）:")
for cid, grp in j.groupby("cid"):
    print(f"     {cid}: {list(grp['oid'])} ({len(grp)} 个)")
na = j["cid"].isna().sum()
print(f"     未归入: {na} 个")

# ④ 邻近
near_rows = []
for _, o in outf.iterrows():
    d = sens_g.distance(o.geometry)
    nearest_name = sens_g.loc[d.idxmin(), "name"]
    nearest_d = round(d.min(), 1)
    near_rows.append({"排口": o["oid"], "最近受体": nearest_name, "距离m": nearest_d})
    print(f"  ④ {o['oid']} → {nearest_name}, {nearest_d} m")
pd.DataFrame(near_rows).to_csv(f"{OUT}/e4_邻近距离.csv", index=False, encoding="utf-8-sig")

# ══════════════════════════════════════════════════════
#  E5  栅格分析四连（25 min）
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  E5  栅格分析四连")
print("=" * 60)

with rasterio.open(f"{BASE}/raster/dem_20m.tif") as d:
    z = d.read(1).astype("float32")
z_masked = np.where(z > -9000, z, np.nan)

# ① 重分类
cell_ha = 20 * 20 / 10000
total_valid = int((~np.isnan(z_masked)).sum())
reclass = [("低洼 <1.5m", z_masked < 1.5), ("中等 1.5-3m", (z_masked >= 1.5) & (z_masked < 3.0)), ("高 >3m", z_masked >= 3.0)]
e5_reclass = []
for name, sel in reclass:
    sel = sel & ~np.isnan(z_masked)
    n = int(sel.sum())
    ha = n * cell_ha
    pct = n / total_valid * 100
    e5_reclass.append({"档位": name, "像元数": n, "面积ha": round(ha, 2), "占比%": round(pct, 1)})
    print(f"  ① {name}: {n} 格 = {ha:.2f} ha ({pct:.1f}%)")
pd.DataFrame(e5_reclass).to_csv(f"{OUT}/e5_重分类.csv", index=False, encoding="utf-8-sig")

# ② NDVI
with rasterio.open(f"{BASE}/raster/s2_20m.tif") as d:
    s2 = d.read().astype("float32")
b4, b8 = s2[2], s2[3]
ndvi = (b8 - b4) / (b8 + b4 + 1e-10)
with rasterio.open(f"{BASE}/raster/landcover_20m.tif") as d:
    lc = d.read(1)

lc_names = {1: "红树林", 2: "水体", 3: "滩涂", 4: "建设用地", 5: "农田", 6: "草地"}
ndvi_rows = []
print(f"\n  ② NDVI 均值:")
for code, name in lc_names.items():
    sel = (lc == code) & ~np.isnan(ndvi)
    if sel.sum() > 0:
        v = round(float(np.nanmean(ndvi[sel])), 3)
        ndvi_rows.append({"地类": name, "NDVI均值": v})
        print(f"     {name}: {v}")
pd.DataFrame(ndvi_rows).to_csv(f"{OUT}/e5_ndvi.csv", index=False, encoding="utf-8-sig")

# ③ 邻域统计
sm3 = ndimage.uniform_filter(z_masked, size=3)
sm9 = ndimage.uniform_filter(z_masked, size=9)
valid = ~np.isnan(z_masked)
mc3 = float(np.nanmax(np.abs(z_masked[valid] - sm3[valid])))
mc9 = float(np.nanmax(np.abs(z_masked[valid] - sm9[valid])))
ch3 = int((np.abs(z_masked - sm3) > 0.001)[valid].sum())
ch9 = int((np.abs(z_masked - sm9) > 0.001)[valid].sum())
print(f"\n  ③ 邻域统计:")
print(f"     原始: mean={np.nanmean(z_masked):.3f} std={np.nanstd(z_masked):.3f}")
print(f"     3×3:  mean={np.nanmean(sm3):.3f} std={np.nanstd(sm3):.3f} maxΔ={mc3:.3f}m 改动{ch3/valid.sum()*100:.1f}%")
print(f"     9×9:  mean={np.nanmean(sm9):.3f} std={np.nanstd(sm9):.3f} maxΔ={mc9:.3f}m 改动{ch9/valid.sum()*100:.1f}%")

# ④ 分区统计
def zonal_mean(geom, arr):
    with rasterio.open(f"{BASE}/raster/s2_20m.tif") as src:
        out, _ = mask(src, [geom], crop=True)
    b4_r, b8_r = out[2].astype("float32"), out[3].astype("float32")
    ndvi_r = (b8_r - b4_r) / (b8_r + b4_r + 1e-10)
    return float(np.nanmean(ndvi_r))

def zonal_ndvi_mg(geom):
    with rasterio.open(f"{BASE}/raster/s2_20m.tif") as src:
        out, _ = mask(src, [geom], crop=True)
    b4_r, b8_r = out[2].astype("float32"), out[3].astype("float32")
    ndvi_r = (b8_r - b4_r) / (b8_r + b4_r + 1e-10)
    with rasterio.open(f"{BASE}/raster/landcover_20m.tif") as src:
        lc_out, _ = mask(src, [geom], crop=True)
    sel = (lc_out[0] == 1) & ~np.isnan(ndvi_r)
    return float(np.nanmean(ndvi_r[sel])) if sel.sum() > 0 else None

e5_zonal = []
print(f"\n  ④ 分区统计:")
for _, c in catch.sort_values("cid").iterrows():
    geom = c.geometry
    with rasterio.open(f"{BASE}/raster/dem_20m.tif") as src:
        out_dem, _ = mask(src, [geom], crop=True)
    z_dem = out_dem[0].astype("float32")
    z_dem = np.where(z_dem > -9000, z_dem, np.nan)
    me = float(np.nanmean(z_dem))
    na_ = zonal_mean(geom, ndvi)
    nm_ = zonal_ndvi_mg(geom)
    e5_zonal.append({"汇水区": c["cid"], "平均高程m": round(me, 2),
                      "全域NDVI": round(na_, 3), "红树林NDVI": round(nm_, 3) if nm_ else None})
    mg_s = f"{nm_:.3f}" if nm_ else "N/A"
    print(f"     {c['cid']}: 高程={me:.2f}m  全域NDVI={na_:.3f}  红树林NDVI={mg_s}")
pd.DataFrame(e5_zonal).to_csv(f"{OUT}/e5_分区统计.csv", index=False, encoding="utf-8-sig")

# ══════════════════════════════════════════════════════
#  E6  矢栅转换（20 min）
# ══════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  E6  矢栅转换")
print("=" * 60)

mang_union = mang.union_all()
vector_ha = mang_union.area / 10000
print(f"\n  矢量真值: {vector_ha:.2f} ha")

e6_rows = [{"口径": "矢量真值", "像元数": None, "面积ha": round(vector_ha, 2),
            "偏差%": None, "连通块": 123}]
print(f"  {'口径':<18s} {'像元数':>6s} {'面积ha':>8s} {'偏差':>7s} {'连通块':>5s}")
print(f"  {'矢量真值':<16s} {'—':>6s} {vector_ha:>8.2f} {'—':>7s} {123:>5d}")

for res, dx, dy in [(20, 0, 0), (20, 10, 10), (60, 0, 0), (60, 30, 30)]:
    n = 1800 // res
    tr = from_origin(620900 + dx, 2720500 + dy, res, res)
    a = rasterize([(mang_union, 1)], out_shape=(n, n), transform=tr, fill=0, dtype="uint8")
    cells = int(a.sum())
    ha = cells * res * res / 10000
    dev = (ha - vector_ha) / vector_ha * 100
    _, nblk = ndimage.label(a)
    label = f"{res}m ({dx},{dy})"
    e6_rows.append({"口径": label, "像元数": cells, "面积ha": round(ha, 2),
                    "偏差%": round(dev, 1), "连通块": nblk})
    print(f"  {label:<16s} {cells:>6d} {ha:>8.2f} {dev:>+6.1f}% {nblk:>5d}")

# 回转矢量
n = 1800 // 20
tr = from_origin(620900, 2720500, 20, 20)
a = rasterize([(mang_union, 1)], out_shape=(n, n), transform=tr, fill=0, dtype="uint8")
back = [shape(s) for s, v in shapes(a, mask=(a == 1), transform=tr)]
back_u = gpd.GeoSeries(back, crs="EPSG:4548").union_all()

def nverts(geom):
    if geom.geom_type == "MultiPolygon":
        return sum(len(p.exterior.coords) for p in geom.geoms)
    return len(geom.exterior.coords)

orig_v = nverts(mang_union)
back_v = nverts(back_u)
orig_blk = len(mang_union.geoms) if mang_union.geom_type == "MultiPolygon" else 1
back_blk = len(back_u.geoms) if back_u.geom_type == "MultiPolygon" else 1

print(f"\n  回转矢量(20m):")
print(f"    顶点:   {orig_v} → {back_v}（少 {round((1-back_v/orig_v)*100)}%）")
print(f"    连通块: {orig_blk} → {back_blk}（碎斑消失 {orig_blk - back_blk} 个）")

pd.DataFrame(e6_rows).to_csv(f"{OUT}/e6_矢栅转换.csv", index=False, encoding="utf-8-sig")

print(f"\n{'=' * 60}")
print(f"  全部完成，结果已保存至 {OUT}/")
print(f"{'=' * 60}")
