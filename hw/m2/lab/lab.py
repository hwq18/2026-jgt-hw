# -*- coding: utf-8 -*-
"""
M2-2 下午实验：一块红树林，从矢量做到栅格
完整分析脚本（E1-E6 合并版）

数据根目录：C:/Users/ftdth/Desktop/m2-2/m2-2
坐标系统一：EPSG:4548（CGCS2000 / 3 度带 117E，米制）

输出：所有结果打印到控制台，并保存 CSV 到 ./out/
"""
import os
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import ndimage
import rasterio
from rasterio.mask import mask as rmask
from rasterio.features import rasterize, shapes, geometry_mask
from rasterio.transform import from_origin
from shapely.geometry import shape

# ---------------------------------------------------------------------------
# 路径配置
# ---------------------------------------------------------------------------
DATA = Path(r"C:/Users/ftdth/Desktop/m2-2/m2-2")
VEC = DATA / "vector"
RAS = DATA / "raster"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

EPSG = "EPSG:4548"
HA = 10000.0  # 1 ha = 10000 m^2


def save_csv(name, rows, header):
    """把结果写成 UTF-8-SIG 的 CSV（Excel 直接打开不乱码）。"""
    p = OUT / name
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"    [ saved -> {p.name} ]")


def sec(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


# ===========================================================================
# E1  数据体检
# ===========================================================================
sec("E1 数据体检：8 个矢量文件")
vec_files = [
    "project_area.geojson", "mangrove.geojson", "catchments.gpkg",
    "rivers.gpkg", "outfalls.shp", "redline.geojson", "footprint.geojson",
]
e1_rows = []
for f in vec_files:
    g = gpd.read_file(VEC / f)
    gt = "/".join(sorted(set(g.geom_type)))
    crs = g.crs.to_string() if g.crs else "None"
    e1_rows.append([f, gt, crs, len(g)])
    print(f"  {f:24s} | {gt:12s} | {crs:12s} | {len(g)}")

# sensitive.csv：纯 CSV，经纬度 -> 造点几何，CRS 判为 4326
sens_df = pd.read_csv(VEC / "sensitive.csv")
sens_g = gpd.GeoDataFrame(
    sens_df.copy(),
    geometry=gpd.points_from_xy(sens_df["lon"], sens_df["lat"]),
    crs="EPSG:4326",
).to_crs(EPSG)
e1_rows.append([
    "sensitive.csv(造点后)",
    "/".join(sorted(set(sens_g.geom_type))),
    "EPSG:4326 -> 4548",
    len(sens_g),
])
print(f"  {'sensitive.csv(造点后)':24s} | Point        | "
      f"{'EPSG:4326 -> 4548':12s} | {len(sens_g)}")
save_csv("e1_数据体检.csv", e1_rows, ["文件", "几何类型", "CRS", "要素数"])

# ===========================================================================
# E2  面积与拓扑
# ===========================================================================
sec("E2 面积与拓扑：红树林")
mang = gpd.read_file(VEC / "mangrove.geojson")
area_total_m2 = mang.area.sum()
n_feat = len(mang)
parts = list(mang.geometry.iloc[0].geoms)
n_parts = len(parts)
min_part = min(p.area for p in parts)
small_parts = sum(1 for p in parts if p.area < 400)

print(f"  ① 红树林总面积        : {area_total_m2:.2f} m^2 = {area_total_m2/HA:.4f} ha")
print(f"  ② 要素数 len(mang)     : {n_feat}")
print(f"  ③ 拆分后面数 len(parts): {n_parts}")
print(f"  ④ 最小斑块面积         : {min_part:.2f} m^2")
print(f"  -- 小于 400 m^2(1像元) 的碎斑: {small_parts} 个 "
      f"({small_parts/n_parts*100:.1f}%)")
save_csv(
    "e2_面积拓扑.csv",
    [["总面积 m^2", round(area_total_m2, 2)],
     ["总面积 ha", round(area_total_m2 / HA, 4)],
     ["要素数", n_feat],
     ["拆分后面数", n_parts],
     ["最小斑块 m^2", round(min_part, 2)],
     ["小于400m2碎斑数", small_parts]],
    ["指标", "数值"],
)

# ===========================================================================
# E3  栅格四要素
# ===========================================================================
sec("E3 栅格四要素：DEM 20m vs 60m")
e3_rows = []
rasters = ["dem_20m.tif", "dem_60m.tif"]
dem_data = {}
for f in rasters:
    with rasterio.open(RAS / f) as d:
        z = d.read(1)
        dem_data[f] = (z, d)
        crs_s = d.crs.to_string() if d.crs else "None"
        print(f"  {f}: shape={d.shape}, res={d.res}, nodata={d.nodata}, "
              f"count={d.count}")
        print(f"      crs={crs_s[:60]}...")
        print(f"      transform={d.transform}")
        e3_rows.append([f, str(d.shape), str(d.res), d.nodata, str(d.count)])

# shape 与像元核对
print("\n  [shape 核对] 项目区 1800m 见方")
print(f"      1800/20 = {1800//20} 格 ; 1800/60 = {1800//60} 格  -> 与 shape 一致")

# NoData 杀伤力（20m）
z20, d20 = dem_data["dem_20m.tif"]
raw_mean = z20.mean()
masked = z20[z20 > -9000]
mask_mean = masked.mean()
nodata_frac = (z20 == -9999).mean()
print(f"\n  [NoData] 直接 mean() = {raw_mean:.4f} m  (荒谬负数)")
print(f"           掩膜后 mean() = {mask_mean:.4f} m")
print(f"           NoData 占比   = {nodata_frac*100:.2f}%  (nodata={d20.nodata})")

# 20m vs 60m 有效高程统计
z60, d60 = dem_data["dem_60m.tif"]
m20 = z20[z20 > -9000]
m60 = z60[z60 > -9000]
print(f"\n  [高程统计 20m] mean={m20.mean():.4f}, min={m20.min()}, max={m20.max()}")
print(f"  [高程统计 60m] mean={m60.mean():.4f}, min={m60.min()}, max={m60.max()}")
print(f"      均值差={abs(m20.mean()-m60.mean()):.4f} m ; "
      f"极值(20m 极差)={m20.max()-m20.min()} , (60m 极差)={m60.max()-m60.min()}")
save_csv("e3_栅格四要素.csv", e3_rows, ["文件", "shape", "像元", "nodata", "波段数"])

# ===========================================================================
# E4  矢量分析四连
# ===========================================================================
sec("E4-1 缓冲：排口 300m / 500m 内的敏感受体")
outf = gpd.read_file(VEC / "outfalls.shp")
buf_hits = {}
for dist in (300, 500):
    buf = outf.copy()
    buf["geometry"] = buf.geometry.buffer(dist)
    sens_renamed = sens_g[["sid", "name", "geometry"]].rename(
        columns={"name": "受体名"}
    )
    hit = gpd.sjoin(buf, sens_renamed, how="inner", predicate="intersects")
    buf_hits[dist] = hit
    print(f"  buffer {dist}m -> 命中 {len(hit)} 对")
    # 受体 -> 排口 列表
    rev = hit.groupby("受体名")["oid"].apply(lambda s: ",".join(sorted(s)))
    print(f"    受体 -> 排口: {dict(rev)}")
    save_csv(
        f"e4_缓冲_{dist}m.csv",
        [[r.oid, r.受体名, dist] for r in hit.itertuples()],
        ["排口oid", "敏感受体", "缓冲距离m"],
    )
print(f"  500m 相对 300m 增幅: "
      f"{(len(buf_hits[500])-len(buf_hits[300]))/len(buf_hits[300])*100:.1f}%")

sec("E4-2 叠加：拟建工程 vs 红线 vs 红树林")
foot = gpd.read_file(VEC / "footprint.geojson")
red = gpd.read_file(VEC / "redline.geojson")
foot_geom = foot.geometry[0]
area_foot = foot_geom.area
i_red = foot_geom.intersection(red.union_all())
i_mg = foot_geom.intersection(mang.union_all())
print(f"  工程占地        : {area_foot:.2f} m^2 = {area_foot/HA:.4f} ha")
print(f"  ∩ 生态红线      : {i_red.area:.2f} m^2 = {i_red.area/HA:.4f} ha "
      f"({i_red.area/area_foot*100:.1f}%)")
print(f"  ∩ 红树林        : {i_mg.area:.2f} m^2 = {i_mg.area/HA:.4f} ha "
      f"({i_mg.area/area_foot*100:.1f}%)")
save_csv(
    "e4_叠加.csv",
    [["工程占地", round(area_foot/HA, 4), 100.0],
     ["∩红线", round(i_red.area/HA, 4), round(i_red.area/area_foot*100, 1)],
     ["∩红树林", round(i_mg.area/HA, 4), round(i_mg.area/area_foot*100, 1)]],
    ["项", "面积ha", "占工程比例%"],
)

sec("E4-3 空间连接：排口归汇水区")
catch = gpd.read_file(VEC / "catchments.gpkg")
j = gpd.sjoin(
    outf, catch[["cid", "geometry"]], how="left", predicate="within"
)
nan_oids = j.loc[j["cid"].isna(), "oid"].tolist()
print(f"  within: 未归区(cid=NaN)排口 = {nan_oids}")
# 用 intersects 兜底
j2 = gpd.sjoin(
    outf, catch[["cid", "geometry"]], how="left", predicate="intersects"
)
nan_oids2 = j2.loc[j2["cid"].isna(), "oid"].tolist()
print(f"  intersects: 未归区(cid=NaN)排口 = {nan_oids2}")
cnt = j2.groupby("cid").size()
print(f"  各汇水区排口数(intersects): {cnt.to_dict()}  "
      f"合计={int(cnt.sum())}")
save_csv(
    "e4_排口归汇水区.csv",
    [[cid, int(n)] for cid, n in cnt.items()],
    ["汇水区cid", "排口数"],
)

sec("E4-4 邻近：每个排口最近的敏感受体")
near_rows = []
for _, o in outf.iterrows():
    d = sens_g.distance(o.geometry)
    k = d.idxmin()
    near_rows.append([o["oid"], sens_g.loc[k, "name"], round(d.min(), 2)])
    print(f"  {o['oid']}: 最近={sens_g.loc[k,'name']}, 距离={d.min():.2f} m")
save_csv("e4_最近受体.csv", near_rows, ["排口oid", "最近受体", "距离m"])

# ===========================================================================
# E5  栅格分析四连
# ===========================================================================
sec("E5-1 重分类：DEM 三档淹没风险")
z = np.where(z20 > -9000, z20, np.nan)  # 先处理 NoData
valid_cells = np.isfinite(z)
total_project_ha = 324.0
bins = [("<1.5m 低", z < 1.5),
        ("1.5-3m 中", (z >= 1.5) & (z < 3.0)),
        (">=3m 高", z >= 3.0)]
e5a_rows = []
sum_area = 0.0
for label, m in bins:
    c = int((m & valid_cells).sum())
    a_ha = c * 400 / HA
    sum_frac = c / np.isfinite(z).sum() * 100
    proj_frac = c * 400 / HA / 324.0 * 100
    print(f"  {label:8s}: {c:5d} 像元, {a_ha:7.3f} ha, "
          f"占有效 {sum_frac:5.1f}%, 占项目区 {proj_frac:5.1f}%")
    sum_area += a_ha
    e5a_rows.append([label, c, round(a_ha, 3), round(sum_frac, 1),
                     round(proj_frac, 1)])
print(f"  三档合计面积={sum_area:.3f} ha (< 324 ha, 差值为 NoData 区)")
save_csv("e5_重分类.csv", e5a_rows,
         ["档位", "像元数", "面积ha", "占有效%", "占项目区%"])

sec("E5-2 NDVI：六地类均值")
with rasterio.open(RAS / "s2_20m.tif") as ds:
    b2 = ds.read(1).astype("float32")  # 蓝
    b3 = ds.read(2).astype("float32")  # 绿
    b4 = ds.read(3).astype("float32")  # 红
    b8 = ds.read(4).astype("float32")  # 近红外
with rasterio.open(RAS / "landcover_20m.tif") as ds:
    lc = ds.read(1)
with np.errstate(divide="ignore", invalid="ignore"):
    ndvi = (b8 - b4) / (b8 + b4)
ndvi = np.where((lc > 0) & np.isfinite(ndvi), ndvi, np.nan)
lc_names = {1: "红树林", 2: "水体", 3: "滩涂", 4: "建设用地", 5: "农田", 6: "草地"}
e5_ndvi = {}
for code in range(1, 7):
    v = ndvi[lc == code]
    v = v[np.isfinite(v)]
    e5_ndvi[code] = v.mean() if v.size else float("nan")
    print(f"  {code} {lc_names[code]:6s}: NDVI 均值 = {e5_ndvi[code]:.4f} "
          f"(n={v.size})")
print(f"  >> 红树林/水体 NDVI = {e5_ndvi[1]:.4f} / {e5_ndvi[2]:.4f}")
save_csv(
    "e5_NDVI地类均值.csv",
    [[f"{c} {lc_names[c]}", round(e5_ndvi[c], 4)] for c in range(1, 7)],
    ["地类", "NDVI均值"],
)

sec("E5-3 邻域统计：3x3 / 9x9")
# z 已为 NoData->nan 的 20m DEM；valid 为原始有效格
valid = np.isfinite(z)

def smooth_norm(arr, k):
    """归一化卷积：平滑时排除 NoData 参与平均，避免 NaN 向邻域扩散。"""
    v = np.isfinite(arr)
    a0 = np.where(v, arr, 0.0)
    w = ndimage.uniform_filter(v.astype(float), size=k)
    return ndimage.uniform_filter(a0, size=k) / np.where(w > 0, w, np.nan)

def grid_stats(arr, base=None):
    # 均值/标准差按"原始有效格位置"统计，保证三档口径一致、可比
    a = arr[valid]
    mean, std = np.nanmean(a), np.nanstd(a)
    rg = np.nanmax(arr) - np.nanmin(arr)          # 极差（全域有效）
    rows = np.abs(np.diff(arr, axis=0))           # 相邻最大落差（局地梯度）
    cols = np.abs(np.diff(arr, axis=1))
    grad = max(np.nanmax(np.nan_to_num(rows, nan=0.0)),
               np.nanmax(np.nan_to_num(cols, nan=0.0)))
    delta = 0.0 if base is None else np.nanmax(np.abs(arr - base)[valid])
    change = (0.0 if base is None
              else np.nanmean((np.abs(arr - base) > 0.01)[valid]) * 100)
    return mean, std, rg, grad, delta, change

sm3 = smooth_norm(z, 3)
sm9 = smooth_norm(z, 9)
s0 = grid_stats(z)
s3 = grid_stats(sm3, z)
s9 = grid_stats(sm9, z)
print(f"  {'口径':6s} {'均值':>8s} {'标准差':>8s} {'极差':>8s} "
      f"{'相邻最大落差':>10s} {'单格最大改动':>10s}")
for lab, s in [("原始", s0), ("3x3", s3), ("9x9", s9)]:
    print(f"  {lab:6s} {s[0]:8.4f} {s[1]:8.4f} {s[2]:8.2f} "
          f"{s[3]:10.4f} {s[4]:10.4f}")
print(f"  9x9 被改动(>0.01m)格占比 = {s9[5]:.1f}%")
save_csv(
    "e5_邻域统计.csv",
    [[lab, round(s[0], 4), round(s[1], 4), round(s[2], 2),
      round(s[3], 4), round(s[4], 4)]
     for lab, s in [("原始", s0), ("3x3", s3), ("9x9", s9)]],
    ["口径", "均值", "标准差", "极差", "相邻最大落差", "单格最大改动"],
)

sec("E5-4 分区统计：6 汇水区 × 高程 / NDVI")
e5d_rows = []
transform = d20.transform
for _, c in catch.iterrows():
    inside = geometry_mask(
        [c.geometry], out_shape=z.shape, transform=transform, invert=True
    )
    ve = inside & np.isfinite(z)                 # 有效高程
    vall = ve & np.isfinite(ndvi)                # 全域 NDVI（有效）
    vmg = inside & (lc == 1) & np.isfinite(ndvi)  # 红树林内 NDVI
    elev_mean = z[ve].mean() if ve.any() else float("nan")
    ndvi_all = ndvi[vall].mean() if vall.any() else float("nan")
    ndvi_mg = ndvi[vmg].mean() if vmg.any() else float("nan")
    e5d_rows.append([c["cid"], round(float(elev_mean), 3),
                     round(float(ndvi_all), 4), round(float(ndvi_mg), 4)])
    print(f"  {c['cid']}: 平均高程={elev_mean:.3f} m, "
          f"全域NDVI={ndvi_all:.4f}, 红树林内NDVI={ndvi_mg:.4f}")
save_csv("e5_分区统计.csv", e5d_rows,
         ["汇水区", "平均高程m", "全域NDVI", "红树林内NDVI"])

# ===========================================================================
# E6  矢栅转换
# ===========================================================================
sec("E6 矢栅转换：面积对得上，信息对不对得上")
mg_union = mang.union_all()


def count_vertices(geom):
    from shapely.geometry import Polygon, MultiPolygon
    n = 0
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        n += len(p.exterior.coords)
        for ring in p.interiors:
            n += len(ring.coords)
    return n


orig_vertices = count_vertices(mg_union)
true_area_ha = area_total_m2 / HA
print(f"  矢量真值: 面积={true_area_ha:.4f} ha, "
      f"面数={n_parts}, 顶点数={orig_vertices}")

param_sets = [(20, 0, 0), (20, 10, 10), (60, 0, 0), (60, 30, 30)]
e6_rows = []
raster_a_20 = None
tr_20 = None
for res, dx, dy in param_sets:
    nside = 1800 // res
    tr = from_origin(620900 + dx, 2720500 + dy, res, res)
    a = rasterize(
        [(mg_union, 1)], out_shape=(nside, nside), transform=tr,
        fill=0, dtype="uint8",
    )
    cells = int(a.sum())
    area_ha = cells * res * res / HA
    dev = (area_ha - true_area_ha) / true_area_ha * 100
    _, nblk = ndimage.label(a)
    print(f"  res={res:2d}m dx={dx:2d} dy={dy:2d}: 像元={cells:6d}, "
          f"面积={area_ha:7.4f} ha, 偏差={dev:+6.2f}%, 连通块={nblk:3d}")
    e6_rows.append([f"({res},{dx},{dy})", cells, round(area_ha, 4),
                    f"{dev:+.2f}%", nblk])
    if res == 20 and dx == 0 and dy == 0:
        raster_a_20, tr_20 = a, tr
# 真值行放最后（表格要求四组+真值）
e6_rows.append(["矢量真值", "-", round(true_area_ha, 4), "0.00%", n_parts])
save_csv("e6_矢栅转换.csv", e6_rows,
         ["口径(res,dx,dy)", "像元数", "面积ha", "相对偏差", "连通块数"])

# 再矢量化（20m, 0,0）
back_polys = [shape(s) for s, v in shapes(raster_a_20, mask=(raster_a_20 == 1),
                                          transform=tr_20)]
back_vertices = sum(count_vertices(p) for p in back_polys)
back_nblk = len(back_polys)
print(f"\n  再矢量化(20m): 顶点 {orig_vertices} -> {back_vertices} "
      f"({(1-back_vertices/orig_vertices)*100:.1f}%↓), "
      f"连通块 {n_parts} -> {back_nblk}")
save_csv(
    "e6_再矢量化.csv",
    [["顶点数", orig_vertices, back_vertices],
     ["连通块数", n_parts, back_nblk]],
    ["指标", "矢量原始", "栅格再矢量化"],
)

sec("全部完成：结果已输出到 out/ 目录")
print(f"  out 路径: {OUT}")
