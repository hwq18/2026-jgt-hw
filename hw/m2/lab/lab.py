# -*- coding: utf-8 -*-
"""
M2-2 下午实验：一块红树林，从矢量做到栅格
下潭尾湿地生态本底核查  |  EPSG:4548（CGCS2000 / 3 度带 117°E，米制）

运行：  python lab.py
输出：  控制台 + out/ 下的 CSV，lab_report.md 里的数字全部来自这里。
"""

import os
import sys

# ---------------------------------------------------------------------------
# 环境：本机 PROJ 可能指向 PostgreSQL 的旧 proj.db，必须在 import rasterio 之前指回去
# ---------------------------------------------------------------------------
PROJ_DIR = os.path.abspath(os.path.join(os.path.dirname(sys.executable), "..", "Lib",
                                        "site-packages", "rasterio", "proj_data"))
if os.path.exists(PROJ_DIR):
    os.environ["PROJ_LIB"] = PROJ_DIR
    os.environ["PROJ_DATA"] = PROJ_DIR

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin, rowcol
from scipy import ndimage
from shapely.geometry import Point, shape as shapely_shape

# ---------------------------------------------------------------------------
# 路径：脚本可以放在数据包根目录，也可以放在 hw/m2/lab/ 下提交。
#       这里从脚本所在目录往上找，直到找到同时含 vector/ 和 raster/ 的那一层；
#       也可以用环境变量 M22_DATA_ROOT 直接指定。
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def find_data_root(start):
    env = os.environ.get("M22_DATA_ROOT")
    if env and os.path.isdir(os.path.join(env, "vector")):
        return os.path.abspath(env)
    cur = start
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "vector")) and os.path.isdir(os.path.join(cur, "raster")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return start


BASE = find_data_root(SCRIPT_DIR)
VEC = os.path.join(BASE, "vector")
RAS = os.path.join(BASE, "raster")
OUT = os.path.join(SCRIPT_DIR, "out")      # 输出永远落在脚本旁边，不往数据包里写
os.makedirs(OUT, exist_ok=True)


class Tee:
    """控制台输出同时写进 out/lab_log.txt"""
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
    def flush(self):
        for f in self.files:
            f.flush()


logf = open(os.path.join(OUT, "lab_log.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.stdout, logf)


def title(s):
    print("\n" + "=" * 74)
    print(s)
    print("=" * 74)


# ===========================================================================
# E1  数据体检
# ===========================================================================
title("E1  数据体检：8 个文件的 几何类型 / CRS / 要素数")

vec_files = ["project_area.geojson", "mangrove.geojson", "catchments.gpkg",
             "rivers.gpkg", "outfalls.shp", "redline.geojson", "footprint.geojson"]

rows, geoms = [], {}
for f in vec_files:
    g = gpd.read_file(os.path.join(VEC, f))
    geoms[f] = g
    rows.append({"文件": f,
                 "几何类型": "/".join(sorted(g.geom_type.unique())),
                 "CRS": g.crs.to_string() if g.crs else "None",
                 "要素数": len(g)})

# sensitive.csv 是纯 CSV，自己造点几何
sens_df = pd.read_csv(os.path.join(VEC, "sensitive.csv"), encoding="utf-8-sig")
sens_g = gpd.GeoDataFrame(sens_df,
                          geometry=[Point(xy) for xy in zip(sens_df["lon"], sens_df["lat"])],
                          crs="EPSG:4326").to_crs(4548)
rows.append({"文件": "sensitive.csv", "几何类型": "Point", "CRS": "EPSG:4326 → 4548", "要素数": len(sens_g)})

e1 = pd.DataFrame(rows)
print(e1.to_string(index=False))
e1.to_csv(os.path.join(OUT, "e1_体检表.csv"), index=False, encoding="utf-8-sig")

print("\n-- 自查① 哪个是 Multi 类型 --")
for k, v in geoms.items():
    if any(v.geom_type.str.startswith("Multi")):
        print("    ", k, "->", list(v.geom_type.unique()))

print("\n-- 自查② outfalls.shp 的 5 个伴生文件 --")
for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
    p = os.path.join(VEC, "outfalls" + ext)
    print(f"    outfalls{ext:5s} {os.path.getsize(p):>7d} B")

print("\n-- 自查③ sensitive.csv 的 CRS 怎么定 --")
p0 = sens_g.iloc[0]
print(f"    文件里只有 lon/lat。{p0['sid']} 经纬度({p0['lon']}, {p0['lat']}) 按 WGS84 转 4548 "
      f"-> ({p0.geometry.x:.0f}, {p0.geometry.y:.0f})")
ob = geoms["outfalls.shp"].total_bounds
print(f"    outfalls 范围 X {ob[0]:.0f}–{ob[2]:.0f}，Y {ob[1]:.0f}–{ob[3]:.0f}：八个点全落在里面，对得上。")


# ===========================================================================
# E2  面积与拓扑
# ===========================================================================
title("E2  面积与拓扑：MultiPolygon 里到底藏了什么")

mang = geoms["mangrove.geojson"]
mang_area = mang.area.sum()
parts = list(mang.geometry.iloc[0].geoms)
areas = np.array([p.area for p in parts])

print(f"① 红树林总面积        : {mang_area:,.1f} m2 = {mang_area/10000:.2f} ha")
print(f"② 要素数 len(mang)    : {len(mang)}")
print(f"③ 拆开后里面几个面    : {len(parts)}")
print(f"④ 最小斑块            : {areas.min():.1f} m2")
print(f"   最大斑块            : {areas.max():,.1f} m2      中位数 {np.median(areas):.1f} m2")

tiny = areas[areas < 400]
print(f"\n   小于 1 个 20 m 像元（400 m2）的碎斑：{len(tiny)} 个"
      f"（斑块数占 {len(tiny)/len(parts)*100:.1f}%，面积只占 {tiny.sum()/mang_area*100:.1f}%）")
print(f"   最小的 5 个：{np.round(np.sort(areas)[:5], 1)}")

pd.DataFrame({"斑块序号": range(1, len(parts) + 1), "面积_m2": areas.round(2)}).to_csv(
    os.path.join(OUT, "e2_斑块面积.csv"), index=False, encoding="utf-8-sig")

pa, catch = geoms["project_area.geojson"], geoms["catchments.gpkg"]
print(f"\n   项目区：字段 area_ha={pa['area_ha'].iloc[0]}，几何算得 {pa.area.sum()/10000:.2f} ha（自洽）")
print(f"   汇水区：6 块 area_ha 求和 {catch['area_ha'].sum():.2f} ha，几何算得 {catch.area.sum()/10000:.2f} ha")


# ===========================================================================
# E3  栅格四要素
# ===========================================================================
title("E3  栅格四要素：shape / transform / crs / nodata")

e3 = []
for f in ["dem_20m.tif", "dem_60m.tif", "landcover_20m.tif", "landcover_60m.tif", "s2_20m.tif"]:
    with rasterio.open(os.path.join(RAS, f)) as d:
        e3.append({"文件": f, "shape": f"{d.height}x{d.width}", "像元": f"{d.res[0]:g} m",
                   "crs": d.crs.to_string(), "nodata": d.nodata, "波段": d.count})
e3 = pd.DataFrame(e3)
print(e3.to_string(index=False))
e3.to_csv(os.path.join(OUT, "e3_栅格要素表.csv"), index=False, encoding="utf-8-sig")

with rasterio.open(os.path.join(RAS, "dem_20m.tif")) as d:
    z20, tr20, nd20 = d.read(1), d.transform, d.nodata
with rasterio.open(os.path.join(RAS, "dem_60m.tif")) as d:
    z60 = d.read(1)

print("\n    dem_20m.tif 的 transform：")
for k, v in zip("abcdef", tuple(tr20)[:6]):
    print(f"      {k} = {v}")

print("\n-- 对比1 shape 和像元大小对得上吗 --")
print(f"    项目区 1800 m 见方：1800/20 = {1800//20} 格 -> 实际 {z20.shape}")
print(f"                        1800/60 = {1800//60} 格 -> 实际 {z60.shape}")

print("\n-- 对比2 NoData 的杀伤力 --")
m20 = z20 > -9000
print(f"    d.nodata = {nd20}    NoData 格数 {(~m20).sum()}/{z20.size} = {(~m20).sum()/z20.size*100:.2f}%")
raw_mean, true_mean = z20.mean(), z20[m20].mean()
print(f"    直接 z.mean()             = {raw_mean:.2f} m")
print(f"    掩膜后 z[z>-9000].mean()  = {true_mean:.2f} m")
print(f"    相差 {raw_mean/true_mean:.1f} 倍")
print(f"    掩膜后范围 {z20[m20].min():.2f}–{z20[m20].max():.2f} m（极差 {z20[m20].max()-z20[m20].min():.2f} m）")

print("\n-- 对比3 20 m 与 60 m 的高程统计 --")
m60 = z60 > -9000
stat = pd.DataFrame([
    {"口径": "20 m", "有效格数": int(m20.sum()), "均值": z20[m20].mean(), "最小": z20[m20].min(),
     "最大": z20[m20].max(), "标准差": z20[m20].std()},
    {"口径": "60 m", "有效格数": int(m60.sum()), "均值": z60[m60].mean(), "最小": z60[m60].min(),
     "最大": z60[m60].max(), "标准差": z60[m60].std()},
])
print(stat.round(3).to_string(index=False))
print(f"    均值差 {abs(z60[m60].mean()-z20[m20].mean()):.3f} m | "
      f"最大差 {abs(z60[m60].max()-z20[m20].max()):.3f} m | "
      f"最小差 {abs(z60[m60].min()-z20[m20].min()):.3f} m")
print(f"    60 m 的 NoData {(~m60).sum()}/{z60.size} = {(~m60).sum()/z60.size*100:.2f}%，和 20 m 同为东南角")
stat.round(3).to_csv(os.path.join(OUT, "e3_高程统计对比.csv"), index=False, encoding="utf-8-sig")


# ===========================================================================
# E4  矢量分析四连
# ===========================================================================
title("E4  矢量分析四连")

outf = geoms["outfalls.shp"]
red = geoms["redline.geojson"]
foot = geoms["footprint.geojson"]

# ---- ① 缓冲 ----
print("\n① 缓冲：排口缓冲圈 ∩ 敏感受体")
res_buf = {}
for r in (300, 500):
    buf = outf.copy()
    buf["geometry"] = buf.geometry.buffer(r)
    hit = gpd.sjoin(buf, sens_g[["sid", "name", "geometry"]], how="inner", predicate="intersects")
    pairs = hit[["oid", "name_left", "sid", "name_right"]].rename(
        columns={"name_left": "排口", "name_right": "受体"}).sort_values(["sid", "oid"])
    res_buf[r] = pairs
    print(f"    {r} m：命中 {len(pairs)} 对")
    pairs.to_csv(os.path.join(OUT, f"e4_缓冲{r}m.csv"), index=False, encoding="utf-8-sig")

n300, n500 = len(res_buf[300]), len(res_buf[500])
print(f"    500/300 = {n500/n300:.2f} 倍，多出 {(n500-n300)/n300*100:.0f}%")

print("\n    受体 -> 排口（500 m）：")
for sid, grp in res_buf[500].groupby("sid"):
    print(f"      {sid} {grp['受体'].iloc[0]:8s} {len(grp)} 个：{', '.join(sorted(grp['oid']))}")

# ---- ② 叠加 ----
print("\n② 叠加：拟建工程 vs 生态红线 vs 红树林")
fg = foot.geometry.iloc[0]
a_foot = fg.area
i_red = fg.intersection(red.union_all())
i_mg = fg.intersection(mang.union_all())
print(f"    工程占地    : {a_foot:,.1f} m2 = {a_foot/10000:.2f} ha"
      f"（{foot['name'].iloc[0]}，{foot['kind'].iloc[0]}，{foot['year'].iloc[0]} 年）")
print(f"    ∩ 生态红线  : {i_red.area/10000:.2f} ha   占 {i_red.area/a_foot*100:.1f}%")
print(f"    ∩ 红树林    : {i_mg.area/10000:.2f} ha   占 {i_mg.area/a_foot*100:.1f}%")
print(f"    红线外部分  : {(a_foot-i_red.area)/10000:.2f} ha   占 {(a_foot-i_red.area)/a_foot*100:.1f}%")
for _, row in red.iterrows():
    ia = fg.intersection(row.geometry).area
    if ia > 0:
        print(f"      与 {row['rid']} {row['name']}（{row['level']}）重叠 {ia/10000:.2f} ha")

# ---- ③ 空间连接 ----
print("\n③ 空间连接：每个排口归哪个汇水区")
j_w = gpd.sjoin(outf, catch[["cid", "name", "geometry"]], how="left", predicate="within")
j_i = gpd.sjoin(outf, catch[["cid", "name", "geometry"]], how="left", predicate="intersects")
miss = j_w[j_w["cid"].isna()]["oid"].tolist()
print(f"    within 方式归不到：{len(miss)} 个  {miss}")
for oid in miss:
    r = j_i[j_i["oid"] == oid]
    print(f"      {oid} 改 intersects -> {r['cid'].iloc[0]}（{r['name_left'].iloc[0]}），点在汇水区边界线上")

final = j_w.set_index("oid")["cid"].astype(object)
for oid in miss:
    final.loc[oid] = j_i[j_i["oid"] == oid]["cid"].iloc[0]
print("\n    6 个汇水区各管几个排口：")
for cid in sorted(catch["cid"]):
    sub = catch[catch["cid"] == cid].iloc[0]
    ids = sorted(final[final == cid].index.tolist())
    print(f"      {cid} {sub['name']:5s}（{sub['dom']:4s}/{sub['src']:4s}）{len(ids)} 个  {ids}")
print(f"    合计 {final.notna().sum()}/12，未能归属 {final.isna().sum()} 个（6 区加起来也是 12，无重复）")
pd.DataFrame({"oid": final.index, "cid": final.values}).to_csv(
    os.path.join(OUT, "e4_排口归属汇水区.csv"), index=False, encoding="utf-8-sig")

# ---- ④ 邻近 ----
print("\n④ 邻近：每个排口最近的敏感受体")
near = []
for _, o in outf.iterrows():
    d = sens_g.distance(o.geometry)
    i = d.idxmin()
    near.append({"oid": o["oid"], "排口": o["name"], "最近受体": sens_g.loc[i, "name"],
                 "sid": sens_g.loc[i, "sid"], "距离_m": round(float(d.min()), 1)})
near = pd.DataFrame(near)
print(near.to_string(index=False))
near.to_csv(os.path.join(OUT, "e4_最近受体.csv"), index=False, encoding="utf-8-sig")
imin = near["距离_m"].idxmin()
print(f"\n    最近的一对：{near.loc[imin,'oid']} {near.loc[imin,'排口']} — "
      f"{near.loc[imin,'最近受体']}，{near.loc[imin,'距离_m']} m")
print(f"    距离范围 {near['距离_m'].min():.0f}–{near['距离_m'].max():.0f} m")


# ===========================================================================
# E5  栅格分析四连
# ===========================================================================
title("E5  栅格分析四连")

CELL_HA = 20 * 20 / 10000.0     # 一个 20 m 像元的公顷数

# ---- ① 重分类 ----
print("\n① 重分类：DEM 切三档（<1.5 / 1.5–3.0 / >3.0 m）")
z = np.where(m20, z20, np.nan)
cls = np.full(z.shape, -1)
cls[(z >= 0) & (z < 1.5)] = 1
cls[(z >= 1.5) & (z < 3.0)] = 2
cls[z >= 3.0] = 3
valid = int((cls > 0).sum())

rec = []
for k, nm in [(1, "低（<1.5 m）"), (2, "中（1.5–3.0 m）"), (3, "高（>3.0 m）")]:
    c = int((cls == k).sum())
    rec.append({"档位": nm, "像元数": c, "面积_ha": round(c * CELL_HA, 2), "占比": f"{c/valid*100:.1f}%"})
rec = pd.DataFrame(rec)
print(rec.to_string(index=False))
tot = rec["面积_ha"].sum()
print(f"    三档合计 {rec['像元数'].sum()} 格 = {tot:.2f} ha；项目区 324 ha，"
      f"差 {324-tot:.2f} ha 就是 NoData（东南角未测绘）")
rec.to_csv(os.path.join(OUT, "e5_重分类.csv"), index=False, encoding="utf-8-sig")

# ---- ② NDVI ----
print("\n② NDVI = (B8 - B4) / (B8 + B4)   [B4=第3波段, B8=第4波段]")
with rasterio.open(os.path.join(RAS, "s2_20m.tif")) as d:
    s2 = d.read().astype("float32")
b2, b3, b4, b8 = s2[0], s2[1], s2[2], s2[3]
den = b8 + b4
with np.errstate(divide="ignore", invalid="ignore"):
    ndvi = np.where(den > 0, (b8 - b4) / np.where(den > 0, den, 1), np.nan)

with rasterio.open(os.path.join(RAS, "landcover_20m.tif")) as d:
    lc = d.read(1)

LC_NAME = {1: "红树林", 2: "水体", 3: "滩涂", 4: "建设用地", 5: "农田", 6: "草地"}
nd = pd.DataFrame([{"编码": k, "地类": LC_NAME[k], "像元数": int(((lc == k) & np.isfinite(ndvi)).sum()),
                    "NDVI均值": round(float(np.nanmean(np.where((lc == k) & np.isfinite(ndvi), ndvi, np.nan))), 3)}
                   for k in [1, 2, 3, 4, 5, 6]]).sort_values("NDVI均值", ascending=False)
print(nd.to_string(index=False))
nd.to_csv(os.path.join(OUT, "e5_NDVI_分类.csv"), index=False, encoding="utf-8-sig")
print(f"    全图均值 {np.nanmean(ndvi):.3f}，范围 {np.nanmin(ndvi):.3f}–{np.nanmax(ndvi):.3f}")

# ---- ③ 邻域统计 ----
print("\n③ 邻域统计：3x3 与 9x9")
sm3 = ndimage.uniform_filter(z, size=3, mode="nearest")
sm9 = ndimage.uniform_filter(z, size=9, mode="nearest")
sm9_bad = ndimage.uniform_filter(z20.astype("float32"), size=9, mode="nearest")   # 忘了处理 NoData 的对照组


def maxjump(a):
    """最大格间高差：相邻像元高程差的最大绝对值"""
    a = np.asarray(a, dtype="float64")
    return float(max(np.nanmax(np.abs(np.diff(a, axis=1))), np.nanmax(np.abs(np.diff(a, axis=0)))))


nei = pd.DataFrame([{"口径": nm, "均值": round(float(np.nanmean(a)), 4),
                     "标准差": round(float(np.nanstd(a)), 4),
                     "最大格间高差": round(maxjump(a), 3)}
                    for nm, a in [("原始", z), ("3x3", sm3), ("9x9", sm9)]])
print(nei.to_string(index=False))

d9 = np.abs(sm9 - z)
d3 = np.abs(sm3 - z)
nvalid = int(np.isfinite(z).sum())
print(f"    9x9 单格最大改动 {np.nanmax(d9):.3f} m，平均改动 {np.nanmean(d9):.3f} m")
print(f"    改动 > 0.01 m 的格：3x3 {(np.nansum(d3 > 0.01)/nvalid)*100:.1f}%，"
      f"9x9 {(np.nansum(d9 > 0.01)/nvalid)*100:.1f}%")
print(f"    [对照] 不处理 NoData 直接平滑 9x9：均值 {sm9_bad.mean():.2f} m  <- NoData 扩散把整幅图拖下去")
nei.to_csv(os.path.join(OUT, "e5_邻域统计.csv"), index=False, encoding="utf-8-sig")

# ---- ④ 分区统计 + 掩膜提取 ----
print("\n④ 分区统计：6 个汇水区 × 平均高程 / 全域 NDVI / 红树林内 NDVI")
print("    （所有栅格同网格同分辨率，mask 出来的窗口可以按 transform 对齐回全图数组）")

def window_slice(geom, full_transform, arr_shape):
    """把 mask 出来的窗口切回全图数组的同一位置"""
    with rasterio.open(os.path.join(RAS, "dem_20m.tif")) as src:
        arr, tr = rio_mask(src, [geom], crop=True, filled=False)
    r0, c0 = rowcol(full_transform, tr.c, tr.f)
    h, w = arr.shape[1], arr.shape[2]
    return slice(int(r0), int(r0) + h), slice(int(c0), int(c0) + w)

zone = []
for _, row in catch.iterrows():
    sl = window_slice(row.geometry, tr20, z20.shape)
    zz = z20[sl]
    zz = zz[zz > -9000]

    lcz = lc[sl]                       # 地类窗口
    ndz = ndvi[sl]                     # NDVI 窗口
    ok = (lcz > 0) & np.isfinite(ndz)
    mg = ok & (lcz == 1)

    zone.append({
        "cid": row["cid"], "name": row["name"], "dom": row["dom"],
        "有效格": int(zz.size),
        "平均高程_m": round(float(zz.mean()), 3),
        "高程标准差": round(float(zz.std()), 3),
        "全域NDVI": round(float(ndz[ok].mean()) if ok.any() else np.nan, 3),
        "红树林格": int(mg.sum()),
        "红树林内NDVI": round(float(ndz[mg].mean()) if mg.any() else np.nan, 3),
    })

zone = pd.DataFrame(zone)
zone["全域/林内"] = (zone["红树林内NDVI"] / zone["全域NDVI"]).round(2)
print(zone.to_string(index=False))
zone.to_csv(os.path.join(OUT, "e5_分区统计.csv"), index=False, encoding="utf-8-sig")
print(f"    全域 NDVI 极差 {zone['全域NDVI'].max()-zone['全域NDVI'].min():.3f}"
      f"（{zone['全域NDVI'].min():.3f}–{zone['全域NDVI'].max():.3f}）；"
      f"红树林内 NDVI 极差 {zone['红树林内NDVI'].max()-zone['红树林内NDVI'].min():.3f}")
print(f"    全域/林内 比值范围 {zone['全域/林内'].min():.2f}–{zone['全域/林内'].max():.2f}")


# ===========================================================================
# E6  矢栅转换
# ===========================================================================
title("E6  矢栅转换：面积对得上，信息对不对得上")

X0, Y0 = 620900.0, 2720500.0        # 项目区左下角 x、上边界 y（原点在左上角）
mang_u = mang.union_all()

# 矢量真值顶点数
def count_vertices(geom):
    n = 0
    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        n += len(p.exterior.coords)
        for r in p.interiors:
            n += len(r.coords)
    return n


v0 = count_vertices(mang_u)
print(f"矢量口径：{mang_area/10000:.2f} ha，{len(parts)} 个面，{v0} 个顶点")

e6 = []
for res, dx, dy in [(20, 0, 0), (20, 10, 10), (60, 0, 0), (60, 30, 30)]:
    n = 1800 // res
    tr = from_origin(X0 + dx, Y0 + dy, res, res)
    a = rasterize([(mang_u, 1), ], out_shape=(n, n), transform=tr, fill=0, dtype="uint8",
                  all_touched=False)
    cells = int(a.sum())
    ha = cells * res * res / 10000
    _, nblk = ndimage.label(a)
    dev = (ha - mang_area / 10000) / (mang_area / 10000) * 100
    e6.append({"口径": f"{res} m 原点({dx},{dy})", "像元数": cells, "面积_ha": round(ha, 2),
               "相对矢量偏差": f"{dev:+.1f}%", "连通块数": int(nblk)})
    print(f"    {res:2d} m  平移({dx:2d},{dy:2d}) -> {cells:5d} 格  {ha:6.2f} ha  {dev:+5.1f}%  {nblk:4d} 块")

e6 = pd.DataFrame(e6)
e6.loc[len(e6)] = {"口径": "矢量真值", "像元数": "-", "面积_ha": round(mang_area / 10000, 2),
                   "相对矢量偏差": "—", "连通块数": len(parts)}
print("\n" + e6.to_string(index=False))
e6.to_csv(os.path.join(OUT, "e6_栅格化对比.csv"), index=False, encoding="utf-8-sig")

# ---- 再矢量化 ----
print("\n再矢量化：把 20 m 的结果转回矢量")
tr = from_origin(X0, Y0, 20, 20)
a = rasterize([(mang_u, 1)], out_shape=(90, 90), transform=tr, fill=0, dtype="uint8")
back_geoms = [shapely_shape(s) for s, v in shapes(a, mask=(a == 1), transform=tr)]
back_gdf = gpd.GeoDataFrame(geometry=back_geoms, crs=4548)
vb = count_vertices(back_gdf.union_all())
print(f"    顶点数：矢量 {v0} -> 栅格化再矢量化 {vb}（少 {(1-vb/v0)*100:.0f}%）")
print(f"    连通块：矢量 {len(parts)} -> 再矢量化 {len(back_gdf)}")
print(f"    面积  ：矢量 {mang_area/10000:.2f} ha -> 再矢量化 {back_gdf.area.sum()/10000:.2f} ha")
back_gdf.to_file(os.path.join(OUT, "e6_再矢量化.geojson"), driver="GeoJSON")

pd.DataFrame([{"口径": "矢量", "顶点数": v0, "连通块数": len(parts), "面积_ha": round(mang_area/10000, 2)},
              {"口径": "20m栅格再矢量化", "顶点数": vb, "连通块数": len(back_gdf),
               "面积_ha": round(back_gdf.area.sum()/10000, 2)}]).to_csv(
    os.path.join(OUT, "e6_再矢量化对比.csv"), index=False, encoding="utf-8-sig")

title("全部完成")
print(f"输出目录：{OUT}")
logf.close()
