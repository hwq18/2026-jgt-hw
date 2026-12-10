"""E4 矢量分析四连：缓冲、叠加、空间连接、邻近。"""
import os
import site
from pathlib import Path

for p in site.getsitepackages():
    proj_data = Path(p) / "rasterio" / "proj_data"
    if proj_data.is_dir():
        os.environ["PROJ_LIB"] = str(proj_data)
        break

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
VEC = ROOT / "vector"

# ---------- 读取数据 ----------
outf = gpd.read_file(VEC / "outfalls.shp")
red = gpd.read_file(VEC / "redline.geojson")
mang = gpd.read_file(VEC / "mangrove.geojson")
foot = gpd.read_file(VEC / "footprint.geojson")
catch = gpd.read_file(VEC / "catchments.gpkg")

sens_df = pd.read_csv(VEC / "sensitive.csv", encoding="utf-8-sig").rename(
    columns={"name": "sens_name", "kind": "sens_kind"}
)
sens_g = gpd.GeoDataFrame(
    sens_df,
    geometry=[Point(x, y) for x, y in zip(sens_df["lon"], sens_df["lat"])],
    crs="EPSG:4326",
).to_crs(4548)
catch = catch.rename(columns={"name": "catch_name"})

for label, g in [("outfalls", outf), ("sensitive", sens_g), ("redline", red),
                 ("mangrove", mang), ("footprint", foot), ("catchments", catch)]:
    print(f"{label:12s} CRS = {g.crs} | 要素数 = {len(g)}")
assert all(g.crs.to_epsg() == 4548 for g in [outf, sens_g, red, mang, foot, catch])

# ---------- ① 缓冲：300 m / 500 m ----------
buffer_tables = {}
pair_counts = {}
for r in (300, 500):
    buf = outf.copy()
    buf["geometry"] = buf.geometry.buffer(r)
    hit = gpd.sjoin(buf, sens_g[["sid", "sens_name", "sens_kind", "geometry"]],
                    how="inner", predicate="intersects")
    by_receptor = (
        hit.groupby(["sid", "sens_name", "sens_kind"])["oid"]
        .apply(lambda s: "、".join(sorted(s)))
        .reset_index(name="命中排口")
    )
    by_receptor["命中排口数"] = by_receptor["命中排口"].apply(lambda x: len(x.split("、")) if x else 0)
    by_receptor = by_receptor[["sid", "sens_name", "sens_kind", "命中排口数", "命中排口"]]
    by_receptor.insert(0, "缓冲距离_m", r)
    by_receptor.to_csv(OUT / f"e4_buffer_{r}.csv", index=False, encoding="utf-8-sig")
    buffer_tables[r] = by_receptor
    pair_counts[r] = len(hit)
    print(f"\n缓冲 {r} m：命中 {len(hit)} 对，涉及 {len(by_receptor)} 个受体")
    print(by_receptor.to_string(index=False))

n300, n500 = pair_counts[300], pair_counts[500]
growth = (n500 - n300) / n300 * 100 if n300 else float("nan")
print(f"\n500 m 比 300 m 命中对数增幅: {growth:.2f}%")
print("自查（>50%）:", "通过" if growth > 50 else "不通过，请检查 buffer 单位/CRS")

# ---------- ② 叠加：工程占地 vs 红线 / 红树林 ----------
foot_geom = foot.geometry.iloc[0]
i_red = foot_geom.intersection(red.union_all())
i_mg = foot_geom.intersection(mang.union_all())
foot_ha = foot_geom.area / 10000
red_ha = i_red.area / 10000
mg_ha = i_mg.area / 10000
overlay = pd.DataFrame([{
    "工程占地_ha": round(foot_ha, 4),
    "交集红线_ha": round(red_ha, 4),
    "占工程比例_pct": round(red_ha / foot_ha * 100, 2),
    "交集红树林_ha": round(mg_ha, 4),
    "红树林占工程比例_pct": round(mg_ha / foot_ha * 100, 2),
}])
overlay.to_csv(OUT / "e4_overlay.csv", index=False, encoding="utf-8-sig")
print(f"\n叠加：工程 {foot_ha:.4f} ha | ∩红线 {red_ha:.4f} ha ({red_ha/foot_ha*100:.2f}%) "
      f"| ∩红树林 {mg_ha:.4f} ha ({mg_ha/foot_ha*100:.2f}%)")
print("自查（占地 24—25 ha）:", "通过" if 24 <= foot_ha <= 25 else "不通过")
print("自查（∩红线 70%—85%）:", "通过" if 70 <= red_ha / foot_ha * 100 <= 85 else "不通过")
print("自查（∩红树林非零几公顷）:", "通过" if 1 <= mg_ha <= 10 else "请复核")
print("想一想：红线外部分仍需湿地占补平衡；GIS 只算面积，判不了该不该批。")

# ---------- ③ 空间连接：排口归汇水区 ----------
join = gpd.sjoin(outf, catch[["cid", "catch_name", "geometry"]],
                 how="left", predicate="within")
miss = join[join["cid"].isna()]
if len(miss):
    miss_oids = "、".join(miss["oid"].astype(str))
    join = gpd.sjoin(outf, catch[["cid", "catch_name", "geometry"]],
                     how="left", predicate="intersects")
    join_note = f"within 有 {len(miss)} 个未匹配（{miss_oids}），改用 intersects"
else:
    miss_oids = ""
    join_note = "within 全部匹配"

join_out = join[["oid", "cid", "catch_name"]].copy()
join_out["cid"] = join_out["cid"].fillna("未匹配")
join_out.to_csv(OUT / "e4_catchment_join.csv", index=False, encoding="utf-8-sig")
counts = join.groupby("cid").size().reindex(catch["cid"], fill_value=0)
print(f"\n空间连接：{join_note}")
for cid, c in counts.items():
    print(f"  {cid}: {int(c)} 个排口")
print("自查（6 区合计 = 12）:", "通过" if counts.sum() == 12 else "不通过")
print("自查（归不到汇水区）:", len(miss), "个")

# ---------- ④ 邻近：每个排口最近的敏感受体 ----------
nearest_rows = []
for _, o in outf.iterrows():
    d = sens_g.distance(o.geometry)
    i = d.idxmin()
    nearest_rows.append({
        "oid": o["oid"],
        "最近受体sid": sens_g.loc[i, "sid"],
        "最近受体name": sens_g.loc[i, "sens_name"],
        "距离_m": round(float(d.loc[i]), 2),
    })
near = pd.DataFrame(nearest_rows)
near.to_csv(OUT / "e4_nearest.csv", index=False, encoding="utf-8-sig")
gmin = near.loc[near["距离_m"].idxmin()]
print("\n邻近：12 行距离表已写入 out/e4_nearest.csv")
print(near.to_string(index=False))
print(f"全局最近：{gmin['oid']} — {gmin['最近受体name']}，{gmin['距离_m']} m")
print("自查（距离应为两位数到三位数米）:",
      "通过" if 10 <= near["距离_m"].min() <= 1000 else "不通过，请检查 CRS")

# ---------- 汇总 ----------
summary_rows = [
    {"指标": "300m命中对数", "数值": n300},
    {"指标": "500m命中对数", "数值": n500},
    {"指标": "500m比300m增幅_pct", "数值": round(growth, 2)},
    {"指标": "工程占地_ha", "数值": round(foot_ha, 4)},
    {"指标": "交集红线_ha", "数值": round(red_ha, 4)},
    {"指标": "交集红线占比_pct", "数值": round(red_ha / foot_ha * 100, 2)},
    {"指标": "交集红树林_ha", "数值": round(mg_ha, 4)},
    {"指标": "归不到汇水区个数", "数值": int(len(miss))},
    {"指标": "全局最近排口", "数值": gmin["oid"]},
    {"指标": "全局最近受体", "数值": gmin["最近受体name"]},
    {"指标": "全局最近距离_m", "数值": gmin["距离_m"]},
]
for cid, c in counts.items():
    summary_rows.append({"指标": f"汇水区_{cid}_排口数", "数值": int(c)})
pd.DataFrame(summary_rows).to_csv(OUT / "e4_summary.csv", index=False, encoding="utf-8-sig")
print("\n汇总已写入 out/e4_summary.csv")
