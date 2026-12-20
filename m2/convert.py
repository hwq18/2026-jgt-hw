"""hw-m2：批量坐标转换（第 1 题）+ 三套坐标系对比图与距离计算（第 3 题）。

在 m2/ 目录下执行：python convert.py
一次运行产出：
  points_3857.csv、points_4548.csv  —— 8 列固定顺序，UTF-8 with BOM
  compare_4326.png、compare_3857.png、compare_4548.png —— 三套坐标系点位图
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无窗口环境也能出图
import matplotlib.pyplot as plt
from pyproj import Geod, Transformer

HERE = Path(__file__).resolve().parent
SRC_CSV = HERE / "points_12.csv"

# 第 1 题两套目标坐标系：Web 墨卡托（网页地图）与 CGCS2000 3 度带 117°E（本地量算）
TARGETS = {
    3857: HERE / "points_3857.csv",
    4548: HERE / "points_4548.csv",
}

FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]

# 中文字体，保证图上标注不乱码
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def read_src():
    """读原始 CSV，返回行列表（保留 epsg 列供逐行读取）。"""
    with SRC_CSV.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def convert(rows):
    """第 1 题：一次遍历，按每行的 epsg 列决定源坐标系，转成两套投影坐标。"""
    out_records = {epsg: [] for epsg in TARGETS}
    transformers = {}  # 缓存 (源, 目标) -> Transformer，避免重复创建

    for row in rows:
        src_epsg = int(row["epsg"])  # 关键：从列里读，下一批混入 4490 也能正确工作
        lon, lat = float(row["lon"]), float(row["lat"])  # 源文件顺序：先经后纬

        for epsg in TARGETS:
            key = (src_epsg, epsg)
            if key not in transformers:
                # always_xy=True 不可省，否则返回 (lat, lon) 顺序
                transformers[key] = Transformer.from_crs(
                    f"EPSG:{src_epsg}", f"EPSG:{epsg}", always_xy=True
                )
            x, y = transformers[key].transform(lon, lat)
            out_records[epsg].append(
                {
                    "point_id": row["point_id"],
                    "name": row["name"],
                    "type": row["type"],
                    "lon": row["lon"],  # 保留原始字符串，逐行对照不变
                    "lat": row["lat"],
                    "x": f"{x:.2f}",  # 单位米，保留 2 位小数
                    "y": f"{y:.2f}",
                    "source_epsg": str(src_epsg),
                }
            )

    for epsg, path in TARGETS.items():
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(out_records[epsg])
        print(f"已写出 {path.name}：1 行表头 + {len(out_records[epsg])} 行数据")
    return out_records


def read_output(epsg):
    with TARGETS[epsg].open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def plot_one(xs, ys, ids, title, xlabel, ylabel, path):
    """第 3 题：画一张散点图，标出 12 个点编号。"""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(xs, ys, c="#1f77b4", s=38, zorder=2)
    for x, y, pid in zip(xs, ys, ids):
        ax.annotate(pid, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_aspect("equal", adjustable="datalim")  # 横向拉伸对齐，便于肉眼比较
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"已写出图 {path.name}")


def make_figures(rows, out_records):
    """第 3 题：三套坐标系各出一张图。"""
    ids = [r["point_id"] for r in rows]

    # 4326：直接拿源文件的 lon / lat
    plot_one(
        [float(r["lon"]) for r in rows],
        [float(r["lat"]) for r in rows],
        ids,
        "EPSG:4326 经纬度（度）",
        "经度 lon (°)",
        "纬度 lat (°)",
        HERE / "compare_4326.png",
    )

    # 3857 / 4548：用第 1 题产出的 x / y
    for epsg, title, xlabel, ylabel, name in [
        (3857, "EPSG:3857 Web 墨卡托（米）", "x (m)", "y (m)", "compare_3857.png"),
        (4548, "EPSG:4548 CGCS2000 3°带 117°E（米）", "x (m)", "y (m)", "compare_4548.png"),
    ]:
        recs = out_records[epsg]
        plot_one(
            [float(r["x"]) for r in recs],
            [float(r["y"]) for r in recs],
            ids,
            title,
            xlabel,
            ylabel,
            HERE / name,
        )


def distance_check(rows, out_records):
    """第 3 题：P01—P02 在 3857 上量距 vs Geod 大地线距离。"""
    p01, p02 = rows[0], rows[1]
    r3857 = out_records[3857]
    a, b = r3857[0], r3857[1]

    # 3857 上用 x/y 直接量（勾股定理，单位米）
    dx = float(b["x"]) - float(a["x"])
    dy = float(b["y"]) - float(a["y"])
    planar = (dx * dx + dy * dy) ** 0.5

    # Geod 在 WGS84 椭球上算真实大地线距离
    geod = Geod(ellps="WGS84")
    _az12, _az21, geodesic = geod.inv(
        float(p01["lon"]), float(p01["lat"]),
        float(p02["lon"]), float(p02["lat"]),
    )

    bias = (planar - geodesic) / geodesic * 100
    print(f"\nP01—P02 距离对比：3857 量出 {planar:.2f} m，Geod 大地线 {geodesic:.2f} m，偏差 {bias:+.2f}%")
    return planar, geodesic, bias


if __name__ == "__main__":
    rows = read_src()
    records = convert(rows)
    make_figures(rows, records)
    distance_check(rows, records)
