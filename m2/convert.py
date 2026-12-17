import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from pyproj import Geod, Transformer

# 让 matplotlib 正常显示中文
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
SRC_CSV = BASE_DIR / "points_12.csv"
OUT_3857 = BASE_DIR / "points_3857.csv"
OUT_4548 = BASE_DIR / "points_4548.csv"

FIELD_NAMES = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]


def main():
    # 1) 读取源数据，并从 epsg 列读取源坐标系，按源 EPSG 缓存 Transformer
    with open(SRC_CSV, "r", encoding="utf-8-sig", newline="") as f:
        src_rows = list(csv.DictReader(f))

    transformers_3857 = {}
    transformers_4548 = {}

    with open(OUT_3857, "w", encoding="utf-8-sig", newline="") as f3857, open(
        OUT_4548, "w", encoding="utf-8-sig", newline=""
    ) as f4548:
        writer_3857 = csv.DictWriter(f3857, fieldnames=FIELD_NAMES)
        writer_4548 = csv.DictWriter(f4548, fieldnames=FIELD_NAMES)
        writer_3857.writeheader()
        writer_4548.writeheader()

        # 同一次遍历，同时生成两份投影结果
        for row in src_rows:
            src_epsg = row["epsg"].strip()
            src_crs = f"EPSG:{src_epsg}"
            lon = float(row["lon"])
            lat = float(row["lat"])

            if src_epsg not in transformers_3857:
                transformers_3857[src_epsg] = Transformer.from_crs(
                    src_crs, "EPSG:3857", always_xy=True
                )
                transformers_4548[src_epsg] = Transformer.from_crs(
                    src_crs, "EPSG:4548", always_xy=True
                )

            x_3857, y_3857 = transformers_3857[src_epsg].transform(lon, lat)
            x_4548, y_4548 = transformers_4548[src_epsg].transform(lon, lat)

            common = {
                "point_id": row["point_id"],
                "name": row["name"],
                "type": row["type"],
                "lon": row["lon"],
                "lat": row["lat"],
                "source_epsg": src_epsg,
            }

            writer_3857.writerow(
                {**common, "x": f"{x_3857:.2f}", "y": f"{y_3857:.2f}"}
            )
            writer_4548.writerow(
                {**common, "x": f"{x_4548:.2f}", "y": f"{y_4548:.2f}"}
            )

    # 2) 第 3 题：画三张对比图
    def read_points(csv_path, x_col, y_col):
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        xs = [float(r[x_col]) for r in rows]
        ys = [float(r[y_col]) for r in rows]
        ids = [r["point_id"] for r in rows]
        return xs, ys, ids

    def plot_points(xs, ys, ids, title, xlabel, ylabel, out_path):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(xs, ys, c="tab:blue", s=45, zorder=3)
        for x, y, pid in zip(xs, ys, ids):
            ax.annotate(pid, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_aspect("equal", adjustable="datalim")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    xs, ys, ids = read_points(SRC_CSV, "lon", "lat")
    plot_points(
        xs, ys, ids,
        "EPSG:4326 经纬度分布",
        "经度 lon (°)", "纬度 lat (°)",
        BASE_DIR / "compare_4326.png",
    )

    xs, ys, ids = read_points(OUT_3857, "x", "y")
    plot_points(
        xs, ys, ids,
        "EPSG:3857 Web 墨卡托分布",
        "x (m)", "y (m)",
        BASE_DIR / "compare_3857.png",
    )

    xs, ys, ids = read_points(OUT_4548, "x", "y")
    plot_points(
        xs, ys, ids,
        "EPSG:4548 CGCS2000 3度带分布",
        "x (m)", "y (m)",
        BASE_DIR / "compare_4548.png",
    )

    # 3) 第 3 题：计算 P01 与 P02 的距离对比
    with open(OUT_3857, "r", encoding="utf-8-sig", newline="") as f:
        rows_3857 = {r["point_id"]: r for r in csv.DictReader(f)}

    p1 = rows_3857["P01"]
    p2 = rows_3857["P02"]

    d_3857 = math.hypot(
        float(p2["x"]) - float(p1["x"]),
        float(p2["y"]) - float(p1["y"]),
    )

    geod = Geod(ellps="WGS84")
    _, _, d_geod = geod.inv(
        float(p1["lon"]), float(p1["lat"]),
        float(p2["lon"]), float(p2["lat"]),
    )

    diff_pct = (d_3857 - d_geod) / d_geod * 100

    print("转换完成，已生成 CSV 和 3 张对比图。")
    print(f"P01 3857: {p1['x']}, {p1['y']}")
    print(f"P01 4548: ", end="")
    with open(OUT_4548, "r", encoding="utf-8-sig", newline="") as f:
        rows_4548 = {r["point_id"]: r for r in csv.DictReader(f)}
    print(f"{rows_4548['P01']['x']}, {rows_4548['P01']['y']}")
    print(f"P01-P02 3857 距离: {d_3857:.2f} m")
    print(f"P01-P02 Geod 大地线距离: {d_geod:.2f} m")
    print(f"偏差: {diff_pct:.2f}%")


if __name__ == "__main__":
    main()