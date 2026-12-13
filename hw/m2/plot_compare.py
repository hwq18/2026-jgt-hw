"""M2 第 3 题：三套坐标系对比图 + 距离偏差测算

生成 compare_4326.png / compare_3857.png / compare_4548.png，
并计算 P01–P02 在 3857 平面上的欧氏距离与 WGS84 大地线距离的偏差。

运行：python plot_compare.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Geod

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def scatter_plot(xs, ys, ids, xlabel, ylabel, title, out_name):
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    ax.scatter(xs, ys, s=42, color="#D85A30", zorder=3)
    for x, y, pid in zip(xs, ys, ids):
        ax.annotate(pid, (x, y), textcoords="offset points", xytext=(6, 5), fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(BASE_DIR / out_name)
    plt.close(fig)
    print(f"已生成 {out_name}")


def main():
    src = read_rows(BASE_DIR / "points_12.csv")
    rows_3857 = read_rows(BASE_DIR / "points_3857.csv")
    rows_4548 = read_rows(BASE_DIR / "points_4548.csv")

    scatter_plot(
        [float(r["lon"]) for r in src],
        [float(r["lat"]) for r in src],
        [r["point_id"] for r in src],
        "经度 lon (°)",
        "纬度 lat (°)",
        "EPSG:4326 经纬度直接绘制",
        "compare_4326.png",
    )

    scatter_plot(
        [float(r["x"]) for r in rows_3857],
        [float(r["y"]) for r in rows_3857],
        [r["point_id"] for r in rows_3857],
        "x (m)",
        "y (m)",
        "EPSG:3857 Web 墨卡托",
        "compare_3857.png",
    )

    scatter_plot(
        [float(r["x"]) for r in rows_4548],
        [float(r["y"]) for r in rows_4548],
        [r["point_id"] for r in rows_4548],
        "x (m)",
        "y (m)",
        "EPSG:4548 CGCS2000 3 度带 117°E",
        "compare_4548.png",
    )

    def pick(rows, pid):
        return next(r for r in rows if r["point_id"] == pid)

    a, b = pick(rows_3857, "P01"), pick(rows_3857, "P02")
    dx = float(b["x"]) - float(a["x"])
    dy = float(b["y"]) - float(a["y"])
    dist_3857 = (dx * dx + dy * dy) ** 0.5

    p1, p2 = pick(src, "P01"), pick(src, "P02")
    geod = Geod(ellps="WGS84")
    _, _, dist_geod = geod.inv(
        float(p1["lon"]), float(p1["lat"]), float(p2["lon"]), float(p2["lat"])
    )

    ratio = dist_3857 / dist_geod
    print("\n=== P01–P02 距离对比 ===")
    print(f"3857 平面上欧氏距离: {dist_3857:.2f} m")
    print(f"WGS84 大地线距离:    {dist_geod:.2f} m")
    print(f"偏差: {dist_3857 - dist_geod:+.2f} m ({ratio - 1:+.2%})")
    print(f"1/cos(24.6°) ≈ {1 / __import__('math').cos(__import__('math').radians(24.6)):.4f}")


if __name__ == "__main__":
    main()
