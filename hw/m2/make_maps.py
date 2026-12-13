# -*- coding: utf-8 -*-
"""
M2 第 3 题：同一批 12 个点在 4326 / 3857 / 4548 下的对比图

4326 图直接取 points_12.csv 的 lon / lat；
3857、4548 图读第 1 题产出的两份 CSV 里的 x / y。

"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = Path(__file__).resolve().parent

plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

TYPE_ORDER = ["水质断面", "湖库点位", "湿地样方", "空气站", "入河排口", "入海排口"]
COLORS = dict(zip(TYPE_ORDER, ["#1f77b4", "#2ca02c", "#9467bd",
                               "#ff7f0e", "#8c564b", "#d62728"]))


def read_csv(name):
    with (BASE / name).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def draw(rows, xkey, ykey, title, xlabel, ylabel, outname):
    fig, ax = plt.subplots(figsize=(7.4, 6.4), dpi=160)

    for t in TYPE_ORDER:
        pts = [r for r in rows if r["type"] == t]
        if not pts:
            continue
        ax.scatter([float(p[xkey]) for p in pts],
                   [float(p[ykey]) for p in pts],
                   s=46, color=COLORS[t], edgecolor="white",
                   linewidth=0.8, label=t, zorder=3)

    for r in rows:
        ax.annotate(r["point_id"], (float(r[xkey]), float(r[ykey])),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color="#444444", zorder=4)

    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7, zorder=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.ticklabel_format(style="plain", axis="both")
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=9, frameon=False, title="点位类型", title_fontsize=9)

    fig.tight_layout()
    fig.savefig(BASE / outname, bbox_inches="tight")
    plt.close(fig)
    print("已写出", outname)


def main():
    src = read_csv("points_12.csv")
    p3857 = read_csv("points_3857.csv")
    p4548 = read_csv("points_4548.csv")

    draw(src, "lon", "lat",
         "EPSG:4326 地理坐标系（经纬度，单位：度）",
         "经度 lon (°)", "纬度 lat (°)", "compare_4326.png")

    draw(p3857, "x", "y",
         "EPSG:3857 Web 墨卡托（单位：米）",
         "x (m)", "y (m)", "compare_3857.png")

    draw(p4548, "x", "y",
         "EPSG:4548 CGCS2000 3 度带 117°E（单位：米）",
         "x (m)", "y (m)", "compare_4548.png")


if __name__ == "__main__":
    main()