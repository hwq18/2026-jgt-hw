# -*- coding: utf-8 -*-
"""
hw-m2 第 1 题：批量坐标转换
把 points_12.csv 中的点位从源坐标系（读 epsg 列）批量转成两套投影坐标：
  - points_3857.csv  Web 墨卡托 EPSG:3857（网页地图用）
  - points_4548.csv  CGCS2000 3 度带 117E EPSG:4548（厦门本地量算用）
两份输出由同一次遍历产生，只是目标坐标系不同。
用法：在 hw/m2/ 目录下运行  python convert.py
"""

import csv
import os

from pyproj import CRS, Transformer

# 目标坐标系：换/加坐标系只需改这张表，主流程不用动
TARGETS = {
    "3857": CRS.from_epsg(3857),  # Web 墨卡托
    "4548": CRS.from_epsg(4548),  # CGCS2000 3 度带 117E
}

# 输出固定 8 列，顺序不变
OUT_FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_CSV = os.path.join(HERE, "points_12.csv")


def build_transformers(src_epsg):
    """按源 EPSG 建立到各目标坐标系的 Transformer（always_xy=True 保证 lon,lat 顺序）"""
    src = CRS.from_epsg(int(src_epsg))
    return {
        code: Transformer.from_crs(src, tgt, always_xy=True)
        for code, tgt in TARGETS.items()
    }


def main():
    # 每个目标坐标系一个输出文件句柄 + DictWriter
    writers = {}
    files = {}
    for code in TARGETS:
        path = os.path.join(HERE, f"points_{code}.csv")
        f = open(path, "w", newline="", encoding="utf-8-sig")  # UTF-8 with BOM
        files[code] = f
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        w.writeheader()
        writers[code] = w

    n = 0
    with open(SRC_CSV, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # 按源坐标系缓存 Transformer，遇到不同 epsg 自动切换（下一批混入 4490 也能跑）
        transformers = None
        current_epsg = None

        for row in reader:
            src_epsg = row["epsg"].strip()  # 从列里读源坐标系，不写死
            if src_epsg != current_epsg:
                transformers = build_transformers(src_epsg)
                current_epsg = src_epsg

            lon = float(row["lon"])
            lat = float(row["lat"])

            # 同一次遍历，逐个目标坐标系转换并写出
            for code, transformer in transformers.items():
                x, y = transformer.transform(lon, lat)
                writers[code].writerow({
                    "point_id": row["point_id"],
                    "name": row["name"],
                    "type": row["type"],
                    "lon": row["lon"],        # 原始值保留，便于对照
                    "lat": row["lat"],
                    "x": f"{x:.2f}",          # 保留 2 位小数（米）
                    "y": f"{y:.2f}",
                    "source_epsg": src_epsg,
                })
            n += 1

    for f in files.values():
        f.close()
    print(f"完成：{n} 个点位 -> points_3857.csv, points_4548.csv")


if __name__ == "__main__":
    main()
