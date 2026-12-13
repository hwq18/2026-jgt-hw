# -*- coding: utf-8 -*-
"""
M2 第 1 题：批量坐标转换

读 points_12.csv，逐行按 epsg 列确定源坐标系，
一次遍历同时写出 points_3857.csv 与 points_4548.csv。

"""

import csv
import sys
from pathlib import Path

from pyproj import Transformer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = Path(__file__).resolve().parent
SRC_FILE = BASE / "points_12.csv"

# 目标坐标系：只改这里的 dst_epsg 就换一套，脚本本身不用重写
TARGETS = [
    ("EPSG:3857", BASE / "points_3857.csv"),
    ("EPSG:4548", BASE / "points_4548.csv"),
]

FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]


def main():
    if not SRC_FILE.exists():
        sys.exit("找不到源文件：%s" % SRC_FILE)

    # 源文件是 UTF-8 with BOM，必须用 utf-8-sig 读，否则首列名会带上 \ufeff
    with SRC_FILE.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    rows.sort(key=lambda r: r["point_id"])

    # 按 (源, 目标) 缓存 transformer：同一批数据只建一次，混入 4490 也能自动分组
    cache = {}

    def get_transformer(src_epsg, dst_epsg):
        key = (src_epsg, dst_epsg)
        if key not in cache:
            # always_xy=True 不能省，否则 transform() 的顺序是 (lat, lon)
            cache[key] = Transformer.from_crs(src_epsg, dst_epsg, always_xy=True)
        return cache[key]

    # 两份文件同时打开，后面在同一个循环里一起写
    handles = []
    for dst_epsg, path in TARGETS:
        fh = path.open("w", encoding="utf-8-sig", newline="")
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        handles.append((dst_epsg, fh, writer))

    try:
        for row in rows:
            # 源坐标系从 epsg 列读，不写死 4326
            src_epsg_code = row["epsg"].strip()
            src_epsg = "EPSG:%s" % src_epsg_code
            lon = float(row["lon"])
            lat = float(row["lat"])

            for dst_epsg, fh, writer in handles:
                tr = get_transformer(src_epsg, dst_epsg)
                x, y = tr.transform(lon, lat)
                writer.writerow({
                    "point_id": row["point_id"],
                    "name": row["name"],
                    "type": row["type"],
                    "lon": row["lon"],          
                    "lat": row["lat"],
                    "x": "%.2f" % x,            
                    "y": "%.2f" % y,
                    "source_epsg": src_epsg_code,
                })
    finally:
        for _, fh, _ in handles:
            fh.close()

    print("源文件 %s：%d 行" % (SRC_FILE.name, len(rows)))
    for dst_epsg, path in TARGETS:
        print("已写出 %s（%s）" % (path.name, dst_epsg))


if __name__ == "__main__":
    main()