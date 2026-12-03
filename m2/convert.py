# -*- coding: utf-8 -*-
"""批量坐标转换：points_12.csv -> points_3857.csv / points_4548.csv

同一次遍历产生两份结果，只换目标坐标系；源坐标系从 epsg 列读取，不写死。
"""
import csv
from pathlib import Path

from pyproj import Transformer

HERE = Path(__file__).resolve().parent
SRC = HERE / "points_12.csv"

# 目标坐标系：文件名 -> EPSG 代码
TARGETS = {
    "points_3857.csv": 3857,
    "points_4548.csv": 4548,
}

OUT_FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]


def main():
    with SRC.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # 目标坐标系 -> 已写出数据的行；transformer 按 (src, dst) 缓存，避免重复构造
    buckets = {name: [] for name in TARGETS}
    transformers = {}

    for row in rows:
        src_epsg = int(row["epsg"])          # 必须先读 epsg 列，下一批数据可能混入 4490
        lon = float(row["lon"])
        lat = float(row["lat"])

        for name, dst_epsg in TARGETS.items():
            key = (src_epsg, dst_epsg)
            if key not in transformers:
                transformers[key] = Transformer.from_crs(
                    f"EPSG:{src_epsg}", f"EPSG:{dst_epsg}", always_xy=True
                )
            x, y = transformers[key].transform(lon, lat)
            buckets[name].append(
                {
                    "point_id": row["point_id"],
                    "name": row["name"],
                    "type": row["type"],
                    "lon": row["lon"],       # 保留原始字符串，不被转换值覆盖
                    "lat": row["lat"],
                    "x": f"{x:.2f}",
                    "y": f"{y:.2f}",
                    "source_epsg": src_epsg,
                }
            )

    for name, data in buckets.items():
        with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
            writer.writeheader()
            writer.writerows(data)
        print(f"{name}: {len(data)} 行")


if __name__ == "__main__":
    main()
