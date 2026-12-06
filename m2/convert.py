"""hw-m2 第 1 题：points_12.csv 批量转 EPSG:3857 / EPSG:4548

在 m2/ 目录下运行：python convert.py
"""
import csv
import math

from pyproj import Transformer

SRC_FILE = "points_12.csv"
TARGETS = [("points_3857.csv", 3857), ("points_4548.csv", 4548)]
FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]

def main():
    with open(SRC_FILE, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # 一次遍历、同时写两份结果文件
    handles, writers = [], []
    for out_name, _ in TARGETS:
        fh = open(out_name, "w", encoding="utf-8-sig", newline="")
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        handles.append(fh)
        writers.append(w)

    transformers = {}  # 源 EPSG -> {目标 EPSG: Transformer}，兼容 4490 混入
    try:
        for row in rows:
            src_epsg = int(row["epsg"])          # 从列里读，绝不写死 4326
            if src_epsg not in transformers:
                transformers[src_epsg] = {
                    dst: Transformer.from_crs(src_epsg, dst, always_xy=True)
                    for _, dst in TARGETS
                }
            lon, lat = float(row["lon"]), float(row["lat"])

            for (_, dst), w in zip(TARGETS, writers):
                x, y = transformers[src_epsg][dst].transform(lon, lat)
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError(f"{row['point_id']} 结果非有限值 {x},{y}：先查经纬度是否写反")
                w.writerow({
                    "point_id": row["point_id"],
                    "name": row["name"],
                    "type": row["type"],
                    "lon": row["lon"],          # 保留原始字符串，不被浮点格式化污染
                    "lat": row["lat"],
                    "x": f"{x:.2f}",
                    "y": f"{y:.2f}",
                    "source_epsg": src_epsg,
                })
    finally:
        for fh in handles:
            fh.close()

    print(f"完成：{len(rows)} 行 -> " + "、".join(n for n, _ in TARGETS))

if __name__ == "__main__":
    main()