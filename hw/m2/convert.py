"""M2 第 1 题：批量坐标转换

从 points_12.csv 读取点位，按每行的 epsg 列确定源坐标系，
一次遍历同时生成 EPSG:3857 与 EPSG:4548 两份投影坐标 CSV。

运行：python convert.py
"""

import csv
from pathlib import Path

from pyproj import Transformer

BASE_DIR = Path(__file__).resolve().parent
SRC_FILE = BASE_DIR / "points_12.csv"

# 目标坐标系：文件名 -> EPSG 代码
TARGETS = {
    "points_3857.csv": 3857,
    "points_4548.csv": 4548,
}

# 输出列顺序固定，不可更改
FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]


def main():
    with open(SRC_FILE, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise SystemExit("源文件为空")

    # 缓存 Transformer，避免重复创建
    transformers = {}
    results = {name: [] for name in TARGETS}

    for row in rows:
        src_epsg = int(row["epsg"])
        lon = float(row["lon"])
        lat = float(row["lat"])

        for out_name, dst_epsg in TARGETS.items():
            key = (src_epsg, dst_epsg)
            if key not in transformers:
                transformers[key] = Transformer.from_crs(
                    src_epsg, dst_epsg, always_xy=True
                )
            x, y = transformers[key].transform(lon, lat)

            results[out_name].append(
                {
                    "point_id": row["point_id"],
                    "name": row["name"],
                    "type": row["type"],
                    "lon": row["lon"],   # 保留原始值，便于对照
                    "lat": row["lat"],
                    "x": f"{x:.2f}",
                    "y": f"{y:.2f}",
                    "source_epsg": src_epsg,
                }
            )

    for out_name, data in results.items():
        with open(BASE_DIR / out_name, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(data)
        print(f"已生成 {out_name}：{len(data)} 行数据")


if __name__ == "__main__":
    main()
