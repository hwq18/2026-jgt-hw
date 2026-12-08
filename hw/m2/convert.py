# -*- coding: utf-8 -*-
"""
批量坐标转换：points_12.csv -> points_3857.csv + points_4548.csv

做法：一次遍历源 CSV，逐行转成两套投影坐标，同时写入两个文件。
源坐标系从每行的 epsg 列读取（以后混入 4490 也不用改代码）。
"""

import csv
from pyproj import Transformer

SRC_FILE = "points_12.csv"
TARGETS = {
    3857: "points_3857.csv",   # Web 墨卡托
    4548: "points_4548.csv",   # CGCS2000 3 度带 117°E
}
FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]

# 同一个源坐标系只建一次 Transformer，避免每行都新建
transformers = {}


def get_transformer(src_epsg, dst_epsg):
    key = (src_epsg, dst_epsg)
    if key not in transformers:
        transformers[key] = Transformer.from_crs(src_epsg, dst_epsg, always_xy=True)
    return transformers[key]


def main():
    with open(SRC_FILE, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    # 先把两个输出文件都打开，遍历一次写两份
    writers = {}
    files = {}
    for dst_epsg, out_name in TARGETS.items():
        f_out = open(out_name, "w", encoding="utf-8-sig", newline="")
        files[dst_epsg] = f_out
        writer = csv.DictWriter(f_out, fieldnames=FIELDS)
        writer.writeheader()
        writers[dst_epsg] = writer

    for row in rows:
        lon = float(row["lon"])
        lat = float(row["lat"])
        src_epsg = int(row["epsg"])  # 关键：从列里读，不写死 4326

        for dst_epsg, writer in writers.items():
            tf = get_transformer(src_epsg, dst_epsg)
            x, y = tf.transform(lon, lat)
            writer.writerow({
                "point_id": row["point_id"],
                "name": row["name"],
                "type": row["type"],
                "lon": row["lon"],
                "lat": row["lat"],
                "x": f"{x:.2f}",
                "y": f"{y:.2f}",
                "source_epsg": src_epsg,
            })

    for f_out in files.values():
        f_out.close()

    print(f"共转换 {len(rows)} 个点，已生成：")
    for dst_epsg, out_name in TARGETS.items():
        print(f"  {out_name}  (EPSG:{dst_epsg})")


if __name__ == "__main__":
    main()
