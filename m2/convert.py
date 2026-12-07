#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""M2 第 1 题：把 points_12.csv 批量转到 EPSG:3857 与 EPSG:4548。

约定：
  * 源坐标系逐行从 epsg 列读取，不写死 4326（下一批数据会混入 4490）；
  * 用 pyproj 逐行转换，不把坐标抄进代码；
  * 一次遍历同时产出两份 CSV，列名与顺序固定为 8 列；
  * x / y 保留 2 位小数（米），lon / lat 保留原始值便于对照；
  * 输出 UTF-8 with BOM。

用法：在本目录下 `python convert.py`；可重复运行，结果一致。
"""

from __future__ import annotations

import csv
from pathlib import Path

from pyproj import Transformer

BASE_DIR = Path(__file__).resolve().parent
SRC_PATH = BASE_DIR / "points_12.csv"

# 目标坐标系：Web 墨卡托（网页地图）与 CGCS2000 3 度带 117°E（本地量算）
TARGETS = (3857, 4548)

FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]


def load_rows(path: Path) -> list[dict[str, str]]:
    """读取源 CSV。源文件带 BOM，必须用 utf-8-sig 打开。"""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"源文件没有数据行：{path}")
    return rows


def write_rows(path: Path, records: list[dict[str, object]]) -> None:
    """按 FIELDS 固定顺序写出，编码 utf-8-sig 让 Excel 双击不乱码。"""
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    rows = load_rows(SRC_PATH)

    # 同一 (源, 目标) 只建一次 Transformer；转换仍是一行一行做。
    cache: dict[tuple[int, int], Transformer] = {}

    def transformer_for(src_epsg: int, dst_epsg: int) -> Transformer:
        key = (src_epsg, dst_epsg)
        if key not in cache:
            # always_xy=True：强制按 (x=东, y=北) 工作，避免 4548 的 (北, 东) 轴序陷阱
            cache[key] = Transformer.from_crs(src_epsg, dst_epsg, always_xy=True)
        return cache[key]

    results: dict[int, list[dict[str, object]]] = {dst: [] for dst in TARGETS}

    for row in rows:
        src_epsg = int(row["epsg"])          # ← 关键：先读 epsg 列再决定源坐标系
        lon = float(row["lon"])
        lat = float(row["lat"])
        for dst_epsg in TARGETS:
            x, y = transformer_for(src_epsg, dst_epsg).transform(lon, lat)
            results[dst_epsg].append(
                {
                    "point_id": row["point_id"],
                    "name": row["name"],
                    "type": row["type"],
                    "lon": row["lon"],       # 原值，不参与转换
                    "lat": row["lat"],
                    "x": f"{x:.2f}",
                    "y": f"{y:.2f}",
                    "source_epsg": src_epsg,
                }
            )

    for dst_epsg in TARGETS:
        out_path = BASE_DIR / f"points_{dst_epsg}.csv"
        write_rows(out_path, results[dst_epsg])
        print(f"已写出 {out_path.name}：1 行表头 + {len(results[dst_epsg])} 行数据")

    # 顺带把 P01 打出来，方便和作业里的抽查值对照
    first = {dst: results[dst][0] for dst in TARGETS}
    print(
        "P01 自检："
        + "  ".join(
            f"{dst} -> ({first[dst]['x']}, {first[dst]['y']})" for dst in TARGETS
        )
    )


if __name__ == "__main__":
    main()
