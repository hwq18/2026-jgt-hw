from __future__ import annotations

import csv
from math import hypot
from pathlib import Path

import matplotlib.pyplot as plt
from pyproj import Geod, Transformer

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "points_12.csv"
OUT_3857 = BASE / "points_3857.csv"
OUT_4548 = BASE / "points_4548.csv"

FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]
TARGETS = {"3857": "EPSG:3857", "4548": "EPSG:4548"}


def get_transformer(src_epsg: str, dst_crs: str, cache: dict) -> Transformer:
    key = (src_epsg, dst_crs)
    if key not in cache:
        cache[key] = Transformer.from_crs(
            f"EPSG:{src_epsg}", dst_crs, always_xy=True
        )
    return cache[key]


def convert() -> None:
    cache: dict[tuple[str, str], Transformer] = {}

    with (
        SOURCE.open("r", encoding="utf-8-sig", newline="") as fin,
        OUT_3857.open("w", encoding="utf-8-sig", newline="") as f3857,
        OUT_4548.open("w", encoding="utf-8-sig", newline="") as f4548,
    ):
        reader = csv.DictReader(fin)
        required = {"point_id", "name", "type", "lon", "lat", "epsg"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"源文件缺少字段：{sorted(missing)}")

        writers = {
            "3857": csv.DictWriter(f3857, fieldnames=FIELDS),
            "4548": csv.DictWriter(f4548, fieldnames=FIELDS),
        }
        for writer in writers.values():
            writer.writeheader()

        count = 0
        for row in reader:
            src_epsg = row["epsg"].strip()
            if not src_epsg:
                raise ValueError(f"{row['point_id']} 的 epsg 为空")

            lon = float(row["lon"])
            lat = float(row["lat"])
            base = {
                "point_id": row["point_id"],
                "name": row["name"],
                "type": row["type"],
                "lon": row["lon"],
                "lat": row["lat"],
                "source_epsg": src_epsg,
            }

            for code, dst_crs in TARGETS.items():
                transformer = get_transformer(src_epsg, dst_crs, cache)
                x, y = transformer.transform(lon, lat)
                out = dict(base)
                out["x"] = f"{x:.2f}"
                out["y"] = f"{y:.2f}"
                writers[code].writerow(out)

            count += 1

    print(f"转换完成：{count} 个点 -> {OUT_3857.name}, {OUT_4548.name}")


def plot_points(
    csv_path: Path,
    x_field: str,
    y_field: str,
    output: Path,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    xs = [float(row[x_field]) for row in rows]
    ys = [float(row[y_field]) for row in rows]

    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.scatter(xs, ys, s=55, alpha=0.85)
    for row, x, y in zip(rows, xs, ys):
        ax.annotate(
            row["point_id"],
            (x, y),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"已出图：{output.name}")


def report_distance() -> None:
    with OUT_3857.open("r", encoding="utf-8-sig", newline="") as f:
        projected = {row["point_id"]: row for row in csv.DictReader(f)}
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
        original = {row["point_id"]: row for row in csv.DictReader(f)}

    a, b = projected["P01"], projected["P02"]
    grid_distance = hypot(
        float(b["x"]) - float(a["x"]),
        float(b["y"]) - float(a["y"]),
    )

    sa, sb = original["P01"], original["P02"]
    geod = Geod(ellps="WGS84")
    _, _, geod_distance = geod.inv(
        float(sa["lon"]), float(sa["lat"]),
        float(sb["lon"]), float(sb["lat"]),
    )

    bias = (grid_distance - geod_distance) / geod_distance * 100
    print(
        "P01-P02 3857网格距离 = "
        f"{grid_distance:.2f} m; Geod大地线 = {geod_distance:.2f} m; "
        f"偏差 = {bias:+.2f}%"
    )


def main() -> None:
    convert()

    plot_points(
        SOURCE, "lon", "lat",
        BASE / "compare_4326.png",
        "EPSG:4326 - source geographic coordinates",
        "Longitude (degree)", "Latitude (degree)",
    )
    plot_points(
        OUT_3857, "x", "y",
        BASE / "compare_3857.png",
        "EPSG:3857 - Web Mercator",
        "Easting x (m)", "Northing y (m)",
    )
    plot_points(
        OUT_4548, "x", "y",
        BASE / "compare_4548.png",
        "EPSG:4548 - CGCS2000 3-degree GK zone 39",
        "Easting x (m)", "Northing y (m)",
    )

    report_distance()


if __name__ == "__main__":
    main()
