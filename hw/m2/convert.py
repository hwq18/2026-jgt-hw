import csv
from pyproj import Transformer, Geod
import matplotlib.pyplot as plt

INPUT_CSV = "points_12.csv"
OUT_3857 = "points_3857.csv"
OUT_4548 = "points_4548.csv"
OUT_FIELDS = ["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"]


def main():
    rows_all = []
    with open(INPUT_CSV, "r", encoding="utf-8-sig") as f_in:
        reader = csv.DictReader(f_in)
        for row in reader:
            src_epsg = int(row["epsg"])
            lon = float(row["lon"])
            lat = float(row["lat"])
            rows_all.append({
                **row,
                "src_epsg": src_epsg,
                "lon_val": lon,
                "lat_val": lat
            })

    target_list = [
        (OUT_3857, 3857),
        (OUT_4548, 4548)
    ]

    for out_filename, dst_epsg in target_list:
        with open(out_filename, "w", newline="", encoding="utf-8-sig") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=OUT_FIELDS)
            writer.writeheader()
            for r in rows_all:
                trans = Transformer.from_crs(
                    f"EPSG:{r['src_epsg']}",
                    f"EPSG:{dst_epsg}",
                    always_xy=True
                )
                x, y = trans.transform(r["lon_val"], r["lat_val"])
                out_row = {
                    "point_id": r["point_id"],
                    "name": r["name"],
                    "type": r["type"],
                    "lon": r["lon"],
                    "lat": r["lat"],
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "source_epsg": r["src_epsg"]
                }
                writer.writerow(out_row)
    print("✅坐标转换完成，生成 points_3857.csv points_4548.csv")

    plt.figure()
    lons = [r["lon_val"] for r in rows_all]
    lats = [r["lat_val"] for r in rows_all]
    plt.scatter(lons, lats)
    plt.title("EPSG:4326 WGS84 点位")
    plt.xlabel("longitude 经度(度)")
    plt.ylabel("latitude 纬度(度)")
    plt.savefig("compare_4326.png", dpi=150)
    plt.close()

    xs_3857 = []
    ys_3857 = []
    with open(OUT_3857, "r", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        for rr in rd:
            xs_3857.append(float(rr["x"]))
            ys_3857.append(float(rr["y"]))
    plt.figure()
    plt.scatter(xs_3857, ys_3857)
    plt.title("EPSG:3857 Web墨卡托点位")
    plt.xlabel("X(m)")
    plt.ylabel("Y(m)")
    plt.savefig("compare_3857.png", dpi=150)
    plt.close()

    xs_4548 = []
    ys_4548 = []
    with open(OUT_4548, "r", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        for rr in rd:
            xs_4548.append(float(rr["x"]))
            ys_4548.append(float(rr["y"]))
    plt.figure()
    plt.scatter(xs_4548, ys_4548)
    plt.title("EPSG:4548 CGCS2000 3度带117E")
    plt.xlabel("X(m)")
    plt.ylabel("Y(m)")
    plt.savefig("compare_4548.png", dpi=150)
    plt.close()
    print("✅三张对比图 compare_4326/3857/4548.png 已生成")

    p01 = [r for r in rows_all if r["point_id"] == "P01"][0]
    p02 = [r for r in rows_all if r["point_id"] == "P02"][0]
    geod = Geod(ellps="WGS84")
    _, _, dist_geod = geod.inv(
        p01["lon_val"], p01["lat_val"],
        p02["lon_val"], p02["lat_val"]
    )
    import math
    dist_3857 = math.hypot(
        xs_3857[1] - xs_3857[0],
        ys_3857[1] - ys_3857[0]
    )
    bias = dist_3857 - dist_geod
    bias_percent = (bias / dist_geod)*100
    print("\n==== P01-P02距离结果")
    print(f"3857平面距离：{dist_3857:.2f} m")
    print(f"Geod大地线距离：{dist_geod:.2f} m")
    print(f"偏差：{bias:.2f} m，偏差百分比：{bias_percent:.2f} %")


if __name__ == "__main__":
    main()
