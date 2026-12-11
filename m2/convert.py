# 按照CSV规则自动解析
import csv
import matplotlib.pyplot as plt
# 解决文件在哪问题
from pathlib import Path
from pyproj import Transformer

# HERE = C:\Users\48570\Desktop\practice-jgt\m2
HERE = Path(__file__).resolve().parent

with open(HERE / "points_12.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

out_3857 = HERE / "points_3857.csv"
out_4548 = HERE / "points_4548.csv"

transformer_3827 = {}
transformer_4548 = {}

with open(out_3857, "w", encoding="utf-8-sig", newline="") as f3857, \
        open(out_4548, "w", encoding="utf-8-sig", newline="") as f4548:
    writer_3857 = csv.writer(f3857)
    writer_4548 = csv.writer(f4548)
    writer_3857.writerow(["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"])
    writer_4548.writerow(["point_id", "name", "type", "lon", "lat", "x", "y", "source_epsg"])
    for row in rows:
        s_epsg = row["epsg"]
        if s_epsg not in transformer_3827:
            transformer_3827[s_epsg] = Transformer.from_crs(s_epsg, 3857, always_xy=True)
        if s_epsg not in transformer_4548:
            transformer_4548[s_epsg] = Transformer.from_crs(s_epsg, 4548, always_xy=True)
        lon = float(row["lon"])
        lat = float(row["lat"])
        x, y = transformer_3827[s_epsg].transform(lon, lat)
        x1, y1 = transformer_4548[s_epsg].transform(lon, lat)
        writer_3857.writerow([
            row["point_id"], row["name"], row["type"],
            row["lon"], row["lat"], f"{x:.2f}", f"{y:.2f}", row["epsg"]
        ])
        writer_4548.writerow([
            row["point_id"], row["name"], row["type"],
            row["lon"], row["lat"], f"{x1:.2f}", f"{y1:.2f}", row["epsg"]
        ])

# compare_4326
ids = [row["point_id"] for row in rows]
lon = [float(row["lon"]) for row in rows]
lat = [float(row["lat"]) for row in rows]

plt.figure(figsize=(6, 6))
plt.scatter(lon, lat, s=30, c="tab:blue")

for i, pid in enumerate(ids):
    plt.annotate(pid, (lon[i], lat[i]), textcoords="offset points", xytext=(4, 4), fontsize=8)

plt.xlabel("Longitude (°)")
plt.ylabel("Latitude (°)")
plt.title("EPSG:4326 (lon/lat)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(HERE / "compare_4326.png", dpi=200)
plt.close()

# compare_3857
with open(HERE / "points_3857.csv", encoding="utf-8-sig", newline="") as f:
    rows_3857 = list(csv.DictReader(f))

ids = [row["point_id"] for row in rows_3857]
x = [float(row["x"]) for row in rows_3857]
y = [float(row["y"]) for row in rows_3857]

plt.figure(figsize=(6, 6))
plt.scatter(x, y, s=30, c="tab:blue")

for i, pid in enumerate(ids):
    plt.annotate(pid, (x[i], y[i]), textcoords="offset points", xytext=(4, 4), fontsize=8)

plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("EPSG:3857 (m)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(HERE / "compare_3857.png", dpi=200)
plt.close()

# compare_4548
with open(HERE / "points_4548.csv", encoding="utf-8-sig", newline="") as f:
    rows_4548 = list(csv.DictReader(f))

ids = [row["point_id"] for row in rows_4548]
x = [float(row["x"]) for row in rows_4548]
y = [float(row["y"]) for row in rows_4548]

plt.figure(figsize=(6, 6))
plt.scatter(x, y, s=30, c="tab:blue")

for i, pid in enumerate(ids):
    plt.annotate(pid, (x[i], y[i]), textcoords="offset points", xytext=(4, 4), fontsize=8)

plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("EPSG:4548 (m)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(HERE / "compare_4548.png", dpi=200)
plt.close()