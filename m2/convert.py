import csv
from pathlib import Path

from pyproj import Transformer


DIRECTORY = Path(__file__).resolve().parent
TARGETS = (3857, 4548)
SOURCE_FIELDS = ("point_id", "name", "type", "lon", "lat")
OUTPUT_FIELDS = (*SOURCE_FIELDS, "x", "y", "source_epsg")


def main():
    transformers = {}
    results = {target: [] for target in TARGETS}

    with (DIRECTORY / "points_12.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            source_epsg = int(row["epsg"])
            lon = float(row["lon"])
            lat = float(row["lat"])
            original = {field: row[field] for field in SOURCE_FIELDS}

            for target in TARGETS:
                key = (source_epsg, target)
                if key not in transformers:
                    transformers[key] = Transformer.from_crs(source_epsg, target, always_xy=True)

                x, y = transformers[key].transform(lon, lat, errcheck=True)
                results[target].append({
                    **original,
                    "x": f"{x:.2f}",
                    "y": f"{y:.2f}",
                    "source_epsg": source_epsg,
                })

    for target in TARGETS:
        path = DIRECTORY / f"points_{target}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            writer.writerows(results[target])


if __name__ == "__main__":
    main()
