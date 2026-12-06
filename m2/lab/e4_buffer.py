"""Run E4 with the supplied M2-2 data and export the result tables."""

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path, help="Directory containing vector/")
    parser.add_argument("receptor_crs", help="Source CRS for the receptor CSV")
    args = parser.parse_args()

    vector = args.data_root / "vector"
    output = Path(__file__).resolve().parent / "out"
    output.mkdir(exist_ok=True)

    outfalls = gpd.read_file(vector / "outfalls.shp")[["oid", "geometry"]]
    catchments = gpd.read_file(vector / "catchments.gpkg")[["cid", "geometry"]]
    footprint = gpd.read_file(vector / "footprint.geojson")
    redline = gpd.read_file(vector / "redline.geojson")
    mangrove = gpd.read_file(vector / "mangrove.geojson")
    layers = [outfalls, catchments, footprint, redline, mangrove]
    if any(layer.crs is None or layer.crs.to_epsg() != 4548 for layer in layers):
        raise ValueError("Expected all supplied vector layers to use EPSG:4548.")

    source = pd.read_csv(vector / "sensitive.csv")
    points = gpd.points_from_xy(source["lon"], source["lat"])
    receptors = gpd.GeoDataFrame(
        source[["sid", "name"]], geometry=points, crs=args.receptor_crs
    ).to_crs(outfalls.crs)
    print(f"Receptor CSV source CRS used for this run: {args.receptor_crs}")

    for radius in (300, 500):
        buffers = outfalls.copy()
        buffers["geometry"] = buffers.geometry.buffer(radius)
        hits = gpd.sjoin(buffers, receptors, how="inner", predicate="intersects")
        pairs = hits[["sid", "name", "oid"]].sort_values(["sid", "oid"])
        pairs.to_csv(output / f"e4_buffer_{radius}m.csv", index=False, encoding="utf-8-sig")
        print(f"{radius} m: {len(pairs)} pairs")

    project = footprint.union_all()
    overlaps = [
        ("Footprint", project.area),
        ("Redline overlap", project.intersection(redline.union_all()).area),
        ("Mangrove overlap", project.intersection(mangrove.union_all()).area),
    ]
    areas = pd.DataFrame(
        [(name, area / 10000, 100 * area / project.area) for name, area in overlaps],
        columns=["measure", "area_ha", "footprint_pct"],
    )
    areas.to_csv(output / "e4_overlap.csv", index=False, float_format="%.4f")

    joined = gpd.sjoin(outfalls, catchments, how="left", predicate="within")
    counts = joined.groupby("cid").size().reindex(catchments["cid"], fill_value=0)
    counts.sort_index().rename("outfall_count").to_csv(output / "e4_catchments.csv")
    print("Unmatched outfalls:", joined.loc[joined["cid"].isna(), "oid"].tolist())

    nearest_rows = []
    for row in outfalls.itertuples(index=False):
        distances = receptors.distance(row.geometry)
        receptor = receptors.loc[distances.idxmin()]
        nearest_rows.append((row.oid, receptor["sid"], receptor["name"], distances.min()))
    nearest = pd.DataFrame(nearest_rows, columns=["oid", "sid", "name", "distance_m"])
    nearest.to_csv(output / "e4_nearest.csv", index=False, encoding="utf-8-sig", float_format="%.2f")
    print(nearest.loc[nearest["distance_m"].idxmin()].to_string())


if __name__ == "__main__":
    main()
