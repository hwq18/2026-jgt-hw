import geopandas as gpd
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import shape

mang = gpd.read_file("vector/mangrove.geojson")
geom = mang.union_all()
original_parts = list(geom.geoms)
original_ha = geom.area / 10000

cases = [(20, 0, 0), (20, 10, 10), (60, 0, 0), (60, 30, 30)]

print("case                 cells   area_ha   diff_pct   blocks")
print(f"{'Vector':20} {'-':>5} {original_ha:9.3f} {'-':>10} {len(original_parts):8}")

for res, dx, dy in cases:
    n = 1800 // res
    tr = from_origin(620900 + dx, 2720500 + dy, res, res)
    a = rasterize(
        [(geom, 1)], out_shape=(n, n), transform=tr,
        fill=0, dtype="uint8", all_touched=False,
    )
    cells = int(a.sum())
    area_ha = cells * res * res / 10000
    diff_pct = (area_ha - original_ha) / original_ha * 100
    _, blocks = ndimage.label(a)

    label = f"{res} m, shift {dx} m"
    print(f"{label:20} {cells:5} {area_ha:9.3f} {diff_pct:10.1f} {blocks:8}")

    if (res, dx, dy) == (20, 0, 0):
        back = [
            shape(s)
            for s, _ in shapes(a, mask=(a == 1), transform=tr, connectivity=4)
        ]


def vertex_count(polygons):
    # Count the exterior and interior rings, including each closing coordinate.
    return sum(
        len(p.exterior.coords) + sum(len(ring.coords) for ring in p.interiors)
        for p in polygons
    )


print("\nOriginal: parts =", len(original_parts), "vertices =", vertex_count(original_parts))
print("20 m round trip: parts =", len(back), "vertices =", vertex_count(back))