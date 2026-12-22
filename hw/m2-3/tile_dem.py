# -*- coding: utf-8 -*-
"""M2-3 随堂实操 B：把一份 DEM 切成 Web 墨卡托瓦片。

    python tile_dem.py --src raster/dem_20m.tif --zmin 13 --zmax 17

产出：
    tiles/{z}/{x}/{y}.png     —— 256 × 256，标准 XYZ 目录结构
    tiles/_meta.json          —— 本次切图的范围与层级

顺带把账算给你看：
    z=13 一张瓦片盖 4.4 km，源数据 20 m，一个源像元显示 1.15 px —— 正好 1:1；
    z=15 一张 1.1 km，同 20 m 被放大到 4.6 px —— 已经糊了；
    z=17 一张 278 m，一个源像元铺成 18 px —— 全是插值。
"""
import argparse
import json
import math
import os
import sysconfig

import numpy as np

# 本机 PROJ_LIB 常被 PostgreSQL 抢走（旧 proj.db 会直接报 LAYOUT.VERSION），
# 必须在 import rasterio 之前把它指回 rasterio 自带的 proj_data。
import importlib.util
_spec = importlib.util.find_spec("rasterio")
_pkgdir = os.path.dirname(_spec.origin) if _spec and _spec.origin else os.path.join(sysconfig.get_paths()["purelib"], "rasterio")
_proj = os.path.join(_pkgdir, "proj_data")
if os.path.isdir(_proj):
    os.environ["PROJ_LIB"] = _proj
    os.environ["PROJ_DATA"] = _proj

import rasterio
import rasterio.warp
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from PIL import Image

R = 20037508.342789244  # Web 墨卡托半边世界，单位是「3857 米」
SIZE = 256


def tile_bbox(z, x, y):
    """瓦片在 EPSG:3857 里的范围 —— 注意这四个数是 3857 米，不是地面米。"""
    span = 2 * R / (2 ** z)
    west = -R + x * span
    north = R - y * span
    return west, north - span, west + span, north


def fill_nearest(a, iters=12):
    """把 NoData 用四周的有效值一层层填掉，算梯度时边界才不会跳。"""
    f = a.copy()
    for _ in range(iters):
        if not np.isnan(f).any():
            break
        pad = np.pad(f, 1, mode="edge")
        nb = np.nanmean(np.stack([pad[:-2, 1:-1], pad[2:, 1:-1],
                                  pad[1:-1, :-2], pad[1:-1, 2:]]), axis=0)
        f = np.where(np.isnan(f), nb, f)
    return f


def make_shade(dem):
    """整幅算晕渲，不按瓦片算 —— 按瓦片算的话，边界上的单侧差分一定拼出网格线。"""
    zn = np.where(dem > -9000, dem, np.nan)
    gy, gx = np.gradient(fill_nearest(zn))
    return np.clip(0.84 + (-gx * 0.9 - gy * 0.9) * 1.4, 0.76, 1.10).astype("float32")


def colorize(dem, vmin, vmax, shade=None):
    """高程 → RGB：低处墨绿、高处米黄，叠上晕渲；NoData 刷浅米，和幻灯片底色一致。"""
    zn = np.where(dem > -9000, dem, np.nan)
    t = np.clip((zn - vmin) / max(vmax - vmin, 1e-6), 0, 1)

    c0 = np.array([47, 93, 80], dtype=float)      # #2F5D50
    c1 = np.array([143, 169, 140], dtype=float)   # #8FA98C
    c2 = np.array([232, 220, 191], dtype=float)   # #E8DCBF
    rgb = np.zeros(dem.shape + (3,), dtype=float)
    lo = t <= 0.5
    rgb[lo] = c0 + (c1 - c0) * (t[lo] / 0.5)[..., None]
    hi = ~lo
    rgb[hi] = c1 + (c2 - c1) * ((t[hi] - 0.5) / 0.5)[..., None]

    if shade is not None:
        rgb = rgb * np.asarray(shade)[..., None]
    rgb = np.nan_to_num(rgb, nan=0.0)
    out = np.clip(rgb, 0, 255).astype(np.uint8)
    # NoData 连同外沿一圈一起涂浅米：不然填充值算出的梯度会在洞边描一道深绿
    nd = np.isnan(zn)
    ndp = np.pad(nd, 1, constant_values=False)
    nd = ndp[:-2, 1:-1] | ndp[2:, 1:-1] | ndp[1:-1, :-2] | ndp[1:-1, 2:]
    out[nd] = (242, 237, 226)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="raster/dem_20m.tif")
    ap.add_argument("--zmin", type=int, default=13)
    ap.add_argument("--zmax", type=int, default=17)
    ap.add_argument("--out", default="tiles")
    ap.add_argument("--vmin", type=float, default=0.0)
    ap.add_argument("--vmax", type=float, default=6.5)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    meta = {"src": os.path.basename(a.src), "levels": {}, "vmin": a.vmin, "vmax": a.vmax}
    total = 0
    dst_crs = CRS.from_epsg(3857)

    with rasterio.open(a.src) as src:
        band = src.read(1)
        src_T, src_crs = src.transform, src.crs
        # src.bounds 是源坐标系（4548）的米，算瓦片号前必须先转到 3857
        w, s, e, n = rasterio.warp.transform_bounds(src_crs, dst_crs, *src.bounds)
        print("源数据 %s  %s  %dx%d  %.0f m" % (a.src, src_crs, src.width, src.height,
                                               src.res[0]))
        print("在 3857 里的范围：%.0f, %.0f ~ %.0f, %.0f" % (w, s, e, n))

        # 整幅落到 3857 的 4 m 网格：比源细一档，缩放时不至于立刻锯齿；晕渲也在这张图上一次算完
        res = 4.0
        T3857, W, H = rasterio.warp.calculate_default_transform(
            src_crs, dst_crs, src.width, src.height, *src.bounds, resolution=res)
        dem = np.full((H, W), -9999.0, dtype="float32")
        rasterio.warp.reproject(
            source=band, destination=dem,
            src_transform=src_T, src_crs=src_crs,
            dst_transform=T3857, dst_crs=dst_crs,
            resampling=Resampling.bilinear, dst_nodata=-9999.0)
        shade_full = make_shade(dem)
        print("工作网格 %d × %d（%.0f m）" % (W, H, res))

        def warp(plane, z, x, y):
            """把整幅平面投到某张瓦片的 256 × 256 网格上。"""
            bb = tile_bbox(z, x, y)
            dT = from_bounds(bb[0], bb[1], bb[2], bb[3], SIZE, SIZE)
            dst = np.full((SIZE, SIZE), -9999.0, dtype="float32")
            rasterio.warp.reproject(
                source=plane, destination=dst,
                src_transform=T3857, src_crs=dst_crs,
                dst_transform=dT, dst_crs=dst_crs,
                resampling=Resampling.bilinear, dst_nodata=-9999.0)
            return dst

        for z in range(a.zmin, a.zmax + 1):
            span = 2 * R / (2 ** z)
            x0 = int((w + R) // span)
            x1 = int((e + R) // span)
            y0 = int((R - n) // span)
            y1 = int((R - s) // span)
            cnt = 0
            for x in range(x0, x1 + 1):
                d = os.path.join(a.out, str(z), str(x))
                os.makedirs(d, exist_ok=True)
                for y in range(y0, y1 + 1):
                    arr = warp(dem, z, x, y)
                    sh = warp(shade_full, z, x, y)
                    Image.fromarray(colorize(arr, a.vmin, a.vmax, sh)).save(
                        os.path.join(d, "%d.png" % y))
                    cnt += 1
            ground = 156543.03392804097 * math.cos(math.radians(24.6)) / 2 ** z
            meta["levels"][str(z)] = {"x": [x0, x1], "y": [y0, y1], "count": cnt}
            print("z=%2d  x %d—%d  y %d—%d  共 %3d 张  地面分辨率 %6.2f m/px  "
                  "一瓦片 %.0f m" % (z, x0, x1, y0, y1, cnt, ground, ground * 256))
            total += cnt

    with open(os.path.join(a.out, "_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("-" * 56)
    print("共 %d 张，写到 %s/  ——  接着 python -m http.server 8000" % (total, a.out))
    print("浏览器打开 http://localhost:8000/viewer/")


if __name__ == "__main__":
    main()
