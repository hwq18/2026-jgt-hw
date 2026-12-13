# -*- coding: utf-8 -*-
"""M2-3 随堂实操 A：把一个经纬度算成瓦片号。

只用标准库，不需要装任何东西。

    python calc_tile.py
    python calc_tile.py --lon 118.152340 --lat 24.638190 --z 15

输出里会给出：
    x、y            —— 该层级下第几张瓦片（XYZ 约定，y 自北向南）
    TMS 的 y        —— OGC 旧约定，y = 2^z - 1 - y
    标准 XYZ 路径    —— /{z}/{x}/{y}.png
    天地图地址       —— 把 tk 换成自己的密钥就能直接在浏览器打开
    经纬度范围       —— 这张瓦片盖住了哪一块地
"""
import argparse
import math


def lonlat_to_tile(lon, lat, z):
    """经纬度 → 瓦片行列号（Web 墨卡托，XYZ 约定）。"""
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    r = math.radians(lat)
    y = int((1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi) / 2.0 * n)
    return x, y


def tile_to_lonlat(x, y, z):
    """瓦片行列号 → 该瓦片左上角经纬度（用来核对范围）。"""
    n = 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2.0 * y / n))))
    return lon, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lon", type=float, default=118.207476, help="项目区中心的经度")
    ap.add_argument("--lat", type=float, default=24.579828, help="项目区中心的纬度")
    ap.add_argument("--z", type=int, default=15, help="层级，试着改成 13、14、16 再跑")
    ap.add_argument("--tk", default="你的天地图密钥", help="天地图密钥，没有就保留默认")
    a = ap.parse_args()

    x, y = lonlat_to_tile(a.lon, a.lat, a.z)
    y_tms = 2 ** a.z - 1 - y
    lon0, lat0 = tile_to_lonlat(x, y, a.z)
    lon1, lat1 = tile_to_lonlat(x + 1, y + 1, a.z)

    print("=" * 58)
    print("经纬度      %.6f, %.6f" % (a.lon, a.lat))
    print("层级 z      %d" % a.z)
    print("瓦片号      x = %d,  y = %d        ← XYZ 约定，y 自北向南" % (x, y))
    print("TMS 的 y    y = %d                 ← OGC 旧约定，别混用" % y_tms)
    print("标准路径    /%d/%d/%d.png" % (a.z, x, y))
    print("覆盖范围    %.6f ~ %.6f E ／ %.6f ~ %.6f N" % (lon0, lon1, lat1, lat0))
    print("瓦片边长    %.0f m（按 24.6°N 折算，不是 3857 米）"
          % (156543.03392804097 * math.cos(math.radians(a.lat)) / 2 ** a.z * 256))
    print("-" * 58)
    print("天地图影像（把 tk 换成自己的密钥，粘到浏览器）：")
    print("https://t0.tianditu.gov.cn/img_w/wmts?SERVICE=WMTS&REQUEST=GetTile"
          "&VERSION=1.0.0&LAYER=img&STYLE=default&TILEMATRIXSET=w"
          "&FORMAT=tiles&TILEMATRIX=%d&TILEROW=%d&TILECOL=%d&tk=%s"
          % (a.z, y, x, a.tk))
    print("=" * 58)
    print("自检：z=15 应该是 x=27143, y=14074；z=13 应该是 x=6785, y=3518。")
    print("对不上，八成是经度纬度写反了 —— 厦门经度 118 开头，纬度 24 开头。")
    print("这个点就是实操 B 切出来的那套瓦片的中心，算完可以直接去看目录。")


if __name__ == "__main__":
    main()
