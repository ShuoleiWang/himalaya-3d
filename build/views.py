"""给沿线名山各找一个看得见山体、前景不挡的机位，打印成 src/scene.js 里的写法。

做法：在山顶周围按方位和距离撒候选点，机位高度取"山顶下 900 m"和"脚下地面上 1500 m"里较高的一个，
视线落在山顶下 700 m。沿视线每隔一小段量一次离地高度，最小值就是这个机位的净空。
净空够（≥ 250 m）的候选里，优先朝阳的一侧（影像里太阳在南偏东，约 160°），其次净空大的、距离适中的。

用法：python views.py [--tiles tiles]
"""
import argparse
import math
import os
import sys
from functools import lru_cache

import numpy as np

import tiling as T

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
Z = 10                      # 用 10 级地形瓦片（约 150 m 一个点），找机位足够
# 名称, 山顶经度, 纬度, 海拔
PEAKS = [
    ("南迦帕尔巴特", 74.5892, 35.2375, 8126),
    ("努恩峰", 76.0210, 33.9810, 7135),
    ("楠达德维", 79.9708, 30.3758, 7816),
    ("冈仁波齐", 81.3119, 31.0672, 6638),
    ("纳木那尼", 81.2978, 30.4381, 7694),
    ("道拉吉里", 83.4931, 28.6967, 8167),
    ("安纳布尔纳", 83.8203, 28.5961, 8091),
    ("马纳斯卢", 84.5597, 28.5497, 8163),
    ("希夏邦马", 85.7792, 28.3525, 8027),
    ("卓奥友", 86.6608, 28.0942, 8188),
    ("珠穆朗玛", 86.9250, 27.9881, 8849),
    ("珠峰北坡", 86.9250, 27.9881, 8849),
    ("马卡鲁", 87.0889, 27.8897, 8485),
    ("干城章嘉", 88.1475, 27.7025, 8586),
    ("绰莫拉日", 89.2744, 27.8269, 7326),
    ("库拉岗日", 90.6150, 28.2280, 7538),
    ("南迦巴瓦", 95.0553, 29.6306, 7782),
]
# 个别山指定从哪一侧看（方位 = 机位在山顶的哪个方向，度）
SIDE = {"珠穆朗玛": (200, 245), "珠峰北坡": (345, 5), "冈仁波齐": (150, 230), "希夏邦马": (300, 60), "纳木那尼": (330, 60)}
# 个别山指定距离（公里）和机位离地高度（米）。冈仁波齐只比四周高出约 1800 m，得靠近看
NEAR = {"冈仁波齐": ((8, 10, 12, 14), 1000, 11)}


@lru_cache(maxsize=400)
def tile(x, y, root):
    p = T.tile_path(root, "dem", Z, x, y)
    return T.decode_dem(open(p, "rb").read()) if os.path.exists(p) else None


def ground(lon, lat, root):
    mx, my = T.lonlat_to_merc(lon, lat)
    s = T.tile_size(Z)
    fx, fy = (mx + T.MERC) / s, (T.MERC - my) / s
    h = tile(int(fx), int(fy), root)
    if h is None:
        return None
    u, v = (fx - int(fx)) * 256, (fy - int(fy)) * 256
    i, j = min(255, int(u)), min(255, int(v))
    u, v = u - i, v - j
    return float((h[j, i] * (1 - u) + h[j, i + 1] * u) * (1 - v) + (h[j + 1, i] * (1 - u) + h[j + 1, i + 1] * u) * v)


def offset(lon, lat, brg, km):
    b = math.radians(brg)
    return lon + km * math.sin(b) / (111.32 * math.cos(math.radians(lat))), lat + km * math.cos(b) / 111.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default=os.path.join(ROOT, "tiles"))
    a = ap.parse_args()
    for name, lon, lat, ele in PEAKS:
        top = ground(lon, lat, a.tiles) or ele
        aim = max(top, ele - 250) - 700
        lo, hi = SIDE.get(name, (95, 235))
        best = None
        for brg in range(0, 360, 10):
            inside = lo <= brg <= hi if lo <= hi else (brg >= lo or brg <= hi)
            if not inside:
                continue
            kms, up, want = NEAR.get(name, ((14, 17, 20, 24, 28), 1500, 20))
            for km in kms:
                clon, clat = offset(lon, lat, brg, km)
                g = ground(clon, clat, a.tiles)
                if g is None:
                    continue
                alt = max(ele - 900, g + up)
                clear = front = 1e9
                for t in np.linspace(0.02, min(0.88, 1 - 3.0 / km), 60):      # 山顶 3 km 以内是山体自己，不算遮挡
                    q = ground(clon + (lon - clon) * t, clat + (lat - clat) * t, a.tiles)
                    if q is None:
                        clear = -1e9
                        break
                    clear = min(clear, alt + (aim - alt) * t - q)
                    if t < 0.4:
                        front = min(front, alt + (aim - alt) * t - q)
                # 机位四周 4 km 内也不能有贴近的山坡，否则前景是一大片放大了的雪面
                for b2 in range(0, 360, 30):
                    for k2 in (1.5, 3, 4.5):
                        q = ground(*offset(clon, clat, b2, k2), a.tiles)
                        if q is not None:
                            front = min(front, alt - q)
                if clear < 250 or front < 0.6 * up:
                    continue
                side = abs((brg - 160 + 180) % 360 - 180)        # 和太阳方位差多少：40–70° 侧光最有立体感
                score = min(clear, 1200) - 6 * abs(side - 50) - 25 * abs(km - want) - 0.15 * max(0, alt - ele)
                if best is None or score > best[0]:
                    best = (score, brg, km, clon, clat, alt, clear)
        if best is None:
            print(f"      // {name}: 没找到无遮挡的机位", file=sys.stderr)
            continue
        _, brg, km, clon, clat, alt, clear = best
        print(f"      {{ name: '{name}', p: [{clon:.4f}, {clat:.4f}, {round(alt, -1):.0f}], l: [{lon:.4f}, {lat:.4f}, {round(aim, -1):.0f}] }},"
              f"   // 方位 {brg}° 距离 {km} km 净空 {clear:.0f} m")


if __name__ == "__main__":
    main()
