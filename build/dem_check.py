"""检查 tiles/dem：每项打印一行，最后一行是 DONE 或 FAILED。不依赖 dem_tiles.py，只按 tiling.py 的约定核对。

    python dem_check.py [--index tiles/index.json] [--out tiles] [--workers 10]
"""
import argparse
import os
import sys
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

import tiling as T

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
G = {}


def init(index, out):
    G.update(cov=T.Coverage.load(index), out=out)


@lru_cache(maxsize=512)
def tile(z, x, y):
    return T.decode_dem(open(T.tile_path(G["out"], "dem", z, x, y), "rb").read())


def check(t):
    """一块瓦片：(字节数, 编码是否可逆, 父子对数, 父子不符点数, 邻边对数, 邻边不符点数, 最低, 最高)。"""
    z, x, y = t
    has = G["cov"].has_dem
    buf = open(T.tile_path(G["out"], "dem", z, x, y), "rb").read()
    h = tile(z, x, y)
    ok = h.shape == (257, 257) and T.encode_dem(h) == buf
    pc = pm = ec = em = 0
    for b in (0, 1):
        for a in (0, 1):
            if has(z + 1, 2 * x + a, 2 * y + b):
                c = tile(z + 1, 2 * x + a, 2 * y + b)
                pc += 1
                pm += int((h[128 * b:128 * b + 129, 128 * a:128 * a + 129] != c[::2, ::2]).sum())
    # 右、下、右下角、左下角：每对相邻瓦片恰好查一次
    for dx, dy, mine, other in ((1, 0, np.s_[:, 256], np.s_[:, 0]), (0, 1, np.s_[256, :], np.s_[0, :]),
                                (1, 1, np.s_[256, 256], np.s_[0, 0]), (-1, 1, np.s_[256, 0], np.s_[0, 256])):
        if has(z, x + dx, y + dy):
            ec += 1
            em += int(np.sum(h[mine] != tile(z, x + dx, y + dy)[other]))
    return len(buf), ok, pc, pm, ec, em, float(h.min()), float(h.max())


def height(lon, lat, z=12):
    """12 级瓦片里双线性插值。"""
    mx, my = T.lonlat_to_merc(lon, lat)
    s = T.tile_size(z)
    u, v = (mx + T.MERC) / s, (T.MERC - my) / s
    x, y = int(u), int(v)
    i, j = (u - x) * 256, (v - y) * 256
    a, b = min(int(i), 255), min(int(j), 255)
    q = tile(z, x, y)[b:b + 2, a:a + 2]
    f, g = i - a, j - b
    return float((q[0, 0] * (1 - f) + q[0, 1] * f) * (1 - g) + (q[1, 0] * (1 - f) + q[1, 1] * f) * g)


def patch(lon, lat, r_km, n=61):
    """以某点为中心、半径 r_km 的圆内的海拔。"""
    d = np.linspace(-r_km, r_km, n)
    return np.array([height(lon + a / (111.32 * np.cos(np.radians(lat))), lat + b / 110.9)
                     for a in d for b in d if a * a + b * b <= r_km * r_km])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=os.path.join(ROOT, "tiles", "index.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tiles"))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    init(a.index, a.out)
    cov, bad = G["cov"], 0

    def line(ok, text):
        nonlocal bad
        bad += not ok
        print("通过" if ok else "不通过", text, flush=True)

    want = {(z, x, y) for z in range(T.DEM["zmin"], T.DEM["zmax"] + 1) for x, y in cov.tiles("dem", z)}
    base = os.path.join(a.out, "dem")
    names = {os.path.relpath(os.path.join(d, f), base) for d, _, fs in os.walk(base) for f in fs if f != ".DS_Store"}
    exp = {f"{z}/{x}/{y}.bin" for z, x, y in want}
    line(names == exp, f"1 瓦片集合：应有 {len(exp)}，缺 {len(exp - names)}，多 {len(names - exp)} {sorted(names - exp)[:3]}")
    todo = sorted(t for t in want if f"{t[0]}/{t[1]}/{t[2]}.bin" in names)
    if len(todo) < len(want):
        return bad
    with get_context("spawn").Pool(a.workers, init, (a.index, a.out)) as pool:
        res = pool.map(check, todo, 16)
    R = np.array(res, dtype="float64")
    z = np.array([t[0] for t in todo])
    line(R[:, 1].all(), f"2 解码再编码逐字节相同：{int(R[:, 1].sum())}/{len(R)}")
    line(R[:, 3].sum() == 0 and R[:, 2].sum() > 0, f"3 上下级：{int(R[:, 2].sum())} 对，不符 {int(R[:, 3].sum())} 点")
    line(R[:, 5].sum() == 0 and R[:, 4].sum() > 0, f"4 同级相邻（边和角）：{int(R[:, 4].sum())} 对，不符 {int(R[:, 5].sum())} 点")

    def inside(lon, lat):
        return cov.has_dem(12, *T.tile_of(lon, lat, 12))
    if inside(90.40, 28.57):
        p = patch(90.40, 28.57, 1.0)
        line(abs(np.median(p) - 5010) < 15 and np.ptp(p) <= 3, f"5a 普莫雍错 1 km 内：中位 {np.median(p):.1f}，{p.min():.1f}–{p.max():.1f} m（应约 5010 且平）")
    if inside(90.62, 28.23):
        p = patch(90.62, 28.23, 1.5, 121)
        line(p.max() > 7300, f"5b 库拉岗日 1.5 km 内最高 {p.max():.1f} m（应超过 7300）")
    if inside(89.8876, 28.2302):      # 湖面中心由瓦片里的平坦水面量出；(89.90, 28.25) 在湖外 2.5 km 处
        p = patch(89.8876, 28.2302, 0.15, 21)
        line(abs(np.median(p) - 4920) < 25, f"5c 40 冰川末端湖 (89.8876, 28.2302) 150 m 内：中位 {np.median(p):.1f}，{p.min():.1f}–{p.max():.1f} m（应约 4920）")
    print("  6 每级：" + "  ".join(f"z{k}:{int((z == k).sum())}块/{R[z == k, 0].sum() / 1e6:.2f}MB/{R[z == k, 6].min():.0f}–{R[z == k, 7].max():.0f}m" for k in sorted(set(z))))
    m = R[z == 12, 0].mean()
    print(f"  6 合计 {R[:, 0].sum() / 1e6:.2f} MB；12 级平均 {m:.0f} 字节/块，{m / 257 ** 2:.3f} 字节/点")
    return bad


if __name__ == "__main__":
    try:
        n = main()
        print("DONE 全部通过" if n == 0 else f"FAILED {n} 项不通过")
    except Exception as e:
        n = 1
        print(f"FAILED {type(e).__name__}: {e}")
    sys.exit(1 if n else 0)
