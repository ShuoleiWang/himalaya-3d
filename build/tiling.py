"""喜马拉雅全域三维地形：瓦片约定和覆盖范围。所有数据脚本共用，网页端按同一套规则判断某块瓦片是否存在。

坐标
    Web 墨卡托（EPSG:3857）的 XYZ 瓦片：z 级有 2^z × 2^z 块，x 向东，y 从北向南。
    瓦片边长 S(z) = 2·MERC / 2^z（墨卡托米）；地面上的真实长度要再乘 cos(纬度)。

覆盖范围（写在 tiles/index.json 里）
    cover：一组 10 级格子，全分辨率区域（喜马拉雅主脊两侧各 BUF_KM 公里）。
    back ：一组 7 级格子，低分辨率背景，包住 cover 并向外多出 BACK_KM 公里。

影像瓦片 tiles/img/{z}/{x}/{y}.webp
    512×512 像素，RGB，像素是面积（左上角像素的左上角 = 瓦片的西北角）。
    像素值 = round(255 · clip(ρ/1.6, 0, 1)^(1/2.2))，ρ 是 Sentinel-2 L2A 地表反射率。
    级别 5–9 ：背景规则（见 has_back）。
    级别 10–13：它的 10 级祖先在 cover 里。13 级每像素约 8.3 m（北纬 30°）。

地形瓦片 tiles/dem/{z}/{x}/{y}.bin
    257×257 个采样点，点采样：点 (i, j) 在墨卡托 X = x·S + i·S/256，Y = MERC − y·S − j·S/256，
    所以相邻瓦片共用边上的一行（列），上下级之间偶数点重合。
    任何一级的值都是"源地形在这个点上的值"，不做平均；因此必须满足
        tile(z, x, y)[j, i] == tile(z+1, 2x+a, 2y+b)[2j − 256b, 2i − 256a]   （两者都存在时，量化后逐点相等）
    网页端靠这一点让不同精细度的网格严丝合缝地过渡。
    文件 = zlib( 头 4 字节 [版本 1, 量化 Q16, 0, 0] + 低字节平面 + 高字节平面 )，
    其中整数值 v = round((h − HMIN) / q)，q = Q16/16 米；按行存平面预测的残差（之字形编码成无符号 16 位）：
        预测 p = 首行: 左邻（首个为 0）；其余行: 首列取上邻，其它取 左 + 上 − 左上
        u = ((v − p) << 1) ^ ((v − p) >> 31)
    级别 2–8 ：背景规则。
    级别 9   ：它的四个 10 级子格里至少有一个在 cover 里。
    级别 10–12：它的 10 级祖先在 cover 里。12 级采样间距约 33 m（北纬 30°）。

用法
    python tiling.py [--pilot] [--out tiles]      写 index.json 并打印统计
"""
import json
import math
import os
import sys
import zlib

import numpy as np

MERC = 20037508.342789244
R_MERC = 6378137.0
COVER_Z, BACK_Z = 10, 7
IMG = dict(size=512, zmin=5, zback=9, zmax=13, encMax=1.6, ext="webp")
DEM = dict(size=257, zmin=2, zback=8, zmax=12, hmin=-500.0, q16=16)
BUF_KM = 110.0      # 主脊两侧各取多宽
BACK_KM = 160.0     # 背景比全分辨率区域再向外多远
# 主脊缓冲区之外、另外补进全分辨率区域的地点：经度、纬度、半径（公里）
EXTRA = [
    (81.3119, 31.0672, 35.0),   # 冈仁波齐（属冈底斯山，离主脊约 120 km，紧挨着已在范围内的玛旁雍错）
]
SUN = dict(az=160.0, el=36.0)   # 天空和大气用的名义太阳方位（11 月中旬上午约 10:50）

# 喜马拉雅主脊（西端南迦帕尔巴特 → 东端南迦巴瓦），经度、纬度
CREST = [
    (74.589, 35.237),  # 南迦帕尔巴特
    (76.02, 33.98),    # 努恩-昆
    (77.39, 32.35),    # 拉胡尔 / 库卢
    (78.74, 31.88),    # 里奥帕吉尔
    (79.59, 30.92),    # 卡美特
    (79.97, 30.38),    # 楠达德维
    (80.93, 30.00),    # 阿比
    (81.50, 29.89),    # 赛帕尔
    (82.63, 29.37),    # 坎吉罗巴
    (83.49, 28.70),    # 道拉吉里
    (83.82, 28.60),    # 安纳布尔纳
    (84.56, 28.55),    # 马纳斯卢
    (85.52, 28.26),    # 朗塘
    (85.78, 28.35),    # 希夏邦马
    (86.66, 28.09),    # 卓奥友
    (86.925, 27.988),  # 珠穆朗玛
    (87.09, 27.89),    # 马卡鲁
    (88.147, 27.703),  # 干城章嘉
    (89.27, 27.83),    # 绰莫拉日
    (90.62, 28.23),    # 库拉岗日
    (92.53, 27.87),    # 康托
    (93.80, 28.50),
    (94.40, 29.00),
    (95.055, 29.631),  # 南迦巴瓦
]
# 试验区：40 冰川、库拉岗日、普莫雍错一带（9 级格子 x 383–384, y 213–214）
PILOT = [(x, y) for x in range(766, 770) for y in range(426, 430)]


# ───────────── 瓦片数学 ─────────────
def tile_size(z):
    return 2 * MERC / 2 ** z


def lonlat_to_merc(lon, lat):
    return R_MERC * np.radians(lon), R_MERC * np.arcsinh(np.tan(np.radians(lat)))


def merc_to_lonlat(mx, my):
    return np.degrees(mx / R_MERC), np.degrees(np.arctan(np.sinh(my / R_MERC)))


def tile_bounds(z, x, y):
    """(西, 南, 东, 北)，墨卡托米。"""
    s = tile_size(z)
    return x * s - MERC, MERC - (y + 1) * s, (x + 1) * s - MERC, MERC - y * s


def tile_lonlat_bounds(z, x, y):
    w, s, e, n = tile_bounds(z, x, y)
    lon0, lat0 = merc_to_lonlat(w, s)
    lon1, lat1 = merc_to_lonlat(e, n)
    return float(lon0), float(lat0), float(lon1), float(lat1)


def tile_of(lon, lat, z):
    mx, my = lonlat_to_merc(lon, lat)
    s = tile_size(z)
    return int((mx + MERC) // s), int((MERC - my) // s)


def dem_lattice(z, x, y):
    """地形瓦片 257×257 个采样点的墨卡托坐标：返回 (X[257], Y[257])，Y 从北到南。"""
    s = tile_size(z)
    k = np.arange(257) / 256.0
    return x * s - MERC + k * s, MERC - y * s - k * s


def ground_km(lon1, lat1, lon2, lat2):
    """球面距离（公里），支持数组。"""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


# ───────────── 覆盖范围 ─────────────
def crest_points(step_km=4.0):
    out = []
    for (a, b) in zip(CREST[:-1], CREST[1:]):
        n = max(1, int(ground_km(a[0], a[1], b[0], b[1]) / step_km))
        for i in range(n):
            out.append((a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n))
    out.append(CREST[-1])
    return np.array(out)


def full_cover():
    """主脊两侧 BUF_KM 以内的 10 级格子：格子里 5×5 个检查点只要有一个够近就算。"""
    pts = crest_points()
    lon0, lon1 = pts[:, 0].min() - 2.5, pts[:, 0].max() + 2.5
    lat0, lat1 = pts[:, 1].min() - 2.0, pts[:, 1].max() + 2.0
    xa, yb = tile_of(lon0, lat0, COVER_Z)
    xb, ya = tile_of(lon1, lat1, COVER_Z)
    cells = []
    f = (np.arange(5) + 0.5) / 5
    for y in range(ya, yb + 1):
        for x in range(xa, xb + 1):
            w, s, e, n = tile_lonlat_bounds(COVER_Z, x, y)
            glon, glat = np.meshgrid(w + (e - w) * f, s + (n - s) * f)
            d = ground_km(glon.ravel()[:, None], glat.ravel()[:, None], pts[None, :, 0], pts[None, :, 1])
            near = d.min() <= BUF_KM
            for elon, elat, ekm in EXTRA:
                near = near or ground_km(glon.ravel(), glat.ravel(), elon, elat).min() <= ekm
            if near:
                cells.append((x, y))
    return cells


def back_cells(cover):
    """包住 cover、并向外多出 BACK_KM 的 7 级格子。"""
    sh = COVER_Z - BACK_Z
    cov = np.array([tile_bounds(COVER_Z, x, y) for x, y in cover])
    xs = [x >> sh for x, _ in cover]
    ys = [y >> sh for _, y in cover]
    out = []
    for y in range(min(ys) - 2, max(ys) + 3):
        for x in range(min(xs) - 2, max(xs) + 3):
            w, s, e, n = tile_bounds(BACK_Z, x, y)
            lat = merc_to_lonlat(0, (s + n) / 2)[1]
            m = BACK_KM * 1000 / math.cos(math.radians(float(lat)))   # 公里换成墨卡托米
            hit = (cov[:, 0] < e + m) & (cov[:, 2] > w - m) & (cov[:, 1] < n + m) & (cov[:, 3] > s - m)
            if hit.any():
                out.append((x, y))
    return out


class Coverage:
    """按 index.json 判断瓦片是否存在。"""

    def __init__(self, cover, back):
        self.cover = set(map(tuple, cover))
        self.back = set(map(tuple, back))
        self.back_anc = {z: {(x >> (BACK_Z - z), y >> (BACK_Z - z)) for x, y in self.back} for z in range(0, BACK_Z)}
        self.cover9 = {(x >> 1, y >> 1) for x, y in self.cover}

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["cover"]["cells"], d["back"]["cells"])

    def has_back(self, z, x, y):
        if z >= BACK_Z:
            return (x >> (z - BACK_Z), y >> (z - BACK_Z)) in self.back
        return (x, y) in self.back_anc[z]

    def in_cover(self, z, x, y):
        return z >= COVER_Z and (x >> (z - COVER_Z), y >> (z - COVER_Z)) in self.cover

    def has_img(self, z, x, y):
        if z < IMG["zmin"] or z > IMG["zmax"]:
            return False
        return self.has_back(z, x, y) if z <= IMG["zback"] else self.in_cover(z, x, y)

    def has_dem(self, z, x, y):
        if z < DEM["zmin"] or z > DEM["zmax"]:
            return False
        if z <= DEM["zback"]:
            return self.has_back(z, x, y)
        if z == 9:
            return (x, y) in self.cover9
        return self.in_cover(z, x, y)

    def tiles(self, kind, z):
        """某一级里存在的全部瓦片 [(x, y), ...]，按行排好。"""
        has = self.has_img if kind == "img" else self.has_dem
        if z >= COVER_Z:
            base, bz = self.cover, COVER_Z
        elif z == 9 and kind == "dem":
            base, bz = self.cover9, 9
        else:
            base, bz = self.back, BACK_Z
        out = set()
        if z >= bz:
            n = 1 << (z - bz)
            for bx, by in base:
                for dy in range(n):
                    for dx in range(n):
                        out.add((bx * n + dx, by * n + dy))
        else:
            out = {(bx >> (bz - z), by >> (bz - z)) for bx, by in base}
        return sorted((t for t in out if has(z, *t)), key=lambda t: (t[1], t[0]))


# ───────────── 地形瓦片的编码 ─────────────
def encode_dem(h):
    """h：257×257 的海拔（米，float）。返回文件字节。"""
    q = DEM["q16"] / 16.0
    v = np.rint((np.asarray(h, dtype="float64") - DEM["hmin"]) / q).astype("int32")
    assert v.shape == (257, 257) and v.min() >= 0 and v.max() < 65536, (v.shape, v.min(), v.max())
    p = np.zeros_like(v)
    p[0, 1:] = v[0, :-1]
    p[1:, 0] = v[:-1, 0]
    p[1:, 1:] = v[1:, :-1] + v[:-1, 1:] - v[:-1, :-1]
    r = v - p
    u = (r << 1) ^ (r >> 31)
    assert u.max() < 65536, u.max()
    u = u.astype("<u2").ravel()
    return zlib.compress(bytes([1, DEM["q16"], 0, 0]) + (u & 255).astype("u1").tobytes() + (u >> 8).astype("u1").tobytes(), 9)


def decode_dem(buf):
    """encode_dem 的逆运算，返回 float32 的 257×257（量化后的海拔）。"""
    raw = np.frombuffer(zlib.decompress(buf), dtype="u1")
    assert raw[0] == 1, "未知版本"
    q, n = raw[1] / 16.0, 257 * 257
    u = raw[4:4 + n].astype("int32") | (raw[4 + n:4 + 2 * n].astype("int32") << 8)
    r = ((u >> 1) ^ -(u & 1)).reshape(257, 257)
    # 预测是线性的，逆运算就是残差的二维前缀和
    v = np.cumsum(np.cumsum(r, axis=0), axis=1)
    return (DEM["hmin"] + v * q).astype("float32")


def tile_path(root, kind, z, x, y):
    return os.path.join(root, kind, str(z), str(x), f"{y}.{'bin' if kind == 'dem' else IMG['ext']}")


def main():
    pilot = "--pilot" in sys.argv
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tiles")
    cover = sorted(PILOT if pilot else full_cover(), key=lambda t: (t[1], t[0]))
    back = sorted(back_cells(cover), key=lambda t: (t[1], t[0]))
    cov = Coverage(cover, back)
    os.makedirs(out, exist_ok=True)
    lon = [tile_lonlat_bounds(COVER_Z, x, y) for x, y in cover]
    area = sum((tile_size(COVER_Z) * math.cos(math.radians((b[1] + b[3]) / 2)) / 1000) ** 2 for b in lon)
    idx = dict(version=1, name="pilot" if pilot else "himalaya", img=IMG, dem=DEM, sun=SUN,
               cover=dict(z=COVER_Z, cells=cover), back=dict(z=BACK_Z, cells=back),
               bbox=[min(b[0] for b in lon), min(b[1] for b in lon), max(b[2] for b in lon), max(b[3] for b in lon)])
    json.dump(idx, open(os.path.join(out, "index.json"), "w"), separators=(",", ":"))
    print(f"{'试验区' if pilot else '全域'}：cover {len(cover)} 个 10 级格子，约 {area:,.0f} km²；back {len(back)} 个 7 级格子")
    print(f"经纬度范围 {idx['bbox'][0]:.2f}–{idx['bbox'][2]:.2f}°E, {idx['bbox'][1]:.2f}–{idx['bbox'][3]:.2f}°N")
    tot = {}
    for kind, spec in (("img", IMG), ("dem", DEM)):
        n = {z: len(cov.tiles(kind, z)) for z in range(spec["zmin"], spec["zmax"] + 1)}
        tot[kind] = sum(n.values())
        print(f"{kind} 瓦片数：" + "  ".join(f"z{z}:{c}" for z, c in n.items()) + f"  合计 {tot[kind]}")
    print(f"DONE index.json → {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
