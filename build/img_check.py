"""影像瓦片的检查。

用法
    python img_check.py quality              WebP 参数对比表（需要 img_tiles.py --keep 留下的全分辨率块）
    python img_check.py seams                接缝差异是镶嵌造成的还是压缩造成的
    python img_check.py verify [--index …]   瓦片集合、接缝、地理位置、金字塔一致性、体积
    python img_check.py preview              data/check/ 里的预览图
"""
import argparse
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

import img_tiles as M
import tiling as T

CHECK = os.path.join(M.ROOT, "data", "check")
S = T.IMG["size"]
QUAL = (75, 80, 85, 90)


def load(z, x, y):
    return np.asarray(Image.open(T.tile_path(M.TILES, "img", z, x, y)))


def decode(v):
    return (np.asarray(v, "float32") / 255) ** 2.2 * T.IMG["encMax"]


def tone(v):
    """预览色调：反射率 ×1.6，0.7 以上用软肩部，伽马 2.2。"""
    x = decode(v) * 1.6
    k = 0.7
    y = np.where(x < k, x, k + (1 - k) * (1 - np.exp(-(x - k) / (1 - k))))
    return np.rint(255 * np.clip(y, 0, 1) ** (1 / 2.2)).astype("u1")


def mosaic(z, x0, y0, nx, ny):
    return np.vstack([np.hstack([load(z, x0 + i, y0 + j) for i in range(nx)]) for j in range(ny)])


def pixel(z, lon, lat):
    """经纬度 → 该级的全局像素坐标（连续值）。"""
    mx, my = T.lonlat_to_merc(lon, lat)
    s = T.tile_size(z) / S
    return (mx + T.MERC) / s, (T.MERC - my) / s


def crop(z, px, py, n):
    """以全局像素 (px, py) 为左上角的 n×n 裁切。"""
    x0, y0 = px // S, py // S
    k = (n + S - 1) // S + 1
    a = np.zeros((k * S, k * S, 3), "u1")
    for j in range(k):
        for i in range(k):
            if os.path.exists(T.tile_path(M.TILES, "img", z, x0 + i, y0 + j)):
                a[j * S:j * S + S, i * S:i * S + S] = load(z, x0 + i, y0 + j)
    return a[py - y0 * S:py - y0 * S + n, px - x0 * S:px - x0 * S + n]


# ───────────── WebP 参数 ─────────────
def classify(e):
    """按编码值粗分类：雪、湖、谷地（偏绿或较暗平缓）、岩石。"""
    r, g, b = (float(np.median(decode(e[..., k]))) for k in range(3))
    snow = float((decode(e[..., 2]) > 0.45).mean())
    dark = float(((decode(e[..., 0]) < 0.06) & (e[..., 2] > e[..., 0])).mean())
    tex = float(np.abs(np.diff(e[..., 1].astype("f4"), axis=1)).mean())
    return "雪" if snow > 0.35 else "湖" if dark > 0.5 and tex < 2.5 else "岩石" if tex > 4 else "谷地"


def ssim(a, b):
    a, b = a.astype("f4"), b.astype("f4")
    g = lambda x: ndimage.gaussian_filter(x, 1.5)
    ma, mb = g(a), g(b)
    va, vb, c = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return float((((2 * ma * mb + 6.5) * (2 * c + 58.5)) / ((ma * ma + mb * mb + 6.5) * (va + vb + 58.5))).mean())


def q_one(args):
    e, kind = args
    luma = lambda v: v @ np.array([0.299, 0.587, 0.114], "f4")
    out = []
    for q in QUAL:
        d = M.webp(e, q)
        v = np.asarray(Image.open(io.BytesIO(d)))
        err = v.astype("f4") - e
        out.append((q, len(d), float((err ** 2).mean()), float((luma(err) ** 2).mean()), float(np.percentile(np.abs(err), 99)),
                    ssim(luma(e.astype("f4")), luma(v.astype("f4")))))
    return kind, out


def q_cell(cell):
    a = M.encode(M.compose_cell(cell, FULL, M.plan_cell(cell, FULL, 85)[1]))
    return [a[j * S:j * S + S, i * S:i * S + S] for j in range(8) for i in range(8)]


FULL = None


def q_init(plan):
    global FULL
    FULL = [s for s in (M.Scene(e["id"], e["use"], e.get("mask")) for e in json.load(open(plan))["scenes"]) if s.use == "full"]


def quality(a):
    pts = [(90.62, 28.23), (89.90, 28.25), (90.40, 28.57), (89.45, 27.8), (90.5, 27.8)]
    cells = sorted({T.tile_of(lo, la, T.COVER_Z) for lo, la in pts})
    with ProcessPoolExecutor(5, initializer=q_init, initargs=(a.plan,)) as ex:
        tiles = [t for r in ex.map(q_cell, cells) for t in r]
        kinds = {}
        for t in tiles:
            kinds.setdefault(classify(t), []).append(t)
        pick = []
        for k, ts in kinds.items():
            st = np.linspace(0, len(ts) - 1, min(13, len(ts))).astype(int)
            pick += [(ts[i], k) for i in st]
        res = list(ex.map(q_one, pick))
    print("可选数量", {k: len(v) for k, v in kinds.items()}, "选用", len(pick))
    print("类别 质量  KB/块  字节/像素  RGB-RMSE  亮度RMSE  99%误差  SSIM")
    for k in [*kinds, "全部"]:
        for n, q in enumerate(QUAL):
            r = np.array([o[n][1:] for kk, o in res if k in (kk, "全部")])
            m = r.mean(0)
            print(f"{k}  {q}  {m[0] / 1024:6.1f}  {m[0] / S / S:.3f}  {m[1] ** .5:.2f}  {m[2] ** .5:.2f}  {m[3]:.1f}  {m[4]:.4f}")
    rows = []       # 每类一行：无损 | 75 | 80 | 85 | 90，256 像素裁切放大 2 倍
    for k in kinds:
        e = [t for t, kk in pick if kk == k]
        e = max(e, key=lambda t: t.std())
        im = [e] + [np.asarray(Image.open(io.BytesIO(M.webp(e, q)))) for q in QUAL]
        rows.append(np.hstack([np.asarray(Image.fromarray(tone(i[128:320, 128:320])).resize((384, 384), Image.BICUBIC)) for i in im]))
    Image.fromarray(np.vstack(rows)).save(os.path.join(CHECK, "img_webp_quality.png"))
    print("DONE quality")


def seams(a):
    """接缝差异的来源：同一片区域分别用无损编码值和各档 WebP 量"边界差 / 瓦片内差"，并存一张湖面放大图。"""
    cells = [(768, 427), (769, 427), (768, 428), (769, 428)]
    with ProcessPoolExecutor(4, initializer=q_init, initargs=(a.plan,)) as ex:
        t = dict(zip(cells, ex.map(q_cell, cells)))
        g = {((cx * 8) + k % 8, (cy * 8) + k // 8): v for (cx, cy), ts in t.items() for k, v in enumerate(ts)}
        for q in (None, *QUAL):
            e = g if q is None else {k: np.asarray(Image.open(io.BytesIO(d))) for k, d in zip(g, ex.map(M.webp, g.values(), [q] * len(g)))}
            f = {k: v.astype("f4") for k, v in e.items()}
            b, i, c = [], [], []
            for (x, y), v in f.items():
                i += [np.abs(np.diff(v, axis=0)).mean(), np.abs(np.diff(v, axis=1)).mean()]
                for d in ((1, 0), (0, 1)):
                    if (o := f.get((x + d[0], y + d[1]))) is not None:
                        r = np.abs(v[:, -1] - o[:, 0]).mean() if d[0] else np.abs(v[-1] - o[0]).mean()
                        b.append(r)
                        if (x + d[0]) % 8 == 0 and d[0] or (y + d[1]) % 8 == 0 and d[1]:
                            c.append(r)
            print(f"{'无损' if q is None else q}：边界 {np.mean(b):.3f}（其中 10 级格子边界 {np.mean(c):.3f}） 瓦片内 {np.mean(i):.3f} 比值 {np.mean(b) / np.mean(i):.3f}")
            if q in (None, 85, 90):
                x, y = T.tile_of(90.40, 28.57, 13)
                m = np.vstack([np.hstack([e[x + i, y + j] for i in (0, 1)]) for j in (0, 1)])[352:672, 352:672]
                Image.fromarray(tone(m)).resize((960, 960), Image.BICUBIC).save(os.path.join(CHECK, f"img_seam_{q or 'lossless'}.png"))
    print("DONE seams")


# ───────────── 验收 ─────────────
def v_tile(t):
    p = T.tile_path(M.TILES, "img", *t)
    im = Image.open(p)
    im.load()
    ok = im.size == (S, S) and im.mode == "RGB"
    v = np.asarray(im).astype("f4") if t[0] == 13 and ok else None
    if v is None:
        return t, ok, os.path.getsize(p), None
    row, col = np.abs(np.diff(v, axis=0)).mean((1, 2)), np.abs(np.diff(v, axis=1)).mean((0, 2))
    return t, ok, os.path.getsize(p), (v[0], v[-1], v[:, 0], v[:, -1], row.mean(), col.mean(), row[255], col[255])


def water(z, lon, lat, half_deg):
    """在给定范围里找最大的深蓝水体，返回质心、外包框和面积。"""
    x0, y0 = (int(v) for v in pixel(z, lon - half_deg, lat + half_deg))
    n = int(pixel(z, lon + half_deg, lat)[0]) - x0
    c = decode(crop(z, x0, y0, n))
    m = (c[..., 1:].min(-1) > 1.12 * c[..., 0]) & (c[..., 0] < 0.25) & (ndimage.uniform_filter(c[..., 1], 5) < 0.4)
    m = ndimage.binary_opening(m, iterations=2)
    lab, k = ndimage.label(m)
    ar = np.bincount(lab.ravel())[1:]
    res, s = [], T.tile_size(z) / S
    for i in np.argsort(-ar)[:3] + 1:
        jj, ii = np.nonzero(lab == i)
        ll = lambda i, j: T.merc_to_lonlat((x0 + i + .5) * s - T.MERC, T.MERC - (y0 + j + .5) * s)
        lo, la = ll(ii.mean(), jj.mean())
        a, b = ll(ii.min(), jj.max()), ll(ii.max(), jj.min())
        res.append((float(lo), float(la), float(a[0]), float(b[0]), float(a[1]), float(b[1]),
                    ar[i - 1] * (s * np.cos(np.radians(lat)) / 1000) ** 2, bool(lab[min(n // 2, n - 1), n // 2] == i)))
    return res


def registration(plan):
    """用 pyproj 逐像素换算坐标、直接在原始 COG 块里取值，和成品瓦片做相位相关，量出偏移（13 级像素）。"""
    import pyproj
    import rasterio
    q_init(plan)
    out = []
    for lon, lat in ((89.90, 28.25), (90.62, 28.23), (90.40, 28.62), (89.5, 27.9)):
        z, x, y = 13, *T.tile_of(lon, lat, 13)
        box = T.tile_bounds(z, x, y)
        ws, _ = M.weights(FULL, box, 64)
        s = max(ws, key=lambda k: ws[k].mean())
        k = (np.arange(S) + 0.5) / S
        X, Y = np.meshgrid(box[0] + k * (box[2] - box[0]), box[3] - k * (box[3] - box[1]))
        E, N = pyproj.Transformer.from_crs("EPSG:3857", s.crs, always_xy=True).transform(X, Y)
        c, r = (E - s.tr.c) / 10 - 0.5, (s.tr.f - N) / 10 - 0.5
        c0, r0 = int(c.min()) - 2, int(r.min()) - 2
        p = M.W("raw", f"{s.id}_green.tif")
        if not os.path.exists(p):
            continue
        with rasterio.open(p) as ds:
            d = ds.read(1, window=((r0, int(r.max()) + 4), (c0, int(c.max()) + 4))).astype("f4")
        ref = ndimage.map_coordinates(d, [r - r0, c - c0], order=3) * 1e-4
        ref = (np.clip(ref / 1.6, 0, 1) ** (1 / 2.2) * 255)
        t = load(z, x, y)[..., 1].astype("f4")
        gy, gx = np.gradient(ref)       # 小位移的最小二乘：t − ref = −dx·gx − dy·gy
        A = np.stack([-gx.ravel(), -gy.ravel(), np.ones(gx.size)], 1)
        dx, dy, _ = np.linalg.lstsq(A, (t - ref).ravel(), rcond=None)[0]
        out.append((s.id, x, y, dx, dy, float(np.abs(t - ref).mean()), float(ws[s].mean())))
    return out


def verify(a):
    cov = T.Coverage.load(a.index)
    want = {(z, x, y) for z in range(5, 14) for x, y in cov.tiles("img", z)}
    have = {(int(z), int(x), int(f[:-5])) for z in os.listdir(os.path.join(M.TILES, "img"))
            for x in os.listdir(os.path.join(M.TILES, "img", z)) for f in os.listdir(os.path.join(M.TILES, "img", z, x)) if f.endswith(".webp")}
    tmp = [f for _, _, fs in os.walk(os.path.join(M.TILES, "img")) for f in fs if not f.endswith(".webp")]
    print(f"1 瓦片集合：应有 {len(want)}，实有 {len(have)}，缺 {len(want - have)}，多 {len(have - want)}，其它文件 {len(tmp)}")
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(v_tile, sorted(want & have), chunksize=16))
    bad = [r[0] for r in res if not r[1]]
    print(f"  解码为 512×512 RGB：{len(res) - len(bad)}，失败 {len(bad)}")
    e = {r[0][1:]: r[3] for r in res if r[3]}
    h, v, ir, ic, mid = [], [], [], [], []
    for (x, y), t in e.items():
        ir.append(t[4]); ic.append(t[5]); mid.append((t[6] + t[7]) / 2)
        if (x + 1, y) in e:
            h.append((np.abs(t[3] - e[x + 1, y][2]).mean(), (t[5] + e[x + 1, y][5]) / 2, x, y))
        if (x, y + 1) in e:
            v.append((np.abs(t[1] - e[x, y + 1][0]).mean(), (t[4] + e[x, y + 1][4]) / 2, x, y))
    for n, g, i in (("东西", h, ic), ("南北", v, ir)):
        b = np.array(g)
        cell = (b[:, 2 if n == "东西" else 3] + 1) % 8 == 0
        rt = b[:, 0] / b[:, 1]
        print(f"2 接缝（{n}相邻 {len(b)} 对）：边界 {b[:, 0].mean():.3f}，瓦片内 {b[:, 1].mean():.3f}，比值 {b[:, 0].mean() / b[:, 1].mean():.3f}；"
              f"10 级格子边界上 {b[cell, 0].mean() / b[cell, 1].mean():.3f}；单对比值 99% 分位 {np.percentile(rt, 99):.2f}，最大 {rt.max():.2f} @13/{int(b[rt.argmax(), 2])}/{int(b[rt.argmax(), 3])}")
    print(f"  对照：瓦片正中相邻行列的差 {np.mean(mid):.3f}")
    for n, z, lo, la, hd in (("普莫雍错", 11, 90.40, 28.57, 0.25), ("Cogarbo", 12, 89.90, 28.25, 0.05)):
        for w in water(z, lo, la, hd):
            km = T.ground_km(lo, la, w[0], w[1])
            print(f"3 {n}：质心 {w[0]:.4f}E {w[1]:.4f}N，离标称点 {km:.2f} km；范围 {w[2]:.4f}–{w[3]:.4f}E {w[4]:.4f}–{w[5]:.4f}N，{w[6]:.2f} km²，标称点在水里 {w[7]}")
    for r in registration(a.plan):
        print(f"3 配准 {r[0]} 13/{r[1]}/{r[2]}：偏移 dx {r[3]:+.3f} dy {r[4]:+.3f} 像素，平均差 {r[5]:.2f}/255，权重 {r[6]:.2f}")
    z12 = cov.tiles("img", 12)
    for x, y in [z12[i] for i in np.linspace(5, len(z12) - 6, 5).astype(int)]:
        c = M.half(decode(mosaic(13, 2 * x, 2 * y, 2, 2)))
        d = M.encode(c).astype("f4") - load(12, x, y)
        print(f"4 金字塔 12/{x}/{y}：编码值平均差 {d.mean():+.3f}，平均绝对差 {np.abs(d).mean():.2f}，99% {np.percentile(np.abs(d), 99):.0f}；反射率平均绝对差 {np.abs(c - decode(load(12, x, y))).mean():.5f}")
    for z in range(5, 14):
        b = [r[2] for r in res if r[0][0] == z]
        print(f"6 z{z}: {len(b)} 块 {sum(b) / 1e6:.2f} MB，平均 {np.mean(b) / 1024:.1f} KB，{np.mean(b) / S / S:.3f} 字节/像素")
    print(f"  合计 {sum(r[2] for r in res) / 1e6:.1f} MB")
    ok = want == have and not bad and not tmp
    print("DONE verify" if ok else "FAILED 瓦片集合不对")


def preview(a):
    cov = T.Coverage.load(a.index)
    save = lambda v, n: Image.fromarray(v).save(os.path.join(CHECK, n), quality=92)
    xs, ys = [x for x, _ in cov.cover], [y for _, y in cov.cover]
    if len(cov.cover) < 64:
        save(tone(mosaic(10, min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)), "img_pilot_z10.jpg")
    bx = sorted(cov.tiles("img", 7))
    X, Y = [x for x, _ in bx], [y for _, y in bx]
    if len(bx) < 20:
        save(tone(mosaic(7, min(X), min(Y), max(X) - min(X) + 1, max(Y) - min(Y) + 1)), "img_back_z7.jpg")
    spots = [("cogarbo", 89.90, 28.25), ("kula_kangri", 90.62, 28.23)]
    # 接缝处：在 cover 里找两景权重最接近各半的地方
    q_init(a.plan)
    best = None
    for c in sorted(cov.cover):
        ws, _ = M.weights(FULL, T.tile_bounds(10, *c), 128)
        for s, w in ws.items():
            m = ndimage.uniform_filter((np.abs(w - 0.5) < 0.45).astype("f4"), 48)[24:-24, 24:-24]
            j, i = np.unravel_index(m.argmax(), m.shape)
            if best is None or m[j, i] > best[0]:
                t = T.tile_bounds(10, *c)
                k = (t[2] - t[0]) / 128
                best = (m[j, i], s.id, [o.id for o in ws], *map(float, T.merc_to_lonlat(t[0] + (i + 24.5) * k, t[3] - (j + 24.5) * k)))
    print("接缝裁切", best)
    spots.append(("blend", best[3], best[4]))
    for n, lo, la in spots:
        px, py = pixel(13, lo, la)
        save(tone(crop(13, int(px) - 768, int(py) - 768, 1536)), f"img_crop_{n}.jpg")
    print("DONE preview")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["quality", "seams", "verify", "preview"])
    p.add_argument("--index", default=os.path.join(M.TILES, "index.json"))
    p.add_argument("--plan", default=os.path.join(M.ROOT, "data", "s2_plan_pilot.json"))
    a = p.parse_args()
    try:
        {"quality": quality, "seams": seams, "verify": verify, "preview": preview}[a.cmd](a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED {type(e).__name__}: {e}")
        sys.exit(1)
