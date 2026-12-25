"""自动选景：全域每个 Sentinel-2 分幅用哪一天的影像，哪里有云、用哪一天补。只用 STAC 元数据和 160 m 概览。

步骤
 1 分幅  覆盖 cover（full）和背景（back）所需的最少分幅（贪心集合覆盖，去掉完全被邻幅盖住的）。
 2 候选  10-15 到 12-15，2024–2026。先只下 SCL 的 320 m 概览（约 20 KB/景）做初筛：某像素若在大多数日期都被标成云，
         那是雪或亮地面被误判，降低它的权重；按"扣掉常年误判之后的云量"每幅留下 K 景。
 3 筛云  留下的景读 红绿蓝 + B11（约 2.7 MB/景）。每景的参考 = 日期最近的 9 景逐像素中位数（先剔除坏像素再算第二遍）。
         看可见光 v 和短波红外 s 相对参考的变化方向：
             v 升 s 升 = 云        v 升 s 降 = 新雪（不算坏，只加一点代价）
             v 降 s 降 = 云影      v 降 s 升 = 融雪（正常）
         雪面上的云 v 不变、s 明显升高。云影还要求附近有云。处在"冰云 / 斑驳新雪"之间的含糊像素、
         以及大半幅被云盖住的雪暴日，才参考 SCL。
 4 选日  能量 = Σ 单幅代价（剩余坏像素、要补的面积、比该幅少雪日期多出的雪、霾、季节、年份）
               + Σ 邻幅接缝代价（重叠带里两景的实测色差 + 不同过境的常数）。同一次过境色差约为 0，所以自然偏向成片同日。
         从多个初始解出发，单幅改换 + "从一个种子向外生长同一次过境"的成块改换，直到不再下降。
 5 补洞  每幅最多两景，优先邻幅正在用的过境和色差小的。

用法
    python s2_plan.py --index tiles/index.json --out data/s2_plan.json --name full [--pin id1,id2] [--keep id3,id4] [--no-back]
    python s2_plan.py --box 74.0,34.7,75.3,35.7 --name west --out data/plan/west.json
        --kfull / --kback 每幅细筛多少景；--jobs 下载线程数；--limit-min 总时限（分钟，超时后重跑会接着来）
"""
import argparse
import hashlib
import json
import os
import signal
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import rasterio
from affine import Affine
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

import s2_plan_io as io
import tiling

VERSION = "14"                       # 改了筛云算法就加一，旧的筛云缓存自动失效
H = 343                             # 320 m 网格边长：选日、接缝都在这一级算
YEARS = (2026, 2025, 2024)
W = dict(left=3.0, fill=0.6, nod=0.15, snow=1.5, veil=2.0, season=0.05, year=0.01, seam=1.3, jump=0.02, twin=0.004)


class Timeout(Exception):
    pass


# ───────────── 1 分幅 ─────────────
def lookup(cells):
    """一组瓦片格子 → 快速判断点是否在里面的函数。"""
    c = np.array(sorted(cells))
    x0, y0 = c.min(0)
    g = np.zeros(tuple(c.max(0) - (x0, y0) + 1), bool)
    g[c[:, 0] - x0, c[:, 1] - y0] = True

    def f(lon, lat, z):
        mx, my = tiling.lonlat_to_merc(np.asarray(lon), np.asarray(lat))
        s = tiling.tile_size(z)
        i, j = np.floor((mx + tiling.MERC) / s).astype(int) - x0, np.floor((tiling.MERC - my) / s).astype(int) - y0
        ok = (i >= 0) & (j >= 0) & (i < g.shape[0]) & (j < g.shape[1])
        return ok & g[np.clip(i, 0, g.shape[0] - 1), np.clip(j, 0, g.shape[1] - 1)]
    return f


def sample_pts(cells, z, n):
    """每个格子 n×n 个检查点（含边界）的经纬度。"""
    s, f = tiling.tile_size(z), np.linspace(0.001, 0.999, n)
    c = np.array(sorted(cells), float)
    mx = ((c[:, 0, None, None] + f[None, None, :]) * s - tiling.MERC).repeat(n, 1).ravel()
    my = (tiling.MERC - (c[:, 1, None, None] + f[None, :, None]) * s).repeat(n, 2).ravel()
    return tiling.merc_to_lonlat(mx, my)


def set_cover(tiles, lon, lat, margin):
    """贪心集合覆盖；再把冗余的删掉。返回选中的分幅。"""
    ins = {}
    for t in tiles:
        u, v = t.frac(lon, lat)
        m = (u > margin) & (u < 1 - margin) & (v > margin) & (v < 1 - margin)
        if m.any():
            ins[t] = m
    left, pick = np.ones(lon.size, bool), []
    while left.any() and ins:
        t = max(ins, key=lambda t: ((ins[t] & left).sum(), t.code))
        if not (ins[t] & left).any():
            break
        pick.append(t)
        left &= ~ins[t]
    cnt = sum(ins[t].astype(int) for t in pick)
    for t in sorted(pick, key=lambda t: ins[t].sum()):
        if (cnt[ins[t]] > 1).all():
            pick.remove(t)
            cnt = cnt - ins[t]
    return pick, left


def half_ll(t):
    c = (np.arange(H) + 0.5) * 2 / io.N * io.SIDE
    x, y = np.meshgrid(t.x0 + c, t.y1 - c)
    return t.to_ll(x, y)


def half(a):
    """160 m → 320 m 平均。"""
    return a[:2 * H, :2 * H].reshape(H, 2, H, 2, *a.shape[2:]).mean((1, 3))


# ───────────── 2 候选和初筛 ─────────────
def pass_of(it):
    """同一次过境 = 日期 + 卫星 + 相对轨道。"""
    p = it.get("s2:product_uri") or ""
    orb = next((q for q in p.split("_") if len(q) == 4 and q[0] == "R" and q[1:].isdigit()), it["id"][:3])
    return it["datetime"][:10], it["id"][:3], orb


def season(it):
    """季节代价 0–1：11-10 到 11-30 为 0，两头线性升到 1。"""
    d = date.fromisoformat(it["datetime"][:10])
    k = (d - date(d.year, 11, 1)).days
    return max(0.0, (9 - k) / 26 if k < 9 else (k - 29) / 15)


def prior(it):
    return W["season"] * season(it) + W["year"] * (YEARS[0] - int(it["datetime"][:4]))


def dedupe(items):
    """同一次过境、同一分幅、覆盖也一样的重复处理，只留后处理的那份。"""
    out = {}
    for it in sorted(items, key=lambda i: i["id"]):
        out[pass_of(it) + (round(it.get("s2:nodata_pixel_percentage") or 0),)] = it
    return list(out.values())


def shortlist(items, rel, wide, k, keep):
    """SCL 初筛。rel 是 320 m 的有效区，wide 是连背景在内要负责的区域。返回留下的条目，并在条目里写上初筛数字。"""
    scl = np.stack([io.read(i, "SCL")[:H, :H] for i in items])
    valid = scl > 0
    cloud = np.isin(scl, (3, 8, 9, 10))
    freq = cloud.sum(0) / np.maximum(valid.sum(0), 1)
    w = np.clip(1.6 - 2 * freq, 0.05, 1) * rel      # 六成以上日期都是"云"的像素基本不计
    orb = defaultdict(list)
    for i, it in enumerate(items):
        it["cover"] = float((valid[i] & wide).sum() / wide.sum())
        it["scl_raw"] = float((cloud[i] & rel).sum() / max((valid[i] & rel).sum(), 1))
        it["scl_adj"] = float((cloud[i] * w).sum() / max((valid[i] * w).sum(), 1e-6))
        if it["cover"] > 0.03:
            orb[pass_of(it)[2]].append(it)
    out = [i for i in items if i["id"] in keep]
    best = max((max(i["cover"] for i in v) for v in orb.values()), default=0)
    for v in orb.values():
        c = max(i["cover"] for i in v)
        n = k if c > 0.9 * best else max(2, round(k * c * 0.6))      # 只扫到一角的轨道少留几景
        out += sorted(v, key=lambda i: i["scl_adj"] + 1 - i["cover"] + prior(i))[:n]
    return list({i["id"]: i for i in out}.values())


# ───────────── 3 筛云 ─────────────
def tone(r):
    """反射率 ×1.6，软肩（不切雪），伽马 2.2 → uint8。"""
    x = np.clip(np.nan_to_num(r) * 1.6, 0, None)
    y = np.where(x < 0.6, x, 0.6 + 0.4 * (1 - np.exp(-(x - 0.6) / 0.4)))
    return (y ** (1 / 2.2) * 255 + 0.5).astype("uint8")


def median(a, m):
    """沿第 0 轴的中位数，只算 m 为真的；没有就 NaN。"""
    b = np.sort(np.where(m, a, np.inf), axis=0)
    n = m.sum(0)
    r = np.take_along_axis(b, np.maximum((n - 1) // 2, 0)[None], 0)[0]
    return np.where(n > 0, r, np.nan)


def detect(x, ref, scl, freq):
    """一景的坏像素。x、ref：[红, 绿, 蓝, B11]。返回 (云, 云影)。"""
    r, g, b, s = x
    rR, gR, bR, sR = ref
    v, vR = (r + g + b) / 3, (rR + gR + bR) / 3
    ndsi = (g - s) / np.maximum(g + s, 0.02)
    dv, ds = v - vR, s - sR
    # 云是叠加上去的白光；坡面光照变化是各波段同比例变亮。按短波红外的倍数放大参考蓝光，剩下的才算云
    white = (vR > 0.3) | (b - bR * np.clip(s / np.maximum(sR, 0.02), 1, 3) > 0.04)
    ground = (dv > 0.06) & (ds > 0.03) & (ndsi < 0.4) & white              # 地面上空的水云
    onsnow = (sR < 0.2) & (ds > 0.08) & (v > 0.28) & (dv > -0.12) & (ndsi < 0.6) & (vR > 0.25)   # 雪面上空的云
    thick = (v > 0.38) & (s > 0.24) & (ndsi < 0.4) & ((dv > 0.05) | (ds > 0.06)) & white
    haze = (b - bR > 0.035) & (b - bR > (r - rR) + 0.012) & (ds > -0.02) & (vR < 0.3)             # 薄云、霾：蓝光抬得更多
    vote = np.isin(scl, (8, 9, 10)) & (freq < 0.5)
    iffy = vote & (dv > 0.05) & (s > 0.13) & (ndsi < 0.65) & (ds > -0.22)  # 冰云还是斑驳新雪，分不清时才听 SCL
    storm = vote & (dv > 0.05) if vote.mean() > 0.6 else False             # 大半幅都是云的雪暴日：厚冰云短波红外也暗，和雪分不开，听 SCL
    cloud = ground | onsnow | thick | haze | iffy | storm
    cloud = ndi.binary_opening(cloud, np.ones((2, 2)))
    lab, n = ndi.label(cloud, np.ones((3, 3)))
    if n:
        sz = np.bincount(lab.ravel())
        up = np.bincount(lab.ravel(), dv.ravel()) / sz                     # 块内平均变亮多少：小积云很亮，河滩变化不大
        nd = np.bincount(lab.ravel(), ndsi.ravel()) / sz                   # 小块还要确实不像雪，否则雪线边缘的斑驳新雪会误入
        cloud &= ((sz >= 14) | ((sz >= 4) & (up > 0.12) & (nd < 0.15)))[lab] & np.where(vR < 0.25, True, sz[lab] >= 14)
    far = ndi.distance_transform_edt(~cloud) if cloud.any() else np.full(cloud.shape, 1e9)
    dark = (v < 0.62 * vR) & (s < 0.7 * sR + 0.005) & (vR - v > 0.03) & (vR > 0.07) & (far < 75)      # 12 km 以内有云
    dark |= (s < 0.6 * sR) & (v < 0.72 * vR) & (sR > 0.08) & (vR < 0.12) & (far < 38)                  # 森林本来就暗，主要看短波红外
    dark = ndi.binary_opening(dark, np.ones((2, 2)))
    lab, n = ndi.label(dark, np.ones((3, 3)))
    if n:
        dark &= np.bincount(lab.ravel())[lab] >= 6
    return cloud, dark


def screen(job):
    """一个分幅的细筛，结果缓存成 npz。各数组按候选顺序排。"""
    code, items, path = job
    if os.path.exists(path):
        return path
    n = len(items)
    X = np.stack([np.stack([io.read(i, b) for b in io.BANDS]) for i in items])      # n×4×687×687
    ok = np.isfinite(X).all(1)
    S = np.stack([io.read(i, "SCL").repeat(2, 0).repeat(2, 1)[:io.N, :io.N] for i in items])
    freq = (np.isin(S, (8, 9, 10)) & ok).sum(0) / np.maximum(ok.sum(0), 1)
    day = np.array([(date.fromisoformat(i["datetime"][:10]) - date(int(i["datetime"][:4]), 10, 1)).days for i in items])
    yr = np.array([int(i["datetime"][:4]) for i in items])
    # 第一遍的初始坏像素：绝对阈值（亮、短波红外也亮、不像雪）加上"非常年"的 SCL 云
    ndsi = (X[:, 1] - X[:, 3]) / np.maximum(X[:, 1] + X[:, 3], 0.02)
    bad = ok & (((X[:, :3].mean(1) > 0.4) & (X[:, 3] > 0.25) & (ndsi < 0.35)) | (np.isin(S, (3, 8, 9, 10)) & (freq < 0.5)))
    cloud, shadow = np.zeros_like(ok), np.zeros_like(ok)
    for _ in range(2):
        good = ok & ~bad
        base = np.stack([median(X[:, b], np.where(good.sum(0) >= 2, good, ok)) for b in range(4)])
        new = np.zeros_like(bad)
        for i in range(n):
            o = np.argsort(np.abs(day - day[i]) + 12 * np.abs(yr - yr[i]) + 1e3 * (np.arange(n) == i))[:9]
            o = o[o != i]
            m = good[o]
            ref = np.stack([median(X[o, b], m) for b in range(4)])
            ref = np.where(m.sum(0) >= 3, ref, base)
            with np.errstate(invalid="ignore"):
                c, d = detect(np.nan_to_num(X[i]), ref, S[i], freq)
            cloud[i], shadow[i] = c & ok[i], d & ok[i] & ~c
            new[i] = cloud[i] | shadow[i]
        bad = new
    disk = np.hypot(*np.mgrid[-2:3, -2:3]) <= 2.3
    mask = np.stack([ndi.binary_dilation(b, disk) for b in bad]) & ok       # 外扩两个像素
    snow = (ndsi > 0.4) & (X[:, 1] > 0.18) & ok & ~mask
    # 霾：暗的无雪地面上，蓝光比这个像素自己最清澈的日期（第 10 百分位附近）抬高多少
    B = np.sort(np.where(ok & ~mask & ~snow, X[:, 2], np.inf), axis=0)
    clean = B[max(1, n // 10)]
    veil = np.clip(np.nan_to_num(X[:, 2] - clean, nan=0, neginf=0, posinf=0) - 0.008, 0, 0.12) * (ok & ~mask & ~snow & (clean < 0.15))
    tmp = path[:-4] + f".{os.getpid()}.npz"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(tmp, ids=[i["id"] for i in items],
             rgb=np.stack([half(tone(np.moveaxis(X[i, :3], 0, 2)).astype("float32")).round().astype("uint8") for i in range(n)]),
             ok=np.stack([half(o.astype("float32")) > 0.99 for o in ok]), bad=np.stack([half(m.astype("float32")) > 0.3 for m in mask]),
             snow=np.stack([half(s.astype("float32")) > 0.5 for s in snow]),
             veil=np.stack([(half(q.astype("float32")) * 2000).astype("uint8") for q in veil]),
             cloud=np.stack([half(c.astype("float32")) > 0.5 for c in cloud]), shadow=np.stack([half(c.astype("float32")) > 0.5 for c in shadow]),
             full=np.packbits(mask | ~ok, axis=-1), mask=np.packbits(mask, axis=-1))
    os.replace(tmp, path)
    return path


# ───────────── 4 选日 ─────────────
class Solver:
    def __init__(self, T, pins):
        """T: {code: dict(items, rel, rgb, ok, bad, snow, tile, use)}"""
        self.T, self.codes = T, list(T)
        self.unary, self.info, self.pas, self.allowed = {}, {}, {}, {}
        for c, t in T.items():
            n = len(t["items"])
            self.pas[c] = [pass_of(i) for i in t["items"]]
            a = t["rel"].sum()
            usable = t["ok"] & ~t["bad"]
            u, inf = np.zeros(n), []
            snow = (t["snow"] & t["rel"]).sum((1, 2)) / np.maximum((usable & t["rel"]).sum((1, 2)), 1)
            snow = snow - np.percentile(snow, 10)
            veil = (t["veil"] * t["rel"].astype("f4")).sum((1, 2)) / 2000 / np.maximum((usable & t["rel"]).sum((1, 2)), 1)
            for k in range(n):
                nod = (~t["ok"][k] & t["rel"]).sum() / a
                bad = (t["bad"][k] & t["ok"][k] & t["rel"]).sum() / a
                _, left = self.fills(c, k, {}, usable)
                filled = max(nod + bad - left, 0)
                fb = min(bad, filled)
                u[k] = (W["left"] * left + W["fill"] * fb + W["nod"] * (filled - fb) + W["snow"] * max(snow[k], 0)
                        + W["veil"] * veil[k] + prior(t["items"][k]))
                inf.append(dict(nod=nod, bad=bad, left=left, snow=float(snow[k]), veil=float(veil[k])))
            self.unary[c], self.info[c] = u, inf
            pin = [k for k in range(n) if t["items"][k]["id"] in pins]
            self.allowed[c] = pin or list(range(n))
        self.pairs()

    def fills(self, c, k, near, usable=None, most=2):
        """给主景 k 贪心选补景。near：邻幅主景的过境 → 加分。返回 ([补景], 剩余坏像素比例)。"""
        t = self.T[c]
        usable = t["ok"] & ~t["bad"] if usable is None else usable
        a, out = t["rel"].sum(), []
        hole = t["rel"] & ~usable[k]
        for _ in range(most):
            if hole.sum() / a < 0.002:
                break
            gain = (usable & hole).sum((1, 2)) / a
            # 补进来的这块里雪占多少。比"这块在少雪日期的雪量"多出来的部分是新雪，补上去就是一块白斑，要扣分
            snow = (t["snow"] & usable & hole).sum((1, 2)) / np.maximum((usable & hole).sum((1, 2)), 1)
            cand = gain >= 0.0015
            base = np.percentile(snow[cand], 10) if cand.any() else 0.0
            sc = np.full(len(gain), -1.0)
            for j in np.argsort(-gain)[:14]:
                if j == k or j in out or gain[j] < 0.0015:
                    continue
                both = usable[k] & usable[j]
                both[::2] = False
                d = np.abs(t["rgb"][k][both].astype("i2") - t["rgb"][j][both]).mean() / 255 if both.sum() > 200 else 0.06
                p = self.pas[c][j]
                sc[j] = (gain[j] * (1 - 2 * min(d, .25)) * (1.0 if p == self.pas[c][k] or p in near else 0.93) * (1 - min(2.5 * max(snow[j] - base, 0), 0.85))
                         - 0.1 * prior(t["items"][j]) * gain[j])
            j = int(sc.argmax())
            if sc[j] <= 0:
                break
            out.append(j)
            hole = hole & ~usable[j]
        left = float(hole.sum() / a)
        if near:                                             # 最终补景：再看 cover 之外（只供背景级别）的刈幅缺口
            gap = t["wide"] & ~t["ok"][[k] + out].any(0)
            if len(out) < most and gap.sum() > 0.01 * t["wide"].sum():
                gain = (usable & gap).sum((1, 2)) / gap.sum()
                snow = (t["snow"] & usable & gap).sum((1, 2)) / np.maximum((usable & gap).sum((1, 2)), 1)
                base = np.percentile(snow[gain > 0.05], 10) if (gain > 0.05).any() else 0.0
                sc = [g * (1.0 if self.pas[c][j] in near else 0.85) * (1 - min(2.5 * max(snow[j] - base, 0), 0.85)) - prior(t["items"][j])
                      for j, g in enumerate(gain)]
                j = int(np.argmax(sc))
                if gain[j] > 0.05:
                    out.append(j)
        return out, left

    def pairs(self):
        """邻幅重叠带里每对候选的实测色差（显示空间，0–1）。"""
        self.S, self.nb = {}, defaultdict(list)
        ll = {c: half_ll(t["tile"]) for c, t in self.T.items()}
        for i, a in enumerate(self.codes):
            for b in self.codes[i + 1:]:
                ta, tb = self.T[a], self.T[b]
                ca, cb = ta["tile"].center, tb["tile"].center
                if abs(ca[0] - cb[0]) > 2.6 or abs(ca[1] - cb[1]) > 2.1:
                    continue
                u, v = tb["tile"].frac(ll[a][0][::2, ::2], ll[a][1][::2, ::2])
                iu, iv = np.floor(u * io.N / 2).astype(int), np.floor(v * io.N / 2).astype(int)
                m = (iu >= 0) & (iv >= 0) & (iu < H) & (iv < H)
                m[m] &= tb["any"][iv[m], iu[m]]
                m &= ta["any"][::2, ::2]
                if m.sum() < 60:
                    continue
                ja, ia = np.nonzero(m)
                ja, ia, jb, ib = ja * 2, ia * 2, iv[m], iu[m]
                A, B = ta["rgb"][:, ja, ia].astype("f4") / 255, tb["rgb"][:, jb, ib].astype("f4") / 255
                ga, gb = (ta["ok"] & ~ta["bad"])[:, ja, ia], (tb["ok"] & ~tb["bad"])[:, jb, ib]
                M = np.full((len(A), len(B)), 0.08)
                for p in range(len(A)):
                    for q in range(len(B)):
                        g = ga[p] & gb[q]
                        if g.sum() >= 40:
                            M[p, q] = np.abs(A[p][g] - B[q][g]).mean()
                        P, Q = self.pas[a][p], self.pas[b][q]
                        M[p, q] = W["seam"] * M[p, q] + (0 if P == Q else W["twin"] if P[0] == Q[0] else W["jump"])
                # 一条完整的边（约 10×110 km）在这个采样下约 2600 点
                w = min(m.sum() / 2600, 1.0)
                self.S[a, b], self.S[b, a] = w * M, w * M.T
                self.nb[a].append(b)
                self.nb[b].append(a)

    def energy(self, L):
        return sum(self.unary[c][k] for c, k in L.items()) + sum(self.S[a, b][L[a], L[b]] for a in L for b in self.nb[a] if a < b)

    def local(self, L, c, k):
        return self.unary[c][k] + sum(self.S[c, b][k, L[b]] for b in self.nb[c])

    def descend(self, L):
        by = defaultdict(lambda: defaultdict(list))
        for c in self.codes:
            for k in self.allowed[c]:
                by[self.pas[c][k]][c].append(k)
                by[self.pas[c][k][0]][c].append(k)          # 同一天的不同轨道也算一组
        while True:
            moved = False
            for c in self.codes:
                k = min(self.allowed[c], key=lambda k: self.local(L, c, k))
                if self.local(L, c, k) < self.local(L, c, L[c]) - 1e-9:
                    L[c], moved = k, True
            for p, have in by.items():
                done = set()
                for seed in have:
                    if seed in done or L[seed] in have[seed]:
                        continue
                    M, gain, best, front, bestM, seen = dict(L), 0.0, 0.0, [seed], None, set()
                    while front:                             # 每次并入让能量降得最多（或升得最少）的邻幅
                        opt = [(self.local(M, c, k) - self.local(M, c, M[c]), c, k) for c in front for k in have[c]]
                        d, c, k = min(opt)
                        if gain + d > 0.6:
                            break
                        gain += d
                        M[c] = k
                        seen.add(c)
                        front = sorted((set(front) | {b for b in self.nb[c] if b in have and M[b] not in have[b]}) - seen)
                        if gain < best - 1e-9:
                            best, bestM = gain, dict(M)
                    if bestM:
                        L, moved = bestM, True
                        done |= seen
            if not moved:
                return L

    def solve(self):
        starts = [{c: min(self.allowed[c], key=lambda k: self.unary[c][k]) for c in self.codes}]
        days = defaultdict(dict)
        for c in self.codes:
            for k in self.allowed[c]:
                d = self.pas[c][k][0]
                if (c not in days[d] or self.unary[c][k] < self.unary[c][days[d][c]]):
                    days[d][c] = k
        rank = sorted(days, key=lambda d: -sum(max(0.5 - self.unary[c][k], 0) for c, k in days[d].items()))
        for first in rank[:8]:                               # 以第 first 天打底，其余按各日的总收益贪心补齐
            L = {}
            for d in [first] + rank:
                L.update({c: k for c, k in days[d].items() if c not in L and self.unary[c][k] < self.unary[c].min() + 0.25})
            starts.append({**starts[0], **L})
        res = [self.descend(dict(s)) for s in starts]
        es = [self.energy(r) for r in res]
        print("  各初始解收敛后的能量：" + " ".join(f"{e:.3f}" for e in es))
        return res[int(np.argmin(es))]


# ───────────── 5 输出 ─────────────
def font(sz):
    for p in ("/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def sheet(T, L, path, codes, size):
    """接触印样：每幅主景一张缩略图，坏像素描红边，按地理位置排（西→东，北在上）。"""
    cols = sorted({(T[c]["tile"].zone, T[c]["tile"].e100) for c in codes})
    rows = sorted({T[c]["tile"].n100 for c in codes}, reverse=True)
    im = Image.new("RGB", (len(cols) * (size + 6), len(rows) * (size + 28)), (24, 24, 28))
    dr, ft = ImageDraw.Draw(im), font(max(12, size // 24))
    for c in codes:
        t, k = T[c], L[c]
        a = t["rgb"][k].copy()
        a[~t["ok"][k]] = (60, 60, 70)
        big = np.array(Image.fromarray(a).resize((size, size), Image.LANCZOS))
        m = np.array(Image.fromarray((t["bad"][k] & t["ok"][k]).astype("u1") * 255).resize((size, size))) > 127
        big[m & ~ndi.binary_erosion(m)] = (255, 30, 30)
        x, y = cols.index((t["tile"].zone, t["tile"].e100)) * (size + 6), rows.index(t["tile"].n100) * (size + 28)
        im.paste(Image.fromarray(big), (x, y + 24))
        f = t["info"][k]
        dr.text((x + 4, y + 2), f"{c} {t['items'][k]['datetime'][:10]} {t['use']} 坏{100 * f['bad']:.1f}% 缺{100 * f['nod']:.0f}%", (240, 240, 240), font=ft)
    im.save(path, quality=88)


def mosaic(T, order, cells, z, path, width=2400):
    """按最终优先级拼成一张墨卡托图，直接看接缝；返回 cells 范围内没有任何干净像素的比例。"""
    c = np.array(sorted(cells))
    s = tiling.tile_size(z)
    x0, x1, y0, y1 = c[:, 0].min(), c[:, 0].max() + 1, c[:, 1].min(), c[:, 1].max() + 1
    px = min(width, int((x1 - x0) * 128 if z == 10 else (x1 - x0) * 512))
    st = (x1 - x0) * s / px
    mx = x0 * s - tiling.MERC + (np.arange(px) + 0.5) * st
    my = tiling.MERC - y0 * s - (np.arange(int((y1 - y0) * s / st)) + 0.5) * st
    lon, lat = tiling.merc_to_lonlat(*np.meshgrid(mx, my))
    inside = lookup(cells)(lon, lat, z)
    out, todo, cache = np.zeros((*lon.shape, 3), "u1"), inside.copy(), {}
    for code, k in order:
        t = T[code]
        if code not in cache:
            u, v = t["tile"].frac(lon, lat)
            iu, iv = np.floor(u * io.N / 2).astype(int), np.floor(v * io.N / 2).astype(int)
            m = (iu >= 0) & (iv >= 0) & (iu < H) & (iv < H)
            cache[code] = (np.flatnonzero(m), iv[m], iu[m])
        ix, iv, iu = cache[code]
        g = (t["ok"][k] & ~t["bad"][k])[iv, iu] & todo.ravel()[ix]
        out.reshape(-1, 3)[ix[g]] = t["rgb"][k][iv[g], iu[g]]
        todo.ravel()[ix[g]] = False
    out[todo] = (255, 0, 255)                                # 品红 = 没有干净像素
    Image.fromarray(out).save(path, quality=90)
    return float(todo.sum() / max(inside.sum(), 1))


def write_mask(t, k, path, fills=None):
    """坏像素掩膜（1 = 坏）。fills 只对主景给：主景坏、补景也都没有干净像素的地方不标坏，切片时就用主景原样，不会留洞。"""
    get = lambda q, i: np.unpackbits(t[q][i], axis=-1)[:, :io.N]
    m = get("mask", k)
    if fills is not None:
        hole = m.astype(bool)
        for j in fills:
            hole &= get("full", j).astype(bool)
        m = np.where(hole, 0, m).astype("uint8")
    if not m.any():
        return None
    r = io.SIDE / io.N
    with rasterio.open(path, "w", driver="GTiff", width=io.N, height=io.N, count=1, dtype="uint8", compress="deflate",
                       crs=f"EPSG:{t['tile'].epsg}", transform=Affine(r, 0, t["tile"].x0, 0, -r, t["tile"].y1)) as d:
        d.write(m, 1)
    return os.path.relpath(path, io.ROOT)


def run(a):
    t0 = time.time()
    if a.box:
        b = [float(v) for v in a.box.split(",")]
        (xa, ya), (xb, yb) = tiling.tile_of(b[0], b[3], 10), tiling.tile_of(b[2], b[1], 10)
        cover, back = [(x, y) for x in range(xa, xb + 1) for y in range(ya, yb + 1)], []
    else:
        d = json.load(open(a.index))
        cover, back = [tuple(c) for c in d["cover"]["cells"]], [] if a.no_back else [tuple(c) for c in d["back"]["cells"]]
    in_cover, in_back = lookup(cover), lookup(back) if back else None
    pins = set(filter(None, a.pin.split(",")))
    keeps = pins | set(filter(None, a.keep.split(",")))      # --keep 只保证进候选，用不用由求解决定

    # 1 分幅
    lon, lat = sample_pts(cover, 10, 15)
    pool_t = io.all_tiles(lon.min() - .2, lat.min() - .2, lon.max() + .2, lat.max() + .2)
    if back:
        blon, blat = sample_pts(back, 7, 90)
        pool_t = io.all_tiles(blon.min(), blat.min(), blon.max(), blat.max())
    probe = [("%d-11-01" % YEARS[0], "%d-11-20" % YEARS[0])]
    have = io.stac([t.code for t in pool_t], probe)
    pool_t = [t for t in pool_t if have[t.code]]
    full, miss = set_cover(pool_t, lon, lat, 0.012)
    full += [t for t in pool_t if t not in full and any(p.split("_")[1] == t.code for p in pins)]
    use = {t.code: "full" for t in full}
    tiles = list(full)
    if back:
        got = in_cover(blon, blat, 10)
        for t in full:
            u, v = t.frac(blon, blat)
            got |= (u > .012) & (u < .988) & (v > .012) & (v < .988)
        extra, bmiss = set_cover([t for t in pool_t if t not in full], blon[~got], blat[~got], 0.012)
        tiles += extra
        use.update({t.code: "back" for t in extra})
        print(f"背景里没有任何分幅覆盖的检查点：{bmiss.mean():.2%}")
    print(f"分幅：full {len(full)}，back {len(tiles) - len(full)}；cover 没盖住的检查点 {miss.mean():.2%}", flush=True)

    # 2 候选
    win = [(f"{y}-10-15", f"{y}-12-15") for y in YEARS]
    items = {c: dedupe(v) for c, v in io.stac([t.code for t in tiles], win).items()}
    T = {}
    for t in tiles:
        ll = half_ll(t)
        rel = in_cover(*ll, 10) if use[t.code] == "full" else in_back(*ll, 7) & ~in_cover(*ll, 10)
        if rel.sum() < 50 or not items[t.code]:
            print(f"  跳过 {t.code}：有效区太小或没有影像")
            continue
        # full 幅在 cover 之外的部分也要供背景级别用，刈幅边缘的缺口得有人补
        T[t.code] = dict(tile=t, use=use[t.code], rel=rel, wide=rel | in_back(*ll, 7) if back else rel)
        if use[t.code] == "back":                       # 背景幅多而且要求低，先按元数据留 30 景左右再下 SCL
            orb = defaultdict(list)                     # 按轨道分别留：只扫到一角的轨道是补刈幅边缘缺口用的，不能被挤掉
            for i in sorted(items[t.code], key=lambda i: i["id"] not in pins and i["eo:cloud_cover"] / 100 + prior(i)):
                orb[pass_of(i)[2]].append(i)
            items[t.code] = [i for v in orb.values() for i in v[:max(12, 30 // len(orb))]]
    ncand = {c: len(items[c]) for c in T}
    print(f"候选 {sum(ncand.values())} 景，每幅 {min(ncand.values())}–{max(ncand.values())}，中位 {int(np.median(list(ncand.values())))}", flush=True)
    io.pool(lambda i: io.fetch(i, "SCL"), [i for c in T for i in items[c] if not os.path.exists(io.band_path(i, "SCL"))], a.jobs, "SCL")
    b_scl = io.stats["bytes"]
    for c, t in T.items():
        t["items"] = sorted(shortlist(items[c], t["rel"], t["wide"], a.kfull if t["use"] == "full" else a.kback, keeps), key=lambda i: i["id"])
    todo = [(i, b) for t in T.values() for i in t["items"] for b in io.BANDS if not os.path.exists(io.band_path(i, b))]
    nsel = sum(len(t["items"]) for t in T.values())
    print(f"细筛 {nsel} 景；要下载 {len(todo)} 个波段概览", flush=True)
    io.pool(lambda j: io.fetch(*j), todo, a.jobs, "概览")
    print(f"下载用量：STAC+SCL {b_scl / 1e6:.0f} MB，波段 {(io.stats['bytes'] - b_scl) / 1e6:.0f} MB，已用 {time.time() - t0:.0f}s", flush=True)

    # 3 筛云
    jobs = []
    for c, t in T.items():
        key = hashlib.md5((VERSION + ",".join(i["id"] for i in t["items"])).encode()).hexdigest()[:10]
        t["npz"] = os.path.join(io.CACHE, "screen", f"{c}_{key}.npz")
        jobs.append((c, t["items"], t["npz"]))
    with ProcessPoolExecutor(6) as ex:
        for k, _ in enumerate(ex.map(screen, jobs), 1):
            if k % 10 == 0 or k == len(jobs):
                print(f"  筛云 {k}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    for t in T.values():
        with np.load(t["npz"]) as z:
            t.update({k: z[k] for k in ("rgb", "ok", "bad", "snow", "veil", "mask", "full")})
        t["any"] = t["rel"]

    # 4 选日、补洞
    S = Solver(T, pins)
    L = S.solve()
    for c, t in T.items():
        t["info"] = S.info[c]
        t["fill"], t["left"] = S.fills(c, L[c], {S.pas[b][L[b]] for b in S.nb[c]})
    size = defaultdict(int)
    for c in T:
        size[S.pas[c][L[c]]] += 1
    codes = sorted(T, key=lambda c: (T[c]["use"] == "back", -size[S.pas[c][L[c]]], S.pas[c][L[c]], S.info[c][L[c]]["bad"]))
    order = []
    for u in ("full", "back"):
        cu = [c for c in codes if T[c]["use"] == u]
        order += [(c, L[c]) for c in cu] + [(c, T[c]["fill"][n]) for n in (0, 1) for c in cu if len(T[c]["fill"]) > n]

    # 5 输出
    scenes = [dict(id=T[c]["items"][k]["id"], use=T[c]["use"],
                   mask=write_mask(T[c], k, os.path.join(io.ROOT, "data", "s2_masks", T[c]["items"][k]["id"] + ".tif"),
                                   T[c]["fill"] if k == L[c] else None)) for c, k in order]
    io.save(a.out, json.dumps(dict(note="s2_plan.py 自动选景，顺序即优先级", scenes=scenes), ensure_ascii=False, indent=1).encode())
    chk = os.path.join(io.ROOT, "data", "check")
    fu = [c for c in codes if T[c]["use"] == "full"]
    sheet(T, L, f"{chk}/plan_{a.name}.jpg", fu, 640 if len(fu) <= 16 else 343)
    left = mosaic(T, order, cover, 10, f"{chk}/plan_{a.name}_mosaic.jpg")
    if back:
        sheet(T, L, f"{chk}/plan_{a.name}_back.jpg", codes, 240)
        mosaic(T, order, back, 7, f"{chk}/plan_{a.name}_back_mosaic.jpg")
    lines = [f"# 选景 {a.name}", "", f"full {len(fu)} 幅，back {len(codes) - len(fu)} 幅；cover 内拼合后仍无干净像素 {left:.2%}", "",
             "过境（日期 卫星 轨道）用于几幅主景：" + "；".join(f"{' '.join(p)} ×{n}" for p, n in sorted(size.items(), key=lambda q: -q[1])), "",
             "分幅 | 用途 | 主景 | 主景坏 % | 主景缺 % | 补景 | 补后剩 % | eo:cloud_cover | 同幅单独最优（代价差）", "---|---|---|---|---|---|---|---|---"]
    for c in sorted(codes, key=lambda c: (T[c]["use"] == "back", T[c]["tile"].center[0])):
        t, k = T[c], L[c]
        f, m = t["info"][k], int(np.argmin(S.unary[c]))
        lines.append(f"{c} | {t['use']} | {t['items'][k]['id']} | {100 * f['bad']:.2f} | {100 * f['nod']:.1f} | "
                     f"{' '.join(t['items'][j]['datetime'][:10] + '/' + S.pas[c][j][2] for j in t['fill']) or '—'} | {100 * t['left']:.2f} | "
                     f"{t['items'][k]['eo:cloud_cover']:.1f} | {t['items'][m]['datetime'][:10]}（{S.unary[c][k] - S.unary[c][m]:+.3f}）")
    io.save(os.path.join(io.CACHE, "summary.md" if a.name == "full" else f"summary_{a.name}.md"), "\n".join(lines).encode())
    det = {c: [dict(id=i["id"], cost=round(float(S.unary[c][k]), 4), **{q: round(float(v), 4) for q, v in S.info[c][k].items()},
                    cc=i["eo:cloud_cover"], scl_raw=round(i["scl_raw"], 4), scl_adj=round(i["scl_adj"], 4)) for k, i in enumerate(t["items"])] for c, t in T.items()}
    io.save(os.path.join(io.CACHE, f"scores_{a.name}.json"), json.dumps(det, indent=0).encode())
    print("\n".join(lines))
    print(f"总用时 {time.time() - t0:.0f}s，下载 {io.stats['bytes'] / 1e6:.0f} MB")
    return f"{len(scenes)} 景 → {a.out}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default=os.path.join(io.ROOT, "tiles", "index.json"))
    p.add_argument("--box", default="")
    p.add_argument("--out", default=os.path.join(io.ROOT, "data", "s2_plan.json"))
    p.add_argument("--name", default="full")
    p.add_argument("--pin", default="")
    p.add_argument("--keep", default="", help="逗号分隔的景 id：初筛时一定留下（初筛偏向新年份，会漏掉旧年份的少雪景）")
    p.add_argument("--no-back", action="store_true")
    p.add_argument("--kfull", type=int, default=16)
    p.add_argument("--kback", type=int, default=8)
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--limit-min", type=float, default=110)
    a = p.parse_args()

    def alarm(*_):
        raise Timeout
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(int(a.limit_min * 60))
    try:
        line = "DONE " + run(a)
        code = 0
    except Timeout:
        line, code = f"TIMEOUT 超过 {a.limit_min:.0f} 分钟；缓存已保留，重跑会接着来", 2
    except BaseException as e:
        import traceback
        traceback.print_exc()
        line, code = f"FAILED {type(e).__name__}: {e}", 1
    sys.stderr.flush()
    print(line, flush=True)
    os._exit(code)


if __name__ == "__main__":
    main()
