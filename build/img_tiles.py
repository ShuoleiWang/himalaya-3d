"""影像瓦片：把多景 Sentinel-2 L2A 镶嵌、重投影到 Web 墨卡托，切成 5–13 级 WebP。约定见 tiling.py。

流程
    1. 每一景先只下载 COG 文件头和 160 m 概览（每波段约 0.7 MB），算出无数据区、云掩膜和羽化权重。
    2. 用同一套权重在粗网格上预演，得到"每个 10 级格子真正用到哪些景、哪些 1024×1024 内部块"，
       只下载这些块（多连接 Range 请求，写进同样偏移的稀疏文件，GDAL 可以直接读）。
    3. 逐格处理（多进程）：10 m → 13 级网格，三次卷积；12、11、10 级在线性反射率里逐级 2×2 平均；同时编码。
       一景不再有格子需要时立刻删除，磁盘占用受 --disk-gb 限制。
    4. 背景 9–5 级：全部景的 160 m 概览按同样规则镶嵌，cover 内换成细数据的平均值；没有数据的像素为 0。

镶嵌规则
    每景有两个羽化系数：g（到云、阴影或数据边缘的距离）和 v（只看数据边缘），FEATHER 米内从 0 平滑升到 1。
    按优先级从前往后叠：先叠全部 g 层，再用 v 层补剩余的份额，最后按总权重归一。
    系数在每景自己的 UTM 网格上算好，因此相邻格子、不同进程得到的权重完全一致。

可续跑
    每个格子的签名（景、权重、编码参数）写在 data/img/done/，签名相同且瓦片齐全就跳过；换了方案会自动重做。

用法
    python img_tiles.py [--index tiles/index.json] [--plan data/s2_plan_pilot.json] [--keep] [--download-only]
                        [--back-only] [--workers 8] [--conns 16] [--disk-gb 12] [--quality 85] [--max-min 720]
    最后一行一定是 DONE / FAILED / TIMEOUT 之一。
"""
import argparse
import glob
import hashlib
import io
import json
import os
import queue
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
import rasterio
import rasterio.errors
from affine import Affine
from PIL import Image
from rasterio.warp import Resampling, reproject, transform, transform_bounds
from scipy import ndimage

import tiling as T

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)   # rasterio 内部误报，结果不受影响

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
WORK = os.environ.get("IMG_WORK", os.path.join(ROOT, "data", "img"))      # 两个环境变量只给测试用
TILES = os.environ.get("IMG_TILES", os.path.join(ROOT, "tiles"))
STAC = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/"
UA = {"User-Agent": "terrain-viewer-dev/0.1"}
BANDS = ("red", "green", "blue")
FEATHER = 640.0        # 羽化宽度（米）
OVR = 3                # 概览层号：0,1,2,3 = 20,40,80,160 m
BLK = 1024             # COG 内部块边长
HEAD = 760_000         # 首个请求的字节数：文件头 + 160 m 概览通常都在里面
CHUNK = 4_000_000      # 单个 Range 请求的目标大小
N13 = 8 * T.IMG["size"]   # 一个 10 级格子在 13 级上的边长（4096）
MERC_CRS = "EPSG:3857"
W = lambda *p: os.path.join(WORK, *p)


# ───────────── 下载 ─────────────
class Net:
    """字节计数和重试；失败后从已收到的位置继续。"""
    bytes = 0
    last = time.time()
    stop = False
    lock = threading.Lock()

    @classmethod
    def get(cls, url, start=None, length=None, tries=8):
        buf, total = bytearray(), None
        for k in range(tries):
            if cls.stop:
                raise RuntimeError("已中止")
            try:
                h = dict(UA)
                if start is not None:
                    h["Range"] = f"bytes={start + len(buf)}-{start + length - 1}"
                with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=45) as r:
                    if start is not None:
                        if r.status != 206:
                            raise OSError(f"服务器没有按 Range 返回（{r.status}）")
                        total = int(r.headers["Content-Range"].split("/")[1])
                        length = min(length, total - start)
                    else:
                        buf.clear()
                    while not cls.stop and (b := r.read(65536)):
                        buf += b
                        with cls.lock:
                            cls.bytes += len(b)
                            cls.last = time.time()
                if start is None or len(buf) == length:
                    return bytes(buf), total
            except urllib.error.HTTPError as e:
                if e.code in (400, 403, 404):
                    raise
            except OSError:
                pass
            time.sleep(min(30, 1.5 ** k))
        raise OSError(f"重试 {tries} 次仍失败：{url} @{start}")


def item(sid):
    p = W("stac", sid + ".json")
    if not os.path.exists(p):
        atomic(p, Net.get(STAC + sid)[0])
    return json.load(open(p))


def atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def block_table(ds, ovr=None):
    """{(列, 行): (偏移, 字节数)}"""
    bw, bh = ds.block_shapes[0][::-1] if ovr is None else (512, 512)
    f = 1 if ovr is None else 2 ** (ovr + 1)
    nx, ny = -(-(-(-ds.width // f)) // bw), -(-(-(-ds.height // f)) // bh)
    g = lambda k, x, y: int(ds.get_tag_item(f"BLOCK_{k}_{x}_{y}", "TIFF", bidx=1, ovr=ovr) or 0)
    return {(x, y): (g("OFFSET", x, y), g("SIZE", x, y)) for y in range(ny) for x in range(nx)}


# ───────────── 每景的 160 m 概览、羽化系数、文件头 ─────────────
def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def prep_scene(sid):
    """下载文件头和 160 m 概览，写 ovr/<sid>.npz。已有就跳过。"""
    out = W("ovr", sid + ".npz")
    if os.path.exists(out):
        return
    it = item(sid)
    rgb, tables = [], []
    for b in BANDS:
        a = it["assets"][b]
        rb = (a.get("raster:bands") or [{}])[0]
        head, total = Net.get(a["href"], 0, HEAD)
        with rasterio.MemoryFile(head) as m, m.open() as ds:
            assert ds.overviews(1) == [2, 4, 8, 16] and ds.block_shapes[0] == (BLK, BLK), f"{sid} 的 COG 结构和预期不同"
            end = max(o + n for o, n in block_table(ds, OVR).values())
            tab = block_table(ds)
            crs, tr, shape = ds.crs.to_wkt(), ds.transform, ds.shape
        if end > len(head):
            head += Net.get(a["href"], len(head), end - len(head))[0]
        with rasterio.MemoryFile(head) as m, m.open(overview_level=OVR) as ds:
            rgb.append(ds.read(1))
            otr = ds.transform
        ifd = min(o for o, n in block_table_mem(head).values() if o)   # 第一块数据之前都是文件头
        atomic(W("hdr", f"{sid}_{b}.hdr"), head[:ifd])
        tables.append([[x, y, o, n] for (x, y), (o, n) in tab.items() if n])
        meta = dict(scale=rb.get("scale", 1e-4), offset=rb.get("offset", 0.0), total=total)
        tables[-1] = dict(meta, href=a["href"], blocks=tables[-1])
    rgb = np.stack(rgb)
    # -0.1 的偏移要不要减，不能只信条目里的标记：2024 年一批 S2C 条目写着 boa_offset_applied = false，COG 里其实已经减过，
    # 再减一次整景发黑。没减过的话 DN 都在 1000 上下以上，所以任何一个波段最暗的 1% 低于 900 就按已减过处理（和 s2_plan_io.py 同一判据）。
    p1 = min((float(np.percentile(b[b > 0], 1)) for b in rgb if (b > 0).any()), default=0.0)
    if it["properties"].get("earthsearch:boa_offset_applied") or p1 < 900:
        for t in tables:
            t["offset"] = 0.0
    # 无数据区：三个波段全为 0、并且和瓦片边缘相连的区域（阴影里零星的 0 不算），再扩 2 个像素避开条带毛边
    lab, _ = ndimage.label((rgb == 0).all(0))
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    nod = np.isin(lab, edge[edge > 0])
    nod = ndimage.binary_dilation(nod, iterations=2) if nod.any() else nod
    bands = json.dumps(tables)
    buf = io.BytesIO()
    np.savez_compressed(buf, rgb=rgb, nodata=nod, otr=np.array(otr)[:6], tr=np.array(tr)[:6], shape=shape, crs=crs, bands=bands)
    atomic(out, buf.getvalue())


def block_table_mem(head):
    with rasterio.MemoryFile(head) as m, m.open() as ds:
        return block_table(ds, OVR)


class Scene:
    """一景的几何、概览和羽化系数（全部来自 ovr/<sid>.npz 和方案里的掩膜）。"""

    def __init__(self, sid, use, mask):
        z = np.load(W("ovr", sid + ".npz"))
        self.id, self.use, self.crs = sid, use, str(z["crs"])
        self.otr, self.tr = Affine(*z["otr"]), Affine(*z["tr"])
        self.h, self.w = map(int, z["shape"])
        self.rgb, self.bands = z["rgb"], json.loads(str(z["bands"]))
        nod = z["nodata"]
        bad = nod
        if mask:
            m = np.zeros(nod.shape, "uint8")
            with rasterio.open(os.path.join(ROOT, mask)) as ds:
                src = (ds.read(1) == 1).astype("uint8")
                reproject(src, m, src_transform=ds.transform, src_crs=ds.crs, dst_transform=self.otr, dst_crs=self.crs,
                          resampling=Resampling.max)
            bad = nod | (m > 0)
        self.v = self.feather(nod)
        self.g = self.v if bad is nod else np.minimum(self.v, self.feather(bad))
        self.bounds = (self.tr.c, self.tr.f + self.h * self.tr.e, self.tr.c + self.w * self.tr.a, self.tr.f)

    def feather(self, bad):
        d = ndimage.distance_transform_edt(np.pad(~bad, 1))[1:-1, 1:-1]
        return smooth((d - 1) * self.otr.a / FEATHER).astype("float32")

    def hits(self, box):
        w, s, e, n = transform_bounds(MERC_CRS, self.crs, *box, densify_pts=9)
        return w < self.bounds[2] and e > self.bounds[0] and s < self.bounds[3] and n > self.bounds[1]

    def warp(self, src, tr, dst_tr, n, how):
        out = np.zeros((n, n), "float32")
        reproject(src, out, src_transform=tr, src_crs=self.crs, dst_transform=dst_tr, dst_crs=MERC_CRS, resampling=how,
                  tolerance=0.02)
        return out


def grid(box, n):
    return Affine((box[2] - box[0]) / n, 0, box[0], 0, -(box[3] - box[1]) / n, box[3])


def weights(scenes, box, n):
    """在 box 上 n×n 个像素处各景的归一化权重：{景: (n, n)}，以及有数据的范围。"""
    tr = grid(box, n)
    rem, out, total = np.ones((n, n), "float32"), {}, np.zeros((n, n), "float32")
    near = [s for s in scenes if s.hits(box)]
    masked = any(s.g is not s.v for s in near)
    for layer in ("g", "v") if masked else ("v",):
        for s in near:
            if not rem.any():
                break
            a = s.warp(getattr(s, layer), s.otr, tr, n, Resampling.bilinear)
            np.clip(a, 0, 1, out=a)
            w = rem * a
            if w.any():
                out[s] = out[s] + w if s in out else w
                total += w
                rem *= 1 - a
                rem[rem < 1e-4] = 0
    ok = total > 1e-6
    for w in out.values():
        np.divide(w, total, out=w, where=ok)
        w[~ok] = 0
    return out, ok


# ───────────── 格子：预演、镶嵌、切片 ─────────────
def reach(scenes, box, n):
    """各景在 box 上可能拿到非零权重的范围（只多不少）：{景: (n, n) 布尔}。
    weights() 在粗网格上算出的权重会漏掉比一个粗像素还窄的缝（细网格上才露出来的低优先级景），
    所以这里把每景自己的覆盖取 5×5 最大值、把它对后面各景的遮挡取 5×5 最小值，得到细网格权重的上界。"""
    tr = grid(box, n)
    rem, out = np.ones((n, n), "float32"), {}
    near = [s for s in scenes if s.hits(box)]
    masked = any(s.g is not s.v for s in near)
    for layer in ("g", "v") if masked else ("v",):
        for s in near:
            if not rem.any():
                break
            a = s.warp(getattr(s, layer), s.otr, tr, n, Resampling.bilinear)
            np.clip(a, 0, 1, out=a)
            m = (rem > 0) & (ndimage.maximum_filter(a, 5, mode="nearest") > 0)
            if m.any():
                out[s] = out[s] | m if s in out else m
                rem *= 1 - ndimage.minimum_filter(a, 5, mode="nearest")
                rem[rem < 1e-4] = 0
    return out


def plan_cell(cell, full, quality):
    """返回 (签名, {景 id: 需要的内部块集合})。"""
    box, n = T.tile_bounds(T.COVER_Z, *cell), 256
    ws, _ = weights(full, box, n)
    sig = hashlib.md5(f"v1 {quality} {FEATHER} {T.IMG}".encode())
    for s, w in ws.items():
        sig.update(s.id.encode() + np.round(w * 250).astype("u1").tobytes())
    need = {}
    tr = grid(box, n)
    for s, m in reach(full, box, n).items():
        # 四周再放宽一个粗像素，保证细网格上权重非零处的数据一定已经下载
        jj, ii = np.nonzero(ndimage.maximum_filter(np.pad(m, 1, mode="edge"), 3))
        x, y = transform(MERC_CRS, s.crs, tr.c + (ii - 0.5) * tr.a, tr.f + (jj - 0.5) * tr.e)
        c, r = (np.array(x) - s.tr.c) / 10, (s.tr.f - np.array(y)) / 10
        blocks = set()
        for dc in (-24, 24):
            for dr in (-24, 24):
                k = np.stack([c + dc, r + dr]).astype(int) // BLK
                ok = (c + dc >= 0) & (r + dr >= 0) & (c + dc < s.w) & (r + dr < s.h)
                blocks |= set(map(tuple, np.unique(k[:, ok], axis=1).T.tolist()))
        if blocks:
            need[s.id] = blocks
    return sig.hexdigest(), need


def read_blocks(s, b, blocks):
    """把一组内部块读成一个数组，返回 (数组, 仿射变换)；没下载的块保持 0（那里的权重是 0）。"""
    c0, r0 = min(c for c, _ in blocks) * BLK, min(r for _, r in blocks) * BLK
    c1, r1 = min((max(c for c, _ in blocks) + 1) * BLK, s.w), min((max(r for _, r in blocks) + 1) * BLK, s.h)
    a = np.zeros((r1 - r0, c1 - c0), "float32")
    with rasterio.open(W("raw", f"{s.id}_{BANDS[b]}.tif")) as ds:
        for c, r in blocks:
            d = ds.read(1, window=((r * BLK, min((r + 1) * BLK, s.h)), (c * BLK, min((c + 1) * BLK, s.w))))
            a[r * BLK - r0:r * BLK - r0 + d.shape[0], c * BLK - c0:c * BLK - c0 + d.shape[1]] = d
    m = s.bands[b]
    if m["offset"]:
        a = np.where(a > 0, a * m["scale"] + m["offset"], 0).astype("float32")
    else:
        a *= m["scale"]
    return a, s.tr * Affine.translation(c0, r0)


def compose_cell(cell, scenes, need):
    """一个 10 级格子的 13 级镶嵌：(4096, 4096, 3) 线性反射率，无数据为 NaN。"""
    box = T.tile_bounds(T.COVER_Z, *cell)
    # 只在预演认定可能用到的景里分配权重（预演取的是上界，所以结果和用全部景算的一样），这样用到的数据一定已经下载
    ws, ok = weights([s for s in scenes if s.id in need], box, N13)
    out, tr = np.zeros((N13, N13, 3), "float32"), grid(box, N13)
    for s, w in ws.items():
        for b in range(3):
            a, atr = read_blocks(s, b, need[s.id])
            out[..., b] += w * s.warp(a, atr, tr, N13, Resampling.cubic)
    np.clip(out, 0, T.IMG["encMax"], out=out)
    out[~ok] = np.nan
    return out


def half(a):
    """2×2 面积平均；无数据的像素不参与，四个都没有才算没有。"""
    q = np.stack([a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2]])
    if not np.isnan(q).any():
        return q.mean(0)
    n = np.isfinite(q).sum(0)
    return np.where(n > 0, np.nansum(q, 0) / np.maximum(n, 1), np.nan).astype("float32")


def encode(a):
    """线性反射率 → 8 位编码值（无数据为 0）。"""
    return np.rint(255 * np.clip(np.nan_to_num(a) / T.IMG["encMax"], 0, 1) ** (1 / 2.2)).astype("u1")


def webp(rgb8, quality):
    f = io.BytesIO()
    Image.fromarray(rgb8).save(f, "WEBP", quality=quality, method=6)
    return f.getvalue()


def cut(a, z, x0, y0, quality):
    """把一块对齐的图切成 512 瓦片写盘，返回字节数。"""
    S, tot = T.IMG["size"], 0
    for j in range(a.shape[0] // S):
        for i in range(a.shape[1] // S):
            d = webp(encode(a[j * S:(j + 1) * S, i * S:(i + 1) * S]), quality)
            atomic(T.tile_path(TILES, "img", z, x0 + i, y0 + j), d)
            tot += len(d)
    return tot


_G = {}


def init_worker(full):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _G["full"] = full


def do_cell(cell, sig, need, quality):
    t0 = time.time()
    a = compose_cell(cell, _G["full"], need)
    tm, te, size = time.time() - t0, 0.0, {}
    hole = float(np.isnan(a[..., 0]).mean())
    for z in (13, 12, 11, 10):
        t = time.time()
        k = 2 ** (z - T.COVER_Z)
        size[z] = cut(a, z, cell[0] * k, cell[1] * k, quality)
        te += time.time() - t
        a = half(a)
    f = io.BytesIO()
    np.save(f, a.astype("float16"))      # 256×256，9 级分辨率，给背景用
    atomic(W("l9", f"{cell[0]}_{cell[1]}.npy"), f.getvalue())
    rec = dict(sig=sig, bytes=size, hole=hole, mosaic_s=round(tm, 1), encode_s=round(te, 1), scenes=sorted(need))
    atomic(W("done", f"{cell[0]}_{cell[1]}.json"), json.dumps(rec).encode())
    return cell, rec


def cell_done(cell, sig):
    p = W("done", f"{cell[0]}_{cell[1]}.json")
    if not (os.path.exists(p) and os.path.exists(W("l9", f"{cell[0]}_{cell[1]}.npy"))):
        return False
    if json.load(open(p))["sig"] != sig:
        return False
    return all(os.path.exists(T.tile_path(TILES, "img", z, (cell[0] << z - 10) + i, (cell[1] << z - 10) + j))
               for z in range(10, 14) for i in range(1 << z - 10) for j in range(1 << z - 10))


# ───────────── 全分辨率块的下载（稀疏文件） ─────────────
class Raw:
    """raw/<sid>_<band>.tif：和远端同样大小、同样偏移的稀疏文件；.have 记录已完成的块。"""

    def __init__(self, conns):
        self.q, self.left, self.err = queue.PriorityQueue(), {}, None
        self.lock, self.n = threading.Lock(), 0
        os.makedirs(W("raw"), exist_ok=True)
        for _ in range(conns):
            threading.Thread(target=self.run, daemon=True).start()

    @staticmethod
    def have(path):
        return {tuple(map(int, l.split())) for l in open(path + ".have") if l.endswith("\n")} if os.path.exists(path + ".have") else set()

    def chunks(self, s, blocks):
        out = []
        for b, name in enumerate(BANDS):
            path, m = W("raw", f"{s.id}_{name}.tif"), s.bands[b]
            miss = blocks - self.have(path)
            todo = sorted((o, n, x, y) for x, y, o, n in m["blocks"] if (x, y) in miss)
            cur = None
            for o, n, x, y in todo:
                if cur and 0 <= o - cur[1] <= 64 and o + n - cur[0] <= CHUNK:    # 块之间有几个字节的间隔
                    cur[1] = o + n
                    cur[2].append((x, y))
                else:
                    cur = [o, o + n, [(x, y)]]
                    out.append((path, m, cur))
        return out

    def size(self, s, blocks):
        return sum(c[1] - c[0] for _, _, c in self.chunks(s, blocks))

    def add(self, s, blocks, rank):
        for b, name in enumerate(BANDS):
            path = W("raw", f"{s.id}_{name}.tif")
            if not os.path.exists(path):
                tmp = path + ".tmp"
                shutil.copy(W("hdr", f"{s.id}_{name}.hdr"), tmp)
                os.truncate(tmp, s.bands[b]["total"])
                if os.path.exists(path + ".have"):
                    os.remove(path + ".have")
                os.replace(tmp, path)
        cs = self.chunks(s, blocks)
        with self.lock:
            self.left[s.id] = len(cs)
        for path, m, c in cs:
            self.n += 1
            self.q.put((rank, self.n, s.id, path, m["href"], c))

    def run(self):
        while True:
            _, _, sid, path, href, (o, e, blocks) = self.q.get()
            if self.err:
                continue
            try:
                d, _ = Net.get(href, o, e - o)
                fd = os.open(path, os.O_WRONLY)
                os.pwrite(fd, d, o)
                os.close(fd)
                with self.lock:
                    with open(path + ".have", "a") as f:
                        f.write("".join(f"{x} {y}\n" for x, y in blocks))
                    self.left[sid] -= 1
            except Exception as ex:
                self.err = f"{type(ex).__name__}: {ex}"

    def ready(self, sid):
        return self.left.get(sid) == 0

    @staticmethod
    def drop(sid):
        for p in glob.glob(W("raw", sid + "_*")):
            os.remove(p)


def disk_used():
    return sum(os.stat(os.path.join(d, f)).st_blocks * 512 for d, _, fs in os.walk(WORK) for f in fs if os.path.exists(os.path.join(d, f)))


# ───────────── 背景 9–5 级 ─────────────
def back_block(args):
    """一个 7 级格子（9 级分辨率 2048×2048）：概览镶嵌 + cover 内的细数据。写 9、8、7 级，返回 256×256 的 6 级小块。"""
    (bx, by), scenes, cover, quality = args
    n, box = 4 * T.IMG["size"], T.tile_bounds(T.BACK_Z, bx, by)
    ws, ok = weights(scenes, box, n)
    a, tr = np.zeros((n, n, 3), "float32"), grid(box, n)
    for s, w in ws.items():
        for b in range(3):
            m, src = s.bands[b], s.rgb[b].astype("float32")
            src = np.where(src > 0, src * m["scale"] + m["offset"], 0).astype("float32")
            a[..., b] += w * s.warp(src, s.otr, tr, n, Resampling.cubic)
    np.clip(a, 0, T.IMG["encMax"], out=a)
    a[~ok] = np.nan
    for cx, cy in cover:
        if (cx >> 3, cy >> 3) == (bx, by):
            f = np.load(W("l9", f"{cx}_{cy}.npy")).astype("float32")
            v = a[(cy & 7) * 256:(cy & 7) * 256 + 256, (cx & 7) * 256:(cx & 7) * 256 + 256]
            v[...] = np.where(np.isfinite(f), f, v)
    size, hole = {}, {}
    for z in (9, 8, 7):
        k = 1 << z - T.BACK_Z
        size[z], hole[z] = cut(a, z, bx * k, by * k, quality), float(np.isnan(a[..., 0]).mean())
        a = half(a)
    return (bx, by), a, size, hole


def backdrop(cov, scenes, quality, pool):
    size, hole, low = defaultdict(int), {}, {}
    jobs = [(c, [s for s in scenes if s.hits(T.tile_bounds(T.BACK_Z, *c))], sorted(cov.cover), quality) for c in sorted(cov.back)]
    holes = defaultdict(list)
    for c, a, sz, h in pool.map(back_block, jobs):
        low[c] = a
        for z in sz:
            size[z] += sz[z]
            holes[z].append(h[z])
    for z in (6, 5):       # 2×2 拼成上一级，背景之外为空
        nxt = {}
        for x, y in cov.tiles("img", z):
            a = np.full((512, 512, 3), np.nan, "float32")
            for i in (0, 1):
                for j in (0, 1):
                    if (2 * x + i, 2 * y + j) in low:
                        a[j * 256:j * 256 + 256, i * 256:i * 256 + 256] = low[2 * x + i, 2 * y + j]
            size[z] += cut(a, z, x, y, quality)
            holes[z].append(float(np.isnan(a[..., 0]).mean()))
            nxt[x, y] = half(a)
        low = nxt
    hole = {z: float(np.mean(h)) for z, h in holes.items()}
    print("背景未覆盖比例：" + "  ".join(f"z{z}:{hole[z] * 100:.1f}%" for z in sorted(hole)), flush=True)
    return dict(size), hole


# ───────────── 主流程 ─────────────
class Timeout(Exception):
    pass


def load_scenes(plan):
    """准备全部景（下载概览），按优先级返回 Scene 列表。"""
    ents = plan["scenes"]
    with ThreadPoolExecutor(16) as ex:
        for k, _ in enumerate(ex.map(lambda e: prep_scene(e["id"]), ents), 1):
            if k % 10 == 0 or k == len(ents):
                print(f"概览 {k}/{len(ents)}，已下载 {Net.bytes / 1e6:.0f} MB", flush=True)
    return [Scene(e["id"], e["use"], e.get("mask")) for e in ents]


def run(a, t0):
    def guard():
        if time.time() - t0 > a.max_min * 60:
            raise Timeout(f"超过 {a.max_min} 分钟，重新运行会从断点继续")

    cov = T.Coverage.load(a.index)
    plan = json.load(open(a.plan))
    scenes = load_scenes(plan)
    t_ovr = time.time() - t0
    full = [s for s in scenes if s.use == "full"]
    by_id = {s.id: s for s in full}
    stat = dict(plan=a.plan, quality=a.quality, workers=a.workers, conns=a.conns, overview_s=round(t_ovr, 1), overview_bytes=Net.bytes)
    os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"     # 否则信号量清理的警告会印在最后一行 DONE 之后
    ctx = get_context("spawn")
    pool = ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=init_worker, initargs=(full,))
    try:
        return stages(a, guard, cov, scenes, full, by_id, stat, pool)
    except BaseException:
        Net.stop = True
        for p in list((pool._processes or {}).values()):     # 出错或超时时不等手头的格子
            p.terminate()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def stages(a, guard, cov, scenes, full, by_id, stat, pool):
    # 按列（自西向东）处理，同时需要的景最少
    cells = sorted(cov.cover)
    todo, need, sigs = [], {}, {}
    if not a.back_only:
        with ThreadPoolExecutor(4) as ex:
            for c, (sig, nd) in zip(cells, ex.map(lambda c: plan_cell(c, full, a.quality), cells)):
                sigs[c], need[c] = sig, nd
                if a.download_only or not cell_done(c, sig):
                    todo.append(c)
    refs, blocks = defaultdict(set), defaultdict(set)
    for c in todo:
        for s, bl in need[c].items():
            refs[s].add(c)
            blocks[s] |= bl
    order = list(dict.fromkeys(s for c in todo for s in sorted(need[c])))
    raw = Raw(a.conns)
    if not (a.keep or a.download_only):     # 清掉上次留下、这次用不到的全分辨率块
        for sid in {os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob(W("raw", "*"))} - set(order):
            raw.drop(sid)
    cost = {s: raw.size(by_id[s], blocks[s]) for s in order}
    print(f"格子 {len(cells)} 个，待做 {len(todo)}；用到 {len(order)} 景，需下载 {sum(cost.values()) / 1e9:.2f} GB", flush=True)

    t1, n0 = time.time(), Net.bytes
    live, waiting, fut, done, peak, tick = {}, list(todo), set(), 0, 0, 0
    t_dl = 0.0
    Net.last = time.time()
    while waiting or fut:
        guard()
        if raw.err:
            raise RuntimeError("下载失败：" + raw.err)
        loading = [s for s in live if not raw.ready(s)]
        t_dl = time.time() - t1 if loading else t_dl
        if loading and time.time() - Net.last > 600:
            raise RuntimeError("10 分钟没有收到任何数据")
        while order and (sum(live.values()) + cost[order[0]] < a.disk_gb * 1e9 or not (loading or fut)):
            s = order.pop(0)
            live[s] = cost[s]
            raw.add(by_id[s], blocks[s], len(todo) - len(order))
            loading.append(s)
        for c in [c for c in waiting if all(s in live and raw.ready(s) for s in need[c])]:
            waiting.remove(c)
            if a.download_only:
                done += 1
            else:
                fut.add(pool.submit(do_cell, c, sigs[c], need[c], a.quality))
        for f in [f for f in fut if f.done()]:
            fut.remove(f)
            c, r = f.result()
            done += 1
            print(f"格子 {done}/{len(todo)} {c}  镶嵌 {r['mosaic_s']:.0f}s 编码 {r['encode_s']:.0f}s  "
                  f"{sum(r['bytes'].values()) / 1e6:.1f} MB  空缺 {r['hole'] * 100:.2f}%  用 {len(r['scenes'])} 景", flush=True)
            for s in r["scenes"]:
                refs[s].discard(c)
                if not refs[s]:
                    live.pop(s, None)
                    if not a.keep:
                        raw.drop(s)
        if time.time() - tick > 20:
            tick = time.time()
            peak = max(peak, disk_used())
            if loading:
                n = Net.bytes - n0
                print(f"  [{time.time() - t1:.0f}s] 已下载 {n / 1e9:.2f} GB，{n / 1e6 / max(1, time.time() - t1):.1f} MB/s，"
                      f"磁盘 {peak / 1e9:.1f} GB，格子 {done}/{len(todo)}", flush=True)
        time.sleep(0.3)
    stat.update(full_bytes=Net.bytes - n0, download_s=round(t_dl, 1), cells_s=round(time.time() - t1, 1), peak_disk=max(peak, disk_used()))
    if a.download_only:
        return stat, "只下载"
    t2 = time.time()
    size, hole = backdrop(cov, scenes, a.quality, pool)
    recs = [json.load(open(p)) for c in cells if os.path.exists(p := W("done", f"{c[0]}_{c[1]}.json"))]
    for z in range(10, 14):
        size[z] = sum(r["bytes"][str(z)] for r in recs)
    stat.update(backdrop_s=round(time.time() - t2, 1), bytes={z: size[z] for z in sorted(size)}, uncovered=hole,
                mosaic_cpu_s=round(sum(r["mosaic_s"] for r in recs), 1), encode_cpu_s=round(sum(r["encode_s"] for r in recs), 1),
                cover_hole=float(np.mean([r["hole"] for r in recs])))
    miss = sum(not os.path.exists(T.tile_path(TILES, "img", z, x, y)) for z in range(5, 14) for x, y in cov.tiles("img", z))
    if miss:
        raise RuntimeError(f"还缺 {miss} 块瓦片")
    return stat, f"{sum(size.values()) / 1e6:.1f} MB，cover 空缺 {stat['cover_hole'] * 100:.3f}%"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default=os.path.join(TILES, "index.json"))
    p.add_argument("--plan", default=os.path.join(ROOT, "data", "s2_plan_pilot.json"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--conns", type=int, default=16)
    p.add_argument("--disk-gb", type=float, default=12)
    p.add_argument("--quality", type=int, default=85)
    p.add_argument("--max-min", type=float, default=720)
    p.add_argument("--keep", action="store_true", help="保留全分辨率块")
    p.add_argument("--download-only", action="store_true", help="只下载（隐含 --keep）")
    p.add_argument("--back-only", action="store_true", help="只重做 5–9 级")
    t0, code = time.time(), 1

    def on_term(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    try:
        a = p.parse_args()
        print(f"开始 PID {os.getpid()}", flush=True)
        stat, msg = run(a, t0)
        stat["wall_s"] = round(time.time() - t0, 1)
        with open(W("stats.jsonl"), "a") as f:
            f.write(json.dumps(stat, ensure_ascii=False) + "\n")
        line, code = f"DONE 影像瓦片 {msg}，用时 {stat['wall_s']:.0f}s，下载 {Net.bytes / 1e9:.2f} GB", 0
    except Timeout as e:
        line, code = f"TIMEOUT {e}", 2
    except KeyboardInterrupt:
        line = "FAILED 被中断，重新运行会从断点继续"
    except SystemExit as e:
        if e.code == 0:
            raise
        line = "FAILED 参数错误"
    except BaseException as e:
        line = f"FAILED {type(e).__name__}: {e}"
    print(line, flush=True)
    sys.stdout.flush()
    os._exit(code)      # 下载线程是守护线程，直接退出


if __name__ == "__main__":
    main()
