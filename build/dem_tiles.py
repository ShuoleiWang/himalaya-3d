"""地形瓦片：下载 Copernicus DEM，生成 tiles/dem/{z}/{x}/{y}.bin（编码和覆盖范围见 tiling.py）。

数据源按级别分三档
    9–12 级 ：GLO-30 原始分辨率，双三次（Catmull-Rom）点采样。
    7–8 级  ：GLO-90 原始分辨率，双三次点采样。
    2–6 级  ：瓦片伸到背景之外的部分（2 级一块就有 90°×66°）用 GLO-90 最粗的概览（约 370 m）双线性采样，
              每格只读文件开头约 260 KB；这几级的采样间距是 2–34 km，不需要更细。
    缺的格子（海）按 0 米。

怎样保证上下级、相邻瓦片逐点相等
    1. 从 12 级往 2 级做。某点只要落在任何一块存在的下一级瓦片上（含边界，也含隔壁父瓦片的子瓦片），
       就直接抄那块瓦片解码后的值；否则才采样数据源。
    2. 采样值只取决于该点在 12 级格网里的整数编号 (I, J)：经纬度用 math 逐个算，插值按固定次序逐元素做，
       所以不同瓦片、不同进程算同一个点，结果逐位相同。

断点续跑：data/dem/state.jsonl 记每块瓦片的签名（采样版本 + 所抄子瓦片的内容）。文件完好且签名没变才跳过，
    所以从试验区换到全域时，受影响的旧父瓦片会自动重做。

用法
    python dem_tiles.py [--index tiles/index.json] [--workers 10] [--threads 48] [--max-min 180] [--plan]
    --plan 只统计要下载多少，不下载原始分辨率文件。--max-min 到时退出并打印 TIMEOUT，重跑即可接着做。
"""
import argparse
import http.client
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from multiprocessing import get_context

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.windows import Window

import tiling as T

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "data", "dem")
STATE = os.path.join(RAW, "state.jsonl")
UA = {"User-Agent": "terrain-viewer-dev/0.1"}
VERSION = 1                      # 采样方法变了就加 1，全部瓦片重做
ZMAX, ZMIN = T.DEM["zmax"], T.DEM["zmin"]
FULL = 256 << ZMAX               # 12 级格网一圈的点数
CHUNK = 1 << 20
FAR_F = 4                        # 远处概览的缩小倍数
PX = {30: 3600, 90: 1200}        # 每度像素数


# ───────────── 坐标：只由整数编号决定 ─────────────
def lon_of(i):
    return i * 360.0 / FULL - 180.0


def lat_of(j):
    return math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * j / FULL))))


def tile_axes(z, x, y):
    """瓦片 257 个采样点的 (经度, 纬度)，经度规整到 [−180, 180)。"""
    s = ZMAX - z
    lon = np.array([lon_of((x * 256 + k) << s) for k in range(257)])
    lat = np.array([lat_of((y * 256 + k) << s) for k in range(257)])
    return np.where(lon >= 180, lon - 360, lon), lat


def touching_children(cov, z, x, y):
    """与瓦片（含边界）相接的、存在的下一级瓦片：(cx, cy, 父切片, 子切片)。"""
    def cut(c, p):      # 子瓦片偶数点 = 父编号 c·128 + k（k = 0..128），换成父瓦片内的下标
        a = (c - 2 * p) * 128
        lo, hi = max(a, 0), min(a + 128, 256)
        return slice(lo, hi + 1), slice(2 * (lo - a), 2 * (hi - a) + 1, 2)
    if z >= ZMAX:
        return []
    out = []
    for cy in range(2 * y - 1, 2 * y + 3):
        for cx in range(2 * x - 1, 2 * x + 3):
            if cov.has_dem(z + 1, cx, cy):
                (pj, cj), (pi, ci) = cut(cy, y), cut(cx, x)
                out.append((cx, cy, (pj, pi), (cj, ci)))
    return out


# ───────────── 数据源 ─────────────
def cell_name(res, la, lo):
    return (f"Copernicus_DSM_COG_{10 if res == 30 else 30}_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_"
            f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM")


def url_of(res, name):
    return f"https://copernicus-dem-{res}m.s3.eu-central-1.amazonaws.com/{name}/{name}.tif"


def raw_path(kind, name):        # kind: 30 / 90 / "far"
    return os.path.join(RAW, f"glo{kind}" if kind != "far" else "glo90_far", name + (".tif" if kind != "far" else ".head"))


@lru_cache(maxsize=12)
def open_cell(res, la, lo):
    p = raw_path(res, cell_name(res, la, lo))
    if os.path.exists(p):
        d = rasterio.open(p)
        n = PX[res]
        assert d.shape == (n, n), (p, d.shape)
        assert abs(d.transform.c - (lo - 0.5 / n)) < 1e-9 and abs(d.transform.f - (la + 1 + 0.5 / n)) < 1e-9, p
        return d
    assert os.path.exists(p + ".sea"), f"原始文件没下载：{p}"
    return None


def window(res, r0, r1, c0, c1):
    """全球像素窗口。像素中心：经度 = c/n，纬度 = −r/n（n = 每度像素数）；格子 (la, lo) 的首行在纬度 la+1。"""
    n = PX[res]
    out = np.zeros((r1 - r0, c1 - c0))
    for kr in range(r0 // n, (r1 - 1) // n + 1):
        for kc in range(c0 // n, (c1 - 1) // n + 1):
            d = open_cell(res, -kr - 1, kc)
            if d is None:
                continue
            a, b = max(r0, kr * n), min(r1, (kr + 1) * n)
            e, f = max(c0, kc * n), min(c1, (kc + 1) * n)
            out[a - r0:b - r0, e - c0:f - c0] = d.read(1, window=Window(e - kc * n, a - kr * n, f - e, b - a))
    return out


def cubic(res, lon, lat):
    """在 lon × lat 格点上做 Catmull-Rom 采样。逐元素运算、次序固定，同一点的结果逐位相同。"""
    def axis(u):
        b = np.floor(u).astype(int)
        t = u - b
        return b, ((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0, ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t
    (bc, *wc), (br, *wr) = axis(lon * PX[res]), axis(-lat * PX[res])
    r0, c0 = br.min() - 1, bc.min() - 1
    s = window(res, r0, br.max() + 3, c0, bc.max() + 3)
    m = 0.0
    for k in range(4):
        m = m + s[:, bc - c0 - 1 + k] * wc[k][None, :]
    h = 0.0
    for k in range(4):
        h = h + m[br - r0 - 1 + k, :] * wr[k][:, None]
    return h


def far_cells(lon, lat, todo):
    """todo 里的点落在哪些 1° 格子：{(la, lo): (行下标, 列下标)}。"""
    la, lo = np.floor(lat).astype(int), np.floor(lon).astype(int)
    rows = {a: np.flatnonzero(la == a) for a in np.unique(la)}
    cols = {b: np.flatnonzero(lo == b) for b in np.unique(lo)}
    return {(int(a), int(b)): (r, c) for a, r in rows.items() for b, c in cols.items() if todo[np.ix_(r, c)].any()}


def far_sample(lon, lat, todo):
    """远处：在所属的 1° 格子内双线性采样最粗的概览（格子边缘按最近像素）。"""
    h = np.zeros(todo.shape)
    for (la, lo), (r, c) in far_cells(lon, lat, todo).items():
        p = raw_path("far", cell_name(90, la, lo))
        if not os.path.exists(p):
            assert os.path.exists(p + ".sea"), f"原始文件没下载：{p}"
            continue
        a = read_head(open(p, "rb").read()).astype("float64")
        def axis(f, n):          # f：格内 0..1 的位置；概览像素 k 的中心在原始像素 4k + 1.5
            u = np.clip((f * n * FAR_F - (FAR_F - 1) / 2) / FAR_F, 0, n - 1)
            b = np.minimum(np.floor(u).astype(int), n - 2)
            return b, u - b
        (j, v), (i, u) = axis(la + 1 - lat[r], a.shape[0]), axis(lon[c] - lo, a.shape[1])
        top = a[j][:, i] * (1 - u) + a[j][:, i + 1] * u
        bot = a[j + 1][:, i] * (1 - u) + a[j + 1][:, i + 1] * u
        h[np.ix_(r, c)] = top * (1 - v)[:, None] + bot * v[:, None]
    return h


# ───────────── 下载 ─────────────
class Net:
    bytes, lock = 0, threading.Lock()

    @classmethod
    def add(cls, n):
        with cls.lock:
            cls.bytes += n


def retry(fn, tries=10):
    for k in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) or k == tries - 1:
                raise
        except (OSError, EOFError, ValueError, http.client.HTTPException) as e:   # 超时、断流、代理出错
            if k == tries - 1:
                raise RuntimeError(f"下载失败：{e}") from e
        time.sleep(min(30, 2 ** k))


def fetch(url, a=None, b=None):
    h = dict(UA, **({"Range": f"bytes={a}-{b}"} if a is not None else {}))
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
        buf = r.read()
    Net.add(len(buf))
    if a is not None and len(buf) != b - a + 1:
        raise EOFError("长度不对")
    return buf


def head_end(buf):
    """COG 开头 → 最粗概览数据块的结尾位置（概览紧跟在文件头后面）。"""
    with MemoryFile(buf) as m, m.open() as d:
        assert d.overviews(1)[-1] == FAR_F and d.shape[0] == PX[90], (d.shape, d.overviews(1))
        k = len(d.overviews(1)) - 1
        return sum(int(d.get_tag_item(f"BLOCK_{t}_0_0", "TIFF", 1, k)) for t in ("OFFSET", "SIZE"))


def read_head(buf):
    with MemoryFile(buf) as m, m.open(overview_level=1) as d:
        a = d.read(1)
    assert a.shape[0] == PX[90] // FAR_F and np.isfinite(a).all()
    return a


def fetch_head(url):
    """一次请求：先读 4 KB 解析出概览的长度，再读到那里为止，剩下的不要。"""
    req = urllib.request.Request(url, headers=dict(UA, Range="bytes=0-524287"))
    with urllib.request.urlopen(req, timeout=60) as r:
        buf = r.read(4096)
        end = head_end(buf)
        buf += r.read(end - len(buf))
    Net.add(len(buf))
    if len(buf) != end:
        raise EOFError("断流")
    read_head(buf)
    return buf


def save(path, buf):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(buf)
    os.replace(tmp, path)


def need_files(cov):
    """要用到的 1° 格子：{30: {...}, 90: {...}, "far": {...}}，元素 (la, lo)。"""
    need = {30: set(), 90: set(), "far": set()}
    for z in range(ZMIN, ZMAX):
        for x, y in cov.tiles("dem", z):
            todo = np.ones((257, 257), bool)
            for _, _, p, _ in touching_children(cov, z, x, y):
                todo[p] = False
            if z in (8, 9) or (z > 9 and todo.any()):      # 9 级的外框包住 10–12 级的全部窗口
                res = 90 if z == 8 else 30
                lon, lat = tile_axes(z, x, y)
                m = 4 / PX[res]
                for la in range(math.floor(lat.min() - m), math.floor(lat.max() + m) + 1):
                    for lo in range(math.floor(lon.min() - m), math.floor(lon.max() + m) + 1):
                        need[res].add((la, lo))
            elif todo.any():
                assert z <= 6
                lon, lat = tile_axes(z, x, y)
                need["far"] |= set(far_cells(lon, lat, todo))
    return need


def download(need, threads, plan):
    lists = {}
    for res in (30, 90):
        p = os.path.join(RAW, f"tileList_{res}.txt")
        if not os.path.exists(p):
            save(p, retry(lambda: fetch(url_of(res, "x").rsplit("/", 2)[0] + "/tileList.txt")))
        lists[res] = set(open(p).read().split())
    jobs = []
    for kind, cells in need.items():
        res = 90 if kind == "far" else kind
        n_sea = 0
        os.makedirs(os.path.dirname(raw_path(kind, "x")), exist_ok=True)
        for la, lo in sorted(cells):
            name = cell_name(res, la, lo)
            p = raw_path(kind, name)
            if name not in lists[res]:
                n_sea += 1
                if not plan:
                    open(p + ".sea", "w").close()
            elif not os.path.exists(p):
                jobs.append((kind, url_of(res, name), p))
        print(f"  {kind}: 需要 {len(cells)} 格，其中海 {n_sea}，待下载 {sum(j[0] == kind for j in jobs)}", flush=True)
    if plan or not jobs:
        return
    t0 = last = time.time()
    with ThreadPoolExecutor(threads) as ex:
        def size(j):
            q = urllib.request.Request(j[1], headers=UA, method="HEAD")
            with urllib.request.urlopen(q, timeout=60) as r:
                return int(r.headers["Content-Length"])
        big = [j for j in jobs if j[0] != "far"]
        sizes = dict(zip([j[2] for j in big], ex.map(lambda j: retry(lambda: size(j)), big)))
        left, futs = {}, {}
        for kind, url, p in jobs:
            if kind == "far":
                futs[ex.submit(lambda u=url, p=p: save(p, retry(lambda: fetch_head(u))))] = None
                continue
            n = sizes[p]
            with open(p + ".part", "wb") as f:
                f.truncate(n)
            parts = [(a, min(a + CHUNK, n) - 1) for a in range(0, n, CHUNK)]
            left[p] = len(parts)

            def one(u=url, p=p, a=0, b=0):
                buf = retry(lambda: fetch(u, a, b))
                with open(p + ".part", "r+b") as f:
                    f.seek(a)
                    f.write(buf)
            for a, b in parts:
                futs[ex.submit(one, url, p, a, b)] = p
        try:
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                p = futs[f]
                if p:
                    left[p] -= 1
                    if left[p] == 0:
                        os.replace(p + ".part", p)
                if time.time() - last > 20 or i == len(futs):
                    last = time.time()
                    print(f"  下载 {i}/{len(futs)} 块  {Net.bytes / 1e6:.0f} MB  {Net.bytes / 1e6 / (last - t0):.1f} MB/s", flush=True)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise


# ───────────── 生成瓦片 ─────────────
W = {}


def init(index, out):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    W.update(cov=T.Coverage.load(index), out=out, env=rasterio.Env(GDAL_CACHEMAX=256, GDAL_NUM_THREADS=1))
    W["env"].__enter__()


def make(job):
    """返回 (键, 签名, 是否新做, 字节数)。"""
    (z, x, y), old = job
    cov, out = W["cov"], W["out"]
    path = T.tile_path(out, "dem", z, x, y)
    kids = touching_children(cov, z, x, y)
    bufs = [open(T.tile_path(out, "dem", z + 1, cx, cy), "rb").read() for cx, cy, _, _ in kids]
    sig = zlib.crc32(f"v{VERSION}".encode())
    for (cx, cy, _, _), b in zip(kids, bufs):
        sig = zlib.crc32(b, zlib.crc32(f"{cx}/{cy}".encode(), sig))
    key = f"{z}/{x}/{y}"
    if old == sig and os.path.exists(path):
        try:
            b = open(path, "rb").read()
            T.decode_dem(b)
            return key, sig, False, len(b)
        except Exception:
            pass                 # 文件坏了，重做
    h = np.zeros((257, 257))
    todo = np.ones((257, 257), bool)
    for (_, _, p, c), b in zip(kids, bufs):
        h[p] = T.decode_dem(b)[c]
        todo[p] = False
    if todo.any():
        lon, lat = tile_axes(z, x, y)
        s = cubic(30, lon, lat) if z >= 9 else cubic(90, lon, lat) if z >= 7 else far_sample(lon, lat, todo)
        h[todo] = s[todo]
    b = T.encode_dem(h)
    save(path, b)
    return key, sig, True, len(b)


def build(cov, index, out, workers):
    state = {}
    if os.path.exists(STATE):
        for line in open(STATE):
            try:
                k, s = json.loads(line)
                state[k] = s
            except ValueError:
                pass             # 上次中断时写了一半的行
    tot = [0, 0]
    with get_context("spawn").Pool(workers, init, (index, out)) as pool, open(STATE, "a") as log:
        log.write("\n")
        for z in range(ZMAX, ZMIN - 1, -1):
            t0 = last = time.time()
            # 同一个 10 级格子的瓦片排在一起，数据块缓存才用得上
            g = max(0, z - 10)
            tiles = sorted(cov.tiles("dem", z), key=lambda t: (t[1] >> g, t[0] >> g, t[1], t[0]))
            jobs = [((z, x, y), state.get(f"{z}/{x}/{y}")) for x, y in tiles]
            new = size = 0
            for i, (k, s, made, n) in enumerate(pool.imap_unordered(make, jobs, 16 if z == 12 else 4 if z > 9 else 1), 1):
                size += n
                if made:
                    new += 1
                    state[k] = s
                    log.write(json.dumps([k, s]) + "\n")
                if time.time() - last > 20:
                    last = time.time()
                    print(f"    z{z} {i}/{len(jobs)}", flush=True)
            log.flush()
            tot[0] += new
            tot[1] += size
            print(f"  z{z}: {len(jobs)} 块（新做 {new}），{size / 1e6:.2f} MB，{time.time() - t0:.1f} s", flush=True)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=os.path.join(ROOT, "tiles", "index.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tiles"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--max-min", type=float, default=180)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()

    def on_alarm(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, on_alarm)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    signal.setitimer(signal.ITIMER_REAL, a.max_min * 60)
    os.makedirs(RAW, exist_ok=True)
    cov = T.Coverage.load(a.index)
    print(f"START pid {os.getpid()}  {a.index}", flush=True)
    t0 = time.time()
    download(need_files(cov), a.threads, a.plan)
    t1 = time.time()
    if a.plan:
        return "DONE plan"
    new, size = build(cov, a.index, a.out, a.workers)
    return (f"DONE 新做 {new} 块，共 {size / 1e6:.1f} MB；本次下载 {Net.bytes / 1e6:.0f} MB / {t1 - t0:.0f} s，"
            f"处理 {time.time() - t1:.0f} s")


if __name__ == "__main__":
    code = 1
    try:
        msg, code = main(), 0
    except TimeoutError:
        msg = "TIMEOUT 到了 --max-min 的时限，重跑会接着做"
    except SystemExit as e:
        msg, code = ("DONE help", 0) if not e.code else ("FAILED 参数错误", 2)
    except BaseException as e:
        msg = f"FAILED {type(e).__name__}: {e}".replace("\n", " ")
    print(msg, flush=True)
    os._exit(code)               # 不等还没结束的下载线程
