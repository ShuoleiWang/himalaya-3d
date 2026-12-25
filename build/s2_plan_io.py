"""选景用的底层工具：MGRS 分幅的几何、STAC 查询、只取 COG 最粗一级概览的下载。全部带磁盘缓存。

要点
    Sentinel-2 分幅的左上角 = 百公里方格的西北角按 60 m 取整（x 向下、y 向上），边长 109.8 km，可以直接算出来。
    这批 COG 把最小的概览排在文件最前面，所以一次 Range 请求（10 m 波段约 0.69 MB，SCL 约 20 KB）
    就能拿到 160 m（SCL 320 m）的整景，不用先读文件头再读数据。
"""
import gzip
import http.client
import json
import math
import os
import struct
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from pyproj import Transformer
from rasterio.io import MemoryFile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "data", "plan")
UA = {"User-Agent": "terrain-viewer-dev/0.1"}
SEARCH = "https://earth-search.aws.element84.com/v1/search"
COG = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs"
BANDS = ("B04", "B03", "B02", "B11")        # 红、绿、蓝、短波红外
LEVEL = dict(B02=3, B03=3, B04=3, B11=2, SCL=3)
N = 687                                      # 160 m 概览的边长（像素）
SIDE = 109800.0
stats = dict(bytes=0, files=0)
_lock = threading.Lock()
_tls = threading.local()


def _conn(host):
    """每个线程对每个主机保持一条长连接（走系统代理）；省掉每次请求约 1–4 秒的握手。"""
    d = _tls.__dict__.setdefault("conn", {})
    if host not in d:
        px = urllib.request.getproxies().get("https")
        if px and not urllib.request.proxy_bypass(host):
            u = urllib.parse.urlsplit(px)
            d[host] = http.client.HTTPSConnection(u.hostname, u.port, timeout=60)
            d[host].set_tunnel(host, 443)
        else:
            d[host] = http.client.HTTPSConnection(host, timeout=60)
    return d[host]


def get(url, data=None, headers=None, tries=7):
    """带重试的请求；次数用完就抛异常，不会无限等。"""
    u = urllib.parse.urlsplit(url)
    for k in range(tries):
        try:
            c = _conn(u.netloc)
            c.request("POST" if data else "GET", u.path + ("?" + u.query if u.query else ""), body=data, headers={**UA, **(headers or {})})
            r = c.getresponse()
            b = r.read()
            if r.status in (200, 206):
                with _lock:
                    stats["bytes"] += len(b)
                return gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b
            err = RuntimeError(f"HTTP {r.status} {url}")
            if r.status in (403, 404, 416):
                k = tries
        except (OSError, http.client.HTTPException) as e:
            err = e
        old = _tls.conn.pop(u.netloc, None)
        if old:
            old.close()
        if k >= tries - 1:
            raise err
        time.sleep(min(1.5 * 2 ** k, 20))


def save(path, b):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as f:
        f.write(b)
    os.replace(tmp, path)


# ───────────── 分幅几何 ─────────────
class Tile:
    """一个 MGRS 分幅。code 形如 45RYM。"""

    def __init__(self, zone, e100, n100, band):
        self.zone, self.e100, self.n100 = zone, e100, n100
        cols = {1: "ABCDEFGH", 2: "JKLMNPQR", 0: "STUVWXYZ"}[zone % 3]
        rows = "ABCDEFGHJKLMNPQRSTUV"
        self.code = f"{zone}{band}{cols[e100 - 1]}{rows[(n100 + (0 if zone % 2 else 5)) % 20]}"
        self.x0 = math.floor(e100 * 1e5 / 60) * 60.0
        self.y1 = math.ceil((n100 + 1) * 1e5 / 60) * 60.0
        self.epsg = 32600 + zone

    def to_ll(self, x, y):
        return _tf(self.epsg, 4326).transform(x, y)

    def frac(self, lon, lat):
        """经纬度 → 分幅内的相对坐标 (u, v)，0–1，v 从北向南。"""
        x, y = _tf(4326, self.epsg).transform(lon, lat)
        return (np.asarray(x) - self.x0) / SIDE, (self.y1 - np.asarray(y)) / SIDE

    def grid_ll(self, n):
        c = (np.arange(n) + 0.5) / n * SIDE
        x, y = np.meshgrid(self.x0 + c, self.y1 - c)
        return self.to_ll(x, y)

    @property
    def center(self):
        return self.to_ll(self.x0 + SIDE / 2, self.y1 - SIDE / 2)


def _tf(a, b):
    d = _tls.__dict__.setdefault("d", {})
    if (a, b) not in d:
        d[a, b] = Transformer.from_crs(a, b, always_xy=True)
    return d[a, b]


def all_tiles(lon0, lat0, lon1, lat1):
    """经纬度范围内理论上可能存在的分幅（是否真的有，由 STAC 有没有返回决定）。"""
    out = []
    for zone in range(int((lon0 + 180) // 6) + 1, int((lon1 + 180) // 6) + 2):
        cm = zone * 6 - 183
        a, b = max(lon0, cm - 3), min(lon1, cm + 3)
        if a >= b:
            continue
        lon, lat = np.meshgrid(np.linspace(a, b, 60), np.linspace(lat0, lat1, 120))
        x, y = _tf(4326, 32600 + zone).transform(lon, lat)
        for e, n in sorted({(int(i // 1e5), int(j // 1e5)) for i, j in zip(x.ravel(), y.ravel())}):
            if not 1 <= e <= 8:
                continue
            la = _tf(32600 + zone, 4326).transform([(e + .5) * 1e5] * 2, [n * 1e5, (n + 1) * 1e5])[1]
            out += [Tile(zone, e, n, bd) for bd, lo, hi in (("R", 24, 32), ("S", 32, 40)) if la[1] > lo - .1 and la[0] < hi + .1]
    return out


# ───────────── STAC ─────────────
FIELDS = ["id", "geometry", "properties.datetime", "properties.eo:cloud_cover", "properties.s2:nodata_pixel_percentage",
          "properties.s2:snow_ice_percentage", "properties.s2:product_uri", "properties.s2:processing_baseline",
          "properties.view:sun_elevation", "properties.earthsearch:boa_offset_applied", "properties.earthsearch:s3_path"]


def stac(codes, windows, log=print):
    """每个分幅在每个时间窗里的全部条目。返回 {code: [条目...]}；按 分幅 × 时间窗 缓存。"""
    path = lambda c, w: os.path.join(CACHE, "stac", f"{c}_{w[0]}_{w[1]}.json")
    jobs = []
    for w in windows:
        todo = [c for c in codes if not os.path.exists(path(c, w))]
        jobs += [(w, todo[i:i + 6]) for i in range(0, len(todo), 6)]

    def run(job):
        w, cs = job
        got = {c: [] for c in cs}
        body = dict(collections=["sentinel-2-l2a"], datetime=f"{w[0]}T00:00:00Z/{w[1]}T23:59:59Z", limit=250,
                    query={"grid:code": {"in": ["MGRS-" + c for c in cs]}}, fields=dict(include=FIELDS, exclude=["assets", "links"]))
        while True:
            d = json.loads(get(SEARCH, json.dumps(body).encode(), {"Content-Type": "application/json", "Accept-Encoding": "gzip"}))
            for f in d["features"]:
                got[f["id"].split("_")[1]].append(dict(id=f["id"], geometry=f["geometry"], **f["properties"]))
            nx = [l for l in d.get("links", []) if l["rel"] == "next"]
            if not nx or not d["features"]:
                break
            body = nx[0]["body"]
        for c in cs:
            save(path(c, w), json.dumps(got[c]).encode())

    pool(run, jobs, 8, "STAC", log)
    return {c: [i for w in windows for i in json.load(open(path(c, w)))] for c in codes}


def pool(fn, jobs, n, name, log=print):
    """线程池；任何一个任务最终失败就抛出。"""
    if not jobs:
        return
    t0, b0 = time.time(), stats["bytes"]
    with ThreadPoolExecutor(n) as ex:
        fs = [ex.submit(fn, j) for j in jobs]
        try:
            for k, f in enumerate(as_completed(fs), 1):
                f.result()
                if k % max(1, len(jobs) // 10) == 0 or k == len(jobs):
                    log(f"  {name} {k}/{len(jobs)}  {(stats['bytes'] - b0) / 1e6:.0f} MB  {time.time() - t0:.0f}s", flush=True)
        except BaseException:
            ex.shutdown(cancel_futures=True, wait=False)
            raise


# ───────────── COG 最粗概览 ─────────────
def need_bytes(h, level):
    """解析 TIFF 目录，返回第 level 级概览数据的结束位置；目录不完整时返回 None。"""
    off, i = struct.unpack("<I", h[4:8])[0], -1
    while off:
        if off + 2 > len(h):
            return None
        n = struct.unpack("<H", h[off:off + 2])[0]
        if off + 6 + 12 * n > len(h):
            return None
        tg = {}
        for k in range(n):
            tag, ty, c, v = struct.unpack("<HHII", h[off + 2 + 12 * k:off + 14 + 12 * k])
            tg[tag] = (ty, c, v)
        if i == level:
            def arr(t):
                ty, c, v = tg[t]
                sz = {3: 2, 4: 4}[ty]
                if c * sz <= 4:
                    return np.frombuffer(struct.pack("<I", v), "<u%d" % sz)[:c]
                return np.frombuffer(h[v:v + c * sz], "<u%d" % sz) if v + c * sz <= len(h) else None
            o, l = arr(324), arr(325)
            return None if o is None or l is None else int((o.astype("i8") + l).max())
        off, i = struct.unpack("<I", h[off + 2 + 12 * n:off + 6 + 12 * n])[0], i + 1
    return None


def band_path(it, band):
    return os.path.join(CACHE, "ovr", it["id"].split("_")[1], f"{it['id']}_{band}.bin")


def fetch(it, band):
    p = band_path(it, band)
    if os.path.exists(p):
        return
    url = COG + it["earthsearch:s3_path"].split("sentinel-s2-l2a-cogs", 1)[1] + f"/{band}.tif"
    ok = 1 - (it.get("s2:nodata_pixel_percentage") or 0) / 100
    first = 24000 if band == "SCL" else int(40000 + 665000 * ok)
    b = get(url, headers={"Range": f"bytes=0-{first - 1}"})
    end = need_bytes(b, LEVEL[band])
    if end is None:
        raise RuntimeError(f"TIFF 目录读不全：{url}")
    if end > len(b):
        b += get(url, headers={"Range": f"bytes={len(b)}-{end - 1}"})
    save(p, b[:end])
    with _lock:
        stats["files"] += 1


def read(it, band):
    """返回概览数组：波段是反射率 float32（无数据为 NaN），SCL 是 uint8。"""
    with open(band_path(it, band), "rb") as f, MemoryFile(f.read()) as m, m.open(overview_level=LEVEL[band]) as ds:
        a = ds.read(1)
        assert ds.crs.to_epsg() == 32600 + int(it["id"].split("_")[1][:2])
    if band == "SCL":
        return a
    assert a.shape == (N, N), a.shape
    # -0.1 的偏移要不要减，只能看数据：2024 年一批 S2C 条目写着 boa_offset_applied = false，COG 里其实已经减过了，
    # 再减一次整景发黑。没减过的话所有 DN 都在 1000 上下以上，所以最暗的 1% 低于 900 就是减过了。
    v = a[a > 0]
    off = 0.0 if it.get("earthsearch:boa_offset_applied") or v.size == 0 or np.percentile(v, 1) < 900 else -0.1
    return np.where(a == 0, np.nan, a * 1e-4 + off).astype("float32")
