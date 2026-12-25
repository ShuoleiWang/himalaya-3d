"""地名标注：从 OpenStreetMap（Overpass）取山峰、冰川、湖泊、垭口、聚落，排好等级，写 tiles/labels.json。

    python labels.py [--fetch-only]
原始应答缓存在 data/osm/，重跑不再访问服务器。最后一行一定以 DONE / FAILED / TIMEOUT 开头。
"""
import concurrent.futures as cf
import ctypes, gzip, json, math, os, re, subprocess, sys, threading, time
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiling as T

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW, CHECK = os.path.join(ROOT, "data", "osm"), os.path.join(ROOT, "data", "check")
OUT = os.path.join(ROOT, "tiles", "labels.json")
# 2026-12-24 晚 overpass-api.de 一直 502 / 429，kumi 504，只有第一个能用，所以排在前面
HOSTS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter",
         "https://overpass.kumi.systems/api/interpreter"]
STEP, MARGIN_KM, DEADLINE_S = 2.0, 15.0, 27 * 60
CAPS = dict(peak=3900, glacier=1200, lake=900, **{"pass": 1000}, place=1500)
T0 = time.time()

# ───────────── 手工修正 ─────────────
# 前四条沿用 glacier40-3d/build/scene_def.py 的 SKIP / FEATURED / RENAME / MOVE / EXTRA
SKIP = {"中国", "安孜东俗"}     # 安孜东俗：和康普岗 I 峰落在同一个山顶上
# (类别, 原名, 经度, 纬度, 改动)：在 8 km 以内找同名的最近一个；fill 只在 OSM 没有海拔时填，rmin 是等级下限
FIX = [
    ("glacier", "嘎布冰川", 89.8925, 28.2105, dict(n="40 冰川（岗布冰川）", lon=89.8925, lat=28.2105, rmin=70)),
    # scene_def.FEATURED 里其余几处，给等级下限
    ("lake", "什磨错", 90.066, 28.240, dict(rmin=66)), ("lake", "什娥错", 90.100, 28.215, dict(rmin=64)), ("lake", "错嘎布", 89.89, 28.235, dict(rmin=62)),
    ("peak", "康普岗 I 峰", 90.0776, 28.1555, dict(rmin=68)), ("peak", "特里岗", 89.9424, 28.1717, dict(rmin=56)),
    ("peak", "增康布岗 I", 90.1832, 28.1647, dict(rmin=54)), ("peak", "什磨日", 90.0623, 28.1721, dict(rmin=54)), ("peak", "杰杰康普岗", 90.0244, 28.1449, dict(rmin=54)),
    ("peak", "库拉岗日 I", 90.62, 28.23, dict(n="库拉岗日")),
    # OSM 里的中文名张冠李戴：这是 Hopar（Bualtar）冰川，巴尔托洛冰川在它东南 150 公里外
    ("glacier", "Hopar Glacier", 74.8, 36.15, dict(n="霍帕尔冰川")),
]
# 只有拉丁名的著名山峰，手工补通行中文名（海拔、位置仍用 OSM 的）
ZH = {"Nanda Devi": "楠达德维峰", "Nanda Devi East": "楠达德维东峰", "Rakaposhi": "拉卡波希峰", "Distaghil Sar": "迪斯塔吉尔峰", "Kunyang Chhish": "昆扬基什峰",
      "Shispare": "希斯帕尔峰", "Haramosh": "哈拉莫什峰", "Diran": "迪兰峰", "Ultar Peak": "乌尔塔峰", "Nun": "努恩峰", "Kun": "昆峰", "Kumbhakarna (Jannu)": "贾努峰",
      "Yalung Kang": "雅兰康峰", "Kangbachen": "康巴钦峰", "Kangchenjunga South": "干城章嘉南峰", "Kangchenjunga Central": "干城章嘉中峰",
      "Annapurna Middle Peak": "安纳布尔纳中央峰", "Annapurna East": "安纳布尔纳东峰", "Saipal": "赛帕尔峰", "Kānjirobā": "坎吉罗巴峰", "Chamlang": "查姆朗峰",
      "Reo Purgyil": "里奥帕吉尔峰", "Trisul I": "特里苏尔 I 峰", "Nanda Kot": "楠达科特峰", "Siniolchu": "辛尼奥尔楚峰",
      "Nanga Parbat South Peak": "南迦帕尔巴特南峰", "Nanga Parbat North Peak": "南迦帕尔巴特北峰", "Nanga Parbat East Peak": "南迦帕尔巴特东峰",
      "Nanga Parbat Northeast Peak": "南迦帕尔巴特东北峰"}
EXTRA = [("40 冰川检查站", "place", 89.9120, 28.2920)]
GENERIC = {"wetland", "lake", "pond", "glacier", "peak", "reservoir", "view point", "viewpoint", "hill", "pass", "hill top", "top", "summit", "dam",
           "unnamed", "unknown", "glacial lake", "mountain", "talab", "swamp", "fish pond", "ridge", "camp", "base camp", "high camp"}
# 台湾译名（已转成简体）→ 大陆通行译名
NORM = [("马那斯鹿", "马纳斯卢"), ("安娜普纳", "安纳布尔纳"), ("道拉吉利", "道拉吉里"), ("马卡鲁山", "马卡鲁峰")]
ROMAN = dict(zip("123456ⅠⅡⅢⅣⅤⅥ", ["I", "II", "III", "IV", "V", "VI"] * 2))

NET = dict(bytes=0, req=0)
LOCK = threading.Lock()


# ───────────── 下载 ─────────────
def query(b):
    s, w, n, e = b
    # 键名用正则（name:zh 之类）在服务器上很慢，会超时；只有 name:xx 而没有 name 的对象极少，直接要求有 name
    W = '[natural=water][name][water!~"^(river|stream|canal|ditch|wastewater|rapids)$"](if:length()>1900)'
    return f"""[out:json][timeout:180][bbox:{s},{w},{n},{e}];
(node[natural=peak][name];node[natural=volcano][name];node[mountain_pass=yes][name];node[natural=saddle][name];
node[place=city];node[place=town];node[place=village][population];node[place=village][wikidata];);out body qt;
(nwr[natural=glacier][name];way{W};rel{W};way[landuse=reservoir][name](if:length()>1900);rel[landuse=reservoir][name];);out geom qt;"""


def curl(host, q):
    """用系统 curl 发请求（照常校验证书）：Python 自带的根证书表里没有 maps.mail.ru 用的那个根，系统的有。返回 (应答, 状态码)。"""
    r = subprocess.run(["curl", "-sS", "-m", "240", "-A", "terrain-viewer-dev/0.1", "-H", "Accept-Encoding: gzip",
                        "--data-urlencode", "data@-", "-w", "\\n%{http_code}", host], input=q.encode(), capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode()[:120])
    raw, code = r.stdout.rsplit(b"\n", 1)
    return raw, int(code)


def fetch(b, tries=5):
    """取一个方框；成功返回 True。空文件、出错应答都不写缓存。"""
    path = os.path.join(RAW, "box_%g_%g_%g_%g.json" % b)
    if os.path.exists(path):
        return True
    for k in range(tries):
        if time.time() - T0 > DEADLINE_S:
            return False
        host = HOSTS[k % len(HOSTS)]
        t = time.time()
        try:
            raw, code = curl(host, query(b))
            with LOCK:
                NET["bytes"] += len(raw)
                NET["req"] += 1
            if code != 200:
                raise RuntimeError(f"HTTP {code}")
            d = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
            if "error" in d.get("remark", ""):
                raise RuntimeError(d["remark"][:120])
            json.dump(d, open(path + ".part", "w"), ensure_ascii=False)
            os.replace(path + ".part", path)
            print(f"  方框 {b}：{len(d['elements'])} 个，{len(raw)/1e3:.0f} KB，{time.time()-t:.0f} s", flush=True)
            time.sleep(1)
            return True
        except Exception as e:
            print(f"  方框 {b} 第 {k+1} 次失败（{host.split('/')[2]}）：{type(e).__name__} {str(e)[:120]}", flush=True)
            time.sleep(min(60, 8 * 2 ** k))
    return False


def near_cover(lon, lat, cells):
    """到最近的 10 级格子的距离（公里，近似），格子内为 0。"""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = np.full(lon.shape, 1e9)
    for w, s, e, n in cells:
        dx = np.maximum(np.maximum(w - lon, lon - e), 0) * np.cos(np.radians(lat)) * 111.3
        dy = np.maximum(np.maximum(s - lat, lat - n), 0) * 110.9
        out = np.minimum(out, np.hypot(dx, dy))
    return out


def boxes(cells):
    m = MARGIN_KM / 95
    out = []
    for la in np.arange(26, 37, STEP):
        for lo in np.arange(72, 98, STEP):
            if any(w - m < lo + STEP and e + m > lo and s - m < la + STEP and n + m > la for w, s, e, n in cells):
                out.append((float(la), float(lo), float(la + STEP), float(lo + STEP)))
    return out


def download(bs):
    """两路并行；2° 方框失败就拆成四个 1° 再试。返回彻底失败的方框。"""
    def one(b):
        if fetch(b):
            return []
        s, w, n, e = b
        h = STEP / 2
        return [q for q in ((s + i * h, w + j * h, s + (i + 1) * h, w + (j + 1) * h) for i in (0, 1) for j in (0, 1)) if not fetch(q)]
    with cf.ThreadPoolExecutor(2) as ex:
        return [q for r in ex.map(one, bs) for q in r]


# ───────────── 几何 ─────────────
def rings_of(e):
    """把路线或关系的成员线段首尾相接成闭合环：[(是否外环, N×2 经纬度)]。"""
    if e["type"] == "way":
        parts = [("outer", e.get("geometry") or [])]
    else:
        parts = [(m.get("role") or "outer", m.get("geometry") or []) for m in e.get("members", []) if m["type"] == "way"]
    out = []
    for role in ("outer", "inner"):
        segs = [[(p["lon"], p["lat"]) for p in g if p] for r, g in parts if r == role]
        segs = [g for g in segs if len(g) > 1]
        while segs:
            r = segs.pop()
            while r[0] != r[-1]:
                for i, g in enumerate(segs):
                    if g[0] == r[-1]:
                        r = r + g[1:]
                    elif g[-1] == r[-1]:
                        r = r + g[-2::-1]
                    else:
                        continue
                    segs.pop(i)
                    break
                else:
                    break      # 接不上就直接闭合
            if len(r) > 3:
                out.append((role == "outer", np.array(r + ([r[0]] if r[0] != r[-1] else []))))
    return out


def area_point(e):
    """(经度, 纬度, 面积 km²)：点一定落在面内，尽量离岸远又靠近重心。没有几何返回 None。"""
    rings = rings_of(e)
    if not any(o for o, _ in rings):
        return None
    lon0, lat0 = rings[0][1].mean(0)
    k = np.array([111.32 * math.cos(math.radians(lat0)), 110.9])
    rs = [(o, (r - [lon0, lat0]) * k) for o, r in rings]
    area = 0.0
    for o, r in rs:
        a = abs(np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1])) / 2
        area += a if o else -a
    A = np.concatenate([r[:-1] for _, r in rs])
    B = np.concatenate([r[1:] for _, r in rs])
    lo, hi = A.min(0), A.max(0)
    n = 48
    gx, gy = np.meshgrid(lo[0] + (hi[0] - lo[0]) * (np.arange(n) + .5) / n, lo[1] + (hi[1] - lo[1]) * (np.arange(n) + .5) / n)
    P = np.stack([gx.ravel(), gy.ravel()], 1)
    cnt = np.zeros(len(P), int)
    for (ax, ay), (bx, by) in zip(A, B):       # 奇偶规则
        if ay != by:
            c = (P[:, 1] >= min(ay, by)) & (P[:, 1] < max(ay, by))
            cnt[c] += P[c, 0] < ax + (P[c, 1] - ay) * (bx - ax) / (by - ay)
    Q = P[cnt % 2 == 1]
    if not len(Q):
        Q = A.mean(0)[None]
    d = np.hypot(*(B - A).T)
    m = np.maximum(1, (d / max(1e-6, np.hypot(*(hi - lo)) / 200)).astype(int))
    edge = np.concatenate([a + (b - a) * (np.arange(j) / j)[:, None] for a, b, j in zip(A, B, m)])
    inner = cKDTree(edge).query(Q)[0]
    q = Q[np.argmax(inner - 0.25 * np.hypot(*(Q - Q.mean(0)).T))]
    return lon0 + q[0] / k[0], lat0 + q[1] / k[1], max(area, 0.0)


# ───────────── 名字和数值 ─────────────
HAN = re.compile("[\u3400-\u9fff]")
KANA = re.compile("[\u3040-\u30ff]")
LATIN = re.compile("[A-Za-z]")


def clean(s):
    return re.sub(r"\s+", " ", (s or "").split(";")[0]).strip()


def simplify(s, _cf=[]):
    """繁体转简体，用 macOS 自带的 ICU 转换（CFStringTransform）。"""
    if not _cf:
        c = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        c.CFStringCreateWithCString.restype = c.CFStringCreateMutableCopy.restype = ctypes.c_void_p
        c.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        c.CFStringCreateMutableCopy.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
        c.CFStringTransform.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool]
        c.CFStringTransform.restype = c.CFStringGetCString.restype = ctypes.c_bool
        c.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        c.CFRelease.argtypes = [ctypes.c_void_p]
        U8 = 0x08000100
        _cf[:] = [c, U8, c.CFStringCreateWithCString(None, b"Traditional-Simplified", U8)]
    c, U8, tid = _cf
    a = c.CFStringCreateWithCString(None, s.encode(), U8)
    m = c.CFStringCreateMutableCopy(None, 0, a)
    buf = ctypes.create_string_buffer(len(s) * 8 + 16)
    ok = c.CFStringTransform(m, None, tid, False) and c.CFStringGetCString(m, buf, len(buf), U8)
    c.CFRelease(a)
    c.CFRelease(m)
    return buf.value.decode() if ok else s


def han_only(s):
    """"杂曲错 - Zaqu Co"、"什娥岗日 Shier Kangri" 这类中外文混写只留中文那段；罗马数字和字母编号保留。"""
    s = re.split(r" [-–/] ", s)[0]
    m = re.match(r"^(.*[\u3400-\u9fff）)])\s+[A-Za-z][a-z]{2,}.*$", s)
    return (m.group(1) if m else s).strip()


def names(t):
    """(显示名, 拉丁名或 None)。"""
    zh = next((clean(t[k]) for k in ("name:zh-Hans", "name:zh", "name:zh-CN") if HAN.search(t.get(k, ""))), None)
    raw = clean(t.get("name"))
    if zh is None and HAN.search(raw) and not KANA.search(raw):
        zh = raw
    en = clean(t.get("name:en")) or next((clean(t[k]) for k in ("name", "int_name", "name:bo-Latn", "name:zh_pinyin", "name:zh-Latn-pinyin")
                                         if LATIN.search(t.get(k, "")) and not HAN.search(t[k])), "")
    disp = han_only(zh) if zh else en or raw
    if zh:
        disp = simplify(disp)
        for a, b in NORM:
            disp = disp.replace(a, b)
        # "道拉吉里 2 峰"、"俄宗巴岗Ⅱ"、"安纳布尔纳I峰" 统一成 "… II 峰"
        disp = re.sub(r"(?<=[\u3400-\u9fff]) ?([1-6Ⅰ-Ⅵ]|[IV]{1,3})(?: ?(?=峰)|$)", lambda m: " " + ROMAN.get(m.group(1), m.group(1)) + (" " if m.end() < len(m.string) else ""), disp)
    if not re.search(r"[^\W\d_]", disp):
        return None, None
    return disp, en if en and en != disp else None


def number(v):
    m = re.search(r"\d[\d, ]*(\.\d+)?", v or "")
    return float(re.sub("[, ]", "", m.group(0))) if m else None


def elevation(t):
    v = t.get("ele") or t.get("ele:wgs84") or ""
    if re.match(r"^\s*\d+,\d{1,2}\s*m?\s*$", v):     # 逗号当小数点
        v = v.replace(",", ".")
    h = number(v)
    if h is None:
        return None
    if re.search(r"(ft|feet|')", v, re.I):
        h *= 0.3048
    return h if 0 < h <= 8850 else None


# ───────────── 主流程 ─────────────
def kind_of(t):
    n = t.get("natural")
    if n in ("peak", "volcano"):
        return "peak"
    if n == "glacier":
        return "glacier"
    if n == "water" or t.get("landuse") == "reservoir":
        return "lake"
    if t.get("mountain_pass") == "yes" or n == "saddle":
        return "pass"
    return "place" if t.get("place") in ("city", "town", "village") else None


def collect(cells):
    els = {}
    for f in sorted(os.listdir(RAW)):
        if f.startswith("box_") and f.endswith(".json"):
            for e in json.load(open(os.path.join(RAW, f)))["elements"]:
                els[e["type"], e["id"]] = e
    out, raw = [], Counter()
    for e in els.values():
        t = e.get("tags", {})
        k = kind_of(t)
        if not k:
            continue
        raw[k] += 1
        n, en = names(t)
        if not n or n.lower() in GENERIC or n in SKIP or t.get("name") in SKIP:
            continue
        if not re.search(r"[A-Za-z\u4e00-\u9fff]", n):   # 既没有汉字也没有拉丁字母的名字（乌尔都文、天城文、西里尔字母等）不显示
            continue
        if e["type"] == "node":
            lon, lat, a = e["lon"], e["lat"], None
        else:
            q = area_point(e)
            if q is None:
                continue
            lon, lat, a = q
        if k == "lake" and (a is None or a < 0.3):
            continue
        ele = elevation(t)
        if k == "place" and ele and ele > 5500:      # 没写单位的英尺（如 Astore 8353），不猜，当作没有
            ele = None
        pop = number(t.get("population"))
        wiki = ("wikidata" in t) + ("wikipedia" in t or any(x.startswith("wikipedia:") for x in t))
        if t.get("place") == "village" and k == "place" and not ((pop or 0) >= 1000 or "wikidata" in t):
            continue
        out.append(dict(n=n, en=en, k=k, lon=lon, lat=lat, ele=ele, a=a, pop=pop, wiki=wiki, nt=len(t),
                        place=t.get("place"), src=f"{e['type']}/{e['id']}", names={n, t.get("name"), t.get("name:zh"), en}))
    d = near_cover([o["lon"] for o in out], [o["lat"] for o in out], cells)
    return [o for o, x in zip(out, d) if x <= MARGIN_KM], raw


def override(L):
    """手工修正：FIX 按 (类别, 名字, 位置) 找最近的一个改字段；EXTRA 直接加。返回没对上的条目。"""
    miss = []
    for kind, key, lon, lat, new in FIX:
        c = [(float(T.ground_km(lon, lat, o["lon"], o["lat"])), i) for i, o in enumerate(L) if o["k"] == kind and (key is None or key in o["names"])]
        c = [x for x in c if x[0] < 8]
        if not c:
            miss.append((kind, key))
            continue
        o = L[min(c)[1]]
        o.update({a: b for a, b in new.items() if a != "fill"})
        if o.get("ele") is None and "fill" in new:
            o["ele"] = new["fill"]
    left = set(ZH)
    for o in L:
        if o["k"] == "peak" and o["n"] in ZH and (o["ele"] or 0) > 6000:
            left.discard(o["n"])
            o["n"], o["en"] = ZH[o["n"]], o["n"]
    miss += sorted(left)
    for n, k, lon, lat in EXTRA:
        L.append(dict(n=n, en=None, k=k, lon=lon, lat=lat, ele=None, a=None, pop=None, wiki=0, nt=99, place="extra", src="manual", names={n}))
    return miss


def dedupe(L):
    """同类同名 1.5 km 以内只留标签多的（面状的再放宽一个 √面积，免得一个湖拆成两块标两次）。
    山峰：海拔相同且 1.2 km 以内，或 150 m 以内且其中一个没有海拔，也是同一座；留下的缺中文名就借用另一个的。"""
    keep, by = [], {}
    for o in sorted(L, key=lambda o: (-o["nt"], -(o["a"] or 0))):
        g = by.setdefault((o["k"], o["n"]), [])
        if any(T.ground_km(o["lon"], o["lat"], p["lon"], p["lat"]) < 1.5 + math.sqrt(max(o["a"] or 0, p["a"] or 0)) for p in g):
            continue
        g.append(o)
        keep.append(o)
    P = [o for o in keep if o["k"] == "peak"]
    P.sort(key=lambda o: (o["ele"] is None, -o["wiki"], -o["nt"]))
    drop = set()
    X = xyz(P)
    for i, j in sorted(cKDTree(X).query_pairs(1.2)):
        a, b = P[i], P[j]
        if id(a) in drop or id(b) in drop or a["ele"] is None:
            continue
        if a["ele"] == b["ele"] and a["ele"] >= 5000 or b["ele"] is None and np.linalg.norm(X[i] - X[j]) < 0.15:
            print(f"  合并山峰 {b['n']} → {a['n']}（{a['ele']:.0f} m）")
            if HAN.search(b["n"]) and not HAN.search(a["n"]):
                a["en"], a["n"] = a["en"] or a["n"], b["n"]
            drop.add(id(b))
    return [o for o in keep if id(o) not in drop]


def xyz(L):
    lon, lat = np.radians([o["lon"] for o in L]), np.radians([o["lat"] for o in L])
    return 6371 * np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)


def isolation(P):
    """到最近的更高的有名山峰的距离（公里），上限 300。按海拔从高到低分批建树。"""
    X, h = xyz(P), np.array([o["ele"] or 0 for o in P])
    tree, iso = cKDTree(X), np.full(len(P), 300.0)
    for i in range(len(P)):
        k = 16
        while True:
            d, j = tree.query(X[i], min(k, len(P)))
            hit = np.nonzero(h[j] > h[i])[0]
            if len(hit):
                iso[i] = min(300, d[hit[0]])
                break
            if k >= len(P) or d[-1] > 300:
                break
            k *= 4
    return iso


def rank(L):
    lerp = lambda x, xs, ys: float(np.interp(x, xs, ys))
    P = [o for o in L if o["k"] == "peak"]
    for o, iso in zip(P, isolation(P)):
        o["iso"] = float(iso)
        if o["ele"] is None:
            o["r"] = 12 + 5 * min(o["wiki"], 2)
            continue
        r = lerp(o["ele"], [2000, 4000, 5000, 6000, 6500, 7000, 7500, 8000, 8850], [4, 12, 20, 32, 41, 52, 63, 76, 86])
        r += lerp(math.log10(max(iso, 0.1)), [-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5], [-34, -28, -18, -5, 3, 8, 12, 14])
        o["r"] = r + (0, 4, 7)[o["wiki"]]
    for o in L:
        w = (0, 3, 6)[o["wiki"]]
        if o["k"] == "lake":
            o["r"] = lerp(math.log10(o["a"]), [-0.52, 0, 1, 2, 2.8], [18, 30, 49, 68, 80]) + w
        elif o["k"] == "glacier":
            o["r"] = (lerp(math.log10(max(o["a"], 0.01)), [-1, 0, 1, 2, 2.8], [10, 24, 44, 64, 74]) if o["a"] is not None else 20) + w
        elif o["k"] == "pass":
            o["r"] = lerp(o["ele"] or 3500, [2000, 4000, 5000, 6000], [16, 26, 34, 40]) + 2.5 * w + min(6, o["nt"] / 2)
        elif o["k"] == "place":
            p = math.log10(max(o["pop"] or 0, 1))
            o["r"] = {"city": lerp(p, [4, 5, 6], [62, 72, 84]), "town": lerp(p, [3, 4, 5], [36, 46, 60]),
                      "village": lerp(p, [3, 4, 5], [16, 24, 32]), "extra": 50}[o["place"]] + w / 2
        if o.get("rmin"):
            o["r"] = max(o["r"], o["rmin"])
        o["r"] = int(round(min(100, max(0, o["r"]))))


def listing(L, by_kind):
    s = ["# 地名清单（每类前 100）", ""]
    for k in by_kind:
        s += [f"## {k}", "", "| r | 显示名 | 拉丁名 | 海拔 | 面积 | 隔离 km | 经度 | 纬度 | 来源 |", "|" + "---|" * 9]
        for o in [o for o in L if o["k"] == k][:100]:
            f = lambda v, p: "" if v is None else format(v, p)
            s.append(f"| {o['r']} | {o['n']} | {o['en'] or ''} | {f(o['ele'], '.0f')} | {f(o['a'], '.1f')} | {f(o.get('iso'), '.1f')} | {o['lon']:.4f} | {o['lat']:.4f} | {o['src']} |")
        s.append("")
    open(os.path.join(CHECK, "labels_top.md"), "w").write("\n".join(s))


def build(cells):
    L, raw = collect(cells)
    miss = override(L)
    L = dedupe(L)
    rank(L)
    L.sort(key=lambda o: (-o["r"], -(o["ele"] or 0), o["n"], o["src"]))
    full, seen, keep = Counter(o["k"] for o in L), Counter(), []
    for o in L:
        seen[o["k"]] += 1
        if seen[o["k"]] <= CAPS[o["k"]]:
            keep.append(o)
    L = keep
    listing(L, CAPS)
    lab = []
    for o in L:
        d = dict(n=o["n"], k=o["k"], lon=round(o["lon"], 5), lat=round(o["lat"], 5), ele=None if o["ele"] is None else int(round(o["ele"])), r=o["r"])
        if o["en"]:
            d["en"] = o["en"]
        if o["a"] is not None:
            d["a"] = round(o["a"], 1)
        lab.append(d)
    json.dump({"labels": lab}, open(OUT + ".part", "w"), ensure_ascii=False, separators=(",", ":"))
    os.replace(OUT + ".part", OUT)
    fin, zh = Counter(o["k"] for o in L), Counter(o["k"] for o in L if HAN.search(o["n"]))
    for k in CAPS:
        print(f"{k:8s} 原始 {raw[k]:6d}  过滤去重后 {full[k]:5d}  输出 {fin[k]:5d}  中文名 {zh[k]:5d}")
    r = np.array([o["r"] for o in L])
    print("等级分布：" + "，".join(f"r≥{v} {int((r >= v).sum())}" for v in (80, 60, 40, 20)))
    print(f"没对上的修正：{miss or '无'}")
    return len(L), os.path.getsize(OUT)


def main():
    cells = [T.tile_lonlat_bounds(T.COVER_Z, x, y) for x, y in T.full_cover()]
    bs = boxes(cells)
    print(f"{len(cells)} 个格子，{len(bs)} 个方框", flush=True)
    bad = download(bs)
    print(f"下载 {NET['req']} 次，{NET['bytes']/1e6:.2f} MB，用时 {time.time()-T0:.0f} s；失败方框：{bad or '无'}", flush=True)
    if "--fetch-only" in sys.argv:
        return f"DONE 只下载，失败 {len(bad)} 个"
    if bad and time.time() - T0 > DEADLINE_S:
        return f"TIMEOUT 还有 {len(bad)} 个方框没取到，重跑会接着取"
    n, size = build(cells)
    return f"DONE {n} 个地名，{size/1e6:.2f} MB，用时 {time.time()-T0:.0f} s，失败方框 {len(bad)} 个"


if __name__ == "__main__":
    try:
        msg = main()
    except BaseException as e:
        import traceback
        traceback.print_exc()
        msg = f"FAILED {type(e).__name__}: {e}"
    print(msg, flush=True)
    sys.exit(0 if msg.startswith("DONE") else 1)
