"""查某个点的影像来自哪几景：python who.py <选景方案.json> <经度,纬度> [<经度,纬度> ...]
按方案里的优先级列出在这一点有数据的景、它在这里的羽化系数（g = 扣掉掩膜后，v = 只看有没有数据）和最终权重。"""
import json
import os
import sys

import numpy as np
from pyproj import Transformer

import img_tiles as M
import tiling as T


def main():
    plan = json.load(open(sys.argv[1]))["scenes"]
    for arg in sys.argv[2:]:
        lon, lat = map(float, arg.split(","))
        mx, my = T.lonlat_to_merc(lon, lat)
        box = (mx - 200, my - 200, mx + 200, my + 200)
        rows, tiles_here = [], set()
        for e in plan:                                   # 先用已有概览的景，找出哪些分幅盖住这个点
            f = M.W("ovr", e["id"] + ".npz")
            if e["use"] == "full" and os.path.exists(f):
                z = np.load(f)
                tr, (h, w) = M.Affine(*z["tr"]), map(int, z["shape"])
                x, y = Transformer.from_crs("EPSG:4326", str(z["crs"]), always_xy=True).transform(lon, lat)
                if tr.c <= x <= tr.c + w * tr.a and tr.f + h * tr.e <= y <= tr.f:
                    tiles_here.add(e["id"].split("_")[1])
        for k, e in enumerate(plan):
            if e["use"] != "full":
                continue
            if not os.path.exists(M.W("ovr", e["id"] + ".npz")):
                if e["id"].split("_")[1] not in tiles_here:
                    continue
                M.prep_scene(e["id"])
            z = np.load(M.W("ovr", e["id"] + ".npz"))
            tr, (h, w), crs = M.Affine(*z["tr"]), map(int, z["shape"]), str(z["crs"])
            x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
            if tr.c <= x <= tr.c + w * tr.a and tr.f + h * tr.e <= y <= tr.f:
                rows.append((k, M.Scene(e["id"], e["use"], e.get("mask"))))
        scenes = [s for _, s in rows]
        ws, _ = M.weights(scenes, box, 4)
        print(f"{lon}, {lat}")
        for k, s in rows:
            g = float(s.warp(s.g, s.otr, M.grid(box, 4), 4, M.Resampling.bilinear).mean())
            v = float(s.warp(s.v, s.otr, M.grid(box, 4), 4, M.Resampling.bilinear).mean())
            print(f"  #{k:3d} {s.id}  g {g:.2f}  v {v:.2f}  权重 {float(ws[s].mean()) if s in ws else 0:.2f}")


if __name__ == "__main__":
    main()
