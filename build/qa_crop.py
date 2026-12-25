"""从切好的影像瓦片里拼一块出来看：python qa_crop.py <级别> <西> <南> <东> <北> <输出.jpg> [最长边像素]"""
import os
import sys

from PIL import Image

import tiling as T

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tiles")


def crop(z, w, s, e, n, out, longest=1900):
    size = T.tile_size(z)
    x0, y1 = T.lonlat_to_merc(w, s)
    x1, y0 = T.lonlat_to_merc(e, n)
    px = lambda mx, my: ((mx + T.MERC) / size * 512, (T.MERC - my) / size * 512)
    (ax, ay), (bx, by) = px(x0, y0), px(x1, y1)
    tx0, ty0, tx1, ty1 = int(ax // 512), int(ay // 512), int(bx // 512), int(by // 512)
    im = Image.new("RGB", ((tx1 - tx0 + 1) * 512, (ty1 - ty0 + 1) * 512), (40, 0, 40))
    for x in range(tx0, tx1 + 1):
        for y in range(ty0, ty1 + 1):
            p = T.tile_path(ROOT, "img", z, x, y)
            if os.path.exists(p):
                im.paste(Image.open(p).convert("RGB"), ((x - tx0) * 512, (y - ty0) * 512))
    im = im.crop((int(ax - tx0 * 512), int(ay - ty0 * 512), int(bx - tx0 * 512), int(by - ty0 * 512)))
    # 瓦片里存的是 (反射率/1.6)^(1/2.2)，直接看偏暗，提亮到接近页面里的样子
    im = im.point(lambda v: min(255, int(255 * ((v / 255) ** 2.2 * 1.6 / 0.9) ** (1 / 2.2))))
    im.thumbnail((longest, longest), Image.LANCZOS)
    im.save(out, quality=88)
    print(out, im.size)


if __name__ == "__main__":
    a = sys.argv
    crop(int(a[1]), *map(float, a[2:6]), a[6], int(a[7]) if len(a) > 7 else 1900)
