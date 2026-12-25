# 喜马拉雅三维地形

整条喜马拉雅主脊（南迦帕尔巴特到南迦巴瓦，约 2500 km）的三维地形网页：真实地形加真实卫星影像，比例 1:1，高度未夸大。和 Google Earth 一样按需加载，飞到哪里，细节加载到哪里。

## 怎么看

需要一个静态文件服务器（瓦片是按需取的，不能直接双击打开）：

```bash
python3 -m http.server 8768 --bind 127.0.0.1
```

然后打开 `http://localhost:8768/`。

- 拖动转视角，滚轮前进后退，W A S D 飞行，Q / E 降低和升高，Shift 加速
- 左侧按钮直接飞到沿线名山和 40 冰川一带的机位
- H 隐藏界面，空格暂停航线

## 范围和精度

| | 范围 | 精度 |
|---|---|---|
| 核心区 | 主脊两侧各 110 km，另加冈仁波齐，约 66 万 km² | 影像 10 m，地形 30 m |
| 远景 | 核心区外再 160 km | 影像约 150 m，地形 90 m |

- 影像是 2024–2026 年 10 月中到 12 月中的 Sentinel-2，自动挑选少云、少雪的日期拼接。不同日期的交界处能看到色调差异；西段（约东经 80° 以西）这个季节雪线偏低。
- 地形是 Copernicus DEM。30 m 的网格会把尖峰削低几十到两百多米，标注上的海拔取自 OpenStreetMap，不是从地形量的。

## 目录

```
index.html          页面
src/                着色器、场景配置（机位、航线）、流式加载引擎
tiles/index.json    范围和瓦片规格
tiles/dem/          地形瓦片，z2–12，257×257，1 m 一档
tiles/img/          影像瓦片，z5–13，512 px WebP
tiles/labels.json   地名
build/              生成上述数据的脚本
```

## 重新生成数据

脚本都能续跑。完整跑一遍要下载约 50 GB，生成约 2 GB 瓦片。

```bash
python build/tiling.py --out tiles                 # 范围 → tiles/index.json
python build/dem_tiles.py                          # 地形
python build/s2_plan.py --out data/s2_plan.json    # 选景
python build/img_tiles.py --plan data/s2_plan.json # 影像
python build/labels.py                             # 地名
python build/views.py                              # 名山机位（结果贴进 src/scene.js）
```

`build/tiling.py` 是所有脚本和页面共用的瓦片约定，改了它就要重做全部瓦片。

## 数据来源

- 地形：Copernicus DEM GLO-30 / GLO-90，© DLR e.V. 2010–2014 和 © Airbus Defence and Space GmbH 2014–2018，由欧盟和 ESA 提供
- 影像：Sentinel-2 L2A，含经过处理的 Copernicus Sentinel 数据
- 地名：© OpenStreetMap 贡献者，ODbL
