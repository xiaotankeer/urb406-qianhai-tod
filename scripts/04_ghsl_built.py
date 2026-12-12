"""用 JRC GHSL（R2023A，100 m，Mollweide）独立估算每个车站 500 m 影响范围内的建成面积和建筑体量

数据（GHSL Data Package 2023，JRC，https://ghsl.jrc.ec.europa.eu/documents/GHSL_Data_Package_2023.pdf）：
    GHS-BUILT-S        2020 年建筑基底面积，单位：每个 100 m 像元内的建成平方米（0–10000），NoData 65535（2.1.5 节表 12，第 23 页）
    GHS-BUILT-S NRES   其中非居住部分（定义见 2.1.1.5 节第 7 页；表 12 续，第 24 页）
    GHS-BUILT-V        2020 年地上建筑体积，单位：每个像元内的立方米，NoData 4294967295（2.3.2 节表 16，第 33 页）
    GHS-BUILT-V NRES   其中非居住部分（表 16 续，第 34 页）
    GHS-BUILT-H ANBH   2018 年平均净建筑高度（体积 / 基底面积），单位米，Float32（2.2.1 节第 26 页，2.2.4 节表 15 第 31 页）
页码是 PDF 页脚印的页码。体积不是实测：BUVOL = ANBH(2018) × BUSURF(各年)（2.3 节），高度来自全球 DEM 和影像阴影的回归。

下载：深圳范围全部落在 Mollweide 100 m 分幅的 R7_C29（1000 km × 1000 km 一幅；脚本会检查分幅范围确实包含
深圳窗口和全部车站）。每个图层下载一个 zip 到 data/raw/ghsl/，从里面截出深圳窗口存成 GeoTIFF
（保持原网格，不重采样，不改数值）；zip 超过 100 MB 才删。来源记在 data/raw/ghsl/download_log.json。

算法：在 CRS_M（UTM 50N）里以站点为圆心画 500 m 圆，把圆的顶点转到栅格坐标系（Mollweide），
对每个与圆相交的像元算"被圆覆盖的面积占像元面积的比例"，各项合计都按这个比例加权（面积加权，不是按像元中心取舍）。
500 m 圆只覆盖约 78 个像元面积，边缘像元多，所以必须加权。
占比和容积率的分母用圆在 Mollweide 网格上的面积（= Σ 比例 × 10000），和分子同一套网格。

用法：uv run python scripts/04_ghsl_built.py
"""
import json
import math
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import rasterio
import requests
import shapely
from pyproj import Transformer
from rasterio.windows import Window
from shapely.geometry import Point, box

from config import CATCHMENT_M, CRS_M, OUT, RAW, SHENZHEN_BBOX, STATIONS, USER_AGENT

GHSL = RAW / "ghsl"
BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
RELEASE = "R2023A"
TILE = "R7_C29"
GHSL_CRS = "ESRI:54009"
KEEP_ZIP_BELOW = 100 * 1024 * 1024   # zip 小于 100 MB 就留着

# 假设：平均层高 3.0 m，用来把体积折成建筑面积。这是假设，不是数据；
# 商业、办公、交通建筑层高更大（4–5 m 以上），所以对这类站点 gfa_est 偏高。
STOREY_HEIGHT_M = 3.0

# 图层：键 -> (产品目录, 文件名主体, 年份, 单位)
LAYERS = {
    "S": ("GHS_BUILT_S", "GHS_BUILT_S_E2020", 2020, "m2 built-up surface per 100 m cell"),
    "S_NRES": ("GHS_BUILT_S", "GHS_BUILT_S_NRES_E2020", 2020, "m2 non-residential built-up surface per 100 m cell"),
    "V": ("GHS_BUILT_V", "GHS_BUILT_V_E2020", 2020, "m3 built volume per 100 m cell"),
    "V_NRES": ("GHS_BUILT_V", "GHS_BUILT_V_NRES_E2020", 2020, "m3 non-residential built volume per 100 m cell"),
    "ANBH": ("GHS_BUILT_H", "GHS_BUILT_H_ANBH_E2018", 2018, "m, average net building height of the cell"),
}

TO_GHSL = Transformer.from_crs("EPSG:4326", GHSL_CRS, always_xy=True).transform
TO_M = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True).transform
M_TO_GHSL = Transformer.from_crs(CRS_M, GHSL_CRS, always_xy=True).transform


def station_lonlat(key):
    """站点坐标 = OSM 站点节点经纬度的平均（和 02 一致）"""
    st = json.loads((RAW / "osm" / key.replace(" ", "_") / "station.json").read_text())["elements"]
    return sum(x["lon"] for x in st) / len(st), sum(x["lat"] for x in st) / len(st)


def tif_path(key):
    return GHSL / f"shenzhen_{LAYERS[key][1]}_GLOBE_{RELEASE}_54009_100_{TILE}.tif"


# ---------- 下载并截出深圳窗口 ----------
GHSL.mkdir(parents=True, exist_ok=True)
log_file = GHSL / "download_log.json"
log = json.loads(log_file.read_text()) if log_file.exists() else {}
stations_ll = {k: station_lonlat(k) for k in STATIONS}
s, w, n, e = SHENZHEN_BBOX
corners = [TO_GHSL(x, y) for x in (w, e) for y in (s, n)]   # Mollweide 里 x 随纬度变，四个角都要算
bx0, bx1 = min(c[0] for c in corners), max(c[0] for c in corners)
by0, by1 = min(c[1] for c in corners), max(c[1] for c in corners)

for key, (product, stem, epoch, unit) in LAYERS.items():
    out = tif_path(key)
    if out.exists():
        print("已有", out.name, "，跳过")
        continue
    name = f"{stem}_GLOBE_{RELEASE}_54009_100"
    tile_tif = f"{name}_V1_0_{TILE}.tif"
    url = f"{BASE}/{product}_GLOBE_{RELEASE}/{name}/V1-0/tiles/{name}_V1_0_{TILE}.zip"
    zpath = GHSL / f"{name}_V1_0_{TILE}.zip"
    if not zpath.exists():
        part = zpath.with_suffix(".zip.part")
        with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        part.rename(zpath)
    zip_bytes = zpath.stat().st_size
    assert tile_tif in zipfile.ZipFile(zpath).namelist(), f"{zpath.name} 里没有 {tile_tif}"

    with rasterio.open(f"zip://{zpath}!{tile_tif}") as src:
        b = src.bounds
        # 检查：分幅范围要包含整个深圳窗口和全部车站
        assert b.left <= bx0 and bx1 <= b.right and b.bottom <= by0 and by1 <= b.top, f"{TILE} 不包含深圳窗口"
        for k, (lon, lat) in stations_ll.items():
            x, y = TO_GHSL(lon, lat)
            assert b.left < x < b.right and b.bottom < y < b.top, f"{TILE} 不包含 {k}"
        # 窗口向外取整到像元边界
        res = src.res[0]
        c0, c1 = math.floor((bx0 - b.left) / res), math.ceil((bx1 - b.left) / res)
        r0, r1 = math.floor((b.top - by1) / res), math.ceil((b.top - by0) / res)
        win = Window(c0, r0, c1 - c0, r1 - r0)
        data = src.read(1, window=win)
        profile = src.profile.copy()
        profile.update(height=data.shape[0], width=data.shape[1], transform=src.window_transform(win),
                       compress="deflate", tiled=False)
        for k in ("blockxsize", "blockysize"):
            profile.pop(k, None)
        log[key] = {
            "url": url,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "zip_bytes": zip_bytes,
            "tile_id": TILE,
            "tile_file": tile_tif,
            "tile_bounds_left_bottom_right_top": list(b),
            "product": product.replace("_", "-") + ("" if key != "ANBH" else " ANBH") + (" NRES" if "NRES" in key else ""),
            "epoch": epoch,
            "release": RELEASE,
            "crs": GHSL_CRS,
            "resolution_m": list(src.res),
            "dtype": src.dtypes[0],
            "nodata": src.nodata,
            "units": unit,
            "window_bbox_south_west_north_east": SHENZHEN_BBOX,
            "window_shape_rows_cols": list(data.shape),
            "window_file": out.name,
        }
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(data, 1)
    if zip_bytes > KEEP_ZIP_BELOW:
        zpath.unlink()
    log[key]["zip_kept"] = zpath.exists()
    log_file.write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print(f"已保存 {out.name}：{data.shape[0]} × {data.shape[1]} 像元（zip {zip_bytes:,} 字节）")

# ---------- 读入窗口 ----------
arr = {}
with rasterio.open(tif_path("S")) as src:
    T, shape, cell = src.transform, src.shape, src.res[0]
    win_bounds = src.bounds
for key in LAYERS:
    with rasterio.open(tif_path(key)) as src:
        assert src.transform == T and src.shape == shape and src.crs.to_string() == GHSL_CRS, f"{key} 网格不一致"
        a = src.read(1).astype("float64")
        a[a == src.nodata] = np.nan   # NoData 不当 0 算，下面单独数出来
        arr[key] = a
cell_m2 = cell * cell

# ---------- 每站统计 ----------
res = {}
for key in STATIONS:
    lon, lat = stations_ll[key]
    circle_m = Point(TO_M(lon, lat)).buffer(CATCHMENT_M, quad_segs=64)
    # 只转顶点；500 m 尺度上边的弯曲可忽略
    circle = shapely.transform(circle_m, lambda xy: np.column_stack(M_TO_GHSL(xy[:, 0], xy[:, 1])))
    x0, y0, x1, y1 = circle.bounds
    c0, c1 = math.floor((x0 - T.c) / cell), math.ceil((x1 - T.c) / cell)
    r0, r1 = math.floor((T.f - y1) / cell), math.ceil((T.f - y0) / cell)
    assert 0 <= c0 and c1 <= shape[1] and 0 <= r0 and r1 <= shape[0], f"{key} 的圆超出窗口"
    # 每个像元被圆覆盖的面积比例
    frac = np.array([[box(T.c + c * cell, T.f - (r + 1) * cell, T.c + (c + 1) * cell, T.f - r * cell)
                      .intersection(circle).area / cell_m2 for c in range(c0, c1)] for r in range(r0, r1)])
    assert abs(frac.sum() * cell_m2 - circle.area) < 1e-3
    sub = {k: a[r0:r1, c0:c1] for k, a in arr.items()}
    nodata_cells = int(sum((np.isnan(v) & (frac > 0)).sum() for k, v in sub.items() if k != "ANBH"))
    tot = {k: float(np.nansum(frac * v)) for k, v in sub.items() if k != "ANBH"}
    area = circle.area
    r = res[key] = {}
    r["circle_area_m2"] = round(area)
    r["circle_area_vs_pi_r2_pct"] = round((area / (math.pi * CATCHMENT_M ** 2) - 1) * 100, 3)
    r["cells_touched"] = int((frac > 0).sum())
    r["nodata_cells"] = nodata_cells
    r["built_surface_m2"] = round(tot["S"])
    r["built_surface_share"] = round(tot["S"] / area, 3)
    r["built_volume_m3"] = round(tot["V"])
    r["mean_height_m"] = round(tot["V"] / tot["S"], 1) if tot["S"] > 0 else None
    # 对照：ANBH 按建成面积加权的平均（ANBH 是 2018 年，体积本身就是 ANBH × 面积，所以应当和上一行接近）
    wgt = frac * sub["S"] * (sub["ANBH"] > 0)
    r["anbh_2018_mean_m"] = round(float(np.nansum(wgt * sub["ANBH"]) / np.nansum(wgt)), 1) if np.nansum(wgt) > 0 else None
    r["nres_surface_share"] = round(tot["S_NRES"] / tot["S"], 3) if tot["S"] > 0 else None
    r["nres_volume_share"] = round(tot["V_NRES"] / tot["V"], 3) if tot["V"] > 0 else None
    r["gfa_est_m2"] = round(tot["V"] / STOREY_HEIGHT_M)
    r["far_gross_est"] = round(tot["V"] / STOREY_HEIGHT_M / area, 2)
    assert 0 <= tot["S"] / area <= 1, f"{key} 建成面积占比超出 0–1"

S_SRC = "JRC GHSL GHS-BUILT-S R2023A, epoch 2020, 100 m"
V_SRC = "JRC GHSL GHS-BUILT-V R2023A, epoch 2020, 100 m"
META = [
    # 指标, 单位, 来源, 算法
    ("circle_area_m2", "m2", "-", "500 m 圆（UTM 50N 里画）转到 Mollweide 后的面积；下面各占比的分母"),
    ("circle_area_vs_pi_r2_pct", "%", "-", "上一行相对 π·500² 的偏差"),
    ("cells_touched", "count", "-", "与圆相交的 100 m 像元数"),
    ("nodata_cells", "count", "GHSL", "圆内取 NoData 的像元数（面积、体积四个图层合计；NoData 不计入合计）"),
    ("built_surface_m2", "m2", S_SRC, "Σ 像元建成面积 × 像元被圆覆盖的面积比例"),
    ("built_surface_share", "ratio", S_SRC, "上一行 / 圆面积（相当于建筑密度）"),
    ("built_volume_m3", "m3", V_SRC, "Σ 像元建筑体积 × 像元被圆覆盖的面积比例"),
    ("mean_height_m", "m", S_SRC + " + " + V_SRC, "建筑体积 / 建成面积"),
    ("anbh_2018_mean_m", "m", "JRC GHSL GHS-BUILT-H ANBH R2023A, epoch 2018, 100 m",
     "ANBH 按建成面积加权的平均（对照用；GHSL 的体积本身就是 ANBH × 面积）"),
    ("nres_surface_share", "ratio", S_SRC + " (NRES)", "非居住建成面积 / 建成面积"),
    ("nres_volume_share", "ratio", V_SRC + " (NRES)", "非居住建筑体积 / 建筑体积"),
    ("gfa_est_m2", "m2", V_SRC, f"建筑体积 / {STOREY_HEIGHT_M} m（层高是假设，不是数据）"),
    ("far_gross_est", "ratio", V_SRC, "上一行 / 圆面积（毛容积率，分母含道路、绿地、水面；依赖层高假设）"),
]
df = pd.DataFrame([{"indicator": i, "unit": u, **{k: res[k][i] for k in STATIONS}, "source": src_, "method": m}
                   for i, u, src_, m in META], dtype=object)   # object：整数行不被写成小数
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "ghsl_built.csv", index=False)

# ---------- 核对用的数字 ----------
print(f"\n窗口 {shape[0]} × {shape[1]} 像元，范围（Mollweide）{tuple(round(v) for v in win_bounds)}")
print(f"窗口内建成面积合计 {np.nansum(arr['S']) / 1e6:,.1f} km²（窗口面积 {shape[0] * shape[1] * cell_m2 / 1e6:,.0f} km²，"
      f"含香港北部、东莞南部和海面），建筑体积合计 {np.nansum(arr['V']) / 1e9:,.2f} km³")
print("窗口内 NoData 像元数：", {k: int(np.isnan(a).sum()) for k, a in arr.items()})
print()
print(df.drop(columns=["source", "method"]).to_string(index=False))
print("\n已写出", OUT / "ghsl_built.csv")
