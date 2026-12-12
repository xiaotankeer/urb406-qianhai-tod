"""建筑面积增长和非居住建筑体量：用 JRC GHSL R2023A 的多个年份

为了补 Place 表里“建筑面积增长”“就业密度”两项的空缺，用 GHSL 的替代指标：
    建筑体积 2010、2015、2020（GHS-BUILT-V，每个 100 m 像元内的地上建筑体积，m³）
    非居住建筑体积 2020（GHS-BUILT-V NRES）
建筑面积增长 ≈ 建筑体积增长。注意：GHSL 各年份的体积 = 2018 年平均建筑高度 × 当年建筑基底面积
（GHSL Data Package 2023 第 2.3 节），所以年份之间的变化只反映基底面积的变化，不反映加高。
折算成建筑面积时用 04 里同样的假设：平均层高 3.0 m（这是假设，不是数据）。

范围：前海研究范围（12 的 qianhai_500m，两个项目边界并集外扩 500 m）、前海湾站 500 m 圆、四个对照站 500 m 圆。
新下载：GHS_BUILT_V 的 E2010、E2015 分幅 R7_C29（2020 年和 NRES 已由 04 下载），截出深圳窗口；记在 data/raw/ghsl/download_log.json。

输出：outputs/ghsl_growth.csv
用法：uv run python scripts/17_ghsl_growth.py
"""
import json
import zipfile
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.windows import from_bounds

from common import circle_weighted_sum, station_circle
from config import CRS_M, OUT, PROCESSED, RAW, SHENZHEN_BBOX, USER_AGENT

GHSL = RAW / "ghsl"
BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
STOREY_HEIGHT_M = 3.0
NEW = {2010: "GHS_BUILT_V_E2010", 2015: "GHS_BUILT_V_E2015"}


def get_epoch(year, stem):
    tif = GHSL / f"shenzhen_{stem}_GLOBE_R2023A_54009_100_R7_C29.tif"
    if tif.exists():
        return tif
    name = f"{stem}_GLOBE_R2023A_54009_100_V1_0_R7_C29"
    url = f"{BASE}/GHS_BUILT_V_GLOBE_R2023A/{stem}_GLOBE_R2023A_54009_100/V1-0/tiles/{name}.zip"
    zpath = GHSL / f"{name}.zip"
    if not zpath.exists():
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=600)
        r.raise_for_status()
        zpath.write_bytes(r.content)
    with zipfile.ZipFile(zpath) as z:
        inner = next(n for n in z.namelist() if n.endswith(".tif"))
        z.extract(inner, GHSL / "tmp")
    src_path = GHSL / "tmp" / inner
    s, w, n, e = SHENZHEN_BBOX
    to = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True).transform
    xs, ys = zip(*[to(x, y) for x in (w, e) for y in (s, n)])
    with rasterio.open(src_path) as src:
        win = from_bounds(min(xs), min(ys), max(xs), max(ys), src.transform).round_offsets().round_lengths()
        prof = src.profile | {"height": win.height, "width": win.width, "transform": src.window_transform(win),
                              "compress": "deflate"}
        with rasterio.open(tif, "w", **prof) as dst:
            dst.write(src.read(1, window=win), 1)
    src_path.unlink()
    log_path = GHSL / "download_log.json"
    log = json.loads(log_path.read_text())
    log[f"V_{year}"] = {"url": url, "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "zip_bytes": zpath.stat().st_size, "product": "GHS-BUILT-V", "epoch": year,
                        "release": "R2023A", "units": "m3 built volume per 100 m cell",
                        "window_bbox_south_west_north_east": list(SHENZHEN_BBOX)}
    log_path.write_text(json.dumps(log, indent=1))
    print(f"下载并截取 {stem}：{tif.name}")
    return tif


files = {y: get_epoch(y, s) for y, s in NEW.items()}
files[2020] = next(GHSL.glob("shenzhen_GHS_BUILT_V_E2020_*.tif"))
nres = next(GHSL.glob("shenzhen_GHS_BUILT_V_NRES_E2020_*.tif"))

city = pd.read_csv(OUT / "citywide_node_place_poi.csv")
st = city[city.station.notna()].set_index("station")
sa = gpd.read_file(PROCESSED / "study_area.gpkg", layer="study_area")
AREAS = {"Qianhai study area": sa.query("project == 'qianhai' and buffer_m == 500").geometry.iloc[0]}
for k in ("Qianhaiwan", "Futian", "Shenzhen North", "Hongshan", "Chegongmiao"):
    AREAS[f"{k} 500 m circle"] = station_circle(st.loc[k].x, st.loc[k].y)

rows = []
for name, geom in AREAS.items():
    r = {"area": name, "area_ha": round(geom.area / 1e4, 1)}
    for y, f in sorted(files.items()):
        with rasterio.open(f) as src:
            v, _, _ = circle_weighted_sum(src, geom)
        r[f"volume_{y}_m3"] = round(v)
        r[f"gfa_est_{y}_m2"] = round(v / STOREY_HEIGHT_M)
    with rasterio.open(nres) as src:
        vn, _, _ = circle_weighted_sum(src, geom)
    r["volume_nres_2020_m3"] = round(vn)
    r["nres_share_2020"] = round(vn / r["volume_2020_m3"], 3) if r["volume_2020_m3"] else None
    r["gfa_est_density_2020_m2_per_ha"] = round(r["gfa_est_2020_m2"] / r["area_ha"])
    r["nres_gfa_est_density_2020_m2_per_ha"] = round(vn / STOREY_HEIGHT_M / r["area_ha"])
    for a, b in ((2010, 2020), (2015, 2020)):
        r[f"growth_{a}_{b}_pct"] = round((r[f"volume_{b}_m3"] / r[f"volume_{a}_m3"] - 1) * 100, 1) if r[f"volume_{a}_m3"] else None
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(OUT / "ghsl_growth.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(df.to_string(index=False))
