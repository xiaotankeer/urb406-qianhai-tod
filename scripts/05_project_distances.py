"""前海几个项目与前海湾站、鲤鱼门站的位置关系（用来判断每个项目属于哪个站的影响范围）

每个项目取 OSM 里同名的面要素，对两个站分别算：
    站点到地块最近边的距离（地块包含站点时为 0）、站点到地块形心的距离、地块面积落在站点 500 m 圆内的比例。
要素的类型、编号一并写出，方便到 openstreetmap.org 上核对。OSM 里找不到同名面要素的项目不写。

输出：outputs/project_distances.csv
用法：uv run python scripts/05_project_distances.py
"""
import json

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import Point, Polygon

from config import CATCHMENT_M, CRS_M, OUT, RAW

TO_M = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True).transform
# OSM 名称 -> 它是什么（依据见 docs/DATA_SOURCES.md 第 3 节）
PROJECTS = {
    "前海国际枢纽中心": "前海枢纽上盖（在建）",
    "前海站": "城际铁路前海站（在建，地下）",
    "腾讯数码大厦": "站东侧写字楼（对照）",
    "深圳地铁前海车辆段": "前海车辆段",
    "龙海家园": "车辆段上盖保障性住房",
    "前海深港基金小镇": "车辆段上盖产业园",
    "前海时代": "车辆段上盖商品住宅",
}


def station_xy(key):
    els = json.loads((RAW / "osm" / key / "station.json").read_text())["elements"]
    return TO_M(sum(e["lon"] for e in els) / len(els), sum(e["lat"] for e in els) / len(els))


Q, L = Point(station_xy("Qianhaiwan")), Point(station_xy("Liyumen"))
found = {}
for key in ("Qianhaiwan", "Liyumen"):
    for el in json.loads((RAW / "osm" / key / "features.json").read_text())["elements"]:
        t = el.get("tags", {})
        name = t.get("name")
        geom = el.get("geometry", [])
        if name not in PROJECTS or name in found or el["type"] != "way" or len(geom) < 4 or geom[0] != geom[-1]:
            continue
        poly = Polygon([(p["lon"], p["lat"]) for p in geom])
        poly = shapely.transform(poly, lambda a: np.column_stack(TO_M(a[:, 0], a[:, 1]))).buffer(0)
        r = {"osm_element": f"way/{el['id']}",
             "osm_tag": next((f"{k}={t[k]}" for k in ("building", "landuse") if k in t), ""),
             "area_ha": round(poly.area / 1e4, 2)}
        for label, st in (("qianhaiwan", Q), ("liyumen", L)):
            r[f"nearest_edge_{label}_m"] = round(poly.distance(st))
            r[f"centroid_{label}_m"] = round(poly.centroid.distance(st))
            r[f"share_within_500m_{label}"] = round(poly.intersection(st.buffer(CATCHMENT_M, 128)).area / poly.area, 2)
        found[name] = r

df = pd.DataFrame([{"name": name, "what": what, **found.get(name, {})} for name, what in PROJECTS.items()])
df.to_csv(OUT / "project_distances.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 20)
print(f"前海湾站 — 鲤鱼门站 直线距离 {Q.distance(L):.0f} m\n")
print(df.drop(columns=["what", "osm_tag"]).to_string(index=False))
