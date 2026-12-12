"""Workflow 第 2 步：按“项目边界外扩 500 m（可选 800 m）”定义研究范围，并在这个范围里算 Place 指标

两个项目（边界取 OpenStreetMap 里同名地块的多边形）：
    hub    前海枢纽地块（OSM：前海国际枢纽中心），对应前海湾站
    depot  前海车辆段及其上盖（OSM：深圳地铁前海车辆段、龙海家园、前海深港基金小镇、前海时代 四个面的并集），对应鲤鱼门站
研究范围 = 项目边界向外 500 m 的缓冲区（含项目本身）；800 m 的作为对照。

输入：
    data/raw/osm/Qianhaiwan|Liyumen/features.json   地块多边形（00 下载）
    data/raw/osm/study_area/features.json            覆盖整个研究范围的 OSM 底图要素（本脚本下载，记录进 download_log.json）
    data/raw/worldpop、data/raw/ghsl、data/raw/poi    人口、建成面积、POI（01、04、figshare）
    outputs/citywide_node_place_poi.csv              全市各站的指标（07、09），用来取归一化的最小值、最大值和排名
输出：
    outputs/study_area_indicators.csv     每行一个指标；列 = 两个项目 × 500 m / 800 m，另附两个车站 500 m 圆、800 m 圆的值作对照
    data/processed/study_area.gpkg        项目边界、研究范围、出入口等图层（03 画图用，也可在 QGIS 里打开）

标准化（第 4 步）沿用全市 351 个车站的口径：每个分量用全市车站的最小值、最大值做 (x − 最小) / (最大 − 最小)；
研究范围的 POI 个数先换算成“每 78.5 公顷（一个 500 m 圆的面积）多少个”再取对数，这样和车站圆可比。
研究范围的 Place 百分位 = 它的 Place 指数在全市 351 个车站的 Place 指数里排在什么位置。
Node 指数是车站的属性，不随研究范围变化，直接取对应车站的值。

用法：uv run python scripts/12_study_area.py
"""
import json
import math
import time
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import shapely
from pyproj import Transformer
from shapely import STRtree, points
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from common import POI_MIN_FOR_ENTROPY, POI_OFFICE, circle_weighted_sum, load_poi, lonlat_to_m
from config import CATCHMENT_M, CRS_M, OUT, OVERPASS, PROCESSED, RAW, USER_AGENT

PROJECTS = {
    "hub": {"station": "Qianhaiwan", "parcels": ["前海国际枢纽中心"]},
    "depot": {"station": "Liyumen", "parcels": ["深圳地铁前海车辆段", "龙海家园", "前海深港基金小镇", "前海时代"]},
    # 合并口径（2026-12-07，用户要求把两个项目合成一个案例、按前海湾站算）：两个项目边界的并集
    "qianhai": {"station": "Qianhaiwan", "parcels": ["前海国际枢纽中心", "深圳地铁前海车辆段", "龙海家园", "前海深港基金小镇", "前海时代"]},
}
BUFFERS = (500, 800)
TALL_M, TALL_LEVELS = 100, 30
CIRCLE_HA = math.pi * CATCHMENT_M ** 2 / 1e4


def to_m(geom):
    return shapely.transform(geom, lambda a: np.column_stack(lonlat_to_m(a[:, 0], a[:, 1])))


def way_polygon(el):
    g = el.get("geometry", [])
    if el["type"] != "way" or len(g) < 4 or g[0] != g[-1]:
        return None
    return to_m(Polygon([(p["lon"], p["lat"]) for p in g])).buffer(0)


def station_xy(key):
    els = json.loads((RAW / "osm" / key / "station.json").read_text())["elements"]
    return lonlat_to_m(sum(e["lon"] for e in els) / len(els), sum(e["lat"] for e in els) / len(els))


# ---------- 项目边界 ----------
named = {}
for key in ("Qianhaiwan", "Liyumen"):
    for el in json.loads((RAW / "osm" / key / "features.json").read_text())["elements"]:
        n = el.get("tags", {}).get("name")
        if n and n not in named and any(n in p["parcels"] for p in PROJECTS.values()):
            poly = way_polygon(el)
            if poly is not None:
                named[n] = (poly, f"way/{el['id']}")
boundary = {k: unary_union([named[n][0] for n in p["parcels"]]) for k, p in PROJECTS.items()}
study = {(k, b): boundary[k].buffer(b, 64) for k in PROJECTS for b in BUFFERS}

# ---------- 下载覆盖研究范围的 OSM 要素（底图、出入口、建筑） ----------
osm_path = RAW / "osm/study_area/features.json"
if not osm_path.exists():
    everything = unary_union(list(study.values())).buffer(400)
    back = Transformer.from_crs(CRS_M, "EPSG:4326", always_xy=True).transform
    x0, y0, x1, y1 = everything.bounds
    (w, s), (e, n) = back(x0, y0), back(x1, y1)
    bbox = f"({s:.6f},{w:.6f},{n:.6f},{e:.6f})"
    query = f"""[out:json][timeout:300];
(
  way["highway"]{bbox};
  way["building"]{bbox};
  relation["building"]{bbox};
  way["landuse"="construction"]{bbox};
  node["railway"="subway_entrance"]{bbox};
  node["railway"="station"]["station"="subway"]{bbox};
);
out body geom;"""
    data = last = None
    for attempt in range(3):
        for url in OVERPASS:
            try:
                r = requests.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=400)
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    data = r.json()
                    break
                last = f"{url} -> HTTP {r.status_code}"
            except requests.RequestException as err:
                last = f"{url} -> {err}"
            time.sleep(5)
        if data:
            break
    if not data:
        raise SystemExit(f"Overpass 全部失败：{last}")
    osm_path.parent.mkdir(parents=True, exist_ok=True)
    osm_path.write_text(json.dumps(data, ensure_ascii=False))
    log_path = RAW / "osm/download_log.json"
    log = json.loads(log_path.read_text())
    log["osm/study_area/features.json"] = {
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "endpoint": url,
        "osm_base_timestamp": data.get("osm3s", {}).get("timestamp_osm_base"),
        "n_elements": len(data["elements"]), "query": query}
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(f"下载 osm/study_area/features.json：{len(data['elements'])} 个要素")
osm = json.loads(osm_path.read_text())["elements"]

buildings, construction, entrances, roads = [], [], [], []
for el in osm:
    t = el.get("tags", {})
    if el["type"] == "node" and t.get("railway") == "subway_entrance":
        entrances.append({"ref": t.get("ref") or t.get("name") or "", "geometry": Point(lonlat_to_m(el["lon"], el["lat"]))})
    elif el["type"] == "way" and "highway" in t and len(el.get("geometry", [])) >= 2:
        roads.append({"highway": t["highway"],
                      "geometry": to_m(shapely.LineString([(p["lon"], p["lat"]) for p in el["geometry"]]))})
    elif el["type"] == "way" and t.get("landuse") == "construction":
        poly = way_polygon(el)
        if poly is not None:
            construction.append(poly)
    elif el["type"] == "way" and "building" in t:
        poly = way_polygon(el)
        if poly is None:
            continue
        try:
            layer = float(t.get("layer", 0))
        except ValueError:
            layer = 0
        underground = t.get("location") == "underground" or layer < 0
        try:
            lv = float(str(t.get("building:levels", "")).split(";")[0]) or None
        except ValueError:
            lv = None
        try:
            h = float(str(t.get("height", "")).replace("m", "").strip() or 0)
        except ValueError:
            h = 0.0
        buildings.append({"kind": t["building"], "underground": underground, "levels": lv, "height": h,
                          "name": t.get("name", ""), "geometry": poly})
bld = gpd.GeoDataFrame(buildings, crs=CRS_M)
done = bld[~bld.underground & ~bld.kind.isin(["construction", "roof"])]          # 已建成的地面建筑
under_constr = bld[bld.kind == "construction"]

# ---------- 指标 ----------
poi, func, classes = load_poi()
tree = STRtree(points(func["x"].to_numpy(), func["y"].to_numpy()))
cls_arr = func["cls"].to_numpy()
city = pd.read_csv(OUT / "citywide_node_place_poi.csv")
city["log_poi"] = np.log(city.poi_functional.clip(lower=1))
RANGE = {c: (city[c].min(), city[c].max()) for c in ("pop_density", "built_share", "log_poi", "poi_entropy")}


def norm(col, v):
    lo, hi = RANGE[col]
    return (v - lo) / (hi - lo)


def place_measures(area):
    ha = area.area / 1e4
    with rasterio.open(next((RAW / "worldpop").glob("shenzhen_*.tif"))) as src:
        pop, _, _ = circle_weighted_sum(src, area)
    with rasterio.open(next((RAW / "ghsl").glob("shenzhen_GHS_BUILT_S_E2020_*.tif"))) as src:
        built, a_r, _ = circle_weighted_sum(src, area)
    idx = tree.query(area, predicate="intersects")
    counts = pd.Series(cls_arr[idx]).value_counts()
    n = int(counts.sum())
    p = counts / n
    ent = float(-(p * np.log(p)).sum() / math.log(len(classes))) if n >= POI_MIN_FOR_ENTROPY else RANGE["poi_entropy"][0]
    inside = done[done.intersects(area)].copy()
    inside["geometry"] = inside.geometry.intersection(area)
    foot = unary_union(list(inside.geometry)) if len(inside) else Polygon()
    covered, gfa = Polygon(), 0.0
    for _, b in inside[inside.levels.notna()].sort_values("levels", ascending=False).iterrows():
        gfa += b.geometry.difference(covered).area * b.levels
        covered = covered.union(b.geometry)
    tall = inside[(inside.height >= TALL_M) | (inside.levels.fillna(0) >= TALL_LEVELS)]
    uc = under_constr[under_constr.intersects(area)]
    uc_tall = uc[(uc.height >= TALL_M) | (uc.levels.fillna(0) >= TALL_LEVELS)]
    constr = unary_union([c.intersection(area) for c in construction]) if construction else Polygon()
    m = {
        "area_ha": round(ha, 1),
        "population_2020": round(pop),
        "pop_density": round(pop / ha, 1),
        "built_share": round(built / a_r, 3),
        "poi_functional": n,
        "poi_density": round(n / ha, 2),
        "poi_entropy": round(ent, 3),
        "office_poi_density": round(int(counts.reindex(list(POI_OFFICE)).fillna(0).sum()) / ha, 2),
        "building_coverage_osm": round(foot.area / area.area, 3),
        "levels_tag_share": round(covered.area / foot.area, 2) if foot.area else None,
        "far_gross_tagged": round(gfa / area.area, 2),
        "tall_buildings_completed": len(tall),
        "tall_buildings_under_construction": len(uc_tall),
        "construction_land_share": round(constr.area / area.area, 3),
        "metro_entrances": int(sum(area.contains(e["geometry"]) for e in entrances)),
    }
    comp = [norm("pop_density", pop / ha), norm("built_share", built / a_r),
            norm("log_poi", math.log(max(n / ha * CIRCLE_HA, 1))), norm("poi_entropy", ent)]
    m["place_index"] = round(float(np.mean(comp)), 3)
    m["place_pct"] = round(float((city.place_index_poi < np.mean(comp)).mean() * 100), 1)
    return m


cols = {}
for (k, b), area in study.items():
    st = city[city.station == PROJECTS[k]["station"]].iloc[0]
    m = place_measures(area)
    imb = st.node_pct - m["place_pct"]
    m.update(node_index=st.node_index, node_pct=st.node_pct, imbalance=round(imb, 1),
             imbalance_rank=int((city.drop(st.name).imbalance_poi > imb).sum()) + 1)
    cols[f"{k}_{b}m"] = m
for k, p in PROJECTS.items():        # 对照：车站 500 m 圆和 800 m 圆（位置取车站节点，与 02 一致）
    st = city[city.station == p["station"]].iloc[0]
    for radius, suffix in ((CATCHMENT_M, ""), (800, "_800m")):
        m = place_measures(Point(station_xy(p["station"])).buffer(radius, 128))
        m.update(node_index=st.node_index, node_pct=st.node_pct, imbalance=round(st.node_pct - m["place_pct"], 1))
        cols[f"{p['station']}_station_circle{suffix}"] = m
for k in PROJECTS:                   # 项目边界本身
    cols[f"{k}_project_only"] = {"area_ha": round(boundary[k].area / 1e4, 1)}

META = {
    "area_ha": ("ha", "研究范围面积"),
    "population_2020": ("persons", "WorldPop 2020，像元按被范围覆盖的面积比例加权"),
    "pop_density": ("persons/ha", "人口 / 面积"),
    "built_share": ("ratio", "GHSL 2020 建成（建筑基底）面积 / 面积"),
    "poi_functional": ("count", "范围内功能性 POI 数（figshare 深圳 POI，约 2022–2023 年；14 个大类）"),
    "poi_density": ("POIs/ha", "功能性 POI 数 / 面积"),
    "poi_entropy": ("index 0-1", "功能性 POI 在 14 个大类上的分布熵 / ln 14"),
    "office_poi_density": ("POIs/ha", "公司企业 + 金融保险 POI 数 / 面积"),
    "building_coverage_osm": ("ratio", "OSM 已建成地面建筑基底并集 / 面积（不含地下、在建、顶棚）"),
    "levels_tag_share": ("ratio", "带层数标签的建筑基底面积占比"),
    "far_gross_tagged": ("ratio", "Σ 基底 × 层数 / 面积，只算带层数标签的建筑（下限；毛容积率，分母是整个研究范围）"),
    "tall_buildings_completed": ("count", f"已建成、标注高度 ≥ {TALL_M} m 或层数 ≥ {TALL_LEVELS} 的建筑数（下限）"),
    "tall_buildings_under_construction": ("count", "OSM 标为在建、同样高度口径的建筑数"),
    "construction_land_share": ("ratio", "OSM landuse=construction 面积 / 面积"),
    "metro_entrances": ("count", "范围内 OSM 地铁出入口节点数"),
    "place_index": ("index", "四个分量按全市车站的最小–最大值归一化后取平均（POI 个数换算到 78.5 公顷）"),
    "place_pct": ("percentile", "全市 351 个车站里 Place 指数低于它的比例"),
    "node_index": ("index", "对应车站的 Node 指数（07）"),
    "node_pct": ("percentile", "对应车站的 Node 百分位（07）"),
    "imbalance": ("points", "Node 百分位 − Place 百分位"),
    "imbalance_rank": ("rank", "把这个失衡度放进其余 350 个车站（500 m 圆）的失衡度里，排第几（1 = 最大）"),
}
order = [f"{k}_{b}m" for k in PROJECTS for b in BUFFERS] + [f"{p['station']}_station_circle{sfx}" for p in PROJECTS.values() for sfx in ("", "_800m")] \
    + [f"{k}_project_only" for k in PROJECTS]
df = pd.DataFrame([{"indicator": i, "unit": u, **{c: cols[c].get(i) for c in order}, "method": how}
                   for i, (u, how) in META.items()])
df.to_csv(OUT / "study_area_indicators.csv", index=False)

# ---------- 图层 ----------
PROCESSED.mkdir(parents=True, exist_ok=True)
gpkg = PROCESSED / "study_area.gpkg"
gpkg.unlink(missing_ok=True)
gpd.GeoDataFrame([{"project": k, "geometry": g} for k, g in boundary.items()], crs=CRS_M).to_file(gpkg, layer="project_boundary")
gpd.GeoDataFrame([{"project": k, "buffer_m": b, "geometry": g} for (k, b), g in study.items()], crs=CRS_M).to_file(gpkg, layer="study_area")
gpd.GeoDataFrame([{"name": n, "osm": ref, "geometry": g} for n, (g, ref) in named.items()], crs=CRS_M).to_file(gpkg, layer="parcels")
gpd.GeoDataFrame([{"station": p["station"], "geometry": Point(station_xy(p["station"]))} for p in PROJECTS.values()], crs=CRS_M).to_file(gpkg, layer="stations")
gpd.GeoDataFrame(entrances, crs=CRS_M).to_file(gpkg, layer="entrances")
gpd.GeoDataFrame(roads, crs=CRS_M).to_file(gpkg, layer="roads")
done[["kind", "levels", "height", "name", "geometry"]].to_file(gpkg, layer="buildings")
under_constr[["levels", "height", "geometry"]].to_file(gpkg, layer="buildings_under_construction")
gpd.GeoDataFrame([{"geometry": c} for c in construction], crs=CRS_M).to_file(gpkg, layer="construction_land")

pd.set_option("display.width", 250, "display.max_columns", 20)
print(df.drop(columns=["method"]).to_string(index=False))
