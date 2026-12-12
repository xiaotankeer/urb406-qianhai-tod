"""计算每个车站 500 m 影响范围内的 Node / Place 指标（只用已下载的 OSM 和 WorldPop）

输入：data/raw/osm/<车站>/{station,features,routes}.json、data/raw/worldpop/*.tif
输出：
    outputs/indicators.csv              每行一个指标，每列一个车站，带单位、数据来源、算法说明
    data/processed/station_layers.gpkg  各站的站点、影响范围、建筑、步行网络、步行可达范围（给 03 画图和 QGIS 检查用）

没有数据的指标（客流、班次、就业、房价等）这里不算，也不估，清单见 docs/DATA_SOURCES.md。

用法：uv run python scripts/02_indicators.py
"""
import json
import math
from collections import defaultdict

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
import shapely
from shapely.ops import polygonize, substring, unary_union

from common import circle_weighted_sum, line_groups
from config import CATCHMENT_M, CRS_M, OUT, PROCESSED, RAW, STATIONS, WORLDPOP_TIF

TO_M = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True).transform
TALL_M, TALL_LEVELS = 100, 30   # “高层”的口径：标注高度 ≥ 100 m 或层数 ≥ 30（只能数到带标签的，是下限）
JUNCTION_MERGE_M = 30   # 相距 30 m 以内的交叉节点并成一个路口（双向分幅的道路会把一个路口画成好几个节点）
SHED_BUFFER_M = 50   # 步行可达范围：把 500 m 路网距离内走得到的路段向两侧各扩 50 m
ACCESS_M = 150       # 地铁站厅在地下，OSM 里没有可靠的站内通道；把站点 150 m 内的路网节点都当作出发点，
                     # 出发时已走的距离 = 该节点到站点的直线距离

# 不能步行的道路类型（高速、快速路和它们的匝道；其他等级道路的匝道仍算可步行）和还不存在的道路
NOT_WALKABLE = {"motorway", "motorway_link", "trunk", "trunk_link", "construction", "proposed", "planned", "busway", "raceway"}
# 算"街道交叉口"用的机动车道路类型（不含小区内部路、人行道、匝道）
STREET = {"primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "pedestrian"}
# 不算作兴趣点的 amenity（街道家具、停车设施）
NOT_POI = {"bench", "waste_basket", "parking", "parking_space", "parking_entrance", "bicycle_parking",
           "motorcycle_parking", "toilets", "vending_machine", "telephone", "drinking_water", "shelter",
           "recycling", "waste_disposal", "charging_station", "bicycle_rental", "taxi", "fountain",
           "post_box", "atm", "clock", "loading_dock", "bicycle_repair_station", "smoking_area"}
# OSM landuse 值归并成的用地大类
LANDUSE_CLASS = {
    "residential": "residential",
    "commercial": "commercial", "retail": "commercial",
    "industrial": "industrial",
    "institutional": "public", "governmental": "public", "education": "public", "hospital": "public",
    "religious": "public", "military": "public",
    "grass": "green", "forest": "green", "flowerbed": "green", "meadow": "green", "recreation_ground": "green",
    "village_green": "green", "greenfield": "green", "farmland": "green", "orchard": "green",
    "railway": "transport",
    "construction": "construction", "brownfield": "construction",
}
N_CLASSES = len(set(LANDUSE_CLASS.values()))


def to_m(geom):
    return shapely.transform(geom, lambda a: np.column_stack(TO_M(a[:, 0], a[:, 1])))


def way_coords(el):
    return [(p["lon"], p["lat"]) for p in el.get("geometry", [])]


def element_polygon(el):
    """把闭合的 way 或 multipolygon 关系转成面（经纬度）；转不了返回 None"""
    if el["type"] == "way":
        c = way_coords(el)
        if len(c) >= 4 and c[0] == c[-1]:
            return Polygon(c)
        return None
    if el["type"] == "relation":
        outers, inners = [], []
        for m in el.get("members", []):
            if m.get("type") == "way" and m.get("geometry"):
                line = LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                (inners if m.get("role") == "inner" else outers).append(line)
        if not outers:
            return None
        poly = unary_union(list(polygonize(unary_union(outers))))
        if inners:
            holes = unary_union(list(polygonize(unary_union(inners))))
            poly = poly.difference(holes)
        return poly if not poly.is_empty else None
    return None


def is_not_surface_building(tags):
    """地下结构（地铁站厅等）、在建、仅有顶棚的要素不算建筑：它们不是地面以上已建成的建筑体量"""
    try:
        layer = float(tags.get("layer", 0))
    except ValueError:
        layer = 0
    return tags.get("location") == "underground" or layer < 0 or tags.get("building") in ("construction", "roof")


def levels(tags):
    """building:levels 标签转成层数；没有或不是数字返回 None（不用高度换算，也不猜）"""
    try:
        v = float(str(tags.get("building:levels", "")).split(";")[0])
        return v if v > 0 else None
    except ValueError:
        return None


rows = []          # (指标, 单位, 来源, 算法说明, {车站: 值})
values = defaultdict(dict)
layers = defaultdict(list)


def put(station, indicator, value):
    values[indicator][station] = value


for key, cn in STATIONS.items():
    folder = RAW / "osm" / key.replace(" ", "_")
    st = json.loads((folder / "station.json").read_text())["elements"]
    feats = json.loads((folder / "features.json").read_text())["elements"]
    routes = json.loads((folder / "routes.json").read_text())["elements"]

    lon = sum(x["lon"] for x in st) / len(st)
    lat = sum(x["lat"] for x in st) / len(st)
    pt = to_m(Point(lon, lat))
    circle = pt.buffer(CATCHMENT_M, 128)
    area_m2 = circle.area
    area_ha, area_km2 = area_m2 / 1e4, area_m2 / 1e6
    layers["station"].append({"station": key, "name_cn": cn, "geometry": pt})
    layers["catchment"].append({"station": key, "geometry": circle})

    # ---------- Node ----------
    metro_refs = [x["tags"].get("ref", "") for x in routes if x["tags"].get("route") in ("subway", "light_rail")]
    metro = sorted(set(line_groups(metro_refs).values()), key=lambda s: (len(s.split("&")[0]), s))
    put(key, "metro_lines", len(metro))
    put(key, "metro_line_refs", " / ".join(metro))
    # 公交线路按编号去重；没有编号的用起讫点（from / to 标签，不分方向），再没有就用名字
    bus_routes = {t.get("ref") or frozenset(x for x in (t.get("from"), t.get("to")) if x) or t.get("name")
                  for t in (r["tags"] for r in routes) if t.get("route") == "bus"}
    put(key, "bus_routes", len(bus_routes))
    bus_stops = [to_m(Point(x["lon"], x["lat"])) for x in feats
                 if x["type"] == "node" and x.get("tags", {}).get("highway") == "bus_stop"]
    put(key, "bus_stops", sum(circle.contains(p) for p in bus_stops))

    # ---------- Place：人口 ----------
    if WORLDPOP_TIF.exists():
        with rasterio.open(WORLDPOP_TIF) as src:
            pop, _, _ = circle_weighted_sum(src, circle)   # 按像元被圆覆盖的面积比例加权
        put(key, "population", round(pop))
        put(key, "population_density", round(pop / area_ha, 1))
    else:
        print("  没有人口栅格（先跑 01），人口指标留空")

    # ---------- Place：建筑 ----------
    n_excl = n_tall = 0
    tallest = 0.0
    blds = []   # (层数或 None, 裁到圆内的基底面)
    for el in feats:
        t = el.get("tags", {})
        if "building" not in t:
            continue
        if is_not_surface_building(t):
            n_excl += 1
            continue
        g = element_polygon(el)
        if g is None:
            continue
        g = to_m(g).buffer(0).intersection(circle)
        if g.is_empty:
            continue
        blds.append((levels(t), g))
        try:
            h = float(str(t.get("height", "")).replace("m", "").strip() or 0)
        except ValueError:
            h = 0.0
        if h >= TALL_M or (blds[-1][0] or 0) >= TALL_LEVELS:
            n_tall += 1
        tallest = max(tallest, h)
        layers["buildings"].append({"station": key, "levels": blds[-1][0], "geometry": g})
    # 上盖平台和平台上的塔楼在 OSM 里是叠在一起的面。面积都按并集算；
    # 建筑面积在重叠处只算层数最多的那个面：按层数从高到低处理，每个面只贡献还没被更高的面盖住的部分。
    all_union = unary_union([g for _, g in blds]) if blds else Polygon()
    covered = Polygon()
    gfa = 0.0
    for lv, g in sorted((b for b in blds if b[0]), key=lambda b: -b[0]):
        gfa += g.difference(covered).area * lv
        covered = covered.union(g)
    put(key, "buildings", len(blds))
    put(key, "buildings_excluded", n_excl)
    put(key, "tall_buildings", n_tall)
    put(key, "tallest_tagged_m", round(tallest) if tallest else None)
    put(key, "building_coverage", round(all_union.area / area_m2, 3))
    put(key, "levels_tag_share", round(covered.area / all_union.area, 2) if all_union.area else None)
    put(key, "gfa_tagged", round(gfa))
    put(key, "gfa_density_tagged", round(gfa / area_ha))
    put(key, "far_gross_tagged", round(gfa / area_m2, 2))

    # ---------- Place：兴趣点 ----------
    n_poi = 0
    for el in feats:
        t = el.get("tags", {})
        if not (("amenity" in t and t["amenity"] not in NOT_POI) or "shop" in t or "office" in t or "tourism" in t):
            continue
        if el["type"] == "node":
            p = Point(el["lon"], el["lat"])
        else:
            bb = el.get("bounds")
            if not bb:
                continue
            p = Point((bb["minlon"] + bb["maxlon"]) / 2, (bb["minlat"] + bb["maxlat"]) / 2)
        n_poi += circle.contains(to_m(p))
    put(key, "poi", n_poi)
    put(key, "poi_density", round(n_poi / area_ha, 2))

    # ---------- Place：用地混合 ----------
    by_class = defaultdict(list)
    for el in feats:
        lu = el.get("tags", {}).get("landuse")
        if lu not in LANDUSE_CLASS:
            continue
        g = element_polygon(el)
        if g is not None:
            g = to_m(g).buffer(0).intersection(circle)
            if not g.is_empty:
                by_class[LANDUSE_CLASS[lu]].append(g)
    cls_area = {c: unary_union(g).area for c, g in by_class.items()}
    mapped = unary_union([g for gs in by_class.values() for g in gs]).area if by_class else 0.0
    tot = sum(cls_area.values())
    ent = -sum(a / tot * math.log(a / tot) for a in cls_area.values() if a > 0) / math.log(N_CLASSES) if tot else None
    if by_class.get("construction"):
        layers["construction"].append({"station": key, "geometry": unary_union(by_class["construction"])})
    put(key, "landuse_mapped_share", round(mapped / area_m2, 2))
    put(key, "landuse_entropy", round(ent, 2) if ent is not None else None)

    # ---------- Place：步行网络 ----------
    G = nx.Graph()
    street_deg = defaultdict(set)
    walk_len = 0.0
    walk_lines = []
    for el in feats:
        t = el.get("tags", {})
        hw = t.get("highway")
        if el["type"] != "way" or not hw:
            continue
        c = way_coords(el)
        if len(c) < 2:
            continue
        cm = [TO_M(x, y) for x, y in c]
        if hw in STREET and t.get("area") != "yes":
            for i in range(len(cm)):
                for j in (i - 1, i + 1):
                    if 0 <= j < len(cm):
                        street_deg[cm[i]].add(cm[j])
        if hw in NOT_WALKABLE or t.get("foot") == "no" or t.get("access") in ("no", "private"):
            continue
        line = LineString(cm)
        inside = line.intersection(circle)
        walk_len += inside.length
        if not inside.is_empty:
            walk_lines.append(inside)
        for a, b2 in zip(cm[:-1], cm[1:]):
            G.add_edge(a, b2, weight=math.dist(a, b2))
    put(key, "walk_network_density", round(walk_len / 1000 / area_km2, 1))
    junctions = [Point(xy) for xy, nb in street_deg.items() if len(nb) >= 3 and circle.contains(Point(xy))]
    merged = unary_union([p.buffer(JUNCTION_MERGE_M / 2) for p in junctions]) if junctions else Polygon()
    n_int = len(getattr(merged, "geoms", [merged])) if junctions else 0
    put(key, "intersection_density", round(n_int / area_km2, 1))

    # 步行可达范围：从站点出发沿路网走 500 m 能到的路段（出发点的取法见 ACCESS_M）
    origin = "station"
    near = [(n, math.dist(n, (pt.x, pt.y))) for n in G.nodes]
    starts = [(n, d) for n, d in near if d <= ACCESS_M] or [min(near, key=lambda x: x[1])]
    for n, d in starts:
        G.add_edge(origin, n, weight=d)
    put(key, "shed_start_nodes", len(starts))
    dist = nx.single_source_dijkstra_path_length(G, origin, cutoff=CATCHMENT_M, weight="weight")
    G.remove_node(origin)
    # 每条路段从两端各能走进去多远就算多远；两头加起来够整段就算整段
    reached = []
    for a, b2, w in G.edges(data="weight"):
        ra = max(0.0, CATCHMENT_M - dist[a]) if a in dist else 0.0
        rb = max(0.0, CATCHMENT_M - dist[b2]) if b2 in dist else 0.0
        seg = LineString([a, b2])
        if ra + rb >= w:
            reached.append(seg)
        else:
            if ra > 0:
                reached.append(substring(seg, 0, ra))
            if rb > 0:
                reached.append(substring(seg, w - rb, w))
    shed = unary_union(reached).buffer(SHED_BUFFER_M).intersection(circle) if reached else Polygon()
    put(key, "pedestrian_shed_ratio", round(shed.area / area_m2, 2))
    layers["walk_network"].append({"station": key, "geometry": unary_union(walk_lines)})
    layers["pedestrian_shed"].append({"station": key, "geometry": shed})

    print(f"{key:15s} 站点 ({lat:.5f}, {lon:.5f})，OSM 站点节点 {len(st)} 个，线路 {' / '.join(metro)}")

OSM_SRC = "OpenStreetMap (Overpass)"
META = [
    # 指标, 维度, 单位, 来源, 算法
    ("metro_lines", "Node", "lines", OSM_SRC, "在站点 400 m 内有停靠点的地铁线路关系，按线路编号去重；贯通运营的编号（如 2;8）算一条线"),
    ("metro_line_refs", "Node", "-", OSM_SRC, "上一行对应的线路编号"),
    ("bus_stops", "Node", "count", OSM_SRC, "影响范围内 highway=bus_stop 节点数"),
    ("bus_routes", "Node", "routes", OSM_SRC, "经过影响范围内公交站的公交线路关系，按编号去重（没有编号的按起讫点去重）"),
    ("population", "Place", "persons", "WorldPop 2020", "Σ 像元人口 × 像元被影响范围覆盖的面积比例"),
    ("population_density", "Place", "persons/ha", "WorldPop 2020", "人口 / 影响范围面积"),
    ("buildings", "Place", "count", OSM_SRC, "与影响范围相交的地面建筑面数（不含地下结构、在建、顶棚）"),
    ("buildings_excluded", "Place", "count", OSM_SRC, "下载范围内被排除的地下结构、在建、顶棚要素数"),
    ("tall_buildings", "Place", "count", OSM_SRC, f"已建成的地面建筑里，标注高度 ≥ {TALL_M} m 或层数 ≥ {TALL_LEVELS} 的栋数（只数得到带标签的，是下限）"),
    ("tallest_tagged_m", "Place", "m", OSM_SRC, "已建成的地面建筑里标注的最大高度（没有高度标签的建筑不参与）"),
    ("building_coverage", "Place", "ratio", OSM_SRC, "建筑基底面的并集（裁到影响范围内）面积 / 影响范围面积"),
    ("levels_tag_share", "Place", "ratio", OSM_SRC, "有 building:levels 标签的建筑基底面并集面积 / 全部建筑基底面并集面积"),
    ("gfa_tagged", "Place", "m2", OSM_SRC, "Σ 基底面积 × 层数，只算有层数标签的建筑；面重叠处只算层数最多的那个（下限，不补缺）"),
    ("gfa_density_tagged", "Place", "m2/ha", OSM_SRC, "上一行 / 影响范围面积"),
    ("far_gross_tagged", "Place", "ratio", OSM_SRC, "上上行 / 影响范围面积（毛容积率下限，分母含道路、绿地、水面）"),
    ("poi", "Place", "count", OSM_SRC, "amenity（去掉街道家具和停车设施）、shop、office、tourism 要素数"),
    ("poi_density", "Place", "POIs/ha", OSM_SRC, "上一行 / 影响范围面积"),
    ("landuse_mapped_share", "Place", "ratio", OSM_SRC, "有 landuse 面覆盖的面积 / 影响范围面积"),
    ("landuse_entropy", "Place", "index 0-1", OSM_SRC, f"−Σ p ln p / ln {N_CLASSES}，p 为 {N_CLASSES} 个用地大类在已标注用地中的面积比例"),
    ("walk_network_density", "Place", "km/km2", OSM_SRC, "可步行道路（去掉高速、快速路、在建、禁行）在影响范围内的长度 / 面积"),
    ("intersection_density", "Place", "per km2", OSM_SRC, f"机动车街道网络上连接 ≥ 3 个方向的节点，相距 {JUNCTION_MERGE_M} m 以内的并成一个路口；路口数 / 面积"),
    ("shed_start_nodes", "Place", "count", OSM_SRC, f"步行可达分析的出发节点数（站点 {ACCESS_M} m 内的路网节点；没有则取最近的一个）"),
    ("pedestrian_shed_ratio", "Place", "ratio", OSM_SRC, f"从站点沿步行路网 500 m 内可达的路段（路段在 500 m 处截断）外扩 {SHED_BUFFER_M} m 的面积 / 影响范围面积"),
]
df = pd.DataFrame([{"indicator": i, "dimension": d, "unit": u, **{k: values[i].get(k) for k in STATIONS},
                    "source": s, "method": m} for i, d, u, s, m in META])
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / "indicators.csv", index=False)

PROCESSED.mkdir(parents=True, exist_ok=True)
gpkg = PROCESSED / "station_layers.gpkg"
gpkg.unlink(missing_ok=True)
for name, recs in layers.items():
    gpd.GeoDataFrame(recs, crs=CRS_M).to_file(gpkg, layer=name, driver="GPKG")

pd.set_option("display.width", 250, "display.max_columns", 20)
print(f"\n影响范围：半径 {CATCHMENT_M} m，面积 {math.pi * CATCHMENT_M ** 2 / 1e4:.1f} ha\n")
print(df.drop(columns=["source", "method"]).to_string(index=False))
