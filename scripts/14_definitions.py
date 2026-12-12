"""组内两处口径没有对齐，这里两种都算，并排放在一起

一、研究范围（Place 一侧）四种口径：
    station_500   车站为圆心 500 m 圆（Zhiyan 的指标表）
    station_800   车站为圆心 800 m 圆
    project_500   项目边界外扩 500 m（Yao 的 workflow 参考图）
    project_800   项目边界外扩 800 m
  原始值来自 12 的 outputs/study_area_indicators.csv。
  Place 指数和百分位按“同半径的全市车站圆”来标准化：500 m 的两种口径对全市 351 个站的 500 m 圆，
  800 m 的两种口径对全市 351 个站的 800 m 圆（800 m 圆的人口密度、建成面积占比来自 07，POI 个数和熵在这里算）。
  项目范围的面积比车站圆大，POI 个数先换算到同半径圆的面积再取对数。
  （12 里 800 m 项目范围的 place_pct 是对 500 m 圆排的，这里改为对 800 m 圆排，两个数会略有不同，以这里为准。）

二、Node 指标两张表：
    Zhiyan 的 8 项（线路数、站台、频率、间隔、可达机会、日客流、增长、高峰利用率）
    Yao 贴的 y1–y10（出处未注明的那张表）
  这里只算能用 OpenStreetMap 算出来的；没有数据的写 "no data"，不估算。新增下载：
    data/raw/osm/node_extra/cycleways_<站>.json   车站 2 km 内的自行车道
    data/raw/osm/node_extra/motorway_junctions.json  深圳范围内的高速公路出口节点（highway=motorway_junction）

输出：
    outputs/definitions_place.csv   每行 = 案例 × 口径
    outputs/node_two_tables.csv     每行 = 指标，列 = 六个车站
用法：uv run python scripts/14_definitions.py
"""
import json
import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import shapely
from shapely import STRtree, points
from shapely.geometry import LineString, Point

from common import POI_MIN_FOR_ENTROPY, build_metro_graph, line_groups, load_poi, lonlat_to_m
from config import OUT, OVERPASS, RAW, SHENZHEN_BBOX, STATIONS, USER_AGENT

CASE = {"hub": "Qianhaiwan", "depot": "Liyumen"}
BIKE_RADIUS_M = 2000


def overpass(rel_path, query):
    """下载一次并存盘、记日志；已有文件就直接读"""
    path = RAW / rel_path
    if path.exists():
        return json.loads(path.read_text())["elements"]
    data = last = None
    for _ in range(3):
        for url in OVERPASS:
            try:
                r = requests.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=300)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    log_path = RAW / "osm/download_log.json"
    log = json.loads(log_path.read_text())
    log[rel_path] = {"downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "endpoint": url,
                     "osm_base_timestamp": data.get("osm3s", {}).get("timestamp_osm_base"),
                     "n_elements": len(data["elements"]), "query": query}
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    print(f"下载 {rel_path}：{len(data['elements'])} 个要素")
    time.sleep(2)
    return data["elements"]


# ================= 一、研究范围四种口径 =================
sai = pd.read_csv(OUT / "study_area_indicators.csv").set_index("indicator")
city = pd.read_csv(OUT / "citywide_node_place_poi.csv")
poi, func, classes = load_poi()
tree = STRtree(points(func["x"].to_numpy(), func["y"].to_numpy()))
cls_arr = func["cls"].to_numpy()

ent800 = []
for r in city.itertuples():      # 全市每个站 800 m 圆内的 POI 熵（个数 09 已有，这里重数一遍并核对）
    idx = tree.query(points(r.x, r.y), predicate="dwithin", distance=800)
    counts = pd.Series(cls_arr[idx]).value_counts()
    n = int(counts.sum())
    assert n == r.poi_functional_800
    p = counts / n if n else counts
    ent800.append(float(-(p * np.log(p)).sum() / math.log(len(classes))) if n >= POI_MIN_FOR_ENTROPY else np.nan)
city["poi_entropy_800"] = pd.Series(ent800).fillna(np.nanmin(ent800))

# 两套全市分布：500 m 圆、800 m 圆。每套四个分量：人口密度、建成面积占比、ln(POI 个数)、POI 熵
DIST = {
    500: pd.DataFrame({"pop": city.pop_density, "built": city.built_share,
                       "lpoi": np.log(city.poi_functional.clip(lower=1)), "ent": city.poi_entropy}),
    800: pd.DataFrame({"pop": city.pop_density_800, "built": city.built_share_800,
                       "lpoi": np.log(city.poi_functional_800.clip(lower=1)), "ent": city.poi_entropy_800}),
}
INDEX = {r: ((d - d.min()) / (d.max() - d.min())).mean(axis=1) for r, d in DIST.items()}
node_pct_exact = city.node_index.rank(pct=True) * 100


def place_index(radius, pop, built, n_poi, ent, area_ha):
    d = DIST[radius]
    circle_ha = math.pi * radius ** 2 / 1e4
    v = {"pop": pop, "built": built, "lpoi": math.log(max(n_poi / area_ha * circle_ha, 1)), "ent": ent}
    return float(np.mean([(v[c] - d[c].min()) / (d[c].max() - d[c].min()) for c in d]))


rows = []
for proj, station in CASE.items():
    st = city[city.station == station].iloc[0]
    for label, col, radius in (("station_500", f"{station}_station_circle", 500),
                               ("station_800", f"{station}_station_circle_800m", 800),
                               ("project_500", f"{proj}_500m", 500),
                               ("project_800", f"{proj}_800m", 800)):
        c = sai[col].astype(float)
        idx = place_index(radius, c.pop_density, c.built_share, c.poi_functional, c.poi_entropy, c.area_ha)
        others = INDEX[radius].drop(st.name) if label.startswith("station") else INDEX[radius]
        pct = float((others < idx).mean() * 100)
        # 失衡度排名：把这个口径的 Place 百分位放进全市同半径的失衡度序列里，看排第几
        place_pct_all = INDEX[radius].rank(pct=True) * 100
        imb_all = (node_pct_exact - place_pct_all).drop(st.name)
        imb = st.node_pct - pct
        rows.append({
            "case": station, "definition": label, "area_ha": c.area_ha,
            "pop_density": c.pop_density, "built_share": c.built_share, "poi_count": int(c.poi_functional),
            "poi_density": c.poi_density, "poi_entropy": c.poi_entropy, "office_poi_density": c.office_poi_density,
            "far_gross_tagged": c.far_gross_tagged, "tall_buildings_completed": int(c.tall_buildings_completed),
            "construction_land_share": c.construction_land_share, "metro_entrances": int(c.metro_entrances),
            "node_index": st.node_index, "node_pct": st.node_pct,
            "place_index": round(idx, 3), "place_pct": round(pct, 1), "imbalance": round(imb, 1),
            "imbalance_rank_of_351": int((imb_all > imb).sum()) + 1,
            "below_balance_line": bool(idx > st.node_index),
            "standardised_against": f"351 station circles of {radius} m",
        })
place = pd.DataFrame(rows)
place.to_csv(OUT / "definitions_place.csv", index=False)

# ================= 二、Node 两张表 =================
G, xy, lines = build_metro_graph()
net = json.loads((RAW / "osm/network/routes_and_stops.json").read_text())["elements"]
nd = {e["id"]: e for e in net if e["type"] == "node"}
termini = {}                     # 站名 -> 经停线路的终点站集合
for rel in net:
    t = rel.get("tags", {})
    if rel["type"] != "relation" or t.get("network") != "深圳地铁":
        continue
    seq = [nd[m["ref"]]["tags"]["name"] for m in rel["members"]
           if m["type"] == "node" and m.get("role", "").startswith("stop") and m["ref"] in nd]
    for s in set(seq):
        termini.setdefault(s, set()).update({seq[0], seq[-1]} - {s})

s, w, n, e = SHENZHEN_BBOX
junctions = overpass("osm/node_extra/motorway_junctions.json",
                     f'[out:json][timeout:120];node["highway"="motorway_junction"]({s},{w},{n},{e});out body;')
jxy = np.array([lonlat_to_m(j["lon"], j["lat"]) for j in junctions])

CYCLE_TAGS = ("cycleway", "cycleway:left", "cycleway:right", "cycleway:both")
CYCLE_YES = {"lane", "track", "shared_lane", "share_busway", "opposite_lane", "opposite_track", "separate"}
out = {}
for key, cn in STATIONS.items():
    sx, sy = xy[cn]
    els = json.loads((RAW / "osm" / key.replace(" ", "_") / "station.json").read_text())["elements"]
    lat, lon = np.mean([x["lat"] for x in els]), np.mean([x["lon"] for x in els])
    q = f"""[out:json][timeout:180];
(
  way["highway"="cycleway"](around:{BIKE_RADIUS_M + 200},{lat:.6f},{lon:.6f});
  way["highway"~"^(path|footway|pedestrian)$"]["bicycle"="designated"](around:{BIKE_RADIUS_M + 200},{lat:.6f},{lon:.6f});
  way["highway"][~"^cycleway(:left|:right|:both)?$"~"."](around:{BIKE_RADIUS_M + 200},{lat:.6f},{lon:.6f});
);
out body geom;"""
    ways = overpass(f"osm/node_extra/cycleways_{key.replace(' ', '_')}.json", q)
    circle = Point(lonlat_to_m(lon, lat)).buffer(BIKE_RADIUS_M, 128)
    sep = lane = 0.0
    for wy in ways:
        t = wy.get("tags", {})
        if len(wy.get("geometry", [])) < 2:
            continue
        g = LineString([lonlat_to_m(p["lon"], p["lat"]) for p in wy["geometry"]]).intersection(circle)
        if t.get("highway") == "cycleway" or t.get("bicycle") == "designated":
            sep += g.length
        elif any(t.get(k) in CYCLE_YES for k in CYCLE_TAGS):
            lane += g.length             # 路上的自行车道：按道路中线长度算一次，不按两侧加倍
    # 公交线路终点（00 下载的 routes.json：车站 500 m 内公交站经过的线路关系）
    routes = json.loads((RAW / "osm" / key.replace(" ", "_") / "routes.json").read_text())["elements"]
    bus_ends, bus_no_tag = set(), 0
    for r in routes:
        t = r.get("tags", {})
        if r["type"] == "relation" and t.get("route") == "bus":
            if t.get("from") and t.get("to"):
                bus_ends.update({t["from"], t["to"]})
            else:
                bus_no_tag += 1
    hops = pd.Series(dict(__import__("networkx").single_source_shortest_path_length(G, cn)))
    c = city[city.station == key].iloc[0]
    d_j = np.hypot(jxy[:, 0] - sx, jxy[:, 1] - sy)
    out[key] = {
        # ---- Zhiyan 的表 ----
        "Z1 rail lines": int(c.lines),
        "Z2 platforms / tracks": "no data",
        "Z3 train frequency (trains/hour)": "no data",
        "Z4 average headway (min)": "no data (news reports only, see CASE_STUDY Step 1)",
        "Z5 jobs reachable within 30 min": "no data",
        "Z5 substitute: stations within 5 stops": int(c.reach_5),
        "Z5 substitute: stations within 10 stops": int(((hops > 0) & (hops <= 10)).sum()),
        "Z6 daily ridership": "no data",
        "Z7 annual ridership growth": "no data",
        "Z8 peak-hour utilisation": "no data",
        # ---- y1–y10 ----
        "y1 end stations reachable by train (metro termini of the lines serving the station)": len(termini[cn]),
        "y1 which": " / ".join(sorted(termini[cn])),
        "y2 trains departing per day": "no data",
        "y3 stations reachable within 20 min": "no data (no timetable)",
        "y4 end stations reachable by bus (distinct from/to names, lower bound)": len(bus_ends),
        "y4 bus route relations without from/to tags": bus_no_tag,
        "y5 buses departing per day": "no data",
        "y6 distance to nearest motorway junction (km, straight line)": round(float(d_j.min()) / 1000, 2),
        "y7 separate cycle paths within 2 km (km)": round(sep / 1000, 1),
        "y7 roads tagged with a cycle lane within 2 km (km)": round(lane / 1000, 1),
        "y8 train passengers per day": "no data",
        "y9 long-distance / regional services": "not applicable (metro only in the OSM network used)",
        "y10 presence of train services": 1,
    }
node = pd.DataFrame(out).rename_axis("indicator")
node.to_csv(OUT / "node_two_tables.csv")

pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_colwidth", 60)
print(place.drop(columns=["standardised_against", "node_index"]).to_string(index=False))
print(f"\n高速出口节点 {len(junctions)} 个")
print(node.to_string())
