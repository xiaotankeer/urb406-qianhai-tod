"""报告正文里引用的几条“从 OSM 数出来的事实”，集中算一遍并存表，保证每个数都有出处

输出：outputs/osm_facts.csv（每行一条：事实、数值、怎么得到的）
用法：uv run python scripts/11_osm_facts.py
"""
import json
import math

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point, Polygon

from common import lonlat_to_m
from config import CATCHMENT_M, OUT, RAW

rows = []


def add(fact, value, how):
    rows.append({"fact": fact, "value": value, "how": how})


def load(key, name):
    return json.loads((RAW / "osm" / key / name).read_text())["elements"]


def station_xy(key):
    els = load(key, "station.json")
    return lonlat_to_m(sum(e["lon"] for e in els) / len(els), sum(e["lat"] for e in els) / len(els))


def poly_m(el):
    g = Polygon([(p["lon"], p["lat"]) for p in el["geometry"]])
    return shapely.transform(g, lambda a: np.column_stack(lonlat_to_m(a[:, 0], a[:, 1]))).buffer(0)


Q, L = station_xy("Qianhaiwan"), station_xy("Liyumen")
add("前海湾站与鲤鱼门站的直线距离（m）", round(math.dist(Q, L)), "两站 OSM 车站节点位置之间的距离")
cq, cl = Point(Q).buffer(CATCHMENT_M, 128), Point(L).buffer(CATCHMENT_M, 128)
add("两站 500 m 圆的重叠面积占一个圆的比例", round(cq.intersection(cl).area / cq.area, 3), "两个圆求交")

# 前海湾的公交线路
bus = [e["tags"] for e in load("Qianhaiwan", "routes.json") if e["tags"].get("route") == "bus"]
refs = {t.get("ref") or frozenset(x for x in (t.get("from"), t.get("to")) if x) for t in bus}
cross = {t.get("ref") or "南沙线" for t in bus if any(k in (t.get("name") or "") for k in ("跨市", "中山", "南沙"))}
add("前海湾站 500 m 内公交站经过的公交线路数", len(refs), "OSM 公交线路关系，按编号或起讫点去重")
add("其中名称里带“跨市”“中山”“南沙”的线路数", len(cross), "、".join(sorted(cross)))

# 在建塔楼
feats = load("Qianhaiwan", "features.json")
hub = next(poly_m(e) for e in feats if e["type"] == "way" and e.get("tags", {}).get("name") == "前海国际枢纽中心")
towers = [e for e in feats if e["type"] == "way" and e.get("tags", {}).get("building") == "construction"
          and (e["tags"].get("height") or e["tags"].get("building:levels"))]
on_hub = [e for e in towers if hub.contains(poly_m(e).centroid)]
add("前海湾站 1500 m 内标为在建且带高度或层数标签的建筑数", len(towers), "OSM building=construction")
add("其中位于前海枢纽地块上的栋数及标注高度（m）", f"{len(on_hub)} 栋：" + "、".join(sorted((e['tags'].get('height', '?') for e in on_hub), reverse=True)),
    "建筑形心落在名为“前海国际枢纽中心”的地块内")

# 已建成的高层
done = []
for e in feats:
    t = e.get("tags", {})
    if e["type"] != "way" or "building" not in t or t["building"] in ("construction", "roof"):
        continue
    if t.get("location") == "underground" or str(t.get("layer", "0")).startswith("-"):
        continue
    g = e.get("geometry", [])
    if len(g) < 4 or g[0] != g[-1] or not poly_m(e).intersects(cq):
        continue
    try:
        h = float(str(t.get("height", "0")).replace("m", "") or 0)
        lv = float(t.get("building:levels", 0) or 0)
    except ValueError:
        continue
    if h >= 100 or lv >= 30:
        done.append((t.get("name") or "未命名", h, lv))
add("前海湾站 500 m 内已建成、标注高度 ≥ 100 m 或层数 ≥ 30 的建筑", len(done),
    "；".join(f"{n} {h:.0f} m / {lv:.0f} 层" for n, h, lv in sorted(done, key=lambda x: -x[1])))

# 车辆段库房对鲤鱼门建筑面积的贡献
lf = load("Liyumen", "features.json")
depot = next(e for e in lf if e["type"] == "way" and e.get("tags", {}).get("name") == "深圳地铁前海车辆段")
a = poly_m(depot).intersection(cl).area
ind = pd.read_csv(OUT / "indicators.csv", dtype=str).set_index("indicator")
gfa = float(ind.loc["gfa_tagged", "Liyumen"])
add("车辆段库房（OSM 标 2 层）在鲤鱼门 500 m 圆内的基底面积（m²）", round(a), f"way/{depot['id']}，building:levels={depot['tags'].get('building:levels')}")
add("它按 2 层计占鲤鱼门圆内带标签建筑面积的比例（上限，未扣除被更高建筑盖住的部分）", round(a * 2 / gfa, 2), "基底面积 × 2 / gfa_tagged")
add("它占鲤鱼门 500 m 圆面积的比例", round(a / cl.area, 3), "基底面积 / 圆面积")

# 11 号线的大站快车
net = json.loads((RAW / "osm/network/routes_and_stops.json").read_text())["elements"]
nodes = {e["id"]: e for e in net if e["type"] == "node"}
for rel in net:
    t = rel.get("tags", {})
    if rel["type"] != "relation" or t.get("network") != "深圳地铁" or t.get("ref") != "11":
        continue
    seq = [nodes[m["ref"]]["tags"]["name"] for m in rel["members"] if m["type"] == "node" and m.get("role", "").startswith("stop")]
    if "前海湾" in seq and "机场" in seq and abs(seq.index("前海湾") - seq.index("机场")) == 1:
        add("OSM 里 11 号线“机场”与“前海湾”相邻的线路关系", f"relation/{rel['id']}，停 {len(seq)} 站",
            f"service={t.get('service')}，interval={t.get('interval')}；" + " → ".join(seq))

# 没有 POI 标签也没人口的情况：WorldPop 无数据像元占比不在这里算
df = pd.DataFrame(rows)
df.to_csv(OUT / "osm_facts.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 110)
print(df.to_string(index=False))
