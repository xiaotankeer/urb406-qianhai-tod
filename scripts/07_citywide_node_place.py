"""深圳全部地铁站的 Node–Place 指标、归一化和散点图，用来给前海两个站定位

输入：
    data/raw/osm/network/routes_and_stops.json   深圳范围的地铁线路关系和停靠点（06 下载，OpenStreetMap）
    data/raw/worldpop/*.tif                       2020 年人口（01）
    data/raw/ghsl/shenzhen_GHS_BUILT_S_E2020_*.tif、shenzhen_GHS_BUILT_V_E2020_*.tif   2020 年建成面积、体量（04）
输出：
    outputs/citywide_node_place.csv               每个站一行：原始指标、归一化值、Node 指数、Place 指数、象限
（图由 03_figures.py 统一画。）

车站和线网的取法（全部来自 OSM，没有时刻表）：
    - 只用 network=深圳地铁 的线路关系。
    - OSM 里有跳站运行的线路关系（如 11 号线的快车、2;8 号线的大站车），它们会把不相邻的两站连起来。
      处理办法：按线路编号分别建图，从最长的边开始检查，如果去掉这条边两端仍然连通（说明有逐站停的路径），
      就认定它是跳站边并删掉。深圳没有环线，一条线自身是树状的，所以这样删不会误伤。
    - 同名的停靠点合并成一个车站，位置取这些停靠点的平均位置。
    - 同一条线路关系里相邻的两个停靠点之间连一条边，边长 = 两站直线距离。
Node 指标（都只反映线网结构，不含班次和客流）：
    lines        经停的线路数（贯通运营的编号，如 2;8，算一条线）
    directions   直接相邻的车站数
    reach_5      5 站以内（不计换乘时间）能到的车站数
    closeness    到其余所有车站的平均线网距离（km），越小越好
Place 指标：
    pop_density    500 m 圆内 2020 年人口密度（人 / 公顷），WorldPop
    built_share    500 m 圆内 2020 年建成面积占比，GHSL
    volume_density 500 m 圆内 2020 年建成体量（m³ / 公顷），GHSL —— 只用于敏感性对比，不进主指数（对前海不可靠）
    另外用 800 m 半径重算一遍 Place 指数（place_index_800），看结论是否依赖半径。
归一化：每个指标在全部车站上做 (x − 最小) / (最大 − 最小)，closeness 取反；Node 指数、Place 指数 = 各自指标归一化值的平均。
象限：以全部车站 Node 指数、Place 指数的中位数为界分高低（等于中位数算“高”）。
百分位：指数在全部车站里的排名百分位，并列取平均名次。
失衡度：Node 百分位 − Place 百分位；越大表示节点越强于场所。两个指数的数值本身不能直接相减（分布形状不同），所以用百分位。

用法：uv run python scripts/07_citywide_node_place.py
"""
import json
import math
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
import rasterio

from common import build_metro_graph, circle_weighted_sum, station_circle
from config import OUT, RAW, STATIONS, WORLDPOP_TIF

REACH_STOPS = 5
SENS_RADIUS_M = 800   # 敏感性检查用的第二个半径（JTLU 2025 那篇深圳研究用的是 800 m）
GHSL_S = next((RAW / "ghsl").glob("shenzhen_GHS_BUILT_S_E2020_*.tif"))
GHSL_V = next((RAW / "ghsl").glob("shenzhen_GHS_BUILT_V_E2020_*.tif"))

# ---------- 线网（构建规则见文件开头；代码在 common.build_metro_graph） ----------
G, xy, lines = build_metro_graph(verbose=True)

rows = []
with rasterio.open(WORLDPOP_TIF) as pop, rasterio.open(GHSL_S) as gs, rasterio.open(GHSL_V) as gv:
    for name in G.nodes:
        hops = nx.single_source_shortest_path_length(G, name, cutoff=REACH_STOPS)
        km = nx.single_source_dijkstra_path_length(G, name, weight="km")
        circle = station_circle(*xy[name])
        ha = circle.area / 1e4
        p, _, _ = circle_weighted_sum(pop, circle)
        s, a_s, _ = circle_weighted_sum(gs, circle)
        v, a_v, _ = circle_weighted_sum(gv, circle)
        rows.append({
            "station_cn": name, "x": round(xy[name][0], 1), "y": round(xy[name][1], 1),
            "line_refs": " / ".join(sorted(lines[name], key=lambda r: (len(r.split("&")[0]), r))),
            "lines": len(lines[name]), "directions": G.degree(name), "reach_5": len(hops) - 1,
            "closeness_km": round(sum(km.values()) / (len(km) - 1), 2),
            "pop_density": round(p / ha, 1), "built_share": round(s / a_s, 3),
            "volume_density": round(v / (a_v / 1e4)),
        })
        big = station_circle(*xy[name], radius=SENS_RADIUS_M)
        p8, _, _ = circle_weighted_sum(pop, big)
        s8, a8, _ = circle_weighted_sum(gs, big)
        rows[-1].update(pop_density_800=round(p8 / (big.area / 1e4), 1), built_share_800=round(s8 / a8, 3))
df = pd.DataFrame(rows)


def norm(col, invert=False):
    x = df[col].astype(float)
    z = (x - x.min()) / (x.max() - x.min())
    return 1 - z if invert else z


df["node_index"] = (norm("lines") + norm("directions") + norm("reach_5") + norm("closeness_km", invert=True)) / 4
df["place_index"] = (norm("pop_density") + norm("built_share")) / 2
df["place_index_with_volume"] = (norm("pop_density") + norm("built_share") + norm("volume_density")) / 3
df["place_index_800"] = (norm("pop_density_800") + norm("built_share_800")) / 2
# 百分位、中位数、象限都用没有四舍五入的指数算，最后才四舍五入用于显示
for c in ("node_index", "place_index", "place_index_with_volume", "place_index_800"):
    df[c.replace("index", "pct")] = (df[c].rank(pct=True) * 100).round(1)   # 在全部车站里的百分位（并列取平均名次）
mn, mp = df.node_index.median(), df.place_index.median()
df["quadrant"] = np.where(df.node_index >= mn, "high node", "low node") + " / " + \
    np.where(df.place_index >= mp, "high place", "low place")
df["imbalance"] = (df.node_pct - df.place_pct).round(1)            # 失衡度 = Node 百分位 − Place 百分位
df["imbalance_rank"] = df.imbalance.rank(ascending=False, method="min").astype(int)
for c in ("node_index", "place_index", "place_index_with_volume", "place_index_800"):
    df[c] = df[c].round(3)
en = {cn: key for key, cn in STATIONS.items()}
df.insert(1, "station", df.station_cn.map(en))
missing = [cn for cn in STATIONS.values() if cn not in set(df.station_cn)]
assert not missing, f"线网里找不到这些车站：{missing}"
df.sort_values("station_cn").to_csv(OUT / "citywide_node_place.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 30)
print(f"\n全部车站 Node 指数中位数 {mn:.3f}，Place 指数中位数 {mp:.3f}；Node 与 Place 指数的相关系数 "
      f"{df.node_index.corr(df.place_index):.2f}\n")
sel = df[df.station.notna()].set_index("station").loc[list(STATIONS)]
print(sel[["line_refs", "lines", "directions", "reach_5", "closeness_km", "pop_density", "built_share",
           "volume_density"]].to_string())
print()
print(sel[["node_index", "node_pct", "place_index", "place_pct", "place_pct_with_volume", "place_pct_800",
           "imbalance", "imbalance_rank", "quadrant"]].to_string())
top = df[df.node_index >= df.node_index.quantile(0.9)]
print(f"\nNode 指数前 10% 的 {len(top)} 个站里，Place 指数最低的 5 个：")
print(top.sort_values("place_index").head(5)[["station_cn", "line_refs", "node_index", "place_index"]].to_string(index=False))
print("\n象限车站数：", df.quadrant.value_counts().to_dict())
