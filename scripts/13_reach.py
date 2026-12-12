"""Workflow 第 1 步里的“线网覆盖和区域联系”：从前海湾站、鲤鱼门站出发能到哪、多远

只用 OSM 的深圳地铁线网（06 下载，common.build_metro_graph 建图），没有时刻表，所以给的是：
    站数（最少经过几站，不计换乘时间）、线网距离（沿线网的直线段累加，km）、最少换乘次数。
不是行车时间。

输出：
    outputs/reach_summary.csv        每个出发站：经停线路、N 站以内可达车站数及占全网比例
    outputs/reach_destinations.csv   每个出发站到若干主要目的地的站数、线网距离、最少换乘次数
用法：uv run python scripts/13_reach.py
"""
import networkx as nx
import pandas as pd

from common import build_metro_graph
from config import OUT

ORIGINS = {"Qianhaiwan": "前海湾", "Liyumen": "鲤鱼门"}
# 目的地：OSM 站名 -> 英文名、是什么。只列线网里确实有的车站。
DESTS = {
    "机场": ("Airport", "Shenzhen Bao'an airport"),
    "福田": ("Futian", "Futian CBD; high-speed rail station"),
    "车公庙": ("Chegongmiao", "four-line interchange, office district"),
    "深圳北站": ("Shenzhen North", "main high-speed rail hub"),
    "罗湖": ("Luohu", "Luohu border crossing and Shenzhen railway station"),
    "福田口岸": ("Futian Checkpoint", "border crossing to Hong Kong"),
    "深圳湾口岸": ("Shenzhen Bay Port", "border crossing to Hong Kong"),
    "后海": ("Houhai", "Nanshan commercial centre"),
    "宝安中心": ("Bao'an Center", "Bao'an district centre"),
}

G, xy, lines = build_metro_graph()
missing = [d for d in DESTS if d not in G]
assert not missing, f"线网里没有这些站：{missing}"

# 最少换乘：车站—线路二部图上的最短路，经过的线路数 − 1
B = nx.Graph()
for st, ls in lines.items():
    for l in ls:
        B.add_edge(("s", st), ("l", l))

summary, dest = [], []
for key, cn in ORIGINS.items():
    hops = nx.single_source_shortest_path_length(G, cn)
    km = nx.single_source_dijkstra_path_length(G, cn, weight="km")
    row = {"origin": key, "lines": " / ".join(sorted(lines[cn], key=lambda r: (len(r.split("&")[0]), r))),
           "stations_in_network": G.number_of_nodes()}
    for n in (5, 10, 15, 20):
        c = sum(1 for s, h in hops.items() if 0 < h <= n)
        row[f"within_{n}_stops"] = c
        row[f"within_{n}_stops_share"] = round(c / (G.number_of_nodes() - 1), 2)
    row["max_stops_to_any_station"] = max(hops.values())
    summary.append(row)
    for d, (en, what) in DESTS.items():
        transfers = (nx.shortest_path_length(B, ("s", cn), ("s", d)) // 2) - 1
        dest.append({"origin": key, "destination": en, "destination_cn": d, "what": what, "stops": hops[d],
                     "network_km": round(km[d], 1), "min_transfers": transfers})
pd.DataFrame(summary).to_csv(OUT / "reach_summary.csv", index=False)
pd.DataFrame(dest).to_csv(OUT / "reach_destinations.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 20)
print(pd.DataFrame(summary).to_string(index=False))
print()
print(pd.DataFrame(dest).drop(columns=["what"]).to_string(index=False))
