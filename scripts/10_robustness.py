"""稳健性检查：换一种算法，前海两个站的位置变不变

只读 outputs/citywide_node_place_poi.csv（07、09 的结果），不重新读原始数据。
对每一种替代口径，报告前海湾、鲤鱼门的 Node 百分位、Place 百分位、象限，
以及前海湾在“Node 指数前 10% 的车站”里按 Place 从低到高排第几、失衡度（Node 百分位 − Place 百分位）在全部车站里排第几。

替代口径：
    归一化方法      最小–最大（基准）／z 分数／名次
    Node 的组成     去掉四个分量中的一个；只用线路数；只用 5 站可达；只用线网距离
    Place 的组成    只用人口 + 建成面积（07 的口径）；四项（09 的口径）；去掉其中一项；POI 不取对数
    象限分界        中位数（基准）／平均数
    半径            800 m（只有人口和建成面积两项有 800 m 的值）
    权重            四个 Node 分量、四个 Place 分量各自随机取权重（Dirichlet 分布，5000 次），看结论有多少次成立

输出：outputs/robustness.csv
用法：uv run python scripts/10_robustness.py
"""
import numpy as np
import pandas as pd

from config import CASES, OUT

df = pd.read_csv(OUT / "citywide_node_place_poi.csv")
df["log_poi"] = np.log(df.poi_functional.clip(lower=1))
df["neg_closeness"] = -df.closeness_km           # 距离越小越好，取负号后“越大越好”
NODE = ["lines", "directions", "reach_5", "neg_closeness"]
PLACE4 = ["pop_density", "built_share", "log_poi", "poi_entropy"]
PLACE2 = ["pop_density", "built_share"]

NORMS = {
    "min-max": lambda x: (x - x.min()) / (x.max() - x.min()),
    "z-score": lambda x: (x - x.mean()) / x.std(),
    "rank": lambda x: x.rank(pct=True),
}


def index(cols, norm="min-max", weights=None):
    z = np.column_stack([NORMS[norm](df[c].astype(float)) for c in cols])
    w = np.full(len(cols), 1 / len(cols)) if weights is None else weights
    return pd.Series(z @ w, index=df.index)


def summarise(label, node, place, cut="median"):
    npct, ppct = node.rank(pct=True) * 100, place.rank(pct=True) * 100
    cn, cp = (node.median(), place.median()) if cut == "median" else (node.mean(), place.mean())
    imb = (npct - ppct).rank(ascending=False, method="min")
    top = df[node >= node.quantile(0.9)].index
    row = {"alternative": label}
    for key in CASES:
        i = df.index[df.station == key][0]
        row[f"{key}_node_pct"] = round(npct[i], 1)
        row[f"{key}_place_pct"] = round(ppct[i], 1)
        row[f"{key}_quadrant"] = ("high" if node[i] >= cn else "low") + " node / " + ("high" if place[i] >= cp else "low") + " place"
        row[f"{key}_imbalance_rank"] = int(imb[i])
    q = df.index[df.station == "Qianhaiwan"][0]
    row["Qianhaiwan_rank_by_place_in_top_node_decile"] = (
        f"{int(place[top].rank(method='min')[q])} of {len(top)}" if q in top else "not in top decile")
    return row


rows = [summarise("baseline: 4 node + 4 place components, min-max, median cut", index(NODE), index(PLACE4))]
rows.append(summarise("place = residents + built-up only (script 07)", index(NODE), index(PLACE2)))
for n in ("z-score", "rank"):
    rows.append(summarise(f"normalisation: {n}", index(NODE, n), index(PLACE4, n)))
for c in NODE:
    rows.append(summarise(f"node without {c}", index([x for x in NODE if x != c]), index(PLACE4)))
for c in ("lines", "reach_5", "neg_closeness"):
    rows.append(summarise(f"node = {c} only", index([c]), index(PLACE4)))
for c in PLACE4:
    rows.append(summarise(f"place without {c}", index(NODE), index([x for x in PLACE4 if x != c])))
df["poi_raw"] = df.poi_functional
rows.append(summarise("place with POI count not logged", index(NODE), index(["pop_density", "built_share", "poi_raw", "poi_entropy"])))
rows.append(summarise("quadrant cut at means", index(NODE), index(PLACE4), cut="mean"))
rows.append(summarise("800 m radius, place = residents + built-up", index(NODE), index(["pop_density_800", "built_share_800"])))
out = pd.DataFrame(rows)

# 随机权重
rng = np.random.default_rng(0)
N = 5000
q = df.index[df.station == "Qianhaiwan"][0]
l = df.index[df.station == "Liyumen"][0]
zn = np.column_stack([NORMS["min-max"](df[c].astype(float)) for c in NODE])
zp = np.column_stack([NORMS["min-max"](df[c].astype(float)) for c in PLACE4])
res = []
for _ in range(N):
    node = pd.Series(zn @ rng.dirichlet(np.ones(4)))
    place = pd.Series(zp @ rng.dirichlet(np.ones(4)))
    npct, ppct = node.rank(pct=True) * 100, place.rank(pct=True) * 100
    top = node >= node.quantile(0.9)
    res.append((npct[q], ppct[q], bool(top[q]), bool(top[q] and place[top].idxmin() == q),
                int((npct - ppct).rank(ascending=False, method="min")[q]) == 1, npct[l], ppct[l]))
r = pd.DataFrame(res, columns=["q_node", "q_place", "q_top", "q_lowest_in_top", "q_imb_first", "l_node", "l_place"])
rand = {
    "random_weight_draws": N,
    "Qianhaiwan_node_pct_median": round(r.q_node.median(), 1), "Qianhaiwan_node_pct_5th": round(r.q_node.quantile(0.05), 1),
    "Qianhaiwan_place_pct_median": round(r.q_place.median(), 1), "Qianhaiwan_place_pct_max": round(r.q_place.max(), 1),
    "Qianhaiwan_in_top_node_decile_share": round(r.q_top.mean(), 3),
    "Qianhaiwan_lowest_place_in_top_decile_share": round(r.q_lowest_in_top.mean(), 3),
    "Qianhaiwan_largest_imbalance_share": round(r.q_imb_first.mean(), 3),
    "Liyumen_node_pct_5th_95th": f"{r.l_node.quantile(0.05):.0f}–{r.l_node.quantile(0.95):.0f}",
    "Liyumen_place_pct_5th_95th": f"{r.l_place.quantile(0.05):.0f}–{r.l_place.quantile(0.95):.0f}",
}
out.to_csv(OUT / "robustness.csv", index=False)
pd.Series(rand).to_csv(OUT / "robustness_random_weights.csv", header=["value"])

# 分量之间的相关
corr = df[NODE + PLACE4].corr().round(2)
corr.to_csv(OUT / "robustness_component_correlations.csv")

pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_colwidth", 60)
print(out.to_string(index=False))
print("\n随机权重：")
print(pd.Series(rand).to_string())
print("\n分量之间的相关系数：")
print(corr.to_string())
