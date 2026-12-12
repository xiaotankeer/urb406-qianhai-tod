"""小组报告（英文 LaTeX 版）正文用的三组数：统一口径 = 项目边界外扩 500 m 的研究范围

只读已有结果，不读原始数据：
    outputs/citywide_node_place_poi.csv、outputs/study_area_indicators.csv（深圳，07/09/12 的结果）
    （共享版只保留深圳前海湾；原项目里同一脚本也算苏黎世 HB。）

1. 核心指标表：两个案例的 8 个指数分量、全线网车站（500 m 圆）的中位数、案例在线网里的百分位。
   Node 分量取车站本身；Place 分量取研究范围。POI 个数按 12 / z03 的做法换算到 78.5 公顷（一个 500 m 圆）。
   百分位 = 线网里比它低的车站占比，相等的算一半；线网距离越小越好，所以按“比它远的车站占比”算。
2. 稳健性：把 10_robustness.py 的 17 种替代算法（去掉 800 m 那一种）用在两个研究范围上。
   研究范围不是线网里的一个站，做法与 12 / z03 相同：
       车站的 Node 百分位照常算；研究范围的 Place 分量用线网车站的分布来归一化
       （最小–最大、z 分数用线网的最小/最大、均值/标准差；名次 = 线网里比它低的占比，相等算一半）；
       Place 百分位 = 线网车站 Place 指数低于研究范围的占比；
       失衡度排名 = 放进其余车站（不含本站）的失衡度里排第几（1 = 最大）。
   随机权重：四个 Node 分量、四个 Place 分量各自取 Dirichlet(1,1,1,1) 权重，5000 次，种子 0（与 10 相同）。
3. Node 百分位 ≥ 90 的车站：把案例站的 500 m 圆换成研究范围后，这组车站的失衡度中位数、最大值、|失衡度| < 10 的比例。

输出：outputs/group/core_indicators.csv、robustness_study_area.csv、robustness_study_area_random.csv、high_node_group.csv
用法：uv run python scripts/21_group_core.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
G = OUT / "group"
G.mkdir(parents=True, exist_ok=True)
CIRCLE_HA = math.pi * 500 ** 2 / 1e4        # 78.54 公顷

CITIES = {
    "Qianhaiwan": dict(net=OUT / "citywide_node_place_poi.csv", sa=OUT / "study_area_indicators.csv",
                       col="qianhai_500m", match=("station", "Qianhaiwan"), imb="imbalance_poi", name="station_cn"),
}
NODE = ["lines", "directions", "reach_5", "neg_closeness"]
PLACE4 = ["pop_density", "built_share", "log_poi", "poi_entropy"]


def load(name):
    c = CITIES[name]
    net = pd.read_csv(c["net"])
    net["log_poi"] = np.log(net.poi_functional.clip(lower=1))
    net["poi_raw"] = net.poi_functional.astype(float)
    net["neg_closeness"] = -net.closeness_km
    k, v = c["match"]
    i = net.index[net[k] == v]
    assert len(i) == 1
    s = pd.read_csv(c["sa"]).set_index("indicator")[c["col"]].astype(float)
    n78 = s["poi_functional"] / s["area_ha"] * CIRCLE_HA
    sa = {"pop_density": s["pop_density"], "built_share": s["built_share"], "poi_entropy": s["poi_entropy"],
          "log_poi": math.log(max(n78, 1)), "poi_raw": n78}
    return net, i[0], sa, s


def below(x, v):
    """线网里比 v 低的占比，相等的算一半"""
    x = np.asarray(x, float)
    return float((x < v).mean() + 0.5 * (x == v).mean())


NORM = {"min-max": lambda x, v: ((x - x.min()) / (x.max() - x.min()), (v - x.min()) / (x.max() - x.min())),
        "z-score": lambda x, v: ((x - x.mean()) / x.std(), (v - x.mean()) / x.std()),
        "rank": lambda x, v: (x.rank(pct=True), below(x, v))}


def evaluate(net, i, sa, node_cols, place_cols, norm="min-max", wn=None, wp=None, cut="median"):
    wn = np.full(len(node_cols), 1 / len(node_cols)) if wn is None else wn
    wp = np.full(len(place_cols), 1 / len(place_cols)) if wp is None else wp
    node = pd.Series(np.column_stack([NORM[norm](net[c].astype(float), 0)[0] for c in node_cols]) @ wn, index=net.index)
    zp = [NORM[norm](net[c].astype(float), sa[c]) for c in place_cols]
    place = pd.Series(np.column_stack([z for z, _ in zp]) @ wp, index=net.index)
    p_sa = float(np.dot([v for _, v in zp], wp))
    # 与 07/09/12、z02/z03 相同：百分位先保留一位小数，再相减
    npct, ppct = (node.rank(pct=True) * 100).round(1), (place.rank(pct=True) * 100).round(1)
    n_case = float(npct[i])
    p_case = round(float((place < p_sa).mean() * 100), 1)   # 线网里 Place 指数低于研究范围的占比
    d = round(n_case - p_case, 1)
    others = (npct - ppct).round(1).drop(i)
    cn, cp = (node.median(), place.median()) if cut == "median" else (node.mean(), place.mean())
    quad = ("high" if node[i] >= cn else "low") + " node / " + ("high" if p_sa >= cp else "low") + " place"
    return dict(node_pct=round(n_case, 1), place_pct=round(p_case, 1), imbalance=round(d, 1),
                imbalance_rank=int((others > d).sum()) + 1, stations=len(net), quadrant=quad)


SCEN = [("baseline", NODE, PLACE4, "min-max", "median"),
        ("place: population + built-up only", NODE, ["pop_density", "built_share"], "min-max", "median"),
        ("normalisation: z-score", NODE, PLACE4, "z-score", "median"),
        ("normalisation: rank", NODE, PLACE4, "rank", "median")]
SCEN += [(f"node without {c}", [x for x in NODE if x != c], PLACE4, "min-max", "median") for c in NODE]
SCEN += [(f"node = {c} only", [c], PLACE4, "min-max", "median") for c in ("lines", "reach_5", "neg_closeness")]
SCEN += [(f"place without {c}", NODE, [x for x in PLACE4 if x != c], "min-max", "median") for c in PLACE4]
SCEN += [("POI count not logged", NODE, ["pop_density", "built_share", "poi_raw", "poi_entropy"], "min-max", "median"),
         ("quadrants cut at means", NODE, PLACE4, "min-max", "mean")]

core, rob, rand, grp = [], [], [], []
for name, cfg in CITIES.items():
    net, i, sa, s = load(name)
    # ---------- 1. 核心指标 ----------
    nodeval = {"lines": net.lines[i], "directions": net.directions[i], "reach_5": net.reach_5[i],
               "closeness_km": net.closeness_km[i]}
    for c, v in nodeval.items():
        x = net[c].astype(float)
        # 线网距离越小越好：百分位按“比它远的车站占比”算
        pct = float((x > v).mean() + 0.5 * (x == v).mean()) if c == "closeness_km" else below(x, v)
        core.append(dict(case=name, dimension="Node", indicator=c, unit_of_value="station", value=float(v),
                         network_median=float(x.median()), percentile=round(pct * 100, 1)))
    for c, v in (("pop_density", sa["pop_density"]), ("built_share", sa["built_share"]),
                 ("poi_per_78ha", sa["poi_raw"]), ("poi_entropy", sa["poi_entropy"])):
        x = net["poi_functional" if c == "poi_per_78ha" else c].astype(float)
        core.append(dict(case=name, dimension="Place", indicator=c, unit_of_value="study area", value=round(float(v), 3),
                         network_median=float(x.median()), percentile=round(below(x, v) * 100, 1)))
    core.append(dict(case=name, dimension="Node", indicator="node_rank", unit_of_value="station",
                     value=int((net.node_index > net.node_index[i]).sum()) + 1, network_median=np.nan, percentile=np.nan))

    # ---------- 2. 稳健性 ----------
    for k, (lab, nc, pc, nm, cut) in enumerate(SCEN):
        rob.append(dict(case=name, id=k, scenario=lab, **evaluate(net, i, sa, nc, pc, nm, cut=cut)))
    b = rob[-len(SCEN)]
    assert (b["node_pct"], b["place_pct"], b["imbalance"], b["imbalance_rank"]) == \
        (s["node_pct"], s["place_pct"], s["imbalance"], s["imbalance_rank"]), f"{name} 基准与 12 / z03 不一致：{b}"
    rng = np.random.default_rng(0)
    draws = [evaluate(net, i, sa, NODE, PLACE4, wn=rng.dirichlet(np.ones(4)), wp=rng.dirichlet(np.ones(4)))
             for _ in range(5000)]
    r = pd.DataFrame(draws)
    rand.append(dict(case=name, draws=len(r),
                     node_pct_median=round(r.node_pct.median(), 1), node_pct_p05=round(r.node_pct.quantile(0.05), 1),
                     place_pct_median=round(r.place_pct.median(), 1), place_pct_p05=round(r.place_pct.quantile(0.05), 1),
                     place_pct_p95=round(r.place_pct.quantile(0.95), 1),
                     imbalance_median=round(r.imbalance.median(), 1), imbalance_p05=round(r.imbalance.quantile(0.05), 1),
                     imbalance_p95=round(r.imbalance.quantile(0.95), 1),
                     rank_median=float(r.imbalance_rank.median()), rank_p95=float(r.imbalance_rank.quantile(0.95)),
                     share_rank_le_5=round((r.imbalance_rank <= 5).mean(), 3),
                     share_same_quadrant=round((r.quadrant == b["quadrant"]).mean(), 3)))

    # ---------- 3. Node 百分位 ≥ 90 的车站（案例站换成研究范围） ----------
    d = net[cfg["imb"]].astype(float).copy()
    d[i] = s["imbalance"]
    top = net.node_pct >= 90
    dt = d[top]
    grp.append(dict(case=name, stations=int(top.sum()), median_imbalance=round(dt.median(), 1),
                    max_imbalance=round(dt.max(), 1), case_is_max=bool(dt.idxmax() == i),
                    station_with_max=net[cfg["name"]][dt.idxmax()],
                    share_abs_below_10=round((dt.abs() < 10).mean() * 100, 1),
                    network_rank1_station=net[cfg["name"]][d.drop(i).idxmax()], network_rank1_imbalance=float(d.drop(i).max()),
                    network_rank1_node_pct=float(net.node_pct[d.drop(i).idxmax()])))

pd.DataFrame(core).to_csv(G / "core_indicators.csv", index=False)
pd.DataFrame(rob).to_csv(G / "robustness_study_area.csv", index=False)
pd.DataFrame(rand).to_csv(G / "robustness_study_area_random.csv", index=False)
pd.DataFrame(grp).to_csv(G / "high_node_group.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 30)
print(pd.DataFrame(core).to_string(index=False))
print(pd.DataFrame(rob).pivot(index=["id", "scenario"], columns="case",
                                values=["node_pct", "place_pct", "imbalance", "imbalance_rank"]).to_string())
print(pd.DataFrame(rob)[["case", "id", "quadrant"]].pivot(index="id", columns="case", values="quadrant").to_string())
print(pd.DataFrame(rand).T.to_string())
print(pd.DataFrame(grp).T.to_string())
