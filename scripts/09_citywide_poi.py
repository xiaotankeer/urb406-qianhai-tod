"""全市每个地铁站 500 m 内的兴趣点（POI）指标，并入 Place 指数，重画 Node–Place 图

输入：
    data/raw/poi/figshare_30069094/POI/*.csv   深圳市 POI，约 92 万条（figshare doi:10.6084/m9.figshare.30069094.v1）
    outputs/citywide_node_place.csv            07 算出的车站位置、Node 指数、人口密度、建成面积占比
输出：
    outputs/citywide_node_place_poi.csv        在 07 的表上加 POI 指标、含 POI 的 Place 指数、百分位、象限
    outputs/poi_by_class.csv                   config.STATIONS 里各站 500 m 内分大类的 POI 数
（图由 03_figures.py 统一画。）

关于这份 POI 数据（详见 docs/DATA_SOURCES.md）：
    - 上传者在 figshare 上标的许可是 CC BY 4.0；原始提供方没有写明。字段结构（typecode、adcode、location 等）
      与高德开放平台返回的格式一致，这是从字段推断的，不是数据集自己的说明。
    - 记录的时间戳集中在 2022-06 至 2023-06。
    - location 列是 GCJ-02 坐标（已用 OSM 同名要素核对）。这里自己把它转成 WGS 84，
      文件自带的 wgs84_ 列是同一套公式的一步近似，两者相差 1–2 m，只用来确认量级没错，不算独立核对；
      独立的核对是用 OSM 同名要素做的（见 docs/DATA_SOURCES.md 第 1.5 节）。

口径：
    - “功能性 POI” = 去掉下面 EXCLUDE 里的大类之后的 POI。被去掉的是地名门牌、室内设施、通行设施、道路附属设施
      （不代表用地功能），以及交通设施服务（公交站、地铁口、停车场，属于 Node 一侧）。
    - 汽车服务、汽车维修、汽车销售、摩托车服务并成“汽车相关”一类。
    - poi_density   功能性 POI 数 / 圆面积（个 / 公顷）
    - poi_entropy   功能性 POI 在各大类上的分布熵，除以 ln(类别数) 归一到 0–1；POI 少于 MIN_FOR_ENTROPY 个的站
                    样本太小算不出稳定的熵，记为其余车站里的最小值（不记 0，免得把别的站都挤到高值一端）
    - office_density 公司企业 + 金融保险服务 的 POI 密度（个 / 公顷），作为就业强度的替代指标，不是就业人数
    - Place 指数（含 POI）= 人口密度、建成面积占比、POI 密度、POI 熵 四项归一化值的平均。
      POI 数量分布很偏（少数商业中心远高于其他站），先对圆内的 POI 个数取对数再做最小–最大归一化
      （用个数而不是密度取对数，结果不随面积单位变化）。
    - 另外算三个用于披露的量：800 m 内的功能性 POI 数；按“离哪个站最近就归哪个站”分配后本站 500 m 内的 POI 数
      （相邻车站的 500 m 圆会重叠）；失衡度 = Node 百分位 − Place 百分位。

用法：uv run python scripts/09_citywide_poi.py
"""
import math

import numpy as np
import pandas as pd
from shapely import STRtree, points

from common import POI_MIN_FOR_ENTROPY, POI_OFFICE, load_poi, lonlat_to_m
from config import CATCHMENT_M, OUT, STATIONS

OFFICE = POI_OFFICE
MIN_FOR_ENTROPY = POI_MIN_FOR_ENTROPY
poi, func, classes = load_poi()

# ---------- 每个站 ----------
st = pd.read_csv(OUT / "citywide_node_place.csv")
tree = STRtree(points(func["x"].to_numpy(), func["y"].to_numpy()))
tree_all = STRtree(points(poi["x"].to_numpy(), poi["y"].to_numpy()))
st_tree = STRtree(points(st.x.to_numpy(), st.y.to_numpy()))
nearest_station = st_tree.nearest(points(func["x"].to_numpy(), func["y"].to_numpy()))   # 每个 POI 最近的车站
cls_arr = func["cls"].to_numpy()
ha = math.pi * CATCHMENT_M ** 2 / 1e4
rows, by_class = [], {}
for r in st.itertuples():
    centre = points(r.x, r.y)
    idx = tree.query(centre, predicate="dwithin", distance=CATCHMENT_M)
    counts = pd.Series(cls_arr[idx]).value_counts()
    n = int(counts.sum())
    p = counts / n if n else counts
    ent = float(-(p * np.log(p)).sum() / math.log(len(classes))) if n >= MIN_FOR_ENTROPY else np.nan
    rows.append({"poi_all": len(tree_all.query(centre, predicate="dwithin", distance=CATCHMENT_M)),
                 "poi_functional": n, "poi_density": round(n / ha, 2), "poi_entropy": ent,
                 "poi_functional_nearest": int((nearest_station[idx] == r.Index).sum()),
                 "poi_functional_800": len(tree.query(centre, predicate="dwithin", distance=800)),
                 "office_density": round(int(counts.reindex(list(OFFICE)).fillna(0).sum()) / ha, 2)})
    if isinstance(r.station, str):
        by_class[r.station] = counts.reindex(classes).fillna(0).astype(int)
df = pd.concat([st, pd.DataFrame(rows)], axis=1)
n_small = int(df.poi_entropy.isna().sum())
df["poi_entropy"] = df.poi_entropy.fillna(df.poi_entropy.min()).round(3)
print(f"功能性 POI 少于 {MIN_FOR_ENTROPY} 个、熵记为最小值的车站：{n_small} 个")


def norm(x):
    x = x.astype(float)
    return (x - x.min()) / (x.max() - x.min())


df["place_index_poi"] = (norm(df.pop_density) + norm(df.built_share) + norm(np.log(df.poi_functional.clip(lower=1)))
                         + norm(df.poi_entropy)) / 4
# 百分位、中位数、象限都用没有四舍五入的指数算
df["place_pct_poi"] = (df.place_index_poi.rank(pct=True) * 100).round(1)
df["poi_density_pct"] = (df.poi_density.rank(pct=True) * 100).round(1)
df["poi_density_800_pct"] = (df.poi_functional_800.rank(pct=True) * 100).round(1)
df["office_density_pct"] = (df.office_density.rank(pct=True) * 100).round(1)
mn, mp = df.node_index.median(), df.place_index_poi.median()
df["quadrant_poi"] = np.where(df.node_index >= mn, "high node", "low node") + " / " + \
    np.where(df.place_index_poi >= mp, "high place", "low place")
df["imbalance_poi"] = (df.node_pct - df.place_pct_poi).round(1)
df["imbalance_poi_rank"] = df.imbalance_poi.rank(ascending=False, method="min").astype(int)
df["place_index_poi"] = df.place_index_poi.round(3)
df.to_csv(OUT / "citywide_node_place_poi.csv", index=False)
pd.DataFrame(by_class)[list(STATIONS)].rename_axis("poi_class").to_csv(OUT / "poi_by_class.csv")

pd.set_option("display.width", 250, "display.max_columns", 30)
sel = df[df.station.notna()].set_index("station").loc[list(STATIONS)]
print(f"\n全市 {len(df)} 个站：功能性 POI 密度中位数 {df.poi_density.median():.1f} 个/公顷，最大 {df.poi_density.max():.1f}；"
      f"Place 指数（含 POI）中位数 {mp:.3f}；与不含 POI 的 Place 指数相关系数 {df.place_index_poi.corr(df.place_index):.2f}\n")
print(sel[["poi_all", "poi_functional", "poi_functional_nearest", "poi_functional_800", "poi_density",
           "poi_density_pct", "poi_density_800_pct", "poi_entropy", "office_density", "office_density_pct"]].to_string())
print()
print(sel[["node_index", "node_pct", "place_index", "place_pct", "place_index_poi", "place_pct_poi",
           "imbalance_poi", "imbalance_poi_rank", "quadrant_poi"]].to_string())
print("\n失衡度最大的 5 个站：")
print(df.sort_values("imbalance_poi", ascending=False).head(5)[["station_cn", "line_refs", "node_pct", "place_pct_poi",
                                                                "imbalance_poi"]].to_string(index=False))
top = df[df.node_index >= df.node_index.quantile(0.9)]
print(f"\nNode 指数前 10% 的 {len(top)} 个站里，Place 指数（含 POI）最低的 5 个：")
print(top.sort_values("place_index_poi").head(5)[["station_cn", "line_refs", "node_index", "place_index_poi",
                                                   "poi_density"]].to_string(index=False))
print("\n象限车站数：", df.quadrant_poi.value_counts().to_dict())
print("\n各站 500 m 内分大类的功能性 POI 数：")
print(pd.DataFrame(by_class)[list(STATIONS)].to_string())
