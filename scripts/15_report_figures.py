"""报告用的图（单一案例口径：前海），只读已有结果，不重新计算任何指标

口径（2026-12-07 起）：把前海枢纽项目和前海车辆段项目合成一个案例“前海”，
研究范围 = 两个项目边界的并集外扩 500 m（12 里的 qianhai_500m），Node 取前海湾站。

用法：
    uv run python scripts/15_report_figures.py zh     中文，输出到 outputs/figures/zh/
    uv run python scripts/15_report_figures.py en     英文，输出到 outputs/figures/en/
    uv run python scripts/15_report_figures.py en group   小组报告用（只有前海一个案例）：输出到 outputs/figures/group_en/，
                                                          03 不画 800 m，08、09 不标对照站（对照站仍作为普通车站画出）

输入：
    data/raw/osm/network/routes_and_stops.json        地铁线网（06）
    outputs/citywide_node_place_poi.csv               全市 351 个站的 Node、Place（07、09）
    outputs/reach_destinations.csv                    前海湾到主要目的地的站数（13）
    outputs/study_area_indicators.csv、data/processed/study_area.gpkg   研究范围及其指标（12）
    outputs/indicators.csv、ghsl_built.csv、poi_by_class.csv           对照站的指标（02、04、09）
    outputs/ghsl_growth.csv                           建筑体积 2010–2020（17）
    data/raw/worldpop、data/raw/poi                    人口栅格、POI

图：
    01_network_reach    深圳地铁线网，按“从前海湾出发经过几站”给车站上色
    02_timeline         车站开通、拿地、开发建设期（日期来自 docs/DATA_SOURCES.md 第 3.1 节）
    03_study_area       研究范围：项目边界、外扩 500 m（备选 800 m）、车站和出入口
    04_pop_poi_maps     研究范围内外的人口（WorldPop 2020）和 POI 密度
    05_indicators       前海与四个对照站的原始 Node、Place 指标
    06_growth           建筑体积 2010–2015–2020（GHSL）
    07_poi_mix          POI 的功能构成
    08_node_place       全市 351 个站的 Node–Place 图
    09_imbalance_map    全市各站的失衡度
"""
import logging
import math
import sys

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
import shapely
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from shapely import STRtree, points

from common import build_metro_graph, load_poi
from config import CRS_M, OUT, PROCESSED, RAW

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
LANG = sys.argv[1] if len(sys.argv) > 1 else "zh"
assert LANG in ("zh", "en")
GROUP = len(sys.argv) > 2 and sys.argv[2] == "group"


def t(zh, en):
    return zh if LANG == "zh" else en


# ---------- 样式 ----------
INK, INK2, MUTED = "#191919", "#666666", "#9a9a9a"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
REF, REST = "#6f6e69", "#cfcfcb"
BUILDING, ROAD = "#9a9993", "#d9d8d3"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_ORANGE = ["#fde3d3", "#fbc4a3", "#f8a271", "#f47230", "#d65a1c", "#a8440f", "#7a3009"]
plt.rcParams.update({
    "font.family": "PingFang SC" if LANG == "zh" else "Helvetica", "font.size": 8, "text.color": INK,
    "axes.unicode_minus": False, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.facecolor": "white",
})
FIG = OUT / "figures" / (f"group_{LANG}" if GROUP else LANG)
FIG.mkdir(parents=True, exist_ok=True)
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]
W = 6.6
CASE = t("前海", "Qianhai")
REFS = ["Futian", "Shenzhen North", "Hongshan", "Chegongmiao"]
NAME = {"Futian": t("福田", "Futian"), "Shenzhen North": t("深圳北", "Shenzhen North"),
        "Hongshan": t("红山", "Hongshan"), "Chegongmiao": t("车公庙", "Chegongmiao")}


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)


def clean(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def scale_bar(ax, x0, y0, length, label):
    ax.plot([x0, x0 + length], [y0, y0], color=INK, linewidth=1.1, solid_capstyle="butt", zorder=20)
    ax.text(x0 + length / 2, y0 + length * 0.06, label, ha="center", va="bottom", fontsize=6.5, color=INK2,
            zorder=20, path_effects=HALO)


def north(ax, x, y, length):
    ax.annotate("", (x, y), xytext=(x, y - length),
                arrowprops=dict(arrowstyle="-|>", color=INK2, linewidth=0.7, mutation_scale=7), zorder=20)
    ax.text(x, y - length * 1.12, "N", ha="center", va="top", fontsize=7, color=INK2, path_effects=HALO, zorder=20)


def dot(ax, x, y, color, size=5.0, z=9):
    ax.plot(x, y, marker="o", markersize=size, color=color, markeredgecolor="white", markeredgewidth=1.0,
            linestyle="none", zorder=z)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("已保存", FIG / f"{name}.png")


city = pd.read_csv(OUT / "citywide_node_place_poi.csv")
sel = city[city.station.notna()].set_index("station")
sai = pd.read_csv(OUT / "study_area_indicators.csv").set_index("indicator")
QH = sai["qianhai_500m"].astype(float)
G, XY, _ = build_metro_graph()
SEG = [(XY[a], XY[b]) for a, b in G.edges]
nx_x = np.array([XY[n][0] for n in XY])
nx_y = np.array([XY[n][1] for n in XY])
X0, X1, Y0, Y1 = nx_x.min(), nx_x.max(), nx_y.min(), nx_y.max()


def network(ax, color="#d4d3ce", lw=0.7):
    ax.add_collection(LineCollection(SEG, colors=color, linewidths=lw, zorder=1, capstyle="round"))


def city_frame(ax):
    ax.set_xlim(X0 - 3000, X1 + 2000)
    ax.set_ylim(Y0 - 2500, Y1 + 1500)
    bare(ax)
    scale_bar(ax, X1 - 9000, Y0 - 1500, 5000, "5 km")


# ================= 01 线网覆盖 =================
hops = nx.single_source_shortest_path_length(G, "前海湾")
hv = np.array([hops[n] for n in XY])
cmap = ListedColormap(["#0e3d7e", "#1b64be", "#519ced", "#9dc8f7", "#d6e8fc"])
norm = BoundaryNorm([0.5, 5.5, 10.5, 15.5, 20.5, 100], cmap.N)
fig, ax = plt.subplots(figsize=(W, W * 0.62))
network(ax)
o = hv > 0
ax.scatter(nx_x[o], nx_y[o], c=hv[o], cmap=cmap, norm=norm, s=11, linewidths=0.4, edgecolors="white", zorder=3)
qx, qy = XY["前海湾"]
ax.plot(qx, qy, marker="o", markersize=9, color=INK, markeredgecolor="white", markeredgewidth=1.4, zorder=6)
ax.text(qx - 900, qy - 400, t("前海湾", "Qianhaiwan"), ha="right", va="top", fontsize=9, fontweight="bold",
        path_effects=HALO, zorder=7)
dest = pd.read_csv(OUT / "reach_destinations.csv")
dest = dest[dest.origin == "Qianhaiwan"].set_index("destination_cn")
LAB = {
    "机场": ("机场", "Airport", (-1500, 900)),
    "宝安中心": ("宝安中心", "Bao'an Center", (-3000, 1800)),
    "后海": ("后海", "Houhai", (2600, -2600) if LANG == "zh" else (1400, -4600)),
    "深圳湾口岸": ("深圳湾口岸", "Shenzhen Bay Port", (-1600, -2600)),
    "车公庙": ("车公庙", "Chegongmiao", (-600, -3600)),
    "福田": ("福田", "Futian", (1300, -3600)),
    "深圳北站": ("深圳北站", "Shenzhen North", (900, 1500)),
    "罗湖": ("罗湖", "Luohu", (900, -2000)),
}
for n, (zh, en, (dx, dy)) in LAB.items():
    x, y = XY[n]
    ax.plot(x, y, marker="o", markersize=4.2, color="white", markeredgecolor=INK, markeredgewidth=0.9, zorder=5)
    s = int(dest.loc[n, "stops"])
    ax.annotate(f"{t(zh, en)}\n" + t(f"{s} 站", f"{s} stops"), (x, y), xytext=(x + dx, y + dy),
                ha="left" if dx > 0 else "right", va="center", fontsize=6.8, linespacing=1.25, path_effects=HALO,
                zorder=7, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.45, shrinkA=1, shrinkB=2.5))
city_frame(ax)
north(ax, X1 + 500, Y1 + 800, 2500)
leg = [Line2D([0], [0], marker="o", color="none", markerfacecolor=cmap(i), markeredgecolor="white", markersize=6,
              label=lab) for i, lab in enumerate(t(["1–5 站", "6–10 站", "11–15 站", "16–20 站", "21 站以上"],
                                                    ["1–5 stops", "6–10", "11–15", "16–20", "21 or more"]))]
leg.append(Line2D([0], [0], color="#d4d3ce", linewidth=1.2, label=t("地铁线路", "Metro line")))
ax.legend(handles=leg, title=t("从前海湾出发经过的站数", "Stops from Qianhaiwan"), title_fontsize=7, loc="lower right",
          bbox_to_anchor=(0.97, 0.12), fontsize=6.8, labelspacing=0.4, handletextpad=0.4, alignment="left")
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
save(fig, "01_network_reach")


# ================= 02 时间线 =================
# 出处（docs/DATA_SOURCES.md 第 3.1 节）：#29 车站开通；#1 / #37 车辆段拿地（2009 / 2008，两个来源不一致）；
# #31 枢纽地块作价出资；#36 两块地的建设期（2022 年 3 月披露）；#39 合作区扩区
def yr(y, m=1, d=1):
    return y + (m - 1) / 12 + (d - 1) / 365


ROWS = [t("前海湾站", "Qianhaiwan station"), t("枢纽地块", "Hub site"), t("车辆段地块", "Depot site"),
        t("前海合作区", "Qianhai zone")]
ypos = {r: i for i, r in enumerate(ROWS[::-1])}
fig, ax = plt.subplots(figsize=(W, 2.6))
for r in ROWS:
    ax.axhline(ypos[r], color=GRID, linewidth=0.6, zorder=0)


def span(row, a, b, label):
    ax.barh(ypos[row], b - a, left=a, height=0.36, color=BLUE, alpha=0.85, edgecolor="none", zorder=2)
    ax.barh(ypos[row], b - yr(2022, 3), left=yr(2022, 3), height=0.36, color="white", alpha=0.45, edgecolor="none",
            zorder=3)
    ax.text(a + 0.25, ypos[row], label, ha="left", va="center", fontsize=6.6, color="white", zorder=6)


def event(row, x, color, label, ha="center"):
    ax.plot(x, ypos[row], marker="D", markersize=5.5, color=color, markeredgecolor="white", markeredgewidth=0.9, zorder=4)
    ax.text(x + (0.25 if ha == "right" else 0), ypos[row] + 0.27, label, ha=ha, va="bottom", fontsize=6.5,
            linespacing=1.2, zorder=5, path_effects=HALO)


event(ROWS[0], yr(2011, 6, 15), INK, t("1、5 号线开通\n2011.06", "Lines 1, 5 open\nJun 2011"))
event(ROWS[0], yr(2016, 6, 28), INK, t("11 号线开通\n2016.06", "Line 11 opens\nJun 2016"))
event(ROWS[1], yr(2012, 12, 28), BLUE, t("土地作价出资\n2012.12", "Land-value capital\ncontribution, Dec 2012"))
span(ROWS[1], yr(2015, 9), yr(2027, 12), t("上盖开发 2015.09–2027.12", "Build period, Sep 2015 – Dec 2027"))
ax.barh(ypos[ROWS[2]], yr(2010) - yr(2008), left=yr(2008), height=0.36, color=BLUE, alpha=0.22, edgecolor="none", zorder=2)
ax.text(yr(2009), ypos[ROWS[2]] + 0.27, t("定向招标拿地\n2008 或 2009", "Directional tender\n2008 or 2009"),
        ha="center", va="bottom", fontsize=6.5, linespacing=1.2)
span(ROWS[2], yr(2013, 12), yr(2024, 12), t("上盖开发 2013.12–2024.12", "Build period, Dec 2013 – Dec 2024"))
event(ROWS[3], yr(2021, 9, 6), INK2, t("扩区至 120.56 km²\n2021.09", "Expanded to 120.56 km²\nSep 2021"), ha="right")
ax.axvline(yr(2022, 3), color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
ax.text(yr(2022, 3) + 0.1, len(ROWS) - 0.42, t("之后为 2022 年 3 月披露的计划", "Planned, as disclosed Mar 2022"),
        fontsize=6.2, color=INK2, ha="left", va="bottom")
ax.set_yticks(list(ypos.values()))
ax.set_yticklabels(list(ypos.keys()), fontsize=7.6, color=INK)
ax.tick_params(axis="y", length=0, pad=6)
ax.set_xlim(2007.3, 2028.6)
ax.set_ylim(-0.75, len(ROWS) - 0.3)
ax.set_xticks(range(2008, 2029, 2))
clean(ax, keep=("bottom",))
fig.subplots_adjust(left=0.13 if LANG == "zh" else 0.17, right=0.99, top=0.95, bottom=0.11)
save(fig, "02_timeline")

# ================= 03 研究范围 =================
SA = PROCESSED / "study_area.gpkg"
sa = {n: gpd.read_file(SA, layer=n) for n in ("project_boundary", "study_area", "parcels", "stations", "entrances",
                                               "roads", "buildings", "construction_land")}
B = sa["project_boundary"].set_index("project").geometry["qianhai"]
S5 = sa["study_area"].query("project == 'qianhai' and buffer_m == 500").geometry.iloc[0]
S8 = sa["study_area"].query("project == 'qianhai' and buffer_m == 800").geometry.iloc[0]
bx0, by0, bx1, by1 = (S5.buffer(200) if GROUP else S8.buffer(130)).bounds
if GROUP:
    bx1 += 280                       # 右侧留出“龙海家园”标注的位置
MAJOR = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "motorway_link",
         "trunk_link", "primary_link"]
fig, ax = plt.subplots(figsize=(W, W * (by1 - by0) / (bx1 - bx0)))
sa["roads"][sa["roads"].highway.isin(MAJOR)].plot(ax=ax, color=ROAD, linewidth=0.4, zorder=1)
sa["construction_land"].plot(ax=ax, color="none", edgecolor=MUTED, hatch="/////", linewidth=0, alpha=0.35, zorder=1)
sa["buildings"][sa["buildings"].kind != "depot"].plot(ax=ax, color=BUILDING, edgecolor="none", alpha=0.55, zorder=2)
gpd.GeoSeries([S5]).plot(ax=ax, color=BLUE, alpha=0.07, edgecolor="none", zorder=3)
gpd.GeoSeries([S5]).boundary.plot(ax=ax, color=BLUE, linewidth=1.0, zorder=5)
if not GROUP:
    gpd.GeoSeries([S8]).boundary.plot(ax=ax, color=BLUE, linewidth=0.7, linestyle=(0, (4, 3)), zorder=5)
gpd.GeoSeries([B]).plot(ax=ax, color=BLUE, alpha=0.30, edgecolor="none", zorder=4)
gpd.GeoSeries([B]).boundary.plot(ax=ax, color=BLUE, linewidth=1.1, zorder=6)
sa["parcels"].boundary.plot(ax=ax, color=BLUE, linewidth=0.45, zorder=6)
ent = sa["entrances"][sa["entrances"].within(S8)]
ax.scatter(ent.geometry.x, ent.geometry.y, marker="^", s=16, color=INK, edgecolors="white", linewidths=0.5, zorder=8)
pos = sa["stations"].drop_duplicates("station").set_index("station").geometry
Q, L = (pos["Qianhaiwan"].x, pos["Qianhaiwan"].y), (pos["Liyumen"].x, pos["Liyumen"].y)
dot(ax, *Q, INK, size=6.5)
dot(ax, *L, INK2, size=4.5)


def tag(x, y, text, ha="left", va="center", **kw):
    ax.text(x, y, text, ha=ha, va=va, zorder=11, path_effects=HALO, linespacing=1.2, **kw)


tag(Q[0] - 60, Q[1] + 70, t("前海湾站", "Qianhaiwan"), ha="right", va="bottom", fontsize=8.5, fontweight="bold")
tag(Q[0] - 60, Q[1] + 50, t("1、5、11 号线", "Lines 1, 5, 11"), ha="right", va="top", fontsize=6.8, color=INK2)
tag(L[0] - 60, L[1] + 60, t("鲤鱼门站（1 号线）", "Liyumen (Line 1)"), ha="right", va="bottom", fontsize=6.8, color=INK2)
par = sa["parcels"].set_index("name").geometry
LEADERS = {
    "前海国际枢纽中心": (t("枢纽地块", "Hub site"), (-420, -520)),
    "龙海家园": (t("龙海家园（保障房）", "Longhai Jiayuan\n(public housing)"), (520, 120)),
    "前海深港基金小镇": (t("基金小镇", "Fund Town"), (-520, -330)),
    "前海时代": (t("前海时代", "Qianhai Era"), (520, -60)),
}
for name, (label, (dx, dy)) in LEADERS.items():
    g = par[name]
    if name == "龙海家园":
        g = g.intersection(par["深圳地铁前海车辆段"])
    c = max(getattr(g, "geoms", [g]), key=lambda q: q.area).representative_point()
    ax.annotate(label, (c.x, c.y), xytext=(c.x + dx, c.y + dy), ha="left" if dx > 0 else "right", va="center",
                fontsize=6.8, color=INK, linespacing=1.2, zorder=11, path_effects=HALO,
                arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.5, shrinkA=2, shrinkB=0))
    ax.plot(c.x, c.y, marker="o", markersize=1.6, color=INK, zorder=11)
dx0, dy0, dx1, dy1 = par["深圳地铁前海车辆段"].bounds
nn = par["深圳地铁前海车辆段"].intersection(shapely.box(dx0, dy1 - 160, dx1, dy1)).representative_point()
ax.plot(nn.x, nn.y, marker="o", markersize=1.6, color=INK, zorder=11)
ax.annotate(t("车辆段上盖", "Depot deck"), (nn.x, nn.y), xytext=(nn.x + 420, nn.y + 330), ha="left", va="center",
            fontsize=6.8, color=INK, zorder=11, path_effects=HALO,
            arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.5, shrinkA=2, shrinkB=0))
ax.set_xlim(bx0, bx1)
ax.set_ylim(by0, by1)
bare(ax)
scale_bar(ax, bx1 - 620, by0 + 60, 500, "500 m")
north(ax, bx1 - 90, by1 - 60, 180)
a_b, a_5 = float(sai.loc["area_ha", "qianhai_project_only"]), QH.area_ha
leg = ax.legend(handles=[
    Patch(facecolor=BLUE, alpha=0.35, edgecolor=BLUE, label=t(f"项目边界（{a_b:.1f} 公顷）", f"Project boundary ({a_b:.1f} ha)")),
    Line2D([0], [0], color=BLUE, linewidth=1.0,
           label=t(f"研究范围：外扩 500 m（{a_5:.0f} 公顷）", f"Study area: 500 m buffer ({a_5:.0f} ha)")),
] + ([] if GROUP else [
    Line2D([0], [0], color=BLUE, linewidth=0.7, linestyle=(0, (4, 3)), label=t("外扩 800 m（备选）", "800 m buffer (optional)"))]) + [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor="white", markersize=6,
           label=t("地铁站", "Metro station")),
    Line2D([0], [0], marker="^", color="none", markerfacecolor=INK, markeredgecolor="white", markersize=5.5,
           label=t("地铁出入口", "Station entrance")),
    Patch(facecolor=BUILDING, alpha=0.55, edgecolor="none", label=t("建筑", "Buildings")),
    Patch(facecolor="white", edgecolor=MUTED, hatch="/////", linewidth=0, label=t("在建用地", "Under construction")),
], loc="lower left", fontsize=6.6, handlelength=1.5, handleheight=0.9, borderaxespad=0.5, labelspacing=0.42,
    frameon=True, framealpha=0.94, facecolor="white", edgecolor="none", borderpad=0.6)
leg.set_zorder(12)
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
save(fig, "03_study_area")

# ================= 04 人口与 POI =================
ext = S8.buffer(500)
ex0, ey0, ex1, ey1 = ext.bounds
RES = 100.0
ncol, nrow = int(math.ceil((ex1 - ex0) / RES)), int(math.ceil((ey1 - ey0) / RES))
pop = np.full((nrow, ncol), np.nan)
with rasterio.open(next((RAW / "worldpop").glob("shenzhen_*.tif"))) as src:
    reproject(rasterio.band(src, 1), pop, dst_transform=from_origin(ex0, ey1, RES, RES), dst_crs=CRS_M,
              resampling=Resampling.bilinear, src_nodata=src.nodata, dst_nodata=np.nan)
_, func, classes = load_poi()
m = (func.x > ex0) & (func.x < ex1) & (func.y > ey0) & (func.y < ey1)
H, _, _ = np.histogram2d(func.y[m], func.x[m], bins=[nrow, ncol], range=[[ey0, ey0 + nrow * RES], [ex0, ex0 + ncol * RES]])
H = H[::-1]
fig, axes = plt.subplots(1, 2, figsize=(W, W * 0.5 * (ey1 - ey0) / (ex1 - ex0) + 0.55))
for ax, arr, ramp, edges, title in (
        (axes[0], pop, SEQ_BLUE, [1, 50, 100, 200, 400, 800], t("居住人口，2020 年（人 / 公顷）", "Residents, 2020 (per ha)")),
        (axes[1], H, SEQ_ORANGE, [1, 5, 10, 25, 50, 100], t("POI，约 2022–2023 年（个 / 公顷）", "POIs, c. 2022–23 (per ha)"))):
    arr = np.ma.masked_less(np.ma.masked_invalid(arr), 1)
    cm = ListedColormap(LinearSegmentedColormap.from_list("r", ramp)(np.linspace(0.08, 1, len(edges))))
    cls = np.ma.masked_array(np.digitize(arr.filled(0), edges) - 1, mask=arr.mask)
    im = ax.imshow(cls, extent=(ex0, ex0 + ncol * RES, ey0, ey0 + nrow * RES), cmap=cm, vmin=-0.5,
                   vmax=len(edges) - 0.5, interpolation="nearest", zorder=1)
    gpd.GeoSeries([S5]).boundary.plot(ax=ax, color=INK, linewidth=0.8, linestyle=(0, (3, 2)), zorder=3)
    gpd.GeoSeries([B]).boundary.plot(ax=ax, color=INK, linewidth=1.0, zorder=4)
    dot(ax, *Q, INK, size=5)
    ax.set_xlim(ex0, ex1)
    ax.set_ylim(ey0, ey1)
    bare(ax)
    ax.set_title(title, fontsize=7.8, loc="left", pad=4)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.03, aspect=32,
                      boundaries=list(range(len(edges) + 1)), values=list(range(len(edges))))
    cb.set_ticks(np.arange(len(edges)) + 0.5)
    cb.ax.set_xticklabels([f"{a:g}–{b:g}" for a, b in zip(edges[:-1], edges[1:])] + [f"{edges[-1]:g}+"],
                          fontsize=6.0, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2)
axes[1].text(Q[0] - 80, Q[1] + 90, t("前海湾", "Qianhaiwan"), ha="right", fontsize=6.8, path_effects=HALO, zorder=7)
scale_bar(axes[0], ex0 + 250, ey0 + 250, 1000, "1 km")
fig.legend(handles=[Line2D([0], [0], color=INK, linewidth=1.0, label=t("项目边界", "Project boundary")),
                    Line2D([0], [0], color=INK, linewidth=0.8, linestyle=(0, (3, 2)),
                           label=t("研究范围（外扩 500 m）", "Study area (500 m buffer)"))],
           loc="lower center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.07, wspace=0.03)
save(fig, "04_pop_poi_maps")

# ================= 05 原始指标：前海 vs 四个对照站 =================
ind = pd.read_csv(OUT / "indicators.csv", dtype=str).set_index("indicator")
ghsl = pd.read_csv(OUT / "ghsl_built.csv").set_index("indicator")
gro = pd.read_csv(OUT / "ghsl_growth.csv").set_index("area")
GKEY = {k: f"{k} 500 m circle" for k in REFS}
ROWNAMES = [CASE] + [NAME[k] for k in REFS]


def vals(case_v, ref):
    return np.array([float(case_v)] + [float(ref[k]) for k in REFS])


q = sel.loc["Qianhaiwan"]
panels = [
    (vals(q.lines, sel.lines), t("地铁线路数", "Metro lines"), "{:.0f}"),
    (vals(q.reach_5, sel.reach_5), t("5 站内可达车站数", "Stations within 5 stops"), "{:.0f}"),
    (vals(q.directions, sel.directions), t("相邻车站数", "Adjacent stations"), "{:.0f}"),
    (vals(ind.loc["bus_routes", "Qianhaiwan"], ind.loc["bus_routes"]), t("公交线路数（下限）", "Bus routes (lower bound)"), "{:.0f}"),
    (vals(QH.pop_density, ind.loc["population_density"]), t("居住密度（人/公顷）", "Residents per ha"), "{:.0f}"),
    (vals(QH.far_gross_tagged, ind.loc["far_gross_tagged"]), t("毛容积率（OSM，下限）", "FAR (OSM, lower bound)"), "{:.2f}"),
    (vals(QH.poi_density, sel.poi_density), t("POI 密度（个/公顷）", "POIs per ha"), "{:.1f}"),
    (vals(QH.poi_entropy, sel.poi_entropy), t("POI 混合度（0–1）", "POI mix (0–1)"), "{:.2f}"),
]
L5 = 0.10 if LANG == "zh" else 0.14          # 英文站名更长，左边距加大
fig, axes = plt.subplots(2, 4, figsize=(W, 3.2))
yp = np.arange(len(ROWNAMES))[::-1]
for i, (ax, (v, title, fmt)) in enumerate(zip(axes.ravel(), panels)):
    ax.barh(yp, v, height=0.56, color=[BLUE] + [REST] * len(REFS), zorder=3)
    for y, val in zip(yp, v):
        shown = np.floor(val + 0.5) if fmt == "{:.0f}" else val
        ax.text(val + v.max() * 0.03, y, fmt.format(shown), va="center", ha="left", fontsize=6.6, color=INK2)
    ax.set_xlim(0, v.max() * 1.3)
    ax.set_ylim(-0.6, len(ROWNAMES) - 0.4)
    ax.set_title(title, fontsize=7.2, loc="left", pad=4)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=3)
    clean(ax, keep=("left",))
    ax.spines["left"].set_color(GRID)
    ax.set_yticks(yp if i % 4 == 0 else [])
    if i % 4 == 0:
        ax.set_yticklabels(ROWNAMES, fontsize=7.2, color=INK)
        ax.get_yticklabels()[0].set_fontweight("bold")
fig.text(L5, 0.985, t("Node：交通（前海湾站）", "Node: transport (Qianhaiwan station)"), fontsize=8, fontweight="bold", va="top")
fig.text(L5, 0.50, t("Place：场所（前海为研究范围，对照站为 500 m 圆）", "Place (Qianhai: study area; others: 500 m circle)"),
         fontsize=8, fontweight="bold", va="top")
fig.subplots_adjust(left=L5, right=0.995, top=0.88, bottom=0.02, wspace=0.10, hspace=0.55)
save(fig, "05_indicators")

# ================= 06 建筑体积增长 =================
fig, ax = plt.subplots(figsize=(W * 0.62, 2.6))
YRS = [2010, 2015, 2020]
for k, lab in [(k, NAME[k]) for k in REFS] + [("Qianhai", CASE)]:
    row = gro.loc["Qianhai study area" if k == "Qianhai" else GKEY[k]]
    v = np.array([row[f"volume_{y}_m3"] for y in YRS], float)
    idx = v / v[0] * 100
    case = k == "Qianhai"
    ax.plot(YRS, idx, color=BLUE if case else REST, linewidth=2.0 if case else 1.2, marker="o",
            markersize=4.5 if case else 3, markeredgecolor="white", markeredgewidth=0.8, zorder=4 if case else 2)
    ax.text(2020.4, idx[-1], f"{lab}  {idx[-1] - 100:+.0f}%", va="center", fontsize=7 if case else 6.6,
            color=INK if case else INK2, fontweight="bold" if case else "normal")
ax.set_xticks(YRS)
ax.set_xlim(2009.2, 2024.8)
ax.yaxis.grid(True, color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
ax.set_ylabel(t("建筑体积（2010 年 = 100）", "Built volume (2010 = 100)"), fontsize=7.4)
clean(ax, keep=("bottom",))
ax.tick_params(axis="y", length=0)
fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.12)
save(fig, "06_growth")

# ================= 07 POI 构成 =================
GROUPS = {
    t("公司与金融", "Companies and finance"): ["公司企业", "金融保险服务"],
    t("购物与餐饮", "Shopping and food"): ["购物服务", "餐饮服务"],
    t("生活服务", "Daily services"): ["生活服务", "汽车相关", "住宿服务"],
    t("教育、医疗、政府", "Education, health, government"): ["科教文化服务", "医疗保健服务", "政府机构及社会团体", "公共设施"],
    t("休闲", "Leisure"): ["体育休闲服务", "风景名胜"],
    t("住宅与写字楼", "Housing and office estates"): ["商务住宅"],
}
by = pd.read_csv(OUT / "poi_by_class.csv").set_index("poi_class")[REFS]
tree = STRtree(points(func.x.to_numpy(), func.y.to_numpy()))
inside = func.cls.to_numpy()[tree.query(S5, predicate="intersects")]
by.insert(0, "Qianhai", pd.Series(inside).value_counts().reindex(by.index).fillna(0).astype(int))
assert by["Qianhai"].sum() == int(QH.poi_functional), "研究范围内 POI 数与 12 的结果不一致"
grp = pd.DataFrame({g: by.loc[c].sum() for g, c in GROUPS.items()})
share = grp.div(grp.sum(axis=1), axis=0) * 100
MIX = [BLUE, ORANGE, AQUA, YELLOW, PINK, MUTED]
fig, ax = plt.subplots(figsize=(W, 2.5))
left = np.zeros(len(grp))
for color, g in zip(MIX, GROUPS):
    ax.barh(yp, share[g].values, left=left, height=0.58, color=color, edgecolor="white", linewidth=1.2, zorder=3)
    left += share[g].values
for y, k in zip(yp, grp.index):
    ax.text(101.5, y, f"n = {int(grp.loc[k].sum()):,}", va="center", ha="left", fontsize=6.8, color=INK2)
ax.set_xlim(0, 100)
ax.set_ylim(-0.6, len(grp) - 0.4)
ax.set_yticks(yp)
ax.set_yticklabels(ROWNAMES, fontsize=7.5, color=INK)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.tick_params(axis="y", length=0, pad=5)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel(t("POI 构成（%），约 2022–2023 年", "Share of POIs (%), c. 2022–23"), fontsize=7.6, labelpad=4)
clean(ax, keep=("bottom",))
ax.spines["bottom"].set_color(GRID)
ax.legend(handles=[Patch(facecolor=c, edgecolor="none", label=g) for c, g in zip(MIX, GROUPS)], loc="lower center",
          bbox_to_anchor=(0.5, 1.0), ncol=6 if LANG == "zh" else 3, fontsize=6.8, handlelength=1.1, handleheight=0.8,
          columnspacing=1.3)
fig.subplots_adjust(left=0.10 if LANG == "zh" else 0.15, right=0.905, top=0.85 if LANG == "zh" else 0.80, bottom=0.18)
save(fig, "07_poi_mix")

# ================= 08 Node–Place 图 =================
SHOW = [] if GROUP else REFS          # 小组报告版不标对照站
rest = city[~city.station.isin(SHOW + ["Qianhaiwan"])]
fig, ax = plt.subplots(figsize=(W * 0.74, W * 0.70))
ax.fill_between([0, 1], [0, 1], [1, 1], color=BLUE, alpha=0.035, zorder=0, linewidth=0)
ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, zorder=1)
ax.text(0.05, 0.96, t("节点强于场所", "Node > place"), fontsize=7, color=INK2, va="top")
ax.text(0.95, 0.04, t("场所强于节点", "Place > node"), fontsize=7, color=INK2, ha="right")
ax.text(0.87, 0.895, t("平衡线", "Balance"), fontsize=6.6, color=INK2, rotation=45, ha="center", va="bottom",
        rotation_mode="anchor")
ax.scatter(rest.place_index_poi, rest.node_index, s=9, color=REST, linewidths=0, zorder=2)
OFF = {"Futian": (7, -7), "Shenzhen North": (7, 0), "Hongshan": (-7, 6), "Chegongmiao": (-7, 2)}
for k in SHOW:
    r = sel.loc[k]
    ax.scatter(r.place_index_poi, r.node_index, s=28, color=REF, edgecolors="white", linewidths=0.9, zorder=4)
    dx, dy = OFF[k]
    ax.annotate(NAME[k], (r.place_index_poi, r.node_index), xytext=(dx, dy), textcoords="offset points",
                ha="left" if dx > 0 else "right", va="center", fontsize=7, color=INK2, path_effects=HALO, zorder=5)
ax.scatter(QH.place_index, QH.node_index, s=70, color=BLUE, edgecolors="white", linewidths=1.2, zorder=6)
ax.annotate(t(f"前海\n失衡度 +{QH.imbalance:.1f}，全市第 {int(QH.imbalance_rank)}",
              f"Qianhai\nimbalance +{QH.imbalance:.1f}, rank {int(QH.imbalance_rank)} / {len(city)}"),
            (QH.place_index, QH.node_index), xytext=(-10, 0), textcoords="offset points", ha="right", va="center",
            fontsize=7.4, fontweight="bold", linespacing=1.3, path_effects=HALO, zorder=7)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.04)
ax.set_xticks(np.linspace(0, 1, 6))
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
ax.set_xlabel(t("Place 指数（场所）", "Place index"), fontsize=8, labelpad=5)
ax.set_ylabel(t("Node 指数（节点）", "Node index"), fontsize=8, labelpad=5)
ax.set_aspect("equal")
clean(ax)
ax.legend(handles=[
    Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", markersize=7,
           label=t("前海（研究范围）", "Qianhai (study area)"))] + ([] if GROUP else [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=REF, markeredgecolor="white", markersize=6,
           label=t("对照站", "Reference stations"))]) + [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=REST, markeredgecolor="none", markersize=4,
           label=t("深圳其他地铁站", "Other Shenzhen stations"))],
    loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=6.8, handletextpad=0.4, labelspacing=0.45,
    frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
fig.tight_layout()
save(fig, "08_node_place")

# ================= 09 全市失衡度 =================
DIV = LinearSegmentedColormap.from_list("div", ["#9e2425", "#ec4647", "#f9c0bf", "#efefef", "#b6d5f8", "#338ced", "#0e3d7e"])
c2 = city.copy()
c2.loc[c2.station == "Qianhaiwan", "imbalance_poi"] = QH.imbalance     # 前海用研究范围的失衡度，其余车站用 500 m 圆
o = c2.reindex(c2.imbalance_poi.abs().sort_values().index)
fig, ax = plt.subplots(figsize=(W, W * 0.62))
network(ax, color="#e2e1dc", lw=0.6)
sc = ax.scatter(o.x, o.y, c=o.imbalance_poi, cmap=DIV, norm=TwoSlopeNorm(0, -100, 100), s=12, linewidths=0.35,
                edgecolors="white", zorder=3)
LBL = {"Qianhaiwan": (CASE, QH.imbalance, (-1200, 1800), True),
       "Futian": (NAME["Futian"], sel.loc["Futian"].imbalance_poi, (600, -2600), False),
       "Shenzhen North": (NAME["Shenzhen North"], sel.loc["Shenzhen North"].imbalance_poi, (900, 1700), False),
       "Chegongmiao": (NAME["Chegongmiao"], sel.loc["Chegongmiao"].imbalance_poi, (-500, 2600), False)}
if GROUP:
    LBL = {"Qianhaiwan": LBL["Qianhaiwan"]}
for k, (lab, v, (dx, dy), bold) in LBL.items():
    r = sel.loc[k]
    ax.plot(r.x, r.y, marker="o", markersize=6.5 if bold else 5, color="none", markeredgecolor=INK,
            markeredgewidth=1.0, zorder=5)
    ax.annotate(f"{lab}  {v:+.0f}", (r.x, r.y), xytext=(r.x + dx, r.y + dy), ha="left" if dx > 0 else "right",
                va="center", fontsize=7 if bold else 6.6, fontweight="bold" if bold else "normal", path_effects=HALO,
                zorder=6, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.45, shrinkA=1, shrinkB=3))
city_frame(ax)
cax = ax.inset_axes([0.60, 0.20, 0.30, 0.03])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[-100, -50, 0, 50, 100])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=6.2, length=0, pad=2, colors=INK2)
cax.set_title(t("失衡度 = Node 百分位 − Place 百分位", "Imbalance = node pct − place pct"), fontsize=6.8, loc="left", pad=4)
cax.text(0, -1.7, t("场所强于节点", "place > node"), transform=cax.transAxes, fontsize=6.2, color=INK2, va="top")
cax.text(1, -1.7, t("节点强于场所", "node > place"), transform=cax.transAxes, fontsize=6.2, color=INK2, va="top", ha="right")
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
save(fig, "09_imbalance_map")
