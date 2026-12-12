"""几个脚本共用的小函数：坐标转换、站点圆、按面积加权的栅格汇总"""
import numpy as np
import shapely
from pyproj import Transformer
from rasterio.windows import Window
from shapely.geometry import Point

from config import CATCHMENT_M, CRS_M, RAW

_TO_M = Transformer.from_crs("EPSG:4326", CRS_M, always_xy=True).transform


def lonlat_to_m(lon, lat):
    return _TO_M(lon, lat)


def station_circle(x, y, radius=CATCHMENT_M):
    """以 (x, y)（CRS_M 坐标，米）为圆心的影响范围圆"""
    return Point(x, y).buffer(radius, 128)


def circle_weighted_sum(src, circle_m, valid=None):
    """栅格在圆内的合计：每个像元的值 × 该像元被圆覆盖的面积比例

    src       已打开的 rasterio 数据集（任意坐标系）
    circle_m  CRS_M 里的圆；这里把它的顶点转到栅格坐标系再和像元求交
    valid     可选的函数，输入像元值数组，返回哪些像元算有效；默认排除 NoData 和非有限值
    返回 (合计, 圆在栅格坐标系里的面积, 圆内无效像元数)
    100 m 像元对 500 m 的圆来说很粗（圆只有约 78 个像元大），边缘像元必须按比例算，不能按像元中心取舍。
    """
    tr = Transformer.from_crs(CRS_M, src.crs, always_xy=True).transform
    circle = shapely.transform(circle_m, lambda a: np.column_stack(tr(a[:, 0], a[:, 1])))
    T = src.transform
    minx, miny, maxx, maxy = circle.bounds
    c0, c1 = int(np.floor((minx - T.c) / T.a)), int(np.ceil((maxx - T.c) / T.a))
    r0, r1 = int(np.floor((maxy - T.f) / T.e)), int(np.ceil((miny - T.f) / T.e))   # T.e 为负
    arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype("float64")
    cols, rows = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    cells = shapely.box(T.c + cols * T.a, T.f + (rows + 1) * T.e, T.c + (cols + 1) * T.a, T.f + rows * T.e)
    frac = shapely.area(shapely.intersection(cells, circle)) / abs(T.a * T.e)
    ok = valid(arr) if valid else (np.isfinite(arr) & (arr != src.nodata if src.nodata is not None else True))
    total = float(np.sum(np.where(ok, arr, 0.0) * frac))
    return total, circle.area, int(((frac > 0) & ~ok).sum())


def line_groups(ref_strings):
    """把线路编号归并成"线路"：在同一个 ref 里一起出现的编号（贯通运营，如 "2;8"）算同一条线

    输入若干个 ref 字符串，返回 {编号: 线路名}，线路名是归并后各编号用 "&" 连起来，如 "2&8"。
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ref in ref_strings:
        toks = [t for t in str(ref).split(";") if t]
        for t in toks:
            parent[find(t)] = find(toks[0])
    members = {}
    for t in parent:
        members.setdefault(find(t), []).append(t)
    return {t: "&".join(sorted(m, key=lambda r: (len(r), r))) for m in members.values() for t in m}


# ---------- 深圳 POI（figshare doi:10.6084/m9.figshare.30069094.v1），说明见 09_citywide_poi.py 和 docs/DATA_SOURCES.md 第 1.5 节 ----------
POI_DIR = RAW / "poi/figshare_30069094/POI"
EXCLUDE = {"地名地址信息", "室内设施", "通行设施", "道路附属设施", "交通设施服务"}
MERGE = {"汽车服务": "汽车相关", "汽车维修": "汽车相关", "汽车销售": "汽车相关", "摩托车服务": "汽车相关"}
POI_OFFICE = {"公司企业", "金融保险服务"}
POI_MIN_FOR_ENTROPY = 10


def _gcj_offset(lon, lat):
    """WGS 84 → GCJ-02 的偏移量（公开的加偏公式）"""
    a, ee = 6378245.0, 0.00669342162296594323
    x, y = lon - 105.0, lat - 35.0
    dlat = (-100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * np.sqrt(np.abs(x))
            + (20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0
            + (20.0 * np.sin(y * np.pi) + 40.0 * np.sin(y / 3.0 * np.pi)) * 2.0 / 3.0
            + (160.0 * np.sin(y / 12.0 * np.pi) + 320 * np.sin(y * np.pi / 30.0)) * 2.0 / 3.0)
    dlon = (300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * np.sqrt(np.abs(x))
            + (20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0
            + (20.0 * np.sin(x * np.pi) + 40.0 * np.sin(x / 3.0 * np.pi)) * 2.0 / 3.0
            + (150.0 * np.sin(x / 12.0 * np.pi) + 300.0 * np.sin(x / 30.0 * np.pi)) * 2.0 / 3.0)
    rad = np.radians(lat)
    magic = 1 - ee * np.sin(rad) ** 2
    dlat = dlat * 180.0 / ((a * (1 - ee)) / (magic * np.sqrt(magic)) * np.pi)
    dlon = dlon * 180.0 / (a / np.sqrt(magic) * np.cos(rad) * np.pi)
    return dlon, dlat


def gcj02_to_wgs84(lon, lat, iterations=3):
    """GCJ-02（中国加偏坐标）转 WGS 84：加偏公式没有解析逆，这里迭代反推（3 次后残差远小于 1 cm）"""
    wlon, wlat = lon.copy(), lat.copy()
    for _ in range(iterations):
        dlon, dlat = _gcj_offset(wlon, wlat)
        wlon, wlat = lon - dlon, lat - dlat
    return wlon, wlat


def load_poi():
    """读全部 POI，GCJ-02 转 WGS 84 再转米制坐标，去重；返回 (全部 POI, 功能性 POI, 功能性大类列表)"""
    import pandas as pd
    cols = ["id", "name", "location", "行业大类", "wgs84_经度", "wgs84_纬度"]
    poi = pd.concat([pd.read_csv(f, usecols=cols, encoding="utf-8-sig") for f in sorted(POI_DIR.glob("*.csv"))],
                    ignore_index=True)
    n_raw = len(poi)
    gcj = poi["location"].str.split(",", expand=True).astype(float)
    lon, lat = gcj02_to_wgs84(gcj[0].to_numpy(), gcj[1].to_numpy())
    x, y = lonlat_to_m(lon, lat)
    xs, ys = lonlat_to_m(poi["wgs84_经度"].to_numpy(), poi["wgs84_纬度"].to_numpy())
    diff = np.hypot(np.asarray(x) - np.asarray(xs), np.asarray(y) - np.asarray(ys))
    assert np.nanmax(diff) < 5.0, f"自己换算的坐标与文件自带的 wgs84 列相差最大 {np.nanmax(diff):.2f} m"
    poi["x"], poi["y"] = x, y
    poi = poi.drop_duplicates(subset=["name", "location"])
    print(f"POI 共 {n_raw:,} 条；按 名称 + 坐标 去重后 {len(poi):,} 条；"
          f"自算坐标（迭代反推）与自带 wgs84 列（一步反推）平均相差 {np.nanmean(diff):.2f} m，最大 {np.nanmax(diff):.2f} m")
    poi["cls"] = poi["行业大类"].replace(MERGE)
    func = poi[~poi["cls"].isin(EXCLUDE)].reset_index(drop=True)
    classes = sorted(func["cls"].unique())
    print(f"功能性 POI {len(func):,} 条，{len(classes)} 个大类：{'、'.join(classes)}")
    return poi, func, classes


# ---------- 深圳地铁线网（OpenStreetMap） ----------
def build_metro_graph(verbose=False):
    """从 06 下载的线路关系建深圳地铁线网图；返回 (图, {站名: 米制坐标}, {站名: 线路集合})

    只用 network=深圳地铁 的线路关系；同名停靠点并成一个车站；同一条线上相邻停靠点连边，边长为直线距离（km）；
    跳站运行的线路关系造成的“跳站边”按线路逐条识别并删掉（规则见 07_citywide_node_place.py 开头）。
    """
    import json
    import math
    from collections import defaultdict

    import networkx as nx

    els = json.loads((RAW / "osm/network/routes_and_stops.json").read_text())["elements"]
    nodes = {e["id"]: e for e in els if e["type"] == "node"}
    group = line_groups(r["tags"].get("ref", "") for r in els
                        if r["type"] == "relation" and r.get("tags", {}).get("network") == "深圳地铁")
    stops_xy = defaultdict(list)     # 站名 -> [停靠点坐标]
    lines = defaultdict(set)         # 站名 -> {线路编号}
    G = nx.Graph()
    by_ref = defaultdict(nx.Graph)   # 线路编号 -> 这条线自己的图（含跳站边）
    n_rel = 0
    for rel in els:
        t = rel.get("tags", {})
        if rel["type"] != "relation" or t.get("network") != "深圳地铁":
            continue
        n_rel += 1
        refs = sorted({group[r] for r in str(t.get("ref", "")).split(";") if r})
        seq = [nodes[m["ref"]]["tags"]["name"] for m in rel["members"]
               if m["type"] == "node" and m.get("role", "").startswith("stop") and m["ref"] in nodes]
        for m in rel["members"]:
            if m["type"] == "node" and m.get("role", "").startswith("stop") and m["ref"] in nodes:
                n = nodes[m["ref"]]
                stops_xy[n["tags"]["name"]].append(lonlat_to_m(n["lon"], n["lat"]))
        for name in seq:
            lines[name].update(refs)
        for a, b in zip(seq[:-1], seq[1:]):
            if a != b:
                for r in refs:
                    by_ref[r].add_edge(a, b)

    xy = {name: tuple(np.mean(np.array(list(set(p))), axis=0)) for name, p in stops_xy.items()}
    n_skip = 0
    for r, H in by_ref.items():
        for a, b in sorted(H.edges, key=lambda e: -math.dist(xy[e[0]], xy[e[1]])):
            H.remove_edge(a, b)
            if nx.has_path(H, a, b):
                n_skip += 1                 # 跳站边：不放回
            else:
                H.add_edge(a, b)
        for a, b in H.edges:
            G.add_edge(a, b, km=math.dist(xy[a], xy[b]) / 1000)
    if verbose:
        print(f"删掉跳站边 {n_skip} 条")
    assert nx.is_connected(G), "线网不连通，检查线路关系"
    if verbose:
        print(f"线路关系 {n_rel} 个，车站 {G.number_of_nodes()} 个，站间区段 {G.number_of_edges()} 段，"
              f"区段长度中位数 {np.median([d['km'] for *_, d in G.edges(data=True)]):.2f} km")
    return G, xy, lines
