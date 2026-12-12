"""从 OpenStreetMap（Overpass API）下载每个车站周围的原始数据，原样存成 JSON

每个车站三个文件，放在 data/raw/osm/<车站>/：
    station.json    按中文站名查到的地铁站节点（用来定站点坐标）
    features.json   站点 DOWNLOAD_M 米内的道路、建筑、兴趣点、公交站、用地（带几何）
    routes.json     在站点 400 m 内有停靠点的地铁线路关系，以及经过站点 500 m 内公交站的公交线路关系（只要标签）
另外写 data/raw/osm/download_log.json：下载时间、OSM 数据时间戳、用的查询语句。

已存在的文件不重新下载；要更新就删掉对应文件再跑。

用法：uv run python scripts/00_download_osm.py
"""
import json
import time
from datetime import datetime, timezone

import requests

from config import CATCHMENT_M, DOWNLOAD_M, OVERPASS, RAW, SHENZHEN_BBOX, STATIONS, USER_AGENT

OSM = RAW / "osm"


def overpass(query):
    """依次试几个 Overpass 镜像，每个最多试两次"""
    last = None
    for attempt in range(2):
        for url in OVERPASS:
            try:
                r = requests.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=300)
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    return r.json(), url
                last = f"{url} -> HTTP {r.status_code}"
            except requests.RequestException as e:
                last = f"{url} -> {e}"
            time.sleep(5)
    raise RuntimeError(f"Overpass 全部失败：{last}")


def fetch(path, query, log):
    if path.exists():
        print(f"  已有 {path.relative_to(RAW)}，跳过")
        return json.loads(path.read_text())
    data, url = overpass(query)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    log[str(path.relative_to(RAW))] = {
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "endpoint": url,
        "osm_base_timestamp": data.get("osm3s", {}).get("timestamp_osm_base"),
        "n_elements": len(data["elements"]),
        "query": query,
    }
    print(f"  下载 {path.relative_to(RAW)}：{len(data['elements'])} 个要素")
    time.sleep(3)
    return data


log_path = OSM / "download_log.json"
log = json.loads(log_path.read_text()) if log_path.exists() else {}
s, w, n, e = SHENZHEN_BBOX

for key, name in STATIONS.items():
    print(key)
    folder = OSM / key.replace(" ", "_")

    # 1) 站点节点：名字完全相同的地铁站。一个换乘站在 OSM 里可能有多个节点（每条线一个），后面取平均位置
    q_station = f"""[out:json][timeout:120];
node["railway"="station"]["station"="subway"]["name"="{name}"]({s},{w},{n},{e});
out body;"""
    st = fetch(folder / "station.json", q_station, log)
    if not st["elements"]:
        raise SystemExit(f"OSM 里没有找到名为 {name} 的地铁站节点")
    lat = sum(x["lat"] for x in st["elements"]) / len(st["elements"])
    lon = sum(x["lon"] for x in st["elements"]) / len(st["elements"])

    # 2) 周边要素
    a = f"(around:{DOWNLOAD_M},{lat:.7f},{lon:.7f})"
    q_feat = f"""[out:json][timeout:300];
(
  way["highway"]{a};
  way["building"]{a};
  relation["building"]{a};
  way["landuse"]{a};
  relation["landuse"]{a};
  nwr["amenity"]{a};
  nwr["shop"]{a};
  nwr["office"]{a};
  nwr["tourism"]{a};
  nwr["leisure"]{a};
  node["highway"="bus_stop"]{a};
  node["railway"="subway_entrance"]{a};
);
out body geom;"""
    fetch(folder / "features.json", q_feat, log)

    # 3) 线路关系：地铁线只算在本站有停靠点的；公交线算经过影响范围内公交站的
    q_routes = f"""[out:json][timeout:300];
node["railway"~"^(stop|station)$"](around:400,{lat:.7f},{lon:.7f})->.metro;
rel(bn.metro)["route"~"^(subway|light_rail)$"];
out tags;
node["highway"="bus_stop"](around:{CATCHMENT_M},{lat:.7f},{lon:.7f})->.bus;
rel(bn.bus)["route"="bus"];
out tags;"""
    fetch(folder / "routes.json", q_routes, log)

    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))

print("完成；下载记录在", log_path.relative_to(RAW.parent.parent))
