"""下载深圳范围内全部地铁线路关系和它们的停靠点（OpenStreetMap），原样存成 JSON

一个文件：data/raw/osm/network/routes_and_stops.json
    relation  route=subway / light_rail 的线路关系，带成员列表（停靠点按运行顺序排列）
    node      这些关系的成员节点（停靠点、站台节点），带坐标和标签
查询范围是 config.SHENZHEN_BBOX，会带进香港、东莞的线路；07 里按 network 标签只留深圳地铁。
下载时间、OSM 数据时间戳、查询语句追加到 data/raw/osm/download_log.json。

用法：uv run python scripts/06_download_network.py
"""
import json
import time
from datetime import datetime, timezone

import requests

from config import OVERPASS, RAW, SHENZHEN_BBOX, USER_AGENT

path = RAW / "osm/network/routes_and_stops.json"
log_path = RAW / "osm/download_log.json"

if path.exists():
    print("已有", path.relative_to(RAW), "，跳过")
else:
    s, w, n, e = SHENZHEN_BBOX
    query = f"""[out:json][timeout:300];
relation["route"~"^(subway|light_rail)$"]({s},{w},{n},{e})->.r;
.r out body;
node(r.r);
out body;"""
    data = url = last = None
    for attempt in range(2):
        for url in OVERPASS:
            try:
                resp = requests.post(url, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=400)
                if resp.status_code == 200 and resp.text.lstrip().startswith("{"):
                    data = resp.json()
                    break
                last = f"{url} -> HTTP {resp.status_code}"
            except requests.RequestException as err:
                last = f"{url} -> {err}"
            time.sleep(5)
        if data:
            break
    if not data:
        raise SystemExit(f"Overpass 全部失败：{last}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log[str(path.relative_to(RAW))] = {
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "endpoint": url,
        "osm_base_timestamp": data.get("osm3s", {}).get("timestamp_osm_base"),
        "n_elements": len(data["elements"]),
        "query": query,
    }
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))
    n_rel = sum(x["type"] == "relation" for x in data["elements"])
    print(f"下载 {path.relative_to(RAW)}：{n_rel} 个线路关系，{len(data['elements']) - n_rel} 个节点")
