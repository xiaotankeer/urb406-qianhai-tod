"""下载 WorldPop 2020 年人口栅格（约 100 m，约束版，按联合国估计调整），只保留深圳部分

原文件是全国一个 GeoTIFF（约 626 MB），服务器不支持按字节范围读取，所以先整个下载到临时文件，
截出深圳范围的窗口（不重采样、不改数值）存成 data/raw/worldpop/shenzhen_ppp_2020_UNadj_constrained.tif，
再删掉全国文件。来源地址、下载时间、原文件大小、窗口范围写进 data/raw/worldpop/download_log.json。

用法：uv run python scripts/01_download_worldpop.py
"""
import json
from datetime import datetime, timezone

import rasterio
import requests
from rasterio.windows import from_bounds

from config import SHENZHEN_BBOX, USER_AGENT, WORLDPOP_TIF, WORLDPOP_URL

if WORLDPOP_TIF.exists():
    print("已有", WORLDPOP_TIF.name, "，跳过")
else:
    WORLDPOP_TIF.parent.mkdir(parents=True, exist_ok=True)
    tmp = WORLDPOP_TIF.parent / "_china_full.tif.part"
    with requests.get(WORLDPOP_URL, headers={"User-Agent": USER_AGENT}, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    full_bytes = tmp.stat().st_size

    s, w, n, e = SHENZHEN_BBOX
    with rasterio.open(tmp) as src:
        win = from_bounds(w, s, e, n, src.transform).round_offsets().round_lengths()
        data = src.read(1, window=win)
        profile = src.profile.copy()
        profile.update(height=data.shape[0], width=data.shape[1], transform=src.window_transform(win),
                       compress="deflate", tiled=False)
        for k in ("blockxsize", "blockysize"):
            profile.pop(k, None)
        info = {"source_crs": str(src.crs), "source_res_deg": list(src.res), "source_nodata": src.nodata,
                "source_size_cols_rows": [src.width, src.height]}
    with rasterio.open(WORLDPOP_TIF, "w", **profile) as dst:
        dst.write(data, 1)
    tmp.unlink()

    (WORLDPOP_TIF.parent / "download_log.json").write_text(json.dumps({
        "url": WORLDPOP_URL,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file_bytes": full_bytes,
        "window_bbox_south_west_north_east": SHENZHEN_BBOX,
        "window_shape_rows_cols": list(data.shape),
        **info,
    }, indent=1))
    valid = data[data != info["source_nodata"]]
    print(f"已保存 {WORLDPOP_TIF.name}：{data.shape[0]} × {data.shape[1]} 像元，窗口内人口合计 {valid.sum():,.0f}")
