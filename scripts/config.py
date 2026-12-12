"""各脚本共用的路径和口径

案例：深圳前海。分两个站点范围：
    前海湾站（1 / 5 / 11 号线）——换乘枢纽，500 m 内是在建的前海枢纽和东侧写字楼；
    鲤鱼门站（1 号线）——前海车辆段上盖开发（龙海家园、前海深港基金小镇、前海时代）离它最近。
另外四个深圳车站只作为对照，用同样的数据和算法算同样的指标，让前海的数值有个参照；它们不是本组的案例。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
OUT = ROOT / "outputs"

# 车站：键 = 输出里用的英文名，值 = OSM 里的中文站名（按名字在深圳范围内查找地铁站节点）
STATIONS = {
    "Qianhaiwan": "前海湾",
    "Liyumen": "鲤鱼门",
    "Futian": "福田",
    "Shenzhen North": "深圳北站",
    "Hongshan": "红山",
    "Chegongmiao": "车公庙",
}
CASES = ("Qianhaiwan", "Liyumen")   # 案例站，图里用红色

# 深圳市大致范围（南, 西, 北, 东），只用来限定按名字查站的搜索范围
SHENZHEN_BBOX = (22.40, 113.70, 22.90, 114.70)

CATCHMENT_M = 500      # 站点影响范围半径（与组内框架一致）
DOWNLOAD_M = 1500      # OSM 下载半径：比影响范围大，保证步行网络分析不被边界截断
CRS_M = "EPSG:32650"   # WGS 84 / UTM 50N，单位米；深圳跨 49N / 50N 两带，统一用 50N，500 m 尺度上的变形可忽略

OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
]
USER_AGENT = "urb406-coursework-script/0.1"

# WorldPop 2020 年人口（约束版、按联合国估计调整），约 100 m 栅格，原文件是全国一个 GeoTIFF
WORLDPOP_URL = ("https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/CHN/"
                "chn_ppp_2020_UNadj_constrained.tif")
WORLDPOP_TIF = RAW / "worldpop/shenzhen_ppp_2020_UNadj_constrained.tif"   # 01 从全国文件里截出的深圳窗口
