# URB-406 TOD: data and code for Shenzhen Qianhaiwan

This folder contains the data, Python code and results behind the Shenzhen Qianhaiwan Node–Place analysis in our group report (Chapter 5.2 and the Shenzhen appendices). Everything here runs offline: all data the analysis reads are included, and re-running the scripts reproduces every result table in `outputs/`.

## Folder structure

```
URB406_Qianhai_data_and_code/
├── README.md                  this file
├── pyproject.toml, uv.lock    Python environment (uv)
├── data_sources/
│   ├── DATASETS.md            datasets, versions, URLs (English)
│   ├── DATA_SOURCES_shenzhen_zh.md   full source registry: every fact with quote, page and URL (Chinese; quotes in original language)
│   ├── references.csv         citation text for each registry ID (#n, S#n, Pn, Gn)
│   └── literature_check_en.md verification notes for the framework literature
├── scripts/                   all analysis code (comments in Chinese)
├── data/
│   ├── raw/                   downloaded data; each source has a download_log.json (URL, date, size)
│   └── processed/             station layers and study area (GeoPackage)
└── outputs/                   result tables (CSV) and figures
    ├── group/                 core indicators and robustness used in the report
    └── figures/group_en/      figures used in the report
```

## Method

Node–Place model within the Shenzhen Metro network (351 stations).
- **Node** (station): rail lines, adjacent stations, stations within 5 stops, mean network distance (OpenStreetMap route relations).
- **Place** (area): population density (WorldPop 2020), built-up share (GHSL 2020), log POI count and POI entropy over 14 categories (Shenzhen POI dataset, figshare).
- **Study area**: the five project parcels (Qianhai International Hub Center, Qianhai Depot, Longhai Jiayuan, Fund Town, Qianhai Shidai) buffered by 500 m; all other stations are represented by 500 m circles.
- Indicators are min–max normalized over the network, averaged with equal weights and converted to percentiles; imbalance D = Node percentile − Place percentile.
- Robustness: 16 alternative settings and 5,000 random weightings.

**Result:** Node percentile 98.9 (rank 5 of 351), Place percentile 16.5, D = +82.4 (rank 2 of 351, after Hongshuwan South): an unbalanced node.

## How to run

Install [uv](https://docs.astral.sh/uv/), then from this folder:

```
uv sync
uv run python scripts/04_ghsl_built.py           # GHSL built-up surface
uv run python scripts/17_ghsl_growth.py          # building volume 2010-2020
uv run python scripts/07_citywide_node_place.py  # Node, population, built-up for all 351 stations
uv run python scripts/09_citywide_poi.py         # POI count and entropy, final Place index
uv run python scripts/11_osm_facts.py            # facts counted from OSM (high-rises, construction land)
uv run python scripts/12_study_area.py           # Qianhaiwan study area (boundary + 500 m)
uv run python scripts/13_reach.py                # network reach from Qianhaiwan station
uv run python scripts/21_group_core.py           # core indicators, robustness, high-Node station group
uv run python scripts/15_report_figures.py en group   # report figures (outputs/figures/group_en/)
```

All of these were tested offline and reproduce the CSVs in `outputs/`.

## Scripts

| Script | What it does | Main output |
|---|---|---|
| `00_download_osm.py`, `06_download_network.py` | Download OSM features and the metro network (only needed to fetch the data again) | `data/raw/osm/` |
| `01_download_worldpop.py` | Download WorldPop 2020 and clip to Shenzhen (only needed to fetch again) | `data/raw/worldpop/` |
| `04_ghsl_built.py`, `17_ghsl_growth.py` | GHSL built-up surface and building volume | `outputs/ghsl_*.csv` |
| `07_citywide_node_place.py` | Node and Place indicators for all 351 stations | `outputs/citywide_node_place.csv` |
| `09_citywide_poi.py` | POI indicators and final Node–Place indices | `outputs/citywide_node_place_poi.csv`, `outputs/poi_by_class.csv` |
| `11_osm_facts.py` | Facts counted from OSM | `outputs/osm_facts.csv` |
| `12_study_area.py` | Study area and its Place indicators | `outputs/study_area_indicators.csv`, `data/processed/study_area.gpkg` |
| `13_reach.py` | Stations reachable from Qianhaiwan | `outputs/reach_*.csv` |
| `21_group_core.py` | Core indicators with network median and percentile; 17 alternative calculations; 5,000 random weightings; high-Node group | `outputs/group/` |
| `15_report_figures.py` | Figures (`en group` = report version; `en`, `zh` = earlier versions) | `outputs/figures/` |
| `common.py`, `config.py` | Shared functions, paths and parameters | — |

Earlier exploration (runs, but not used in the final report): `02` and `05` (two-station analysis), `10` (robustness with station circles), `14` (alternative definitions).

## Notes on the data

- WorldPop is a modelled estimate; it could not be checked against official population data at the study-area scale.
- The Shenzhen POI dataset (figshare) does not state its original provider; the uploader labels it CC BY 4.0.
- No ridership, employment or floor-area data exist for the study area. Such numbers in the report come from news, government pages and reports listed in `DATA_SOURCES_shenzhen_zh.md` (section 3).
- Numbers marked "calculated" in the report are derived from registered source values; the calculations are logged in `DATA_SOURCES_shenzhen_zh.md` (section 7, 2026-12-08).
