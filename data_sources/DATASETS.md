# Datasets and sources (Shenzhen Qianhaiwan)

Two kinds of sources are used:

1. **Datasets** downloaded and processed by the scripts (below). Each folder in `data/raw/` has a `download_log.json` with the exact URL, download time and file size.
2. **Facts** (project figures, dates, prices, ridership, policy) from reports, government pages and news. Each fact has a registry ID in `DATA_SOURCES_shenzhen_zh.md` with the original quote and page:
   - section 3.1: #1–#49 (original read)
   - section 3.4: S#1–S#18 (social and travel context)
   - section 3.5: P1–P25 (supplementary figures)
   - section 3.6: G1–G21 (framework literature)
   - section 3.2 lists unverified claims that are **not** used; section 3.3 lists conflicts between sources and which one was chosen.

   `references.csv` maps each ID to its full citation. The registry is written in Chinese, but quotes are kept in their original language and every entry gives its URL or document and page.

## Datasets

| Dataset | Version / date | Used for | Address | Folder |
|---|---|---|---|---|
| OpenStreetMap, Overpass API | Data as of 19–20 Nov 2026 | Metro network (351 stations); buildings, roads, construction land | https://overpass-api.de | `data/raw/osm/` |
| WorldPop population, constrained, UN-adjusted | 2020, ~100 m | Population density | https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/2020/BSGM/CHN/chn_ppp_2020_UNadj_constrained.tif | `data/raw/worldpop/` (clipped to Shenzhen) |
| GHSL R2023A (JRC) | Built-up surface 2020; building volume 2010, 2015, 2020; height 2018; 100 m | Built-up share; building volume change | https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/ (tile R7_C29) | `data/raw/ghsl/` (clipped `.tif`) |
| Shenzhen POI dataset (figshare) | 919,870 records, mostly June 2022 – June 2023; uploader licence CC BY 4.0, original provider not stated | POI count, POI entropy | https://doi.org/10.6084/m9.figshare.30069094.v1 | `data/raw/poi/figshare_30069094/POI/` (22 CSVs) |

## Not included

Only the original download archives are left out; their contents that the analysis reads are included.

| File | Size | Source |
|---|---|---|
| `poi/figshare_30069094/project_data.zip` (archive of the 22 POI CSVs) | 409 MB | https://figshare.com/articles/dataset/project_data_zip/30069094 |
| `ghsl/*.zip` (7 global tiles) | 2.5–24 MB each | exact URLs in `data/raw/ghsl/download_log.json` |
