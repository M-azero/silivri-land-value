# Data dictionary: regression_dataset.csv and value_points (gpkg / shp)

One row per land listing (parcel), 300 rows, İstanbul / Silivri. Coordinates: WGS84 (`latitude`, `longitude`) and WGS 84 / UTM zone 35N, EPSG:32635 (`x`, `y`, metres).

Location features are read from the 30 m feature rasters in `data/layers/features/` at the parcel centroid (buffer means are computed on the raster before sampling). The same rasters are used by the web application to compute features for any location.

| Column | SHP name | Unit | Source | Date | Resolution / method | Description |
|---|---|---|---|---|---|---|
| `listing_id` | id | - | this project | - | - | anonymous listing id (L001 = oldest); the İlan No and URL are kept in the private report appendix |
| `ilan_tarihi` | ilan_tarih | date | listing | 2026 | - | İlan Tarihi, date the listing was published |
| `latitude` | lat | degree | TKGM parcel geometry shown on the listing map | - | - | parcel centroid latitude, WGS84 |
| `longitude` | lon | degree | TKGM parcel geometry shown on the listing map | - | - | parcel centroid longitude, WGS84 |
| `x` | x | m | computed | - | - | parcel centroid easting, UTM 35N (EPSG:32635) |
| `y` | y | m | computed | - | - | parcel centroid northing, UTM 35N (EPSG:32635) |
| `fiyat_tl` | fiyat_tl | TL | listing | 2026 | - | asking price |
| `m2` | m2 | m² | listing | 2026 | - | parcel area (for Hisseli Tapu: the share being sold) |
| `unit_tl_m2` | unit_tl_m2 | TL/m² | computed | 2026 | - | **label**: fiyat_tl / m2 |
| `imar_durumu` | imar_durum | category | listing | 2026 | - | İmar Durumu as listed |
| `imar_grp` | imar_grp | category | computed | - | - | İmar Durumu group used by the models: bag_bahce, konut, tarla, ticari, villa |
| `tapu_durumu` | tapu_durum | category | listing | 2026 | - | Tapu Durumu: Müstakil Tapulu / Hisseli Tapu |
| `dist_center_m` | d_center_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to Silivri town centre (place=town) |
| `dist_main_road_m` | d_mainrd_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to motorway / trunk / primary road (D-100, O-3, Kuzey Marmara) |
| `dist_road_m` | d_road_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest public road (residential and above) |
| `dist_motorway_jct_m` | d_mwjct_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest motorway junction (highway access) |
| `dist_coast_m` | d_coast_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the Marmara Sea coastline |
| `dist_water_m` | d_water_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to a river, stream, lake or reservoir |
| `dist_school_m` | d_school_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest school / kindergarten / university |
| `dist_hospital_m` | d_hosp_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest hospital or clinic |
| `dist_park_m` | d_park_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest park, playground or recreation ground |
| `dist_bus_stop_m` | d_bus_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest bus stop (public transport) |
| `dist_station_m` | d_stat_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest rail station, bus terminal or ferry terminal (rail / metro access) |
| `dist_industrial_m` | d_indus_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest industrial area |
| `dist_settlement_m` | d_settl_m | m | OpenStreetMap contributors (Overpass API extract, 2026-12-21) | 2026-12-21 | 30 m Euclidean distance raster | distance to the nearest village / neighbourhood centre |
| `elevation_m` | elev_m | m | Copernicus DEM GLO-30 (ESA) | 2011-2015 (release 2021) | 30 m | terrain elevation |
| `slope_deg` | slope_deg | degree | Copernicus DEM GLO-30 (ESA) | 2011-2015 (release 2021) | 30 m, mean within 100 m | terrain slope |
| `ndvi_100m` | ndvi | index (-1..1) | Sentinel-2 L2A, summer 2026 median | 2026-07-20 … 2026-09-05 (4 dates) | 10 m bands, mean within 100 m | NDVI = (B8-B4)/(B8+B4), vegetation |
| `ndbi_100m` | ndbi | index (-1..1) | Sentinel-2 L2A, summer 2026 median | 2026-07-20 … 2026-09-05 (4 dates) | 20 m bands, mean within 100 m | NDBI = (B11-B8)/(B11+B8), built-up |
| `mndwi_100m` | mndwi | index (-1..1) | Sentinel-2 L2A, summer 2026 median | 2026-07-20 … 2026-09-05 (4 dates) | 20 m bands, mean within 100 m | MNDWI = (B3-B11)/(B3+B11), water / moisture |
| `built_share_250m` | built | share (0-1) | ESA WorldCover 2021 v200 | 2021 | 10 m, share within 250 m | share of built-up land cover |
| `tree_share_250m` | tree | share (0-1) | ESA WorldCover 2021 v200 | 2021 | 10 m, share within 250 m | share of tree cover |
| `crop_share_250m` | crop | share (0-1) | ESA WorldCover 2021 v200 | 2021 | 10 m, share within 250 m | share of cropland |
| `ghs_built_500m` | ghs_built | share (0-1) | ESA WorldCover 2021 v200 | 2021 | 10 m, share within 500 m | built-up share within 500 m |
| `built_change_500m` | built_chg | index change | Sentinel-2 L2A summer 2018 and summer 2026 medians | 2018-06-12 … 2018-08-31 and 2026-07-20 … 2026-09-05 | 20 m, mean within 500 m | NDBI 2026 minus NDBI 2018 (new construction) |
| `log_area_m2` | log_area | log10(m²) | listing | 2026 | - | log10 of the advertised parcel area |
| `hisseli` | hisseli | 0/1 | listing | 2026 | - | 1 = Hisseli Tapu (share of a parcel), 0 = Müstakil Tapulu |
| `emsal` | emsal | ratio | listing, else approved zoning plan | 2026 | - | Kaks (Emsal); blank = no zoning plan |
| `gabari_m` | gabari_m | m | listing, else approved zoning plan | 2026 | - | Gabari (max. building height); blank = not defined |
| `imar_bag_bahce` | imar_bag_b | 0/1 | listing | 2026 | - | İmar Durumu group = bag_bahce (baseline: tarla) |
| `imar_konut` | imar_konut | 0/1 | listing | 2026 | - | İmar Durumu group = konut (baseline: tarla) |
| `imar_villa` | imar_villa | 0/1 | listing | 2026 | - | İmar Durumu group = villa (baseline: tarla) |
| `imar_ticari` | imar_ticar | 0/1 | listing | 2026 | - | İmar Durumu group = ticari (baseline: tarla) |

Blank `emsal` / `gabari_m`: the plot has no zoning plan (mostly tarla) or the value is not defined; the tree models treat it as missing.
