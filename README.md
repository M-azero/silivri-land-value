# A GIS and ML-Based Land Parcel Valuation System for Decision Support (Silivri, İstanbul)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25493271.svg)](https://doi.org/10.5281/zenodo.25493271)

**Course:** CME434 Geographic Information Systems, Karabük University<br>
**Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**<br>
**Hosted web GIS application:** https://silivri-land-value-yhc3iudzkfvhtifd2jknb6.streamlit.app<br>
**GitHub repository:** https://github.com/M-azero/silivri-land-value<br>
**Zenodo DOI:** [10.5281/zenodo.25493271](https://doi.org/10.5281/zenodo.25493271)

| Group member | Student number |
|---|---|
| Mohammed Shahrah | 2110213596 |
| OSAMAH AL-KUBATI | 2110213617 |
| JABER SWAID | 2010205584 |

> The values produced by this project are statistical estimates for guidance only. They are **not an official appraisal**.

---

## What it does

The system estimates land value (**TL/m²**) anywhere in **Silivri (İstanbul)** from 300 *Satılık Arsa* listings
(June–December 2026), 23 location features and 8 parcel features, and serves the results in a web GIS
decision-support application for land buyers, appraisers, municipalities and planners.

| Step | Result |
|---|---|
| Listings | 300 land listings, collected 21 December 2026, parcel centroids from the cadastral (TKGM) parcel |
| Features | 23 location features on a 30 m grid (OpenStreetMap distances, Sentinel-2 NDVI/NDBI/MNDWI, Copernicus DEM, ESA WorldCover, built-up change) + 8 parcel features (imar, emsal, gabari, area, tapu) |
| Spatial autocorrelation | Global Moran's I = **0.487** (z = 19.2, p = 0.001), LISA: 49 High-High, 44 Low-Low listings |
| Best model | **Ridge + RF residuals**: nested spatial-CV R² = **0.86**, RMSE = **2,364 TL/m²**, MAPE = 33 % |
| Value maps | 30 m grid over 859 km² (954,210 cells); price index with study-area median = 100; mahalle index |

### Model comparison (spatial block cross-validation, 3 km blocks, 5 folds)

| Model                      |   R² (default) |   RMSE TL/m² (default) |   R² (tuned) |   RMSE TL/m² (tuned) |   R² (nested CV) |   RMSE TL/m² (nested CV) |   MAE TL/m² (nested CV) |   MAPE % (nested CV) |   R² log scale (nested CV) |
|:---------------------------|---------------:|-----------------------:|-------------:|---------------------:|-----------------:|-------------------------:|------------------------:|---------------------:|---------------------------:|
| Random Forest              |          0.752 |                   3102 |        0.755 |                 3081 |            0.754 |                     3088 |                    1618 |                 37.6 |                      0.742 |
| XGBoost                    |          0.752 |                   3101 |        0.752 |                 3101 |            0.737 |                     3190 |                    1675 |                 37.8 |                      0.742 |
| LightGBM                   |          0.742 |                   3160 |        0.755 |                 3080 |            0.702 |                     3397 |                    1770 |                 38   |                      0.733 |
| Linear (Ridge) baseline    |          0.854 |                   2381 |        0.854 |                 2381 |            0.854 |                     2381 |                    1468 |                 35.6 |                      0.775 |
| Ridge + RF residuals       |          0.854 |                   2378 |        0.86  |                 2327 |            0.856 |                     2364 |                    1443 |                 33.2 |                      0.793 |
| Ridge + XGBoost residuals  |          0.83  |                   2570 |        0.86  |                 2331 |            0.851 |                     2404 |                    1455 |                 31.7 |                      0.797 |
| Ridge + LightGBM residuals |          0.846 |                   2440 |        0.86  |                 2328 |            0.838 |                     2506 |                    1510 |                 33.3 |                      0.785 |

Models: Random Forest, XGBoost and LightGBM on log(TL/m²); a ridge regression baseline; and three hybrids
(*Ridge + … residuals*) in which the tree ensemble is fitted to the residuals of the ridge model, so the linear part
carries the broad trends and can extrapolate to rare, expensive zoning types while the trees add non-linear effects.
*default* = library defaults; *tuned* = best of 20 random hyper-parameter settings on the spatial folds;
*nested CV* = hyper-parameters tuned inside each training fold (unbiased estimate, used to pick the model).
R², RMSE, MAE and MAPE on TL/m²; *R² log* on log(TL/m²).

### Most important features (mean |SHAP|, best model)

| feature             |   mean_abs_shap |
|:--------------------|----------------:|
| log_area_m2         |          0.2107 |
| imar_villa          |          0.1525 |
| imar_konut          |          0.1351 |
| dist_coast_m        |          0.1306 |
| hisseli             |          0.1214 |
| dist_station_m      |          0.1052 |
| ghs_built_500m      |          0.0986 |
| dist_motorway_jct_m |          0.0817 |

---

## Repository structure

```
app/                  Streamlit web GIS application (streamlit run app/streamlit_app.py)
  views/              one file per page
config/project.yml    title, group members, supervisor, links (shown on every page)
data/
  regression_dataset.csv        one row per listing: id, coordinates, x/y (UTM 35N), unit_tl_m2 label, all features
  value_points.csv              listing points: id, date, coordinates, price, m², unit price, imar, tapu, emsal, gabari
  value_points.gpkg, shp/       the same points with all attributes and features
  data_dictionary.md            name, unit, source, date and resolution of every column
  layers/                       backend layers: osm.gpkg (vector), features/*.tif (30 m rasters), land_mask.tif
gee/                  Google Earth Engine script (Sentinel-2 RGB figure with date, same features in GEE)
models/               trained models (model_v*.joblib) and registry.json
notebooks/            01–05 analysis walkthrough with outputs
outputs/              figures, tables, 30 m value / index grids, LISA layer
scripts/              01–08 reproducible pipeline
src/landval/          library: grid, OSM, remote sensing, features, dataset, spatial statistics, models, prediction
tests/                smoke test of every app page
```

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/01_download_osm.py          # district, mahalle and OSM layers (Overpass API)
python scripts/02_download_rs.py           # DEM, WorldCover, Sentinel-2 composites, RGB figure
python scripts/03_build_feature_rasters.py # 30 m feature rasters
python scripts/04_build_dataset.py         # needs the private listing file (see Data)
python scripts/05_spatial_autocorrelation.py
python scripts/06_train_models.py          # ~15 min: tuning + nested spatial CV + SHAP
python scripts/07_predict_map.py
streamlit run app/streamlit_app.py
```

The app needs only `data/`, `models/`, `outputs/` and `config/`: all features are computed locally from the stored
layers, and no external API is called while it runs. The online basemap is an optional background layer.

## Data

* **Listings:** publicly visible *Satılık Arsa* listings in Silivri, collected 21 December 2026 (listing dates
  2 June – 20 December 2026). Following the course rules, the repository publishes only the variables the model
  needs (coordinates, price, m², imar, tapu, date). The listing numbers (İlan No) and URLs are in the private report appendix.
* **OpenStreetMap** (© OpenStreetMap contributors, ODbL), extract of 21 December 2026.
* **Sentinel-2 L2A** (Copernicus/ESA): summer 2026 median of 4 dates (2026-07-20, 2026-07-27, 2026-08-06, 2026-09-05) and summer 2018 median; pipeline RGB image 2026-09-05. Recent RGB image in Google Earth Engine: 2026-12-17 ([outputs/figures/gee_sentinel2_rgb_2026-12-17.png](outputs/figures/gee_sentinel2_rgb_2026-12-17.png), made with `gee/sentinel2_rgb_and_features.js`).
* **Copernicus DEM GLO-30** (ESA), **ESA WorldCover 2021 v200** (10 m).

Full column documentation: [data/data_dictionary.md](data/data_dictionary.md).

## Citation

A GIS and ML-Based Land Parcel Valuation System for Decision Support (Silivri, İstanbul). Mohammed Shahrah, OSAMAH AL-KUBATI, JABER SWAID. Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab. CME434 Geographic Information Systems, Karabük University, 2026. DOI: 10.5281/zenodo.25493271

License: MIT (code). Data layers keep the licences of their sources.
