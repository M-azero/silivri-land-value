"""Write README.md from config/project.yml (names, links) and the results in outputs/tables.

Run after editing config/project.yml:  python scripts/08_update_readme.py
"""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from landval.config import project  # noqa: E402

p = project()
T = ROOT / "outputs" / "tables"
members = "\n".join(f"| {m['name']} | {m['student_no']} |" for m in p["members"])
doi = p.get("zenodo_doi") or ""
badge = (f"[![DOI](https://zenodo.org/badge/DOI/{doi}.svg)](https://doi.org/{doi})" if doi
         else "<!-- DOI badge: add the Zenodo DOI to config/project.yml and run scripts/08_update_readme.py -->")
app = p.get("app_url") or "_(add the hosted app URL to config/project.yml)_"
gh = p.get("github_url") or ""

comp = pd.read_csv(T / "model_comparison.csv")
comp_md = comp.to_markdown(index=False)
mi = pd.read_csv(T / "morans_i.csv").iloc[0]
reg = json.loads((ROOT / "models" / "registry.json").read_text(encoding="utf-8"))[0]
shap = pd.read_csv(T / "shap_importance.csv").head(8)
grid = json.loads((T / "value_grid_summary.json").read_text(encoding="utf-8"))
_d = pd.to_datetime(pd.read_csv(ROOT / "data" / "regression_dataset.csv", usecols=["ilan_tarihi"])["ilan_tarihi"])
date_span = f"{_d.min().day} {_d.min():%B} – {_d.max().day} {_d.max():%B %Y}"
# the dated Sentinel-2 RGB screenshot made in Google Earth Engine (gee/ script), if it has been added
_gee = sorted((ROOT / "outputs" / "figures").glob("gee_sentinel2_rgb_*.png"))
gee_rgb = ""
if _gee:
    _rel = _gee[-1].relative_to(ROOT).as_posix()
    gee_rgb = (f" Recent RGB image in Google Earth Engine: {_gee[-1].stem.rsplit('_', 1)[1]} "
               f"([{_rel}]({_rel}), made with `gee/sentinel2_rgb_and_features.js`).")
meta = json.loads((ROOT / "data" / "layers" / "layer_sources.json").read_text(encoding="utf-8"))
s2 = meta["sentinel2_2026"]

readme = f"""# {p['title']}

{badge}

**Course:** {p['course']}<br>
**Supervisor: {p['supervisor']}**<br>
**Hosted web GIS application:** {app}{('<br>' + chr(10) + '**GitHub repository:** ' + gh) if gh else ''}{('<br>' + chr(10) + '**Zenodo DOI:** [' + doi + '](https://doi.org/' + doi + ')') if doi else ''}

| Group member | Student number |
|---|---|
{members}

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
| Spatial autocorrelation | Global Moran's I = **{mi['morans_I']:.3f}** (z = {mi['z_score']:.1f}, p = {mi['p_value_perm']}), LISA: {mi.get('lisa_High-High', 0)} High-High, {mi.get('lisa_Low-Low', 0)} Low-Low listings |
| Best model | **{reg['model_name']}**: nested spatial-CV R² = **{reg['cv']['R2']:.2f}**, RMSE = **{reg['cv']['RMSE_TL_m2']:,.0f} TL/m²**, MAPE = {reg['cv']['MAPE_pct']:.0f} % |
| Value maps | 30 m grid over 859 km² (954,210 cells); price index with study-area median = 100; mahalle index |

### Model comparison (spatial block cross-validation, 3 km blocks, 5 folds)

{comp_md}

Models: Random Forest, XGBoost and LightGBM on log(TL/m²); a ridge regression baseline; and three hybrids
(*Ridge + … residuals*) in which the tree ensemble is fitted to the residuals of the ridge model, so the linear part
carries the broad trends and can extrapolate to rare, expensive zoning types while the trees add non-linear effects.
*default* = library defaults; *tuned* = best of 20 random hyper-parameter settings on the spatial folds;
*nested CV* = hyper-parameters tuned inside each training fold (unbiased estimate, used to pick the model).
R², RMSE, MAE and MAPE on TL/m²; *R² log* on log(TL/m²).

### Most important features (mean |SHAP|, best model)

{shap.round(4).to_markdown(index=False)}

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
  {date_span}). Following the course rules, the repository publishes only the variables the model
  needs (coordinates, price, m², imar, tapu, date). The listing numbers (İlan No) and URLs are in the private report appendix.
* **OpenStreetMap** (© OpenStreetMap contributors, ODbL), extract of 21 December 2026.
* **Sentinel-2 L2A** (Copernicus/ESA): summer 2026 median of {len(s2['dates'])} dates ({', '.join(sorted(s2['dates']))}) and summer 2018 median; pipeline RGB image {meta['sentinel2_rgb']['date']}.{gee_rgb}
* **Copernicus DEM GLO-30** (ESA), **ESA WorldCover 2021 v200** (10 m).

Full column documentation: [data/data_dictionary.md](data/data_dictionary.md).

## Citation

{p['title']}. {', '.join(m['name'] for m in p['members'])}. Supervisor: {p['supervisor']}. {p['course']}, 2026. {('DOI: ' + doi) if doi else ''}

License: MIT (code). Data layers keep the licences of their sources.
"""
(ROOT / "README.md").write_text(readme, encoding="utf-8")
print("README.md written")

# .zenodo.json: Zenodo reads it when a GitHub release is archived, so the authors come from the same config.
def zenodo_name(name: str) -> str:
    parts = name.split()
    return name if len(parts) < 2 or name.startswith("Student Name") else f"{parts[-1]}, {' '.join(parts[:-1])}"

zen_path = ROOT / ".zenodo.json"
zen = json.loads(zen_path.read_text(encoding="utf-8"))
zen["title"] = p["title"]
zen["creators"] = [{"name": zenodo_name(m["name"]), "affiliation": "Karabük University"} for m in p["members"]]
zen["description"] = (
    "<p>GIS and machine-learning land value (TL/m²) estimation for Silivri, İstanbul: 300 land listings, "
    "23 location features (OpenStreetMap, Sentinel-2, Copernicus DEM, ESA WorldCover), spatial autocorrelation "
    "analysis, Random Forest, XGBoost, LightGBM, a ridge baseline and ridge + tree hybrids compared with nested "
    f"spatial block cross-validation (best: {reg['model_name']}), SHAP, 30 m land value and price index maps, "
    "and a Streamlit web GIS decision-support application.</p>"
    f"<p>Course: {p['course']}.</p><p>Supervisor: {p['supervisor']}</p>")
zen_path.write_text(json.dumps(zen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("wrote", zen_path.name)
