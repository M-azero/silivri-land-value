"""Join all features to the listing points -> regression dataset, value_points layers and data dictionary."""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import CRS, DATA, LAYERS, PRIVATE
from .features import (IMAR_GROUPS, PARCEL_FEATURES, all_features, catalogue, location_feature_names)

LISTINGS = PRIVATE / "listings_300" / "value_points.csv"
PUBLIC_ID_COLS = ["listing_id", "ilan_tarihi", "latitude", "longitude", "x", "y"]
PUBLIC_AD_COLS = ["fiyat_tl", "m2", "unit_tl_m2", "imar_durumu", "imar_grp", "tapu_durumu", "emsal", "gabari_m"]


def load_listings() -> gpd.GeoDataFrame:
    df = pd.read_csv(LISTINGS, encoding="utf-8-sig", dtype={"ilan_no": str, "ada": str, "parsel": str})
    df = df.rename(columns={"kaks_emsal": "emsal", "lat": "latitude", "lon": "longitude"})
    df["imar_grp"] = df["imar_durumu"].map(IMAR_GROUPS).fillna("tarla")
    df = df.sort_values(["ilan_tarihi", "ilan_no"]).reset_index(drop=True)
    df["listing_id"] = [f"L{i + 1:03d}" for i in range(len(df))]       # public, anonymous id
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326")
    utm = gdf.to_crs(CRS)
    gdf["x"], gdf["y"] = utm.geometry.x.round(2), utm.geometry.y.round(2)
    return gdf


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    gdf = load_listings()
    feats = all_features(gdf, gdf["x"].values, gdf["y"].values)
    feats = feats.astype(float).round({c: (0 if c.startswith("dist_") else 2 if c in ("elevation_m", "slope_deg")
                                           else 4) for c in feats.columns})
    missing = feats[location_feature_names()].isna().sum()
    assert missing.sum() == 0, f"location features missing at some points: {missing[missing > 0]}"
    # parcel features already in the listing table (emsal, gabari_m) are taken from the features frame
    full = pd.concat([gdf.drop(columns=["geometry"]).drop(columns=["emsal", "gabari_m"]), feats], axis=1)
    full["emsal"], full["gabari_m"] = feats["emsal"], feats["gabari_m"]
    feat_cols = list(feats.columns)

    # ---- private (report appendix): keeps ilan_no and URL
    priv_cols = ["ilan_no", "url"] + PUBLIC_ID_COLS + [c for c in PUBLIC_AD_COLS if c not in ("emsal", "gabari_m")] \
        + ["mahalle"] + feat_cols
    full[priv_cols].to_csv(PRIVATE / "regression_dataset_full.csv", index=False, encoding="utf-8-sig")
    gpd.GeoDataFrame(full[priv_cols], geometry=gpd.points_from_xy(full.longitude, full.latitude), crs="EPSG:4326") \
        .to_file(PRIVATE / "value_points_full.gpkg", layer="value_points", driver="GPKG")
    # the listing references for the report's private appendix (İlan No and URL per public listing_id)
    full[["listing_id", "ilan_no", "ilan_tarihi", "mahalle", "imar_durumu", "m2", "fiyat_tl", "url"]] \
        .to_csv(PRIVATE / "report_appendix_listings.csv", index=False, encoding="utf-8-sig")

    # ---- public: only what the model needs (coordinates, price, m², imar, tapu, date + features)
    pub_cols = PUBLIC_ID_COLS + [c for c in PUBLIC_AD_COLS if c not in ("emsal", "gabari_m")] + feat_cols
    pub = full[pub_cols].copy()
    pub.to_csv(DATA / "regression_dataset.csv", index=False, encoding="utf-8")
    # value_points.csv: the listing points with only the ad variables the model needs (no İlan No, URL or title)
    vp_cols = [c for c in PUBLIC_ID_COLS if c not in ("x", "y")] + PUBLIC_AD_COLS
    full[vp_cols].to_csv(DATA / "value_points.csv", index=False, encoding="utf-8-sig")
    pts = gpd.GeoDataFrame(pub, geometry=gpd.points_from_xy(pub.longitude, pub.latitude), crs="EPSG:4326")
    pts.to_file(DATA / "value_points.gpkg", layer="value_points", driver="GPKG")
    shp_dir = DATA / "shp"
    shp_dir.mkdir(exist_ok=True)
    for p in shp_dir.glob("value_points.*"):
        p.unlink()
    pts.rename(columns=_shp_names(pts.columns)).to_file(shp_dir / "value_points.shp", encoding="utf-8")
    (shp_dir / "field_names.json").write_text(json.dumps(_shp_names(pts.columns), indent=1), encoding="utf-8")
    return full, pub


def _shp_names(cols) -> dict:
    out, used = {}, set()
    for c in cols:
        if c == "geometry":
            continue
        s = (c.replace("dist_", "d_").replace("_share", "").replace("_density", "").replace("_change", "_chg")
              .replace("motorway_jct", "mwjct").replace("settlement", "settl").replace("industrial", "indus")
              .replace("hospital", "hosp").replace("bus_stop", "bus").replace("station", "stat")
              .replace("_250m", "").replace("_100m", "").replace("_500m", "").replace("main_road", "mainrd")
              .replace("elevation", "elev").replace("ilan_tarihi", "ilan_tarih").replace("imar_durumu", "imar_durum")
              .replace("tapu_durumu", "tapu_durum").replace("log_area_m2", "log_area").replace("longitude", "lon")
              .replace("latitude", "lat").replace("listing_id", "id"))[:10]
        while s in used:
            s = s[:9] + str(len(used) % 10)
        used.add(s)
        out[c] = s
    return out


def write_data_dictionary(pub: pd.DataFrame) -> None:
    meta = json.loads((LAYERS / "layer_sources.json").read_text(encoding="utf-8"))
    ghsl_used = "ghsl" in meta
    cat = catalogue(ghsl_used)
    s2 = meta.get("sentinel2_2026", {})
    s2_18 = meta.get("sentinel2_2018", {})
    shp = _shp_names(pub.columns)
    lines = [
        "# Data dictionary: regression_dataset.csv and value_points (gpkg / shp)",
        "",
        "One row per land listing (parcel), 300 rows, İstanbul / Silivri. Coordinates: WGS84 (`latitude`, `longitude`) "
        "and WGS 84 / UTM zone 35N, EPSG:32635 (`x`, `y`, metres).",
        "",
        "Location features are read from the 30 m feature rasters in `data/layers/features/` at the parcel centroid "
        "(buffer means are computed on the raster before sampling). The same rasters are used by the web application "
        "to compute features for any location.",
        "",
        "| Column | SHP name | Unit | Source | Date | Resolution / method | Description |",
        "|---|---|---|---|---|---|---|",
    ]
    base = {
        "listing_id": ("-", "this project", "-", "-", "anonymous listing id (L001 = oldest); the İlan No and URL are kept in the private report appendix"),
        "ilan_tarihi": ("date", "listing", "2026", "-", "İlan Tarihi, date the listing was published"),
        "latitude": ("degree", "TKGM parcel geometry shown on the listing map", "-", "-", "parcel centroid latitude, WGS84"),
        "longitude": ("degree", "TKGM parcel geometry shown on the listing map", "-", "-", "parcel centroid longitude, WGS84"),
        "x": ("m", "computed", "-", "-", "parcel centroid easting, UTM 35N (EPSG:32635)"),
        "y": ("m", "computed", "-", "-", "parcel centroid northing, UTM 35N (EPSG:32635)"),
        "fiyat_tl": ("TL", "listing", "2026", "-", "asking price"),
        "m2": ("m²", "listing", "2026", "-", "parcel area (for Hisseli Tapu: the share being sold)"),
        "unit_tl_m2": ("TL/m²", "computed", "2026", "-", "**label**: fiyat_tl / m2"),
        "imar_durumu": ("category", "listing", "2026", "-", "İmar Durumu as listed"),
        "imar_grp": ("category", "computed", "-", "-", "İmar Durumu group used by the models: " + ", ".join(sorted(set(IMAR_GROUPS.values())))),
        "tapu_durumu": ("category", "listing", "2026", "-", "Tapu Durumu: Müstakil Tapulu / Hisseli Tapu"),
    }
    for c in pub.columns:
        if c in base:
            u, src, date, res, desc = base[c]
        elif c in cat:
            u, src, res, desc = cat[c]
            if "2018" in src and s2 and s2_18:
                d26, d18 = sorted(s2["dates"]), sorted(s2_18["dates"])
                date = f"{d18[0]} … {d18[-1]} and {d26[0]} … {d26[-1]}"
            elif "Sentinel-2" in src and s2:
                d = sorted(s2.get("dates", []))
                date = f"{d[0]} … {d[-1]} ({len(d)} dates)" if d else "2026"
            elif "OpenStreetMap" in src:
                date = "2026-12-21"
            elif "WorldCover" in src:
                date = "2021"
            elif "DEM" in src:
                date = "2011-2015 (release 2021)"
            elif "GHSL" in src:
                date = "2015 / 2025"
            else:
                date = "-"
        elif c in PARCEL_FEATURES:
            u, src, res, desc = PARCEL_FEATURES[c]
            date = "2026"
        else:
            u, src, date, res, desc = "-", "-", "-", "-", c
        lines.append(f"| `{c}` | {shp.get(c, c)} | {u} | {src} | {date} | {res} | {desc} |")
    lines += ["", "Blank `emsal` / `gabari_m`: the plot has no zoning plan (mostly tarla) or the value is not defined; "
              "the tree models treat it as missing.", ""]
    (DATA / "data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")
