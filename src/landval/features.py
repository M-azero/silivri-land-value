"""Feature layers (30 m rasters stored in data/layers/features) and feature extraction for any location.

Location features are read from the stored rasters, so the web app can compute them for any point without
calling an external service. Parcel features (imar, emsal, gabari, area, tapu) come from the listing or the user.
"""
from __future__ import annotations

from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt

from .config import LAYERS, RAW
from .grid import (focal_mean, padded_grid, read, sample, study_grid, transform, write)

FEAT_DIR = LAYERS / "features"
FEAT_DIR.mkdir(parents=True, exist_ok=True)
RS_DIR = RAW / "rs"
OSM = LAYERS / "osm.gpkg"

OSM_SRC = "OpenStreetMap contributors (Overpass API extract, 2026-12-21)"

# ----------------------------------------------------------------------------- feature catalogue
# name: (unit, source, resolution / method, description)
LOCATION_FEATURES = {
    "dist_center_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to Silivri town centre (place=town)"),
    "dist_main_road_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to motorway / trunk / primary road (D-100, O-3, Kuzey Marmara)"),
    "dist_road_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest public road (residential and above)"),
    "dist_motorway_jct_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest motorway junction (highway access)"),
    "dist_coast_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the Marmara Sea coastline"),
    "dist_water_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to a river, stream, lake or reservoir"),
    "dist_school_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest school / kindergarten / university"),
    "dist_hospital_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest hospital or clinic"),
    "dist_park_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest park, playground or recreation ground"),
    "dist_bus_stop_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest bus stop (public transport)"),
    "dist_station_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest rail station, bus terminal or ferry terminal (rail / metro access)"),
    "dist_industrial_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest industrial area"),
    "dist_settlement_m": ("m", OSM_SRC, "30 m Euclidean distance raster", "distance to the nearest village / neighbourhood centre"),
    "elevation_m": ("m", "Copernicus DEM GLO-30 (ESA)", "30 m", "terrain elevation"),
    "slope_deg": ("degree", "Copernicus DEM GLO-30 (ESA)", "30 m, mean within 100 m", "terrain slope"),
    "ndvi_100m": ("index (-1..1)", "Sentinel-2 L2A, summer 2026 median", "10 m bands, mean within 100 m", "NDVI = (B8-B4)/(B8+B4), vegetation"),
    "ndbi_100m": ("index (-1..1)", "Sentinel-2 L2A, summer 2026 median", "20 m bands, mean within 100 m", "NDBI = (B11-B8)/(B11+B8), built-up"),
    "mndwi_100m": ("index (-1..1)", "Sentinel-2 L2A, summer 2026 median", "20 m bands, mean within 100 m", "MNDWI = (B3-B11)/(B3+B11), water / moisture"),
    "built_share_250m": ("share (0-1)", "ESA WorldCover 2021 v200", "10 m, share within 250 m", "share of built-up land cover"),
    "tree_share_250m": ("share (0-1)", "ESA WorldCover 2021 v200", "10 m, share within 250 m", "share of tree cover"),
    "crop_share_250m": ("share (0-1)", "ESA WorldCover 2021 v200", "10 m, share within 250 m", "share of cropland"),
    "ghs_built_500m": ("share (0-1)", "JRC GHSL GHS-BUILT-S R2023A, epoch 2025", "100 m, mean within 500 m", "built-up surface share"),
    "built_change_500m": ("share change", "JRC GHSL GHS-BUILT-S R2023A, 2015 -> 2025", "100 m, mean within 500 m", "change in built-up share 2015-2025 (urban growth)"),
    "pop_density_500m": ("persons / km²", "JRC GHSL GHS-POP R2023A, epoch 2025", "100 m, mean within 500 m", "resident population density"),
}
# fallback when the GHSL server is not reachable
GHSL_FALLBACK = {
    "ghs_built_500m": ("share (0-1)", "ESA WorldCover 2021 v200", "10 m, share within 500 m", "built-up share within 500 m"),
    "built_change_500m": ("index change", "Sentinel-2 L2A summer 2018 and summer 2026 medians", "20 m, mean within 500 m", "NDBI 2026 minus NDBI 2018 (new construction)"),
}

IMAR_GROUPS = {                       # listing İmar Durumu -> model group
    "Tarla": "tarla", "Arazi": "tarla", "Çiftlik": "tarla", "Muhtelif Arsa": "tarla",
    "Bağ & Bahçe": "bag_bahce", "Zeytinlik": "bag_bahce",
    "Konut İmarlı": "konut", "Toplu Konut İçin": "konut", "Ada": "konut",
    "Villa İmarlı": "villa",
    "Ticari İmarlı": "ticari", "Sanayi İmarlı": "ticari", "Konut+Ticaret Alanı": "ticari",
    "Depo, Antrepo İzinli": "ticari", "Turizm İmarlı": "ticari",
}
IMAR_LEVELS = ["tarla", "bag_bahce", "konut", "villa", "ticari"]
PARCEL_FEATURES = {
    "log_area_m2": ("log10(m²)", "listing", "-", "log10 of the advertised parcel area"),
    "hisseli": ("0/1", "listing", "-", "1 = Hisseli Tapu (share of a parcel), 0 = Müstakil Tapulu"),
    "emsal": ("ratio", "listing, else approved zoning plan", "-", "Kaks (Emsal); blank = no zoning plan"),
    "gabari_m": ("m", "listing, else approved zoning plan", "-", "Gabari (max. building height); blank = not defined"),
    **{f"imar_{k}": ("0/1", "listing", "-", f"İmar Durumu group = {k} (baseline: tarla)") for k in IMAR_LEVELS[1:]},
}
MODEL_FEATURES = list(LOCATION_FEATURES) + list(PARCEL_FEATURES)


# ----------------------------------------------------------------------------- building the rasters
def _layer(name: str, g: dict):
    gdf = gpd.read_file(OSM, layer=name).to_crs(g["crs"])
    return gdf[~gdf.geometry.is_empty & gdf.geometry.notna()]


def _distance(geoms, g: dict) -> np.ndarray:
    src = rasterize(((geom, 1) for geom in geoms), out_shape=(g["height"], g["width"]), transform=transform(g),
                    fill=0, all_touched=True, dtype="uint8")
    if not src.any():
        return np.full(src.shape, np.nan, "float32")
    return distance_transform_edt(src == 0, sampling=g["res"]).astype("float32")


def _crop(arr_pad: np.ndarray, gp: dict, gs: dict) -> np.ndarray:
    c0 = int(round((gs["minx"] - gp["minx"]) / gs["res"]))
    r0 = int(round((gp["maxy"] - gs["maxy"]) / gs["res"]))
    return arr_pad[r0:r0 + gs["height"], c0:c0 + gs["width"]]


DIST_SOURCES = {
    "dist_main_road_m": ["roads_main"], "dist_road_m": ["roads_all"],
    "dist_motorway_jct_m": ["motorway_junctions"], "dist_coast_m": ["coastline"],
    "dist_water_m": ["rivers", "water_bodies"], "dist_school_m": ["schools"], "dist_hospital_m": ["hospitals"],
    "dist_park_m": ["parks"], "dist_bus_stop_m": ["bus_stops"], "dist_station_m": ["stations"],
    "dist_industrial_m": ["industrial"],
}


def build_distance_rasters() -> None:
    gp, gs = padded_grid(), study_grid()
    for feat, layers in DIST_SOURCES.items():
        geoms = pd.concat([_layer(l, gp).geometry for l in layers])
        write(FEAT_DIR / f"{feat}.tif", _crop(_distance(geoms, gp), gp, gs), gs, 0)
        print(f"{feat:22s} from {len(geoms):6d} features")
    sett = _layer("settlements", gp)
    centre = sett[(sett["name"] == "Silivri") & (sett["kind"] == "town")].geometry
    write(FEAT_DIR / "dist_center_m.tif", _crop(_distance(centre, gp), gp, gs), gs, 0)
    villages = sett[sett["kind"].isin(["town", "village", "suburb", "quarter", "neighbourhood"])].geometry
    write(FEAT_DIR / "dist_settlement_m.tif", _crop(_distance(villages, gp), gp, gs), gs, 0)


def build_rs_rasters() -> dict:
    g = study_grid()
    r = lambda n: read(RS_DIR / f"{n}.tif")
    write(FEAT_DIR / "elevation_m.tif", r("elevation"), g, 1)
    write(FEAT_DIR / "slope_deg.tif", focal_mean(r("slope"), 100), g, 2)
    for k in ("ndvi", "ndbi", "mndwi"):
        write(FEAT_DIR / f"{k}_100m.tif", focal_mean(r(f"s2_{k}_2026"), 100), g, 4)
    for k in ("built", "tree", "crop"):
        write(FEAT_DIR / f"{k}_share_250m.tif", focal_mean(r(f"wc_{k}_share"), 250), g, 3)
    used = {}
    if (RS_DIR / "ghs_built_2025.tif").exists():
        b25, b15 = r("ghs_built_2025"), r("ghs_built_2015")
        write(FEAT_DIR / "ghs_built_500m.tif", focal_mean(b25, 500), g, 4)
        write(FEAT_DIR / "built_change_500m.tif", focal_mean(b25 - b15, 500), g, 4)
        write(FEAT_DIR / "pop_density_500m.tif", focal_mean(r("ghs_pop_2025"), 500), g, 1)
        used["ghsl"] = True
    else:
        write(FEAT_DIR / "ghs_built_500m.tif", focal_mean(r("wc_built_share"), 500), g, 4)
        write(FEAT_DIR / "built_change_500m.tif", focal_mean(r("s2_ndbi_2026") - r("s2_ndbi_2018"), 500), g, 4)
        used["ghsl"] = False
    return used


def catalogue(ghsl_used: bool = True) -> dict:
    cat = dict(LOCATION_FEATURES)
    if not ghsl_used:
        cat.update(GHSL_FALLBACK)
        cat.pop("pop_density_500m", None)
    return cat


def location_feature_names() -> list[str]:
    return [n for n in LOCATION_FEATURES if (FEAT_DIR / f"{n}.tif").exists()]


# ----------------------------------------------------------------------------- reading features
@lru_cache(maxsize=1)
def feature_stack() -> dict[str, np.ndarray]:
    return {n: read(FEAT_DIR / f"{n}.tif") for n in location_feature_names()}


def location_features(x, y, overrides: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Location features for projected (UTM 35N) coordinates, sampled from the stored rasters."""
    g = study_grid()
    stack = dict(feature_stack())
    if overrides:
        stack.update(overrides)
    return pd.DataFrame({n: sample(a, g, x, y) for n, a in stack.items()})


def parcel_features(df: pd.DataFrame) -> pd.DataFrame:
    """Parcel features from columns imar_durumu (or imar_grp), m2, tapu_durumu (or hisseli), emsal, gabari_m."""
    out = pd.DataFrame(index=df.index)
    out["log_area_m2"] = np.log10(df["m2"].astype(float).clip(lower=1))
    if "hisseli" in df:
        out["hisseli"] = df["hisseli"].astype(float)
    else:
        out["hisseli"] = (df["tapu_durumu"] == "Hisseli Tapu").astype(float)
    out["emsal"] = pd.to_numeric(df.get("emsal"), errors="coerce") if "emsal" in df else np.nan
    out["gabari_m"] = pd.to_numeric(df.get("gabari_m"), errors="coerce") if "gabari_m" in df else np.nan
    grp = df["imar_grp"] if "imar_grp" in df else df["imar_durumu"].map(IMAR_GROUPS).fillna("tarla")
    for k in IMAR_LEVELS[1:]:
        out[f"imar_{k}"] = (grp == k).astype(float)
    return out


def all_features(df: pd.DataFrame, x, y, overrides=None) -> pd.DataFrame:
    loc = location_features(x, y, overrides).set_index(df.index)
    return pd.concat([loc, parcel_features(df)], axis=1)
