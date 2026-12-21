"""Shared backend for the web app: data, model, feature extraction, prediction and map building.

Everything runs locally from the files in data/, models/ and outputs/; no external API is called.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from branca.colormap import LinearColormap, StepColormap
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from landval import features as F  # noqa: E402
from landval import models as M  # noqa: E402
from landval import predict as P  # noqa: E402
from landval.config import CRS, DATA, LAYERS, OUTPUTS, project  # noqa: E402
from landval.grid import cell_centers, study_grid  # noqa: E402

UPLOADS = DATA / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
OVERRIDE_DIR = UPLOADS / "feature_overrides"
OVERRIDE_DIR.mkdir(parents=True, exist_ok=True)
TO_UTM = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
TO_WGS = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)

IMAR_CHOICES = {"Tarla / Arazi": "tarla", "Bağ & Bahçe": "bag_bahce", "Konut İmarlı": "konut",
                "Villa İmarlı": "villa", "Ticari / Sanayi İmarlı": "ticari"}
IMAR_NAMES = {v: k for k, v in IMAR_CHOICES.items()}
CENTER = [41.135, 28.18]
DISCLAIMER = ("⚠️ **Guidance only.** Values are statistical estimates from a machine-learning model trained on "
              "asking prices of 300 listings. They are **not an official appraisal** (resmi ekspertiz/değerleme) "
              "and must not be used as one.")


# ----------------------------------------------------------------------------- header on every page
def header() -> None:
    p = project()
    members = " · ".join(f"{m['name']} ({m['student_no']})" for m in p["members"])
    st.markdown(f"#### {p['title']}")
    st.caption(f"**Group members:** {members}  \n**Supervisor:** {p['supervisor']}  \n{p['course']}")
    with st.sidebar:
        st.markdown(f"**{p['short_title']}**")
        st.caption(f"Members: {members}")
        st.caption(f"Supervisor: {p['supervisor']}")
        st.session_state.setdefault("basemap", True)
        st.checkbox("Online basemap (optional background)", key="basemap",
                    help="The app works without it: all layers are drawn from local data.")
        st.info(DISCLAIMER)


# ----------------------------------------------------------------------------- data / model
@st.cache_data
def listings() -> pd.DataFrame:
    df = pd.read_csv(DATA / "regression_dataset.csv")
    df["source"] = "base"
    up = UPLOADS / "uploaded_listings.csv"
    if up.exists():
        u = pd.read_csv(up)
        u["source"] = "uploaded"
        df = pd.concat([df, u], ignore_index=True)
    return df


@st.cache_data
def oof_predictions(version: int) -> pd.DataFrame:
    """Cross-validated (out-of-fold) predictions of the listings made when model `version` was trained."""
    p = M.oof_path(version)
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["listing_id", "pred_tl_m2"])


def current_version() -> int:
    return int((ROOT / "models" / "CURRENT").read_text().strip())


@st.cache_resource
def model_bundle(version: int) -> dict:
    return M.load_model(version)


def bundle() -> dict:
    return model_bundle(current_version())


@st.cache_resource
def grid_locations(override_key: str) -> pd.DataFrame:
    return P.grid_matrix(load_overrides())


@st.cache_data
def reference_parcels() -> dict:
    return P.reference_parcels(listings())


@st.cache_data
def district_geojson() -> dict:
    return json.loads(gpd.read_file(LAYERS / "osm.gpkg", layer="district").to_json())


@st.cache_data
def mahalle_gdf() -> gpd.GeoDataFrame:
    return gpd.read_file(LAYERS / "osm.gpkg", layer="mahalle")


@st.cache_data
def main_roads_geojson() -> dict:
    r = gpd.read_file(LAYERS / "osm.gpkg", layer="roads_main")
    r = r[r["kind"].isin(["motorway", "trunk", "primary"])].to_crs(CRS)
    r["geometry"] = r.simplify(20)
    return json.loads(r.to_crs("EPSG:4326")[["kind", "geometry"]].to_json())


# ----------------------------------------------------------------------------- feature overrides (uploads)
def override_key() -> str:
    files = sorted(OVERRIDE_DIR.glob("*.tif"))
    return "|".join(f"{f.name}:{f.stat().st_mtime_ns}" for f in files) or "none"


def load_overrides() -> dict:
    from landval.grid import read
    return {f.stem: read(f) for f in OVERRIDE_DIR.glob("*.tif")}


def distance_with_points(feature: str, xs, ys, base: np.ndarray | None = None) -> np.ndarray:
    """Distance raster updated with new source points: min(current distance, distance to the new points)."""
    g = study_grid()
    if base is None:
        base = load_overrides().get(feature, F.feature_stack()[feature])
    cx, cy = cell_centers(g)
    d = base.copy()
    for x, y in zip(xs, ys):
        d = np.minimum(d, np.hypot(cx - x, cy - y).astype("float32"))
    return d


# ----------------------------------------------------------------------------- prediction
def parcel_dict(imar_grp: str, m2: float, hisseli: bool, emsal=None, gabari=None) -> dict:
    return {"imar_grp": imar_grp, "m2": float(m2), "hisseli": int(bool(hisseli)),
            "emsal": np.nan if emsal in (None, "") else float(emsal),
            "gabari_m": np.nan if gabari in (None, "") else float(gabari)}


def features_at(lat, lon, overrides=None) -> pd.DataFrame:
    x, y = TO_UTM.transform(np.atleast_1d(lon), np.atleast_1d(lat))
    ov = load_overrides()
    if overrides:
        ov.update(overrides)
    return F.location_features(x, y, ov)


def predict_points(lat, lon, parcels: list[dict] | pd.DataFrame, overrides=None) -> np.ndarray:
    loc = features_at(lat, lon, overrides)
    par = F.parcel_features(pd.DataFrame(parcels).reset_index(drop=True))
    X = pd.concat([loc.reset_index(drop=True), par], axis=1)
    return M.predict_tl(bundle(), X)


def inside_study_area(lat, lon) -> np.ndarray:
    x, y = TO_UTM.transform(np.atleast_1d(lon), np.atleast_1d(lat))
    from landval.grid import sample
    return sample(P.prediction_mask().astype("float32"), study_grid(), x, y) == 1


@st.cache_data(show_spinner="Predicting the 30 m value grid …")
def value_grid(version: int, parcel_items: tuple, okey: str) -> np.ndarray:
    return P.predict_grid(model_bundle(version), dict(parcel_items), loc=grid_locations(okey))


def value_grid_for(parcel: dict, extra_overrides: dict | None = None) -> np.ndarray:
    if extra_overrides:
        ov = load_overrides()
        ov.update(extra_overrides)
        return P.predict_grid(bundle(), parcel, overrides=ov)
    return value_grid(current_version(), tuple(sorted(parcel.items())), override_key())


@st.cache_data
def overlay_cached(key: str, _arr: np.ndarray, kind: str, vmin=None, vmax=None):
    return P.overlay(_arr, kind, vmin, vmax)


def value_class(index: np.ndarray | pd.Series) -> np.ndarray:
    labels = np.array(P.INDEX_LABELS)
    return labels[np.digitize(np.asarray(index, float), P.INDEX_BREAKS[1:-1])]


def fair_label(asking, predicted, tol_pct=15.0) -> tuple[str, float]:
    diff = (asking - predicted) / predicted * 100
    if diff < -tol_pct:
        return "Underpriced", diff
    if diff > tol_pct:
        return "Overpriced", diff
    return "Fair", diff


# ----------------------------------------------------------------------------- maps
def base_map(zoom=11, height_center=None) -> folium.Map:
    m = folium.Map(location=height_center or CENTER, zoom_start=zoom, tiles=None, control_scale=True)
    if st.session_state.get("basemap", True):
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap (online, optional)", opacity=0.7).add_to(m)
    folium.GeoJson(district_geojson(), name="Silivri district",
                   style_function=lambda _: {"color": "#222", "weight": 2, "fill": False}).add_to(m)
    folium.GeoJson(main_roads_geojson(), name="Main roads (local OSM)",
                   style_function=lambda _: {"color": "#555", "weight": 1.2, "opacity": 0.7}).add_to(m)
    return m


def add_raster(m, arr, kind="value", name="Predicted value", vmin=None, vmax=None, key=None):
    url, bnds = overlay_cached(key or f"{kind}-{np.nansum(arr):.0f}", arr, kind, vmin, vmax) if key else P.overlay(arr, kind, vmin, vmax)
    folium.raster_layers.ImageOverlay(url, bounds=bnds, name=name, opacity=0.85, interactive=False,
                                      zindex=1).add_to(m)
    if kind == "value":
        lo = vmin or float(np.nanpercentile(arr, 2))
        hi = vmax or float(np.nanpercentile(arr, 98))
        cm = LinearColormap(["#fcfdbf", "#fc8961", "#b73779", "#51127c", "#000004"], vmin=lo, vmax=hi,
                            caption="Predicted land value (TL/m², colour scale is logarithmic)")
        cm.add_to(m)
    elif kind == "index":
        cm = StepColormap(P.INDEX_COLORS, index=[0, 50, 75, 90, 110, 125, 150, 200, 300], vmin=0, vmax=300,
                          caption="Land price index (study-area median = 100)")
        cm.add_to(m)
    elif kind == "diff":
        lim = vmax or float(np.nanpercentile(np.abs(arr), 99)) or 1
        cm = LinearColormap(["#2166ac", "#f7f7f7", "#b2182b"], vmin=-lim, vmax=lim,
                            caption="Change in predicted value (TL/m²)")
        cm.add_to(m)


def listing_popup(r) -> str:
    rows = [("Listing", r.get("listing_id", "")), ("Date", r.get("ilan_tarihi", "")),
            ("İmar", r.get("imar_durumu", "")), ("Tapu", r.get("tapu_durumu", "")),
            ("Area", f"{r['m2']:,.0f} m²"), ("Asking price", f"{r['fiyat_tl']:,.0f} TL"),
            ("Asking TL/m²", f"{r['unit_tl_m2']:,.0f}")]
    if "pred_tl_m2" in r and pd.notna(r["pred_tl_m2"]):
        rows.append(("Predicted TL/m²", f"{r['pred_tl_m2']:,.0f}"))
    if "fair_label" in r and isinstance(r["fair_label"], str):
        rows.append(("Fair-price check", f"{r['fair_label']} ({r['diff_pct']:+.0f} %)"))
    return "<br>".join(f"<b>{k}:</b> {v}" for k, v in rows)


LABEL_COLORS = {"Underpriced": "#1a9641", "Fair": "#ffd700", "Overpriced": "#d7191c"}


def add_listings(m, df: pd.DataFrame, color_by: str | None = None, name="Listings", radius=5):
    fg = folium.FeatureGroup(name=name)
    for _, r in df.iterrows():
        col = LABEL_COLORS.get(r.get(color_by), "#00bcd4") if color_by else "#00bcd4"
        folium.CircleMarker([r["latitude"], r["longitude"]], radius=radius, color="#222", weight=0.6,
                            fill=True, fill_color=col, fill_opacity=0.9,
                            popup=folium.Popup(listing_popup(r), max_width=280),
                            tooltip=f"{r.get('listing_id', '')}: {r['unit_tl_m2']:,.0f} TL/m²").add_to(fg)
    fg.add_to(m)


def listings_with_predictions(tol=15.0) -> pd.DataFrame:
    df = listings()
    oof = oof_predictions(current_version())
    df = df.merge(oof[["listing_id", "pred_tl_m2"]], on="listing_id", how="left")
    need = df["pred_tl_m2"].isna()
    if need.any():
        par = df.loc[need].assign(hisseli=(df.loc[need, "tapu_durumu"] == "Hisseli Tapu").astype(int))
        df.loc[need, "pred_tl_m2"] = predict_points(df.loc[need, "latitude"], df.loc[need, "longitude"], par)
    lab = [fair_label(a, p, tol) for a, p in zip(df["unit_tl_m2"], df["pred_tl_m2"])]
    df["fair_label"] = [l for l, _ in lab]
    df["diff_pct"] = [d for _, d in lab]
    return df


def model_card() -> dict:
    b = bundle()
    return {"version": b["version"], "model": b["model_name"], "trained_at": b["trained_at"],
            "n_train": b["n_train"], **{k: v for k, v in b["cv"].items() if isinstance(v, (int, float))}}


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")
