"""Land value prediction on the 30 m grid, price index (study-area median = 100), mahalle index, map images."""
from __future__ import annotations

import base64
import io
from functools import lru_cache

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

from .config import DATA, FIGURES, LAYERS, OUTPUTS, RAW
from .features import IMAR_LEVELS, feature_stack, location_feature_names, parcel_features
from .grid import bounds, district_mask, read, study_grid, transform, write

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GRID_OUT = OUTPUTS / "grids"
GRID_OUT.mkdir(parents=True, exist_ok=True)

REF_LABELS = {"tarla": "Tarla (agricultural), Müstakil", "konut": "Konut İmarlı (residential), Müstakil",
              "villa": "Villa İmarlı, Müstakil", "ticari": "Ticari İmarlı (commercial), Müstakil",
              "bag_bahce": "Bağ & Bahçe, Müstakil"}


def reference_parcels(df: pd.DataFrame | None = None) -> dict[str, dict]:
    """Typical parcel of each İmar group, from the listings: median area of its Müstakil plots, and the median
    emsal / gabari when most plots of the group have a zoning plan (else none, as for most tarla)."""
    df = df if df is not None else pd.read_csv(DATA / "regression_dataset.csv")
    out = {}
    for grp in IMAR_LEVELS:
        sub = df[df["imar_grp"] == grp]
        must = sub[sub["tapu_durumu"] == "Müstakil Tapulu"]
        use = must if len(must) >= 3 else sub
        area = float(np.nanmedian(use["m2"])) if len(use) else 1000.0
        # a plan value only when it is typical for the group (>= 40 % of its listings have one)
        typical = {c: float(np.nanmedian(sub[c])) if sub[c].notna().mean() >= 0.4 else np.nan
                   for c in ("emsal", "gabari_m")}
        out[grp] = {"imar_grp": grp, "m2": round(area, -1), "hisseli": 0, **typical}
    return out


@lru_cache(maxsize=1)
def prediction_mask() -> np.ndarray:
    """District cells that are land (WorldCover water share < 50 %)."""
    stored = LAYERS / "land_mask.tif"
    if stored.exists():
        return read(stored).astype(bool)
    g = study_grid()
    m = district_mask(g)
    water = RAW / "rs" / "wc_water_share.tif"
    if water.exists():
        m &= ~(read(water) > 0.5)
    else:
        m &= read(LAYERS / "features" / "mndwi_100m.tif") < 0.3
    return m


def grid_matrix(overrides: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    mask = prediction_mask()
    stack = dict(feature_stack())
    if overrides:
        stack.update(overrides)
    return pd.DataFrame({n: stack[n][mask] for n in location_feature_names()})


def predict_grid(bundle: dict, parcel: dict, overrides=None, loc: pd.DataFrame | None = None,
                 chunk: int = 200_000) -> np.ndarray:
    """Predicted TL/m² for a reference parcel in every land cell (chunked to keep memory low)."""
    loc = loc if loc is not None else grid_matrix(overrides)
    p = parcel_features(pd.DataFrame([parcel]))
    const = {c: float(p[c].iloc[0]) for c in p.columns}
    feats = bundle["features"]
    pred = np.empty(len(loc), dtype="float32")
    for s in range(0, len(loc), chunk):
        X = loc.iloc[s:s + chunk].assign(**const)[feats].astype(float)
        pred[s:s + chunk] = np.exp(bundle["model"].predict(X)) * bundle["smearing"]
    mask = prediction_mask()
    out = np.full(mask.shape, np.nan, dtype="float32")
    out[mask] = pred
    return out


def price_index(arr: np.ndarray, median: float | None = None) -> np.ndarray:
    return arr / (median if median else np.nanmedian(arr)) * 100.0


def mahalle_index(arr: np.ndarray, median: float | None = None) -> gpd.GeoDataFrame:
    g = study_grid()
    mah = gpd.read_file(LAYERS / "osm.gpkg", layer="mahalle").to_crs(g["crs"]).reset_index(drop=True)
    ids = rasterize(((geom, i + 1) for i, geom in enumerate(mah.geometry)), out_shape=arr.shape,
                    transform=transform(g), fill=0, dtype="int32")
    med = median if median else np.nanmedian(arr)
    vals = []
    for i in range(len(mah)):
        v = arr[(ids == i + 1) & np.isfinite(arr)]
        vals.append(np.median(v) if v.size else np.nan)
    mah["pred_tl_m2"] = np.round(vals, 0)
    mah["price_index"] = np.round(mah["pred_tl_m2"] / med * 100, 1)
    return mah.to_crs("EPSG:4326")


# ----------------------------------------------------------------------------- map images
VALUE_CMAP = "magma_r"
INDEX_BREAKS = [0, 50, 75, 90, 110, 125, 150, 200, 1e9]
INDEX_COLORS = ["#2c7bb6", "#6baed6", "#c6dbef", "#f7f7f7", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"]
INDEX_LABELS = ["< 50", "50–75", "75–90", "90–110", "110–125", "125–150", "150–200", "> 200"]


def to_web_mercator(arr: np.ndarray) -> tuple[np.ndarray, list]:
    """Reproject a grid array to EPSG:3857 for a Leaflet image overlay; returns (array, [[s, w], [n, e]])."""
    g = study_grid()
    l, b, r, t = bounds(g)
    dst_t, w, h = calculate_default_transform(g["crs"], "EPSG:3857", g["width"], g["height"], l, b, r, t)
    out = np.full((h, w), np.nan, dtype="float32")
    reproject(arr.astype("float32"), out, src_transform=transform(g), src_crs=g["crs"], dst_transform=dst_t,
              dst_crs="EPSG:3857", src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
    w_, s_, e_, n_ = transform_bounds("EPSG:3857", "EPSG:4326", dst_t.c, dst_t.f + dst_t.e * h, dst_t.c + dst_t.a * w, dst_t.f)
    return out, [[s_, w_], [n_, e_]]


def colorize(arr: np.ndarray, kind: str = "value", vmin=None, vmax=None, alpha=0.8) -> np.ndarray:
    rgba = np.zeros(arr.shape + (4,), dtype="uint8")
    ok = np.isfinite(arr)
    if kind == "index":
        cls = np.digitize(arr, INDEX_BREAKS[1:-1])
        cols = np.array([matplotlib.colors.to_rgba(c) for c in INDEX_COLORS])
        rgba[ok] = (cols[cls[ok]] * 255).astype("uint8")
    elif kind == "diff":
        lim = vmax or np.nanpercentile(np.abs(arr), 99) or 1
        norm = matplotlib.colors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        rgba[ok] = (plt.get_cmap("RdBu_r")(norm(arr[ok])) * 255).astype("uint8")
    else:
        lv = np.log10(np.clip(arr, 1, None))
        lo = np.log10(vmin) if vmin else np.nanpercentile(lv, 2)
        hi = np.log10(vmax) if vmax else np.nanpercentile(lv, 98)
        rgba[ok] = (plt.get_cmap(VALUE_CMAP)(np.clip((lv[ok] - lo) / (hi - lo), 0, 1)) * 255).astype("uint8")
    rgba[..., 3] = np.where(ok, int(alpha * 255), 0)
    return rgba


def png_data_url(rgba: np.ndarray) -> str:
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def overlay(arr: np.ndarray, kind="value", vmin=None, vmax=None, alpha=0.8) -> tuple[str, list]:
    merc, bnds = to_web_mercator(arr)
    return png_data_url(colorize(merc, kind, vmin, vmax, alpha)), bnds


# ----------------------------------------------------------------------------- static outputs
def save_static_maps(bundle: dict, refs: dict, listings: pd.DataFrame | None = None) -> dict:
    """GeoTIFFs and PNG maps for the report (value and index for every reference parcel)."""
    from .grid import district
    g = study_grid()
    loc = grid_matrix()
    summary = {}
    for grp in ("tarla", "konut", "villa"):
        val = predict_grid(bundle, refs[grp], loc=loc)
        idx = price_index(val)
        write(GRID_OUT / f"value_tl_m2_{grp}.tif", val, g, 0)
        write(GRID_OUT / f"price_index_{grp}.tif", idx, g, 1)
        mah = mahalle_index(val)
        mah.to_file(GRID_OUT / f"mahalle_index_{grp}.gpkg", driver="GPKG")
        mah.drop(columns="geometry").to_csv(GRID_OUT / f"mahalle_index_{grp}.csv", index=False, encoding="utf-8-sig")
        summary[grp] = {"median": float(np.nanmedian(val)), "p5": float(np.nanpercentile(val, 5)),
                        "p95": float(np.nanpercentile(val, 95)), "cells": int(np.isfinite(val).sum())}
        l, b, r, t = bounds(g)
        for kind, arr in (("value", val), ("index", idx)):
            fig, ax = plt.subplots(figsize=(10, 9), dpi=150)
            if kind == "value":
                im = ax.imshow(val, extent=(l, r, b, t), cmap=VALUE_CMAP,
                               norm=matplotlib.colors.LogNorm(np.nanpercentile(val, 2), np.nanpercentile(val, 98)))
                cb = fig.colorbar(im, ax=ax, shrink=0.7); cb.set_label("Predicted land value (TL/m²)")
                title = f"Predicted land value, 30 m grid: {REF_LABELS[grp]}, {refs[grp]['m2']:.0f} m²"
            else:
                cmap = matplotlib.colors.ListedColormap(INDEX_COLORS)
                norm = matplotlib.colors.BoundaryNorm([0, 50, 75, 90, 110, 125, 150, 200, 400], cmap.N)
                im = ax.imshow(np.clip(idx, 0, 399), extent=(l, r, b, t), cmap=cmap, norm=norm)
                cb = fig.colorbar(im, ax=ax, shrink=0.7, ticks=[25, 62, 82, 100, 117, 137, 175, 300])
                cb.ax.set_yticklabels(INDEX_LABELS); cb.set_label("Land price index (study-area median = 100)")
                title = f"Land price index (median = 100): {REF_LABELS[grp]}"
            district().boundary.plot(ax=ax, color="black", linewidth=0.7)
            if listings is not None and kind == "value":
                ax.scatter(listings.x, listings.y, s=4, c="cyan", edgecolor="k", linewidth=0.2, label="listings")
                ax.legend(loc="upper right")
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("Easting (m, UTM 35N)"); ax.set_ylabel("Northing (m)")
            fig.savefig(FIGURES / f"map_{kind}_{grp}.png", bbox_inches="tight"); plt.close(fig)
    return summary
