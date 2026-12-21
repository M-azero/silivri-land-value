"""Validation and storage of uploaded listings and feature data."""
from __future__ import annotations

import io
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt

import core
from landval.features import IMAR_GROUPS, all_features
from landval.grid import study_grid, transform, write

LISTING_COLUMNS = {
    "ilan_tarihi": "date the listing was published, YYYY-MM-DD",
    "latitude": "WGS84 latitude of the parcel (e.g. 41.0735)",
    "longitude": "WGS84 longitude of the parcel (e.g. 28.2461)",
    "fiyat_tl": "asking price in TL (whole parcel or share)",
    "m2": "area in m²",
    "imar_durumu": "one of: " + ", ".join(sorted(IMAR_GROUPS)),
    "tapu_durumu": "Müstakil Tapulu or Hisseli Tapu",
    "emsal": "optional: Kaks (Emsal), e.g. 0.30",
    "gabari_m": "optional: Gabari in metres, e.g. 9.5",
}
ALIASES = {"lat": "latitude", "enlem": "latitude", "lon": "longitude", "lng": "longitude", "boylam": "longitude",
           "fiyat": "fiyat_tl", "price": "fiyat_tl", "area": "m2", "m²": "m2", "metrekare": "m2", "imar": "imar_durumu",
           "tapu": "tapu_durumu", "date": "ilan_tarihi", "tarih": "ilan_tarihi", "kaks": "emsal", "gabari": "gabari_m"}
FEATURE_LAYERS = {"School": "dist_school_m", "Hospital / clinic": "dist_hospital_m", "Park": "dist_park_m",
                  "Bus stop": "dist_bus_stop_m", "Rail / metro station": "dist_station_m",
                  "Main road": "dist_main_road_m", "Industrial area": "dist_industrial_m"}


def template_csv() -> bytes:
    ex = pd.DataFrame([{"ilan_tarihi": "2026-12-01", "latitude": 41.0735, "longitude": 28.2461, "fiyat_tl": 4_500_000,
                        "m2": 500, "imar_durumu": "Konut İmarlı", "tapu_durumu": "Müstakil Tapulu", "emsal": 0.3,
                        "gabari_m": 6.5},
                       {"ilan_tarihi": "2026-12-02", "latitude": 41.2101, "longitude": 28.1203, "fiyat_tl": 1_200_000,
                        "m2": 600, "imar_durumu": "Tarla", "tapu_durumu": "Hisseli Tapu", "emsal": "", "gabari_m": ""}])
    return ex.to_csv(index=False).encode("utf-8-sig")


def template_geojson() -> bytes:
    df = pd.read_csv(io.BytesIO(template_csv()), encoding="utf-8-sig")
    g = gpd.GeoDataFrame(df.drop(columns=["latitude", "longitude"]),
                         geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326")
    return g.to_json().encode("utf-8")


def template_features_csv() -> bytes:
    return pd.DataFrame([{"name": "New school", "latitude": 41.09, "longitude": 28.23}]).to_csv(index=False).encode("utf-8-sig")


def read_upload(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith((".geojson", ".json")):
        gdf = gpd.read_file(file)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(4326)
        if not (gdf.geom_type == "Point").all():
            raise ValueError("Listing GeoJSON must contain Point geometries only (one point per parcel).")
        df = pd.DataFrame(gdf.drop(columns="geometry"))
        df["latitude"], df["longitude"] = gdf.geometry.y, gdf.geometry.x
        return df
    if name.endswith(".csv"):
        raw = file.getvalue()
        for enc in ("utf-8-sig", "cp1254", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
        return pd.read_csv(io.StringIO(text), sep=sep, decimal="," if sep == ";" else ".")
    raise ValueError("Unsupported file type: upload a .csv or .geojson file.")


def _fold(s: str) -> str:
    """Turkish-aware lower-case ASCII folding of a column name: 'İmar Durumu' -> 'imar_durumu'."""
    s = str(s).strip().replace("İ", "i").replace("I", "ı").lower()
    s = s.translate(str.maketrans("ıçğöşü", "icgosu")).replace("\u0307", "")
    return "_".join(s.split())


def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=_fold)
    return df.rename(columns={c: ALIASES[c] for c in df.columns if c in ALIASES})


def validate_listings(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (valid rows, error table with row / column / problem)."""
    df = _norm_cols(df).reset_index(drop=True)
    errs = []
    required = [c for c in LISTING_COLUMNS if c not in ("emsal", "gabari_m")]
    miss = [c for c in required if c not in df.columns]
    if miss:
        return df.iloc[0:0], pd.DataFrame([{"row": "-", "column": c, "problem": f"required column missing ({LISTING_COLUMNS[c]})"} for c in miss])
    for c in ("emsal", "gabari_m"):
        if c not in df:
            df[c] = np.nan
    for c in ("latitude", "longitude", "fiyat_tl", "m2", "emsal", "gabari_m"):
        conv = pd.to_numeric(df[c].astype(str).str.replace(" ", "").replace({"": np.nan, "nan": np.nan}), errors="coerce")
        bad = conv.isna() & df[c].notna() & (df[c].astype(str).str.strip() != "")
        for i in df.index[bad]:
            errs.append({"row": i + 2, "column": c, "problem": f"'{df.at[i, c]}' is not a number"})
        df[c] = conv
    dates = pd.to_datetime(df["ilan_tarihi"], errors="coerce")
    for i in df.index[dates.isna()]:
        errs.append({"row": i + 2, "column": "ilan_tarihi", "problem": f"'{df.at[i, 'ilan_tarihi']}' is not a date (use YYYY-MM-DD)"})
    df["ilan_tarihi"] = dates.dt.strftime("%Y-%m-%d")
    imar_map = {_fold(k): k for k in IMAR_GROUPS}
    df["imar_durumu"] = df["imar_durumu"].astype(str).str.strip().map(lambda s: imar_map.get(_fold(s), s))
    for i in df.index[~df["imar_durumu"].isin(IMAR_GROUPS)]:
        errs.append({"row": i + 2, "column": "imar_durumu", "problem": f"'{df.at[i, 'imar_durumu']}' is not a known İmar Durumu"})
    tapu_map = {"mustakil_tapulu": "Müstakil Tapulu", "mustakil": "Müstakil Tapulu",
                "hisseli_tapu": "Hisseli Tapu", "hisseli": "Hisseli Tapu"}
    df["tapu_durumu"] = df["tapu_durumu"].astype(str).str.strip().map(lambda s: tapu_map.get(_fold(s), s))
    for i in df.index[~df["tapu_durumu"].isin(["Müstakil Tapulu", "Hisseli Tapu"])]:
        errs.append({"row": i + 2, "column": "tapu_durumu", "problem": f"'{df.at[i, 'tapu_durumu']}' must be Müstakil Tapulu or Hisseli Tapu"})
    ok_num = df[["latitude", "longitude", "fiyat_tl", "m2"]].notna().all(axis=1)
    for i in df.index[ok_num]:
        lat, lon = df.at[i, "latitude"], df.at[i, "longitude"]
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            errs.append({"row": i + 2, "column": "latitude/longitude", "problem": "coordinates out of range (use decimal degrees, WGS84)"})
        elif 27 < lat < 30 and 40 < lon < 42:
            errs.append({"row": i + 2, "column": "latitude/longitude", "problem": "latitude and longitude look swapped"})
        elif not core.inside_study_area(lat, lon)[0]:
            errs.append({"row": i + 2, "column": "latitude/longitude", "problem": f"({lat:.5f}, {lon:.5f}) is outside the Silivri land area"})
        if df.at[i, "fiyat_tl"] < 50_000:
            errs.append({"row": i + 2, "column": "fiyat_tl", "problem": f"price {df.at[i, 'fiyat_tl']:,.0f} TL is not a realistic asking price"})
        if df.at[i, "m2"] < 50:
            errs.append({"row": i + 2, "column": "m2", "problem": "area must be at least 50 m²"})
        elif df.at[i, "fiyat_tl"] >= 50_000 and not (100 <= df.at[i, "fiyat_tl"] / df.at[i, "m2"] <= 300_000):
            errs.append({"row": i + 2, "column": "fiyat_tl / m2", "problem": f"unit price {df.at[i, 'fiyat_tl'] / df.at[i, 'm2']:,.0f} TL/m² is outside 100–300,000"})
    for i in df.index[df["emsal"].notna() & ~df["emsal"].between(0.01, 10)]:
        errs.append({"row": i + 2, "column": "emsal", "problem": "emsal must be between 0.01 and 10"})
    dup = df.duplicated(["latitude", "longitude", "fiyat_tl", "m2"], keep="first")
    for i in df.index[dup]:
        errs.append({"row": i + 2, "column": "-", "problem": "duplicate of an earlier row"})
    bad_rows = {e["row"] - 2 for e in errs if isinstance(e["row"], int)}
    valid = df.loc[[i for i in df.index if i not in bad_rows]].copy()
    return valid, pd.DataFrame(errs, columns=["row", "column", "problem"])


def add_listings(valid: pd.DataFrame) -> int:
    path = core.UPLOADS / "uploaded_listings.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    start = len(old)
    v = valid.reset_index(drop=True).copy()
    v["listing_id"] = [f"U{start + i + 1:03d}" for i in range(len(v))]
    v["imar_grp"] = v["imar_durumu"].map(IMAR_GROUPS)
    v["unit_tl_m2"] = (v["fiyat_tl"] / v["m2"]).round(2)
    v["x"], v["y"] = core.TO_UTM.transform(v["longitude"].values, v["latitude"].values)
    feats = all_features(v, v["x"].values, v["y"].values, core.load_overrides())
    v = pd.concat([v.drop(columns=[c for c in ("emsal", "gabari_m") if c in v]), feats], axis=1)
    out = pd.concat([old, v], ignore_index=True)
    out.to_csv(path, index=False, encoding="utf-8")
    return len(v)


def clear_listings() -> None:
    (core.UPLOADS / "uploaded_listings.csv").unlink(missing_ok=True)


# ----------------------------------------------------------------------------- feature data
def read_feature_upload(file) -> gpd.GeoDataFrame:
    name = file.name.lower()
    if name.endswith((".geojson", ".json")):
        gdf = gpd.read_file(file)
        gdf = gdf.set_crs(4326) if gdf.crs is None else gdf.to_crs(4326)
    elif name.endswith(".csv"):
        df = _norm_cols(read_upload(file))
        if not {"latitude", "longitude"} <= set(df.columns):
            raise ValueError("Feature CSV needs latitude and longitude columns (see the template).")
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        bad = df[["latitude", "longitude"]].isna().any(axis=1)
        if bad.any():
            raise ValueError(f"Rows {', '.join(str(i + 2) for i in df.index[bad])}: latitude/longitude are not numbers.")
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)
    else:
        raise ValueError("Unsupported file type: upload a .csv or .geojson file.")
    if gdf.empty:
        raise ValueError("The file contains no features.")
    if gdf.geometry.is_empty.any() or gdf.geometry.isna().any():
        raise ValueError("Some features have no geometry.")
    g = study_grid()
    from landval.grid import bounds
    from pyproj import Transformer
    minx, miny, maxx, maxy = bounds(g)
    utm = gdf.to_crs(g["crs"])
    inside = utm.intersects(gpd.GeoSeries.from_xy([minx, maxx], [miny, maxy], crs=g["crs"]).union_all().envelope)
    if not inside.all():
        raise ValueError(f"{(~inside).sum()} feature(s) lie outside the study area (Silivri + 1 km).")
    return gdf


def apply_feature_upload(gdf: gpd.GeoDataFrame, feature: str) -> None:
    g = study_grid()
    utm = gdf.to_crs(g["crs"])
    src = rasterize(((geom, 1) for geom in utm.geometry), out_shape=(g["height"], g["width"]), transform=transform(g),
                    fill=0, all_touched=True, dtype="uint8")
    new = distance_transform_edt(src == 0, sampling=g["res"]).astype("float32")
    base = core.load_overrides().get(feature, core.F.feature_stack()[feature])
    write(core.OVERRIDE_DIR / f"{feature}.tif", np.minimum(base, new), g, 0)
    log = core.UPLOADS / "feature_uploads.json"
    entries = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
    entries.append({"feature": feature, "n_features": len(gdf), "uploaded_at": core.stamp()})
    log.write_text(json.dumps(entries, indent=1), encoding="utf-8")


def clear_feature_uploads() -> None:
    for f in core.OVERRIDE_DIR.glob("*.tif"):
        f.unlink()
    (core.UPLOADS / "feature_uploads.json").unlink(missing_ok=True)
