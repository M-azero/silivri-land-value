"""Remote-sensing layers on the 30 m grid, read from public cloud-optimised GeoTIFFs (no account needed).

* Sentinel-2 L2A (ESA Copernicus, via the AWS Open Data / Element 84 Earth Search STAC catalogue)
* Copernicus DEM GLO-30 (ESA, AWS Open Data)
* ESA WorldCover 2021 v200 (10 m, AWS Open Data)
* GHSL built-up surface and population, R2023A, 100 m (European Commission JRC)

The same products are available in Google Earth Engine; gee/ holds the equivalent Earth Engine script.
"""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds

from .config import FIGURES, LAYERS, RAW

RS_DIR = RAW / "rs"
RS_DIR.mkdir(parents=True, exist_ok=True)
from .grid import bounds, study_grid, transform, write

GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.zip",
                GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MAX_RETRY="5",
                GDAL_HTTP_RETRY_DELAY="3", VSI_CACHE="TRUE")
STAC = "https://earth-search.aws.element84.com/v1"
META = LAYERS / "layer_sources.json"


def _meta(key: str, info: dict) -> None:
    m = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
    m[key] = info
    META.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")


def _to_grid(src, g, band=1, resampling=Resampling.bilinear, src_nodata=None) -> np.ndarray:
    dst = np.full((g["height"], g["width"]), np.nan, dtype="float32")
    reproject(rasterio.band(src, band), dst, dst_transform=transform(g), dst_crs=g["crs"],
              src_nodata=src_nodata if src_nodata is not None else src.nodata, dst_nodata=np.nan,
              resampling=resampling, num_threads=4)
    return dst


def _array_to_grid(arr, arr_transform, arr_crs, g, resampling=Resampling.average, src_nodata=np.nan):
    dst = np.full((g["height"], g["width"]), np.nan, dtype="float32")
    reproject(arr.astype("float32"), dst, src_transform=arr_transform, src_crs=arr_crs,
              dst_transform=transform(g), dst_crs=g["crs"], src_nodata=src_nodata, dst_nodata=np.nan,
              resampling=resampling, num_threads=4)
    return dst


# ----------------------------------------------------------------------------- DEM
def dem() -> None:
    g = study_grid()
    out = np.full((g["height"], g["width"]), np.nan, dtype="float32")
    with rasterio.Env(**GDAL_ENV):
        for lon in (27, 28):
            url = (f"https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N41_00_E0{lon}_00_DEM/"
                   f"Copernicus_DSM_COG_10_N41_00_E0{lon}_00_DEM.tif")
            with rasterio.open("/vsicurl/" + url) as src:
                part = _to_grid(src, g, resampling=Resampling.bilinear)
            out = np.where(np.isfinite(out), out, part)
    out = np.where(np.isfinite(out), out, 0.0)            # sea / no tile -> 0 m
    gy, gx = np.gradient(out, g["res"])
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    write(RS_DIR / "elevation.tif", out, g, 1)
    write(RS_DIR / "slope.tif", slope, g, 2)
    _meta("dem", {"product": "Copernicus DEM GLO-30 (DSM)", "resolution": "30 m (1 arc-second)",
                  "date": "2011-2015 TanDEM-X acquisitions, release 2021", "source": "AWS Open Data copernicus-dem-30m"})
    print("DEM done: elevation", np.nanmin(out), np.nanmax(out))


# ----------------------------------------------------------------------------- Sentinel-2
def _s2_items(start: str, end: str, max_cloud: float):
    from pystac_client import Client
    g = study_grid()
    bbox = transform_bounds(g["crs"], "EPSG:4326", *bounds(g))
    items = Client.open(STAC).search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}",
                                     query={"eo:cloud_cover": {"lt": max_cloud}}, max_items=400).item_collection()
    # keep one item per date and MGRS tile: the latest reprocessing (id suffix _0, _1, _2 ...)
    latest: dict[tuple, object] = {}
    for it in items:
        parts = it.id.split("_")                      # S2B_35TNF_20180612_3_L2A
        key = (it.datetime.strftime("%Y-%m-%d"), parts[1])
        if key not in latest or int(parts[3]) > int(latest[key].id.split("_")[3]):
            latest[key] = it
    by_date: dict[str, list] = {}
    for (d, _), it in sorted(latest.items()):
        by_date.setdefault(d, []).append(it)
    return by_date


def _read_band(item, asset: str, g, overview: bool = True) -> np.ndarray:
    a = item.assets[asset]
    rb = (a.extra_fields.get("raster:bands") or [{}])[0]
    scale, offset = rb.get("scale", 1.0), rb.get("offset", 0.0)
    kw = {"overview_level": 0} if overview else {}
    with rasterio.open("/vsicurl/" + a.href, **kw) as src:
        dn = _to_grid(src, g, resampling=Resampling.average if overview else Resampling.mode, src_nodata=0)
    return dn if asset == "scl" else dn * scale + offset


def _date_stack(items, g):
    bands = {}
    for name in ("green", "red", "nir", "swir16", "scl"):
        acc = np.full((g["height"], g["width"]), np.nan, dtype="float32")
        for it in items:
            part = _read_band(it, name, g, overview=(name != "scl"))
            acc = np.where(np.isfinite(acc), acc, part)
        bands[name] = acc
    clear = np.isin(bands["scl"], [4, 5, 6, 7, 11])        # vegetation, bare, water, unclassified, snow
    return {k: np.where(clear, v, np.nan) for k, v in bands.items() if k != "scl"}


def s2_composite(year: int, months=("06-01", "09-15"), n_dates: int = 4) -> dict:
    g = study_grid()
    by_date = _s2_items(f"{year}-{months[0]}", f"{year}-{months[1]}", 10)
    ranked = sorted(by_date.items(), key=lambda kv: (-len(kv[1]), np.mean([i.properties["eo:cloud_cover"] for i in kv[1]])))
    chosen = ranked[:n_dates]
    print(f"S2 {year}: using dates", [d for d, _ in chosen])
    stacks = []
    with rasterio.Env(**GDAL_ENV):
        for d, items in chosen:
            stacks.append(_date_stack(items, g))
            print("   read", d, [i.id for i in items])
    med = {k: np.nanmedian(np.stack([s[k] for s in stacks]), axis=0) for k in stacks[0]}
    with np.errstate(invalid="ignore", divide="ignore"):
        idx = {"ndvi": (med["nir"] - med["red"]) / (med["nir"] + med["red"]),
               "ndbi": (med["swir16"] - med["nir"]) / (med["swir16"] + med["nir"]),
               "mndwi": (med["green"] - med["swir16"]) / (med["green"] + med["swir16"])}
    return {"dates": [d for d, _ in chosen], "scenes": [i.id for _, its in chosen for i in its], **idx}


def sentinel2(years=(2026, 2018)) -> None:
    g = study_grid()
    if 2026 in years:
        now = s2_composite(2026)
        for k in ("ndvi", "ndbi", "mndwi"):
            write(RS_DIR / f"s2_{k}_2026.tif", np.clip(now[k], -1, 1), g, 4)
        _meta("sentinel2_2026", {"product": "Sentinel-2 L2A surface reflectance, median of cloud-masked scenes (SCL)",
                                 "resolution": "10-20 m, resampled to 30 m", "dates": now["dates"],
                                 "scenes": now["scenes"], "source": "Earth Search STAC (AWS Open Data)"})
    if 2018 not in years:
        return
    old = s2_composite(2018)
    write(RS_DIR / "s2_ndbi_2018.tif", np.clip(old["ndbi"], -1, 1), g, 4)
    write(RS_DIR / "s2_ndvi_2018.tif", np.clip(old["ndvi"], -1, 1), g, 4)
    _meta("sentinel2_2018", {"product": "Sentinel-2 L2A, median of cloud-masked scenes (for built-up change)",
                             "resolution": "10-20 m, resampled to 30 m", "dates": old["dates"],
                             "scenes": old["scenes"], "source": "Earth Search STAC (AWS Open Data)"})


def sentinel2_rgb_figure(start="2026-09-01", end="2026-12-20") -> str:
    """Most recent clear true-colour scene of the study area, annotated with its date."""
    import geopandas as gpd
    import matplotlib.pyplot as plt
    g = study_grid()
    by_date = _s2_items(start, end, 5)
    full = {d: its for d, its in by_date.items() if len(its) >= max(len(v) for v in by_date.values())}
    date = max(full)
    rgb = np.zeros((g["height"], g["width"], 3), dtype="float32")
    with rasterio.Env(**GDAL_ENV):
        for it in full[date]:
            with rasterio.open("/vsicurl/" + it.assets["visual"].href, overview_level=0) as src:
                for b in range(3):
                    part = _to_grid(src, g, band=b + 1, resampling=Resampling.average, src_nodata=0)
                    rgb[..., b] = np.where((rgb[..., b] == 0) & np.isfinite(part), part, rgb[..., b])
    rgb = np.clip(rgb / 255 * 1.6, 0, 1)                    # brighten the TCI a little
    from .grid import district
    fig, ax = plt.subplots(figsize=(10, 9), dpi=150)
    x0, y0, x1, y1 = bounds(g)
    ax.imshow(rgb, extent=(x0, x1, y0, y1))
    district().boundary.plot(ax=ax, color="yellow", linewidth=1.2)
    ax.set_title(f"Sentinel-2 L2A true colour (B4-B3-B2), Silivri\nImage date: {date}", fontsize=13)
    ax.text(0.01, 0.01, f"Sentinel-2 {date} | Copernicus / ESA | UTM 35N", transform=ax.transAxes,
            color="white", fontsize=9, bbox=dict(facecolor="black", alpha=0.5))
    ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
    out = FIGURES / f"sentinel2_rgb_{date}.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    _meta("sentinel2_rgb", {"date": date, "scenes": [i.id for i in full[date]], "figure": out.name})
    print("RGB figure", out)
    return str(out)


# ----------------------------------------------------------------------------- WorldCover
WC_CLASSES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water", 90: "wetland"}


def worldcover() -> None:
    g = study_grid()
    url = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N39E027_Map.tif"
    with rasterio.Env(**GDAL_ENV), rasterio.open("/vsicurl/" + url) as src:
        b = transform_bounds(g["crs"], src.crs, *bounds(g))
        win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        lc = src.read(1, window=win)
        wt = src.window_transform(win)
        crs = src.crs
    for code, name in WC_CLASSES.items():
        if name in ("tree", "crop", "built", "grass", "water"):
            share = _array_to_grid((lc == code).astype("float32"), wt, crs, g, Resampling.average)
            write(RS_DIR / f"wc_{name}_share.tif", share, g, 3)
    _meta("worldcover", {"product": "ESA WorldCover 10 m 2021 v200", "resolution": "10 m (share per 30 m cell)",
                         "date": "2021", "source": "AWS Open Data esa-worldcover"})
    print("WorldCover done")


# ----------------------------------------------------------------------------- GHSL
GHSL = {
    "ghs_built_2025": "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2025_GLOBE_R2023A_54009_100/V1-0/tiles/"
                      "GHS_BUILT_S_E2025_GLOBE_R2023A_54009_100_V1_0_R5_C21.zip",
    "ghs_built_2015": "GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2015_GLOBE_R2023A_54009_100/V1-0/tiles/"
                      "GHS_BUILT_S_E2015_GLOBE_R2023A_54009_100_V1_0_R5_C21.zip",
    "ghs_pop_2025": "GHS_POP_GLOBE_R2023A/GHS_POP_E2025_GLOBE_R2023A_54009_100/V1-0/tiles/"
                    "GHS_POP_E2025_GLOBE_R2023A_54009_100_V1_0_R5_C21.zip",
}
GHSL_BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"


def ghsl() -> bool:
    g = study_grid()
    for name, path in GHSL.items():
        z = RAW / path.split("/")[-1]
        if not z.exists():
            try:
                r = requests.get(GHSL_BASE + path, timeout=120)
                r.raise_for_status()
                z.write_bytes(r.content)
            except requests.RequestException as e:
                print("GHSL not reachable:", repr(e)[:100])
                return False
        tif = next(n for n in zipfile.ZipFile(z).namelist() if n.endswith(".tif"))
        with rasterio.open(f"/vsizip/{z.as_posix()}/{tif}") as src:
            arr = _to_grid(src, g, resampling=Resampling.bilinear)
        if "built" in name:
            arr = arr / 10_000.0                               # m² built per 100 m cell -> share
        else:
            arr = arr * 100.0                                  # persons per 100 m cell -> persons / km²
        write(RS_DIR / f"{name}.tif", np.clip(arr, 0, None), g, 4)
    _meta("ghsl", {"product": "GHSL R2023A: GHS-BUILT-S (2015, 2025) and GHS-POP (2025)",
                   "resolution": "100 m (bilinear to 30 m)", "date": "epochs 2015 and 2025",
                   "source": "European Commission JRC"})
    print("GHSL done")
    return True
