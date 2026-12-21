"""The common 30 m analysis grid (UTM 35N) and raster helpers."""
from __future__ import annotations

import json
import math

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin, rowcol, xy

from .config import CRS, LAYERS, PAD, RES

STUDY_PAD = 1_000.0      # stored feature rasters: district extent + 1 km


def district(crs: str = CRS) -> gpd.GeoDataFrame:
    return gpd.read_file(LAYERS / "osm.gpkg", layer="district").to_crs(crs)


def make_grid(pad: float) -> dict:
    minx, miny, maxx, maxy = district().total_bounds
    minx = math.floor((minx - pad) / RES) * RES
    miny = math.floor((miny - pad) / RES) * RES
    maxx = math.ceil((maxx + pad) / RES) * RES
    maxy = math.ceil((maxy + pad) / RES) * RES
    return {"crs": CRS, "res": RES, "minx": minx, "maxy": maxy,
            "width": int(round((maxx - minx) / RES)), "height": int(round((maxy - miny) / RES))}


def study_grid() -> dict:
    p = LAYERS / "grid.json"
    if p.exists():
        return json.loads(p.read_text())
    g = make_grid(STUDY_PAD)
    p.write_text(json.dumps(g, indent=1))
    return g


def padded_grid() -> dict:
    return make_grid(PAD)


def transform(g: dict):
    return from_origin(g["minx"], g["maxy"], g["res"], g["res"])


def bounds(g: dict) -> tuple[float, float, float, float]:
    return g["minx"], g["maxy"] - g["height"] * g["res"], g["minx"] + g["width"] * g["res"], g["maxy"]


def profile(g: dict, dtype="float32", nodata=np.nan) -> dict:
    return {"driver": "GTiff", "crs": g["crs"], "transform": transform(g), "width": g["width"],
            "height": g["height"], "count": 1, "dtype": dtype, "nodata": nodata,
            "compress": "deflate", "predictor": 3 if "float" in str(dtype) else 2, "tiled": True,
            "blockxsize": 256, "blockysize": 256}


def write(path, arr: np.ndarray, g: dict, decimals: int | None = None) -> None:
    a = arr.astype("float32")
    if decimals is not None:
        a = np.round(a, decimals)
    with rasterio.open(path, "w", **profile(g)) as dst:
        dst.write(a, 1)


def read(path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def district_mask(g: dict) -> np.ndarray:
    return rasterize(district().geometry, out_shape=(g["height"], g["width"]), transform=transform(g),
                     fill=0, default_value=1, dtype="uint8").astype(bool)


def cell_centers(g: dict) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.mgrid[0:g["height"], 0:g["width"]]
    xs = g["minx"] + (cols + 0.5) * g["res"]
    ys = g["maxy"] - (rows + 0.5) * g["res"]
    return xs, ys


def sample(arr: np.ndarray, g: dict, x, y) -> np.ndarray:
    """Value of the grid cell containing each (x, y) in the grid CRS; NaN outside the grid."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    col = np.floor((x - g["minx"]) / g["res"]).astype(int)
    row = np.floor((g["maxy"] - y) / g["res"]).astype(int)
    ok = (row >= 0) & (row < g["height"]) & (col >= 0) & (col < g["width"])
    out = np.full(x.shape, np.nan, dtype="float64")
    out[ok] = arr[row[ok], col[ok]]
    return out


def disk_kernel(radius_m: float, res: float = RES) -> np.ndarray:
    r = int(math.ceil(radius_m / res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return ((xx * res) ** 2 + (yy * res) ** 2 <= radius_m ** 2).astype("float32")


def focal_mean(arr: np.ndarray, radius_m: float) -> np.ndarray:
    """NaN-aware mean within a circular window (the 'mean around each point' buffer)."""
    from scipy.signal import fftconvolve
    k = disk_kernel(radius_m)
    valid = np.isfinite(arr)
    num = fftconvolve(np.where(valid, arr, 0).astype("float64"), k, mode="same")
    den = fftconvolve(valid.astype("float64"), k, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < 0.5] = np.nan
    return out.astype("float32")
