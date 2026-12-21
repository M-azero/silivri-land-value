"""Global Moran's I and LISA (local Moran) for land value."""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN

from .config import CRS, DATA, FIGURES, OUTPUTS, TABLES
from .grid import district

LISA_COLORS = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "High-Low": "#fdae61", "Low-High": "#abd9e9",
               "Not significant": "#d9d9d9"}


def run(k: int = 8, permutations: int = 999, seed: int = 42) -> dict:
    df = pd.read_csv(DATA / "regression_dataset.csv")
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs=CRS)
    y = np.log(gdf["unit_tl_m2"].values)
    # jitter identical coordinates (several shares of one parcel) by 1 cm so KNN is defined
    coords = np.c_[gdf.x, gdf.y] + np.random.default_rng(seed).normal(0, 0.01, (len(gdf), 2))
    w = KNN.from_array(coords, k=k)
    w.transform = "R"
    np.random.seed(seed)
    mi = Moran(y, w, permutations=permutations)
    lisa = Moran_Local(y, w, permutations=permutations, seed=seed)

    quad = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
    gdf["lisa_I"] = lisa.Is
    gdf["lisa_p"] = lisa.p_sim
    gdf["lisa_cluster"] = [quad[q] if p < 0.05 else "Not significant" for q, p in zip(lisa.q, lisa.p_sim)]
    gdf[["listing_id", "unit_tl_m2", "lisa_I", "lisa_p", "lisa_cluster", "geometry"]].to_crs("EPSG:4326") \
        .to_file(OUTPUTS / "lisa.gpkg", layer="lisa", driver="GPKG")

    res = {"variable": "log(unit_tl_m2)", "weights": f"{k} nearest neighbours, row-standardised",
           "n": len(gdf), "morans_I": round(mi.I, 4), "expected_I": round(mi.EI, 4),
           "z_score": round(mi.z_sim, 3), "p_value_perm": round(mi.p_sim, 4), "permutations": permutations,
           **{f"lisa_{k_}": int(v) for k_, v in gdf["lisa_cluster"].value_counts().items()}}
    pd.DataFrame([res]).to_csv(TABLES / "morans_i.csv", index=False)

    # Moran scatter plot
    z = (y - y.mean()) / y.std()
    lag = w.sparse @ z
    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=150)
    for lab, col in LISA_COLORS.items():
        sel = (gdf["lisa_cluster"] == lab).values
        ax.scatter(z[sel], lag[sel], s=12, c=col, edgecolor="k", linewidth=0.2, label=f"{lab} ({sel.sum()})")
    ax.legend(loc="upper left", title="LISA cluster (p < 0.05)", fontsize=8)
    b = np.polyfit(z, lag, 1)
    xs = np.linspace(z.min(), z.max(), 10)
    ax.plot(xs, b[0] * xs + b[1], "k-", lw=1)
    ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel("log(TL/m²), standardised"); ax.set_ylabel("spatial lag")
    ax.set_title(f"Moran scatter plot: I = {mi.I:.3f}, p = {mi.p_sim:.3f} ({permutations} permutations)")
    fig.savefig(FIGURES / "moran_scatter.png", bbox_inches="tight"); plt.close(fig)

    # LISA map
    fig, ax = plt.subplots(figsize=(9, 8), dpi=150)
    district().boundary.plot(ax=ax, color="black", linewidth=0.8)
    for lab, col in LISA_COLORS.items():
        sub = gdf[gdf["lisa_cluster"] == lab]
        if len(sub):
            sub.plot(ax=ax, color=col, markersize=22 if lab != "Not significant" else 10, edgecolor="k",
                     linewidth=0.3, label=f"{lab} ({len(sub)})")
    ax.legend(loc="upper right", title="LISA cluster (p < 0.05)")
    ax.set_title(f"LISA clusters of land value (TL/m²), Silivri\nGlobal Moran's I = {mi.I:.3f} (p = {mi.p_sim:.3f})")
    ax.set_xlabel("Easting (m, UTM 35N)"); ax.set_ylabel("Northing (m)")
    fig.savefig(FIGURES / "lisa_map.png", bbox_inches="tight"); plt.close(fig)
    return res
