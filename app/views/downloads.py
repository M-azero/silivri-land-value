import io
import json

import numpy as np
import pandas as pd
import rasterio
import streamlit as st

import core
from landval.grid import profile, study_grid

st.title("⬇️ Download valuation results")
st.caption(f"Model v{core.current_version()} · generated {core.stamp()} · guidance only, not an official appraisal.")
df = core.listings_with_predictions()
cols = ["listing_id", "ilan_tarihi", "latitude", "longitude", "imar_durumu", "tapu_durumu", "m2", "fiyat_tl",
        "unit_tl_m2", "pred_tl_m2", "diff_pct", "fair_label"]
st.download_button("Listings with predicted value and fair-price label (CSV)",
                   df[cols].round(1).to_csv(index=False).encode("utf-8-sig"), "listing_valuation.csv", "text/csv")

refs = core.reference_parcels()
grp = st.selectbox("Parcel type for the grids", list(core.P.REF_LABELS)[:3], format_func=lambda g: core.P.REF_LABELS[g])
val = core.value_grid_for(refs[grp])
idx = core.P.price_index(val)


def tif_bytes(arr):
    buf = io.BytesIO()
    with rasterio.MemoryFile() as mem:
        with mem.open(**profile(study_grid())) as dst:
            dst.write(arr.astype("float32"), 1)
        buf.write(mem.read())
    return buf.getvalue()


c = st.columns(2)
c[0].download_button("Predicted value grid, 30 m (GeoTIFF, TL/m²)", tif_bytes(np.round(val)), f"value_tl_m2_{grp}.tif")
c[1].download_button("Price index grid, 30 m (GeoTIFF, median = 100)", tif_bytes(np.round(idx, 1)), f"price_index_{grp}.tif")
mah = core.P.mahalle_index(val)
c = st.columns(2)
c[0].download_button("Mahalle price index (CSV)", mah.drop(columns="geometry").to_csv(index=False).encode("utf-8-sig"), f"mahalle_index_{grp}.csv")
c[1].download_button("Mahalle price index (GeoJSON)", mah.to_json().encode("utf-8"), f"mahalle_index_{grp}.geojson")
comp = core.OUTPUTS / "tables" / "model_comparison.csv"
if comp.exists():
    st.download_button("Model comparison table (CSV)", comp.read_bytes(), "model_comparison.csv")
st.download_button("Model versions (JSON)", json.dumps(core.M.registry(), indent=1, default=str).encode(), "model_registry.json")
