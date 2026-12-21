import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core

st.title("🗂️ Filter and visualise listings and predictions")
df = core.listings_with_predictions()
refs = core.reference_parcels()
c = st.columns(3)
imar = c[0].multiselect("İmar durumu (listings)", sorted(df["imar_durumu"].unique()), default=sorted(df["imar_durumu"].unique()))
grp = c[1].selectbox("Prediction surface: parcel type", list(core.P.REF_LABELS)[:3], format_func=lambda g: core.P.REF_LABELS[g])
classes = c[2].multiselect("Value class (price index)", core.P.INDEX_LABELS, default=core.P.INDEX_LABELS)
c = st.columns(3)
tapu = c[0].multiselect("Tapu durumu", sorted(df["tapu_durumu"].unique()), default=sorted(df["tapu_durumu"].unique()))
labels = c[1].multiselect("Fair-price check (±15 %)", ["Underpriced", "Fair", "Overpriced"],
                          default=["Underpriced", "Fair", "Overpriced"])

val = core.value_grid_for(refs[grp])
idx = core.P.price_index(val)
cls = core.value_class(np.nan_to_num(idx, nan=-1))
show = np.where(np.isin(cls, classes) & np.isfinite(idx), idx, np.nan)

df["pred_index"] = df["pred_tl_m2"] / np.nanmedian(val) * 100
df["value_class"] = core.value_class(df["unit_tl_m2"] / np.nanmedian(val) * 100)
sel = df[df["imar_durumu"].isin(imar) & df["value_class"].isin(classes) & df["tapu_durumu"].isin(tapu)
         & df["fair_label"].isin(labels)]
c[2].metric("Listings shown", len(sel))

m = core.base_map()
core.add_raster(m, show, "index", "Price index", key=f"filter-{grp}-{'-'.join(classes)}-{core.current_version()}-{core.override_key()}")
core.add_listings(m, sel, color_by="fair_label", name="Listings")
folium.LayerControl(collapsed=True).add_to(m)
st_folium(m, height=520, use_container_width=True, returned_objects=[])
st.caption(f"Grid: price index of a {core.P.REF_LABELS[grp]} parcel ({refs[grp]['m2']:,.0f} m²), median = 100. "
           f"Points: listings coloured by fair-price check. Listing value class uses the asking TL/m².")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Listings by İmar durumu and value class**")
    st.dataframe(pd.crosstab(sel["imar_durumu"], sel["value_class"]), width="stretch")
with c2:
    st.markdown("**Area of each value class (grid)**")
    a = pd.Series(cls[np.isfinite(idx)]).value_counts().reindex(core.P.INDEX_LABELS).fillna(0) * 0.0009
    st.bar_chart(a.rename("km²"))
