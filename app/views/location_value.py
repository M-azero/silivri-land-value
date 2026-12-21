import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core

st.title("📍 Value at a location")
st.write("Click on the map (or type coordinates) to estimate the land value of a parcel at that location.")

with st.form("parcel"):
    c = st.columns(5)
    imar = c[0].selectbox("İmar durumu", list(core.IMAR_CHOICES))
    m2 = c[1].number_input("Area (m²)", 50.0, 500_000.0, 1000.0, step=50.0)
    hisseli = c[2].selectbox("Tapu", ["Müstakil Tapulu", "Hisseli Tapu"]) == "Hisseli Tapu"
    emsal = c[3].text_input("Emsal (optional)", "")
    gabari = c[4].text_input("Gabari m (optional)", "")
    st.form_submit_button("Apply")

st.session_state.setdefault("loc_pt", [41.08, 28.24])
m = core.base_map()
import folium
df = core.listings()
core.add_listings(m, df, radius=3, name="Listings")
folium.Marker(st.session_state["loc_pt"], icon=folium.Icon(color="red", icon="map-marker")).add_to(m)
out = st_folium(m, height=480, use_container_width=True, returned_objects=["last_clicked"], key="locmap")
if out and out.get("last_clicked"):
    pt = [out["last_clicked"]["lat"], out["last_clicked"]["lng"]]
    if pt != st.session_state["loc_pt"]:
        st.session_state["loc_pt"] = pt
        st.rerun()

c1, c2 = st.columns(2)
lat = c1.number_input("Latitude", value=float(st.session_state["loc_pt"][0]), format="%.6f")
lon = c2.number_input("Longitude", value=float(st.session_state["loc_pt"][1]), format="%.6f")

if not core.inside_study_area(lat, lon)[0]:
    st.error("This point is outside the Silivri land area covered by the model. Click inside the district boundary.")
    st.stop()
try:
    parcel = core.parcel_dict(core.IMAR_CHOICES[imar], m2, hisseli, emsal or None, gabari or None)
except ValueError:
    st.error("Emsal and gabari must be numbers (e.g. 0.30 and 9.5) or left empty.")
    st.stop()
pred = float(core.predict_points([lat], [lon], [parcel])[0])
refs = core.reference_parcels()
ref_grid = core.value_grid_for(refs[core.IMAR_CHOICES[imar]] if core.IMAR_CHOICES[imar] in refs else refs["tarla"])
idx = pred / np.nanmedian(ref_grid) * 100

c = st.columns(3)
c[0].metric("Predicted value (TL/m²)", f"{pred:,.0f}")
c[1].metric("Parcel value (million TL)", f"{pred * m2 / 1e6:,.2f}")
c[2].metric("Price index", f"{idx:.0f}", help="Relative to the median predicted value of the same parcel type over Silivri.")

with st.expander("Location features at this point (computed from the local feature layers)"):
    f = core.features_at(lat, lon).T.rename(columns={0: "value"})
    f["unit / source"] = [core.F.LOCATION_FEATURES.get(n, ("", ""))[0] + " · " + core.F.LOCATION_FEATURES.get(n, ("", ""))[1] for n in f.index]
    st.dataframe(f, width="stretch")

st.subheader("Nearest listings")
x, y = core.TO_UTM.transform(lon, lat)
d = core.listings_with_predictions()
d["distance_km"] = np.hypot(d["x"] - x, d["y"] - y) / 1000
near = d.nsmallest(5, "distance_km")[["listing_id", "distance_km", "ilan_tarihi", "imar_durumu", "tapu_durumu", "m2",
                                      "fiyat_tl", "unit_tl_m2", "pred_tl_m2", "fair_label"]]
st.dataframe(near.round({"distance_km": 2, "pred_tl_m2": 0}), width="stretch", hide_index=True)
