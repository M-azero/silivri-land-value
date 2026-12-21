import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core

st.title("⚖️ Fair-price check for buyers")
st.write("Compare an asking price with the model's predicted value. A listing is **underpriced** when the asking "
         "TL/m² is more than the tolerance below the prediction, **overpriced** when it is more than the tolerance "
         "above, and **fair** otherwise.")
tol = st.slider("Tolerance (± %)", 5, 40, 15)

mode = st.radio("Check", ["A listing in the dataset", "A new listing (enter its details)"], horizontal=True)
df = core.listings_with_predictions(tol)

if mode.startswith("A listing"):
    lid = st.selectbox("Listing", df["listing_id"],
                       format_func=lambda i: (lambda r: f"{i} · {r.imar_durumu} · {r.m2:,.0f} m² · {r.fiyat_tl:,.0f} TL")(df.set_index('listing_id').loc[i]))
    r = df.set_index("listing_id").loc[lid]
    lat, lon, asking, m2 = r.latitude, r.longitude, r.unit_tl_m2, r.m2
    pred = r.pred_tl_m2
    st.caption("For listings used to train the model the prediction is **out-of-fold**: it comes from a model that "
               "did not see this listing (spatial cross-validation), so the check is fair.")
else:
    st.session_state.setdefault("fp_pt", [41.08, 28.24])
    m = core.base_map()
    folium.Marker(st.session_state["fp_pt"], icon=folium.Icon(color="red")).add_to(m)
    out = st_folium(m, height=380, use_container_width=True, returned_objects=["last_clicked"], key="fpmap")
    if out and out.get("last_clicked"):
        pt = [out["last_clicked"]["lat"], out["last_clicked"]["lng"]]
        if pt != st.session_state["fp_pt"]:
            st.session_state["fp_pt"] = pt
            st.rerun()
    c = st.columns(4)
    lat = c[0].number_input("Latitude", value=float(st.session_state["fp_pt"][0]), format="%.6f")
    lon = c[1].number_input("Longitude", value=float(st.session_state["fp_pt"][1]), format="%.6f")
    m2 = c[2].number_input("Area (m²)", 50.0, 500_000.0, 500.0, step=50.0)
    price = c[3].number_input("Asking price (TL)", 10_000.0, 5e9, 2_500_000.0, step=50_000.0)
    c = st.columns(4)
    imar = c[0].selectbox("İmar durumu", list(core.IMAR_CHOICES))
    hisseli = c[1].selectbox("Tapu", ["Müstakil Tapulu", "Hisseli Tapu"]) == "Hisseli Tapu"
    emsal = c[2].text_input("Emsal (optional)", "")
    gabari = c[3].text_input("Gabari m (optional)", "")
    if not core.inside_study_area(lat, lon)[0]:
        st.error("The location is outside the Silivri land area. Click inside the district.")
        st.stop()
    try:
        parcel = core.parcel_dict(core.IMAR_CHOICES[imar], m2, hisseli, emsal or None, gabari or None)
    except ValueError:
        st.error("Emsal and gabari must be numbers or empty.")
        st.stop()
    pred = float(core.predict_points([lat], [lon], [parcel])[0])
    asking = price / m2

label, diff = core.fair_label(asking, pred, tol)
color = core.LABEL_COLORS[label]
c = st.columns(4)
c[0].metric("Asking (TL/m²)", f"{asking:,.0f}")
c[1].metric("Predicted (TL/m²)", f"{pred:,.0f}")
c[2].metric("Difference", f"{diff:+.1f} %")
c[3].markdown(f"<div style='background:{color};padding:18px;border-radius:8px;text-align:center;"
              f"font-size:22px;font-weight:700;color:#111'>{label}</div>", unsafe_allow_html=True)
st.write(f"Fair range at ±{tol} %: **{pred * (1 - tol / 100):,.0f} – {pred * (1 + tol / 100):,.0f} TL/m²**, "
         f"i.e. **{pred * (1 - tol / 100) * m2:,.0f} – {pred * (1 + tol / 100) * m2:,.0f} TL** for {m2:,.0f} m².")
st.caption("Model error is large for single parcels (see *Model & accuracy*); use the label as a first screening, "
           "not as a valuation.")

st.subheader("All listings")
st.dataframe(df["fair_label"].value_counts().rename("listings"), width="content")
