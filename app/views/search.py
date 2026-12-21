import folium
import numpy as np
import streamlit as st
from streamlit_folium import st_folium

import core

st.title("🔎 Search listings by budget, area and imar")
df = core.listings_with_predictions()
c = st.columns(3)
budget = c[0].slider("Budget (TL)", 0, int(df["fiyat_tl"].max()), (0, 10_000_000), step=250_000)
area = c[1].slider("Area (m²)", 0, int(min(df["m2"].max(), 50_000)), (0, 5_000), step=50)
imar = c[2].multiselect("İmar durumu", sorted(df["imar_durumu"].unique()), default=sorted(df["imar_durumu"].unique()))
c = st.columns(3)
tapu = c[0].multiselect("Tapu", sorted(df["tapu_durumu"].unique()), default=sorted(df["tapu_durumu"].unique()))
top_n = c[1].number_input("Best-value options to highlight", 1, 50, 10)

sel = df[df["fiyat_tl"].between(*budget) & df["m2"].between(*area) & df["imar_durumu"].isin(imar) & df["tapu_durumu"].isin(tapu)].copy()
sel["value_ratio"] = sel["unit_tl_m2"] / sel["pred_tl_m2"]
sel = sel.sort_values("value_ratio")
st.write(f"**{len(sel)}** listings match. Best value = lowest asking price relative to the predicted value.")
if sel.empty:
    st.info("No listing matches these filters. Widen the budget or area range.")
    st.stop()
best = sel.head(int(top_n))
m = core.base_map()
core.add_listings(m, sel.iloc[int(top_n):], color_by="fair_label", name="Other matches", radius=4)
fg = folium.FeatureGroup(name="Best value")
for rank, (_, r) in enumerate(best.iterrows(), 1):
    folium.Marker([r.latitude, r.longitude], popup=folium.Popup(core.listing_popup(r), max_width=280),
                  tooltip=f"#{rank} {r.listing_id}", icon=folium.DivIcon(html=f"<div style='background:#1a9641;color:white;border-radius:50%;width:24px;height:24px;text-align:center;line-height:24px;font-weight:700;border:2px solid white'>{rank}</div>")).add_to(fg)
fg.add_to(m)
st_folium(m, height=500, use_container_width=True, returned_objects=[])
cols = ["listing_id", "ilan_tarihi", "imar_durumu", "tapu_durumu", "m2", "fiyat_tl", "unit_tl_m2", "pred_tl_m2", "value_ratio", "fair_label"]
st.dataframe(sel[cols].round({"pred_tl_m2": 0, "value_ratio": 2}), width="stretch", hide_index=True)
st.download_button("Download results (CSV)", sel[cols].to_csv(index=False).encode("utf-8-sig"), "search_results.csv", "text/csv")
