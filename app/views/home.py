import numpy as np
import streamlit as st
from streamlit_folium import st_folium

import core

st.title("🏠 Overview")
st.write(
    "This decision-support system estimates **land value (TL/m²)** for any location in **Silivri (İstanbul)**. "
    f"It combines {len(core.listings())} land listings with {len(core.F.location_feature_names())} location features "
    "(OpenStreetMap distances, Sentinel-2 indices, terrain and land cover) and a machine-learning model validated "
    "with spatial block cross-validation."
)
df = core.listings_with_predictions()
card = core.model_card()
c = st.columns(4)
c[0].metric("Listings", f"{len(df)}")
c[1].metric("Median asking TL/m²", f"{df['unit_tl_m2'].median():,.0f}")
c[2].metric("Spatial-CV R²", f"{card.get('R2', float('nan')):.2f}")
c[3].metric("Spatial-CV RMSE (TL/m²)", f"{card.get('RMSE_TL_m2', float('nan')):,.0f}")
st.caption(f"Model in use: **{card['model']}**, version {card['version']}, trained {card['trained_at'][:16].replace('T', ' ')}.")

refs = core.reference_parcels()
grp = st.radio("Reference parcel for the value surface", list(core.P.REF_LABELS)[:3], horizontal=True,
               format_func=lambda g: f"{core.P.REF_LABELS[g]}, {refs[g]['m2']:,.0f} m²")
val = core.value_grid_for(refs[grp])
m = core.base_map()
core.add_raster(m, val, "value", f"Predicted TL/m² ({grp})", key=f"home-{grp}-{core.current_version()}-{core.override_key()}")
core.add_listings(m, df, color_by="fair_label", name="Listings (colour = fair-price check)")
import folium
folium.LayerControl(collapsed=True).add_to(m)
st_folium(m, height=560, use_container_width=True, returned_objects=[])
st.caption("Listing colours: green = underpriced, yellow = fair, red = overpriced (asking price vs. predicted "
           "value, ±15 %). The value surface is the predicted TL/m² of the selected reference parcel on a 30 m grid.")

st.subheader("How to use")
st.markdown("""
- **Value at a location**: click anywhere to get the predicted TL/m² and nearby listings.
- **Fair-price check**: is an asking price fair? Compare it with the predicted value.
- **Search listings**: find the best-value listings within your budget.
- **Scenarios**: change emsal or add a rail/metro station or park and see how values change.
- **Land price index**: TL/m² as an index (study-area median = 100) per grid cell or mahalle.
- **Upload data / Update the model**: add new listings or feature data, retrain and compare accuracy.
""")
