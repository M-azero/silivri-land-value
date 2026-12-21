"""Silivri Land Value Decision Support System: entry point.

Run locally:   streamlit run app/streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="Silivri Land Value DSS", page_icon="🗺️", layout="wide")

import core  # noqa: E402  (after set_page_config)

core.header()

pages = {
    "Explore": [
        st.Page("views/home.py", title="Overview", icon="🏠", default=True),
        st.Page("views/location_value.py", title="Value at a location", icon="📍"),
        st.Page("views/fair_price.py", title="Fair-price check", icon="⚖️"),
        st.Page("views/search.py", title="Search listings", icon="🔎"),
        st.Page("views/filter_map.py", title="Filter & visualise", icon="🗂️"),
    ],
    "Analyse": [
        st.Page("views/scenarios.py", title="Scenarios", icon="🧪"),
        st.Page("views/price_index.py", title="Land price index", icon="📈"),
        st.Page("views/model_info.py", title="Model & accuracy", icon="🤖"),
    ],
    "Data": [
        st.Page("views/upload.py", title="Upload data", icon="⬆️"),
        st.Page("views/update_model.py", title="Update the model", icon="🔁"),
        st.Page("views/downloads.py", title="Downloads", icon="⬇️"),
    ],
}
st.navigation(pages).run()

st.divider()
st.caption(core.DISCLAIMER)
