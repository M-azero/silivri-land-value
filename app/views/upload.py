import json

import pandas as pd
import streamlit as st

import core
import uploads as U

st.title("⬆️ Upload new data")
tab1, tab2 = st.tabs(["New listings (labels)", "Feature data (new facilities)"])

with tab1:
    st.write("Upload new land listings as **CSV** or **GeoJSON** (points). Every row is checked; only valid rows "
             "are added. Added listings are used the next time you **update the model**.")
    st.dataframe(pd.DataFrame({"column": list(U.LISTING_COLUMNS), "content": list(U.LISTING_COLUMNS.values())}),
                 hide_index=True, width="stretch")
    c = st.columns(2)
    c[0].download_button("Template (CSV)", U.template_csv(), "listings_template.csv", "text/csv")
    c[1].download_button("Template (GeoJSON)", U.template_geojson(), "listings_template.geojson", "application/geo+json")
    f = st.file_uploader("Listings file", type=["csv", "geojson", "json"], key="lst")
    if f is not None:
        try:
            raw = U.read_upload(f)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()
        valid, errors = U.validate_listings(raw)
        st.write(f"Rows in file: **{len(raw)}** · valid: **{len(valid)}** · with problems: **{len(raw) - len(valid)}**")
        if len(errors):
            st.error("Some rows have problems and will not be added:")
            st.dataframe(errors, hide_index=True, width="stretch")
        if len(valid):
            st.dataframe(valid, hide_index=True, width="stretch")
            if st.button(f"Add {len(valid)} valid listing(s)", type="primary"):
                n = U.add_listings(valid)
                st.cache_data.clear()
                st.success(f"{n} listing(s) added. Go to **Update the model** to retrain with them.")
    up = core.UPLOADS / "uploaded_listings.csv"
    if up.exists():
        st.info(f"Uploaded listings stored: {len(pd.read_csv(up))}")
        if st.button("Remove all uploaded listings"):
            U.clear_listings(); st.cache_data.clear(); st.rerun()

with tab2:
    st.write("Upload new facilities (e.g. a planned school or rail station) as **CSV** (latitude, longitude, name) "
             "or **GeoJSON** (points, lines or polygons). The matching distance layer is recomputed locally and used "
             "by predictions, scenarios and retraining.")
    st.download_button("Template (CSV)", U.template_features_csv(), "features_template.csv", "text/csv")
    layer = st.selectbox("Layer", list(U.FEATURE_LAYERS))
    f2 = st.file_uploader("Feature file", type=["csv", "geojson", "json"], key="feat")
    if f2 is not None:
        try:
            gdf = U.read_feature_upload(f2)
            st.success(f"{len(gdf)} feature(s) read; all inside the study area.")
            st.dataframe(pd.DataFrame(gdf.drop(columns="geometry")).head(50), hide_index=True)
            if st.button(f"Apply to '{layer}'", type="primary"):
                U.apply_feature_upload(gdf, U.FEATURE_LAYERS[layer])
                st.cache_data.clear(); st.cache_resource.clear()
                st.success("Distance layer updated. Maps and predictions now include the new features.")
        except Exception as e:
            st.error(f"Problem with the file: {e}")
    log = core.UPLOADS / "feature_uploads.json"
    if log.exists():
        st.write("Feature uploads in use:")
        st.dataframe(pd.DataFrame(json.loads(log.read_text(encoding="utf-8"))), hide_index=True)
        if st.button("Remove all feature uploads"):
            U.clear_feature_uploads(); st.cache_data.clear(); st.cache_resource.clear(); st.rerun()
