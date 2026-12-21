import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core

st.title("🧪 Scenarios")
refs = core.reference_parcels()
tab1, tab2 = st.tabs(["Change emsal (zoning)", "Add a station, park or other facility"])

with tab1:
    st.write("How much would land be worth if the zoning plan allowed a different **emsal (KAKS)**? "
             "The map shows the change for a reference parcel everywhere in Silivri.")
    c = st.columns(4)
    grp = c[0].selectbox("Parcel type", ["konut", "villa", "ticari"], format_func=lambda g: core.P.REF_LABELS[g])
    base = refs[grp]
    base_emsal = base["emsal"] if np.isfinite(base["emsal"]) else 0.3
    c[1].metric("Current emsal (median)", f"{base_emsal:.2f}")
    new_emsal = c[2].slider("New emsal", 0.05, 3.0, float(min(3.0, round(base_emsal * 2, 2))), 0.05)
    area = c[3].number_input("Parcel area (m²)", 100.0, 50_000.0, float(base["m2"]), step=50.0)
    p0 = dict(base, emsal=base_emsal, m2=area)
    p1 = dict(base, emsal=new_emsal, m2=area)
    v0, v1 = core.value_grid_for(p0), core.value_grid_for(p1)
    diff = v1 - v0
    c = st.columns(3)
    c[0].metric("Median before (TL/m²)", f"{np.nanmedian(v0):,.0f}")
    c[1].metric("Median after (TL/m²)", f"{np.nanmedian(v1):,.0f}", f"{(np.nanmedian(v1) / np.nanmedian(v0) - 1) * 100:+.1f} %")
    c[2].metric("Change per parcel (TL)", f"{np.nanmedian(diff) * area:,.0f}")
    m = core.base_map()
    core.add_raster(m, diff, "diff", "Change in TL/m²")
    st_folium(m, height=480, use_container_width=True, returned_objects=[], key="emsalmap")
    st.caption("Tree models change in steps, so small emsal changes may not move the value. The effect learned "
               "from 300 listings is approximate.")

with tab2:
    st.write("Place new facilities on the map (click to add). The distance layer is recomputed locally and the "
             "value surface is predicted again.")
    kinds = {"Rail / metro station": "dist_station_m", "Park": "dist_park_m", "School": "dist_school_m",
             "Hospital": "dist_hospital_m", "Bus stop": "dist_bus_stop_m", "Main road (point access)": "dist_main_road_m"}
    c = st.columns(3)
    kind = c[0].selectbox("Facility", list(kinds))
    grp2 = c[1].selectbox("Parcel type ", list(core.P.REF_LABELS)[:3], format_func=lambda g: core.P.REF_LABELS[g])
    st.session_state.setdefault("new_pts", [])
    if c[2].button("Clear new facilities"):
        st.session_state["new_pts"] = []
    m = core.base_map()
    for p in st.session_state["new_pts"]:
        folium.Marker(p, icon=folium.Icon(color="green", icon="star"), tooltip=kind).add_to(m)
    feat = kinds[kind]
    pts = st.session_state["new_pts"]
    if pts:
        lats, lons = zip(*pts)
        xs, ys = core.TO_UTM.transform(lons, lats)
        new_d = core.distance_with_points(feat, xs, ys)
        v0 = core.value_grid_for(refs[grp2])
        v1 = core.value_grid_for(refs[grp2], {feat: new_d})
        diff = v1 - v0
        core.add_raster(m, diff, "diff", "Change in TL/m²")
    out = st_folium(m, height=500, use_container_width=True, returned_objects=["last_clicked"], key="facmap")
    if out and out.get("last_clicked"):
        pt = [round(out["last_clicked"]["lat"], 6), round(out["last_clicked"]["lng"], 6)]
        if pt not in st.session_state["new_pts"]:
            if core.inside_study_area(*pt)[0]:
                st.session_state["new_pts"].append(pt)
                st.rerun()
            else:
                st.warning("Place facilities inside the Silivri land area.")
    if pts:
        g = core.study_grid()
        cx, cy = core.cell_centers(g)
        dmin = np.min([np.hypot(cx - x, cy - y) for x, y in zip(xs, ys)], axis=0)
        rows = []
        for r in (500, 1000, 2000, 5000):
            sel = (dmin <= r) & np.isfinite(diff)
            rows.append({"within": f"{r / 1000:g} km", "cells": int(sel.sum()),
                         "mean change TL/m²": round(float(np.nanmean(diff[sel])), 0) if sel.any() else 0,
                         "mean change %": round(float(np.nanmean(diff[sel] / v0[sel]) * 100), 1) if sel.any() else 0})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Click on the map to add a facility.")
