import folium
import numpy as np
import streamlit as st
from streamlit_folium import st_folium

import core

st.title("📈 Land price index map")
st.write("Predicted TL/m² expressed as an index: **study-area median = 100**. 150 means 50 % above the Silivri "
         "median for the same parcel type; 50 means half of it.")
refs = core.reference_parcels()
c = st.columns(2)
grp = c[0].selectbox("Parcel type", list(core.P.REF_LABELS)[:3], format_func=lambda g: f"{core.P.REF_LABELS[g]}, {refs[g]['m2']:,.0f} m²")
unit = c[1].radio("Spatial unit", ["30 m grid", "Mahalle"], horizontal=True)
val = core.value_grid_for(refs[grp])
med = float(np.nanmedian(val))
st.metric("Index 100 = (TL/m²)", f"{med:,.0f}")
m = core.base_map()
if unit == "30 m grid":
    core.add_raster(m, core.P.price_index(val, med), "index", "Price index", key=f"idx-{grp}-{core.current_version()}-{core.override_key()}")
    mah = None
else:
    mah = core.P.mahalle_index(val, med)
    colors = core.P.INDEX_COLORS
    def style(f):
        v = f["properties"]["price_index"]
        k = int(np.digitize(v, core.P.INDEX_BREAKS[1:-1])) if v is not None else 0
        return {"fillColor": colors[k], "color": "#333", "weight": 0.7, "fillOpacity": 0.75}
    folium.GeoJson(mah.to_json(), style_function=style, name="Mahalle index",
                   tooltip=folium.GeoJsonTooltip(["mahalle", "pred_tl_m2", "price_index"],
                                                 aliases=["Mahalle", "Median TL/m²", "Index"])).add_to(m)
    from branca.colormap import StepColormap
    StepColormap(colors, index=[0, 50, 75, 90, 110, 125, 150, 200, 300], vmin=0, vmax=300,
                 caption="Land price index (study-area median = 100)").add_to(m)
st_folium(m, height=560, use_container_width=True, returned_objects=[])
st.markdown("**Legend:** " + " ".join(f"<span style='background:{c};padding:2px 8px;border:1px solid #999'>{l}</span>"
                                    for c, l in zip(core.P.INDEX_COLORS, core.P.INDEX_LABELS)), unsafe_allow_html=True)
if mah is not None:
    st.dataframe(mah.drop(columns="geometry").sort_values("price_index", ascending=False), hide_index=True, width="stretch")
