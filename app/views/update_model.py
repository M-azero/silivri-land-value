import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import core
from landval import features as F
from landval import models as M

st.title("🔁 Update the model")
old = core.bundle()
base = pd.read_csv(core.DATA / "regression_dataset.csv")
up_path = core.UPLOADS / "uploaded_listings.csv"
up = pd.read_csv(up_path) if up_path.exists() else pd.DataFrame()
ov = core.load_overrides()
c = st.columns(4)
c[0].metric("Active model version", f"v{old['version']}", help=old["model_name"])
c[1].metric("Trained on", old["trained_at"][:10], help=old["trained_at"].replace("T", " "))
c[2].metric("Listings (base + uploaded)", f"{len(base)} + {len(up)}")
c[3].metric("Feature layers updated", len(ov))
st.caption(f"Active model: **{old['model_name']}**, version {old['version']}, trained "
           f"{old['trained_at'].replace('T', ' ')} on {old['n_train']} listings.")

with st.form("retrain"):
    cc = st.columns(3)
    which = cc[0].multiselect("Models to compare", M.ML_MODELS,
                              default=[old["model_name"]] if old["model_name"] in M.ML_MODELS else ["LightGBM"])
    n_iter = cc[1].slider("Hyper-parameter settings tried per model", 3, 20, 8)
    note = cc[2].text_input("Note for this version", "retrained with uploaded data")
    go = st.form_submit_button("Retrain, evaluate and predict again", type="primary")

if go:
    df = pd.concat([base, up], ignore_index=True) if len(up) else base.copy()
    if ov:  # recompute location features with the updated layers
        loc = F.location_features(df["x"].values, df["y"].values, ov)
        df[loc.columns] = loc.values
    prog = st.status("Training …", expanded=True)
    res = M.train_all(df, n_iter=n_iter, models=which, nested=False, log=prog.write)
    best = res["comparison"].sort_values("tuned_RMSE_TL_m2").iloc[0]
    oof = res["oof"][best["model"]]
    cv = {"R2": best["tuned_R2"], "RMSE_TL_m2": best["tuned_RMSE_TL_m2"], "MAE_TL_m2": best["tuned_MAE_TL_m2"],
          "MAPE_pct": best["tuned_MAPE_pct"], "R2_log": best["tuned_R2_log"], "cv": "spatial block CV (5 folds)"}
    new = M.fit_final(df, best["model"], best["best_params"], res["cols"], cv, note=note)
    prog.update(label=f"New model v{new['version']} saved", state="complete")
    pd.DataFrame({"listing_id": df["listing_id"], "pred_tl_m2": np.exp(oof).round(0)}) \
        .to_csv(M.oof_path(new["version"]), index=False)
    st.session_state["update_result"] = {"old": old["version"], "new": new["version"], "n_up": len(up)}
    st.cache_data.clear(); st.cache_resource.clear()

r = st.session_state.get("update_result")
if r:
    o, n = M.load_model(r["old"]), M.load_model(r["new"])
    st.subheader(f"Before and after: v{o['version']} → v{n['version']}")
    rows = []
    for b, when in ((o, "before"), (n, "after")):
        rows.append({"": when, "version": b["version"], "model": b["model_name"], "trained": b["trained_at"],
                     "listings": b["n_train"], "R²": round(b["cv"].get("R2", np.nan), 3),
                     "RMSE TL/m²": round(b["cv"].get("RMSE_TL_m2", np.nan)),
                     "MAE TL/m²": round(b["cv"].get("MAE_TL_m2", np.nan))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Accuracy is the spatial block cross-validation score of each version on its own training data.")
    if r["n_up"]:
        u = pd.read_csv(up_path)
        Xu = u[o["features"]]
        po = M.predict_tl(o, Xu)
        st.write(f"Old model v{o['version']} on the {len(u)} uploaded listings (not seen in training): "
                 f"RMSE **{np.sqrt(np.mean((po - u['unit_tl_m2']) ** 2)):,.0f} TL/m²**, "
                 f"MAPE **{np.mean(np.abs(po - u['unit_tl_m2']) / u['unit_tl_m2']) * 100:.0f} %**.")
    refs = core.reference_parcels()
    grp = st.selectbox("Map for parcel type", list(core.P.REF_LABELS)[:3], format_func=lambda g: core.P.REF_LABELS[g])
    v_old = core.P.predict_grid(o, refs[grp], loc=core.grid_locations(core.override_key()))
    v_new = core.P.predict_grid(n, refs[grp], loc=core.grid_locations(core.override_key()))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Updated price index (v{n['version']}), median = 100**")
        m = core.base_map(zoom=10)
        core.add_raster(m, core.P.price_index(v_new), "index", "Index")
        st_folium(m, height=420, use_container_width=True, returned_objects=[], key="upd1")
    with c2:
        st.markdown(f"**Change in predicted TL/m² (v{n['version']} − v{o['version']})**")
        m = core.base_map(zoom=10)
        core.add_raster(m, v_new - v_old, "diff", "Change")
        st_folium(m, height=420, use_container_width=True, returned_objects=[], key="upd2")

st.subheader("Model versions")
reg = pd.DataFrame(M.registry())
st.dataframe(reg, hide_index=True, width="stretch")
if len(reg) > 1:
    v = st.selectbox("Activate a version", reg["version"], index=len(reg) - 1)
    if st.button("Activate"):
        (core.ROOT / "models" / "CURRENT").write_text(str(v))
        st.cache_data.clear(); st.cache_resource.clear(); st.rerun()
