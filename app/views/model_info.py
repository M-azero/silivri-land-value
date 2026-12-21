import pandas as pd
import streamlit as st

import core

st.title("🤖 Model and accuracy")
card = core.model_card()
st.write(f"Active model: **{card['model']} v{card['version']}**, trained {card['trained_at']} on {card['n_train']} listings.")
tables = core.OUTPUTS / "tables"
figs = core.OUTPUTS / "figures"
if (tables / "model_comparison.csv").exists():
    st.subheader("Model comparison (spatial block cross-validation)")
    st.dataframe(pd.read_csv(tables / "model_comparison.csv"), hide_index=True, width="stretch")
    st.caption("R² and RMSE are computed on TL/m². *Nested* = hyper-parameters tuned inside each training fold "
               "(unbiased); *tuned* = best of the random search evaluated on the same spatial folds.")
c1, c2 = st.columns(2)
for col, name, cap in ((c1, "shap_beeswarm.png", "SHAP values of the best model"),
                       (c2, "shap_bar.png", "Mean |SHAP| feature importance"),
                       (c1, "lisa_map.png", "LISA clusters of land value"),
                       (c2, "moran_scatter.png", "Moran scatter plot"),
                       (c1, "cv_blocks.png", "Spatial CV folds"),
                       (c2, "observed_vs_predicted.png", "Observed vs predicted (out-of-fold)")):
    if (figs / name).exists():
        col.image(str(figs / name), caption=cap, width="stretch")
st.subheader("Model versions")
st.dataframe(pd.DataFrame(core.M.registry()), hide_index=True, width="stretch")
