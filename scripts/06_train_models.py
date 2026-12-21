"""Train, tune and compare Random Forest, XGBoost, LightGBM (+ ridge baseline) with spatial block CV; SHAP."""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from landval import models as M  # noqa: E402
from landval.config import FIGURES, MODELS, OUTPUTS, TABLES  # noqa: E402
from landval.grid import district  # noqa: E402

for f in [*MODELS.glob("*"), *(OUTPUTS / "predictions").glob("*.csv")]:   # fresh registry for the baseline run
    f.unlink()
df = M.load_training()
res = M.train_all(df, n_iter=20, nested_iter=12)

tun = res["tuning"].copy()
tun["params"] = tun["params"].apply(lambda p: json.dumps(p, default=str))
tun.round(4).to_csv(TABLES / "tuning_results.csv", index=False)
comp = res["comparison"].copy()
comp["best_params"] = comp["best_params"].apply(lambda p: json.dumps(p, default=str))
comp.round(4).to_csv(TABLES / "model_comparison_full.csv", index=False)
show = comp[["model", "default_R2", "default_RMSE_TL_m2", "tuned_R2", "tuned_RMSE_TL_m2", "nested_R2",
             "nested_RMSE_TL_m2", "nested_MAE_TL_m2", "nested_MAPE_pct", "nested_R2_log"]].copy()
show.columns = ["Model", "R² (default)", "RMSE TL/m² (default)", "R² (tuned)", "RMSE TL/m² (tuned)",
                "R² (nested CV)", "RMSE TL/m² (nested CV)", "MAE TL/m² (nested CV)", "MAPE % (nested CV)",
                "R² log scale (nested CV)"]
show = show.round({"R² (default)": 3, "R² (tuned)": 3, "R² (nested CV)": 3, "R² log scale (nested CV)": 3,
                   "RMSE TL/m² (default)": 0, "RMSE TL/m² (tuned)": 0, "RMSE TL/m² (nested CV)": 0,
                   "MAE TL/m² (nested CV)": 0, "MAPE % (nested CV)": 1})
show.to_csv(TABLES / "model_comparison.csv", index=False)
(TABLES / "model_comparison.md").write_text(show.to_markdown(index=False), encoding="utf-8")
print(show.to_string(index=False))

best = res["best_name"]
row = res["comparison"].set_index("model").loc[best]
cv = {"R2": row["nested_R2"], "RMSE_TL_m2": row["nested_RMSE_TL_m2"], "MAE_TL_m2": row["nested_MAE_TL_m2"],
      "MAPE_pct": row["nested_MAPE_pct"], "R2_log": row["nested_R2_log"],
      "cv": "nested spatial block CV (5 outer folds, 3 km blocks)"}
bundle = M.fit_final(df, best, res["best_params"], res["cols"], cv, note="baseline model, 300 listings")
print("best model:", best, res["best_params"])

oof = np.exp(res["oof"][best])
pd.DataFrame({"listing_id": df["listing_id"], "pred_tl_m2": oof.round(0)}).to_csv(M.oof_path(bundle["version"]), index=False)

# figures: CV blocks and observed vs predicted
fold_id = np.zeros(len(df), int)
for k, (_, te) in enumerate(res["folds"]):
    fold_id[te] = k + 1
fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
district().boundary.plot(ax=ax, color="k", lw=0.7)
sc = ax.scatter(df.x, df.y, c=fold_id, cmap="tab10", s=14, edgecolor="k", lw=0.2)
for xb in np.arange(np.floor(df.x.min() / M.BLOCK_M) * M.BLOCK_M, df.x.max() + M.BLOCK_M, M.BLOCK_M):
    ax.axvline(xb, color="grey", lw=0.3)
for yb in np.arange(np.floor(df.y.min() / M.BLOCK_M) * M.BLOCK_M, df.y.max() + M.BLOCK_M, M.BLOCK_M):
    ax.axhline(yb, color="grey", lw=0.3)
ax.legend(*sc.legend_elements(), title="CV fold", loc="upper right")
ax.set_title(f"Spatial block cross-validation: {M.BLOCK_M / 1000:.0f} km blocks, {M.N_FOLDS} folds")
fig.savefig(FIGURES / "cv_blocks.png", bbox_inches="tight"); plt.close(fig)

names = list(res["comparison"]["model"])
fig, axes = plt.subplots(2, 4, figsize=(20, 9.6), dpi=120)
for ax in axes.ravel()[len(names):]:
    ax.set_axis_off()
for ax, name in zip(axes.ravel(), names):
    p = np.exp(res["oof"][name])
    ax.scatter(df.unit_tl_m2, p, s=10, alpha=0.7)
    lim = [df.unit_tl_m2.min() * 0.8, df.unit_tl_m2.max() * 1.2]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    r = res["comparison"].set_index("model").loc[name]
    ax.set_title(f"{name}\nR² = {r['nested_R2']:.2f}, RMSE = {r['nested_RMSE_TL_m2']:,.0f} TL/m²", fontsize=10)
    ax.set_xlabel("Observed TL/m²"); ax.set_ylabel("Predicted TL/m² (out-of-fold)")
fig.tight_layout(); fig.savefig(FIGURES / "observed_vs_predicted.png", bbox_inches="tight"); plt.close(fig)

imp = M.shap_report(bundle, df)
print(imp.head(12).to_string(index=False))
