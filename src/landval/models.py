"""Model development: Random Forest, XGBoost, LightGBM (+ linear baseline), hyper-parameter tuning and
evaluation with spatial block cross-validation, model registry, SHAP explanation."""
from __future__ import annotations

import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import DATA, FIGURES, MODELS, TABLES
from .features import MODEL_FEATURES, location_feature_names

BLOCK_M = 3_000          # spatial CV block size (m)
N_FOLDS = 5
SEED = 42

SPACES = {
    "Random Forest": {"n_estimators": [300, 500, 800], "max_depth": [None, 8, 14, 20],
                      "min_samples_leaf": [1, 2, 4, 6], "max_features": [0.3, 0.5, 0.7, 1.0]},
    "XGBoost": {"n_estimators": [200, 400, 700, 1000], "learning_rate": [0.02, 0.05, 0.1],
                "max_depth": [2, 3, 4, 6], "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.5, 0.7, 0.9],
                "min_child_weight": [1, 3, 6], "reg_lambda": [0.5, 1, 5, 10]},
    "LightGBM": {"n_estimators": [200, 400, 700, 1000], "learning_rate": [0.02, 0.05, 0.1],
                 "num_leaves": [4, 8, 15, 31], "min_child_samples": [5, 10, 20], "subsample": [0.6, 0.8, 1.0],
                 "colsample_bytree": [0.5, 0.7, 0.9], "reg_lambda": [0, 1, 5]},
    "Linear (Ridge) baseline": {"alphas": [(0.1, 1, 10, 100)]},
}
DEFAULTS = {
    "Random Forest": {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "XGBoost": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 1.0,
                "colsample_bytree": 1.0, "min_child_weight": 1, "reg_lambda": 1},
    "LightGBM": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
                 "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0},
    "Linear (Ridge) baseline": {"alphas": (0.1, 1, 10, 100)},
}
LINEAR = "Linear (Ridge) baseline"
# Ridge on log price + trees fitted to its residuals: the linear part carries the broad trends and extrapolates
# beyond the training range (rare, expensive zoning types); the trees add non-linear effects and interactions.
HYBRIDS = {"Ridge + RF residuals": "Random Forest", "Ridge + XGBoost residuals": "XGBoost",
           "Ridge + LightGBM residuals": "LightGBM"}
SPACES.update({h: SPACES[b] for h, b in HYBRIDS.items()})
DEFAULTS.update({h: DEFAULTS[b] for h, b in HYBRIDS.items()})
ML_MODELS = ["Random Forest", "XGBoost", "LightGBM", *HYBRIDS]


class RidgeResidualModel(BaseEstimator, RegressorMixin):
    """prediction = Ridge(X) + trees(X), the trees being fitted to the Ridge residuals."""

    def __init__(self, trees=None):
        self.trees = trees

    def fit(self, X, y):
        self.linear_ = make_model(LINEAR, {}).fit(X, y)
        self.trees_ = self.trees.fit(X, np.asarray(y) - self.linear_.predict(X))
        return self

    def predict(self, X):
        return self.linear_.predict(X) + self.trees_.predict(X)



def feature_columns(df: pd.DataFrame | None = None) -> list[str]:
    locs = set(location_feature_names())
    cols = [c for c in MODEL_FEATURES if c in locs or not c.startswith(("dist_", "ndvi", "ndbi", "mndwi", "built",
                                                                       "tree", "crop", "ghs", "pop", "elevation",
                                                                       "slope"))]
    return [c for c in cols if df is None or c in df.columns]


def make_model(name: str, params: dict):
    if name == "Random Forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
    if name == "XGBoost":
        return XGBRegressor(random_state=SEED, n_jobs=4, tree_method="hist", **params)
    if name == "LightGBM":
        return LGBMRegressor(random_state=SEED, n_jobs=4, subsample_freq=1, verbose=-1, **params)
    if name in HYBRIDS:
        return RidgeResidualModel(make_model(HYBRIDS[name], params))
    if name == "Linear (Ridge) baseline":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             RidgeCV(alphas=params.get("alphas", (0.1, 1, 10, 100))))
    raise ValueError(name)


def spatial_blocks(x, y, size: float = BLOCK_M) -> np.ndarray:
    bx, by = np.floor(np.asarray(x) / size).astype(int), np.floor(np.asarray(y) / size).astype(int)
    return bx * 100_000 + by


def folds(groups, n_splits: int = N_FOLDS, seed: int = SEED):
    return list(GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(groups)), groups=groups))


def smearing(y_log, pred_log) -> float:
    """Duan's smearing factor to remove the bias of exp() when back-transforming log predictions."""
    return float(np.mean(np.exp(np.asarray(y_log) - np.asarray(pred_log))))


def metrics(y_tl, p_tl, y_log=None, p_log=None) -> dict:
    out = {"R2": r2_score(y_tl, p_tl), "RMSE_TL_m2": float(np.sqrt(mean_squared_error(y_tl, p_tl))),
           "MAE_TL_m2": mean_absolute_error(y_tl, p_tl),
           "MAPE_pct": float(np.mean(np.abs(p_tl - y_tl) / y_tl) * 100)}
    if y_log is not None:
        out["R2_log"] = r2_score(y_log, p_log)
    return out


def cv_predict(name, params, X, y_log, fold_list) -> np.ndarray:
    oof = np.full(len(y_log), np.nan)
    for tr, te in fold_list:
        m = make_model(name, params).fit(X.iloc[tr], y_log[tr])
        s = smearing(y_log[tr], m.predict(X.iloc[tr]))
        oof[te] = m.predict(X.iloc[te]) + np.log(s)
    return oof


def cv_score(name, params, X, y_log, fold_list) -> tuple[dict, np.ndarray]:
    oof = cv_predict(name, params, X, y_log, fold_list)
    return metrics(np.exp(y_log), np.exp(oof), y_log, oof), oof


def tune(name, X, y_log, fold_list, n_iter=20, seed=SEED) -> list[dict]:
    space = SPACES[name]
    cand = [DEFAULTS[name]] + ([] if name == LINEAR else
                               list(ParameterSampler(space, n_iter=n_iter - 1, random_state=seed)))
    rows = []
    for i, p in enumerate(cand):
        m, _ = cv_score(name, p, X, y_log, fold_list)
        rows.append({"model": name, "config": "default" if i == 0 else f"random #{i}", "params": p, **m})
    return rows


def nested_cv(name, X, y_log, groups, n_iter=12) -> tuple[dict, np.ndarray, list]:
    """Outer spatial CV for an unbiased score; hyper-parameters chosen by inner spatial CV on each training part."""
    outer = folds(groups)
    oof, chosen = np.full(len(y_log), np.nan), []
    for k, (tr, te) in enumerate(outer):
        inner = folds(groups[tr], n_splits=4, seed=SEED + k)
        res = tune(name, X.iloc[tr], y_log[tr], inner, n_iter=n_iter, seed=SEED + k)
        best = min(res, key=lambda r: r["RMSE_TL_m2"])["params"]
        chosen.append(best)
        m = make_model(name, best).fit(X.iloc[tr], y_log[tr])
        s = smearing(y_log[tr], m.predict(X.iloc[tr]))
        oof[te] = m.predict(X.iloc[te]) + np.log(s)
    return metrics(np.exp(y_log), np.exp(oof), y_log, oof), oof, chosen


# ----------------------------------------------------------------------------- training run
def load_training(path=None) -> pd.DataFrame:
    return pd.read_csv(path or DATA / "regression_dataset.csv")


def train_all(df: pd.DataFrame, n_iter=20, nested_iter=12, models=None, log=print, nested=True) -> dict:
    cols = feature_columns(df)
    X, y_log = df[cols].astype(float), np.log(df["unit_tl_m2"].values)
    groups = spatial_blocks(df["x"], df["y"])
    fl = folds(groups)
    models = models or list(SPACES)
    tuning, comparison, oofs = [], [], {}
    for name in models:
        t0 = time.time()
        res = tune(name, X, y_log, fl, n_iter=n_iter)
        tuning += res
        best = min(res, key=lambda r: r["RMSE_TL_m2"])
        default = res[0]
        if nested:
            nm, noof, chosen = nested_cv(name, X, y_log, groups, n_iter=nested_iter)
        else:
            noof = cv_predict(name, best["params"], X, y_log, fl)
            nm = metrics(np.exp(y_log), np.exp(noof), y_log, noof)
        oofs[name] = noof
        comparison.append({"model": name,
                           "default_R2": default["R2"], "default_RMSE_TL_m2": default["RMSE_TL_m2"],
                           "tuned_R2": best["R2"], "tuned_RMSE_TL_m2": best["RMSE_TL_m2"],
                           "tuned_MAE_TL_m2": best["MAE_TL_m2"], "tuned_MAPE_pct": best["MAPE_pct"],
                           "tuned_R2_log": best["R2_log"],
                           "nested_R2": nm["R2"], "nested_RMSE_TL_m2": nm["RMSE_TL_m2"],
                           "nested_MAE_TL_m2": nm["MAE_TL_m2"], "nested_MAPE_pct": nm["MAPE_pct"],
                           "nested_R2_log": nm["R2_log"], "best_params": best["params"],
                           "seconds": round(time.time() - t0, 1)})
        log(f"{name:24s} default R² {default['R2']:.3f} | tuned R² {best['R2']:.3f} RMSE {best['RMSE_TL_m2']:,.0f} "
            f"| nested R² {nm['R2']:.3f} RMSE {nm['RMSE_TL_m2']:,.0f} TL/m² ({time.time() - t0:.0f}s)")
    comp = pd.DataFrame(comparison)
    ml = comp[comp.model != LINEAR]
    best_name = ml.sort_values("nested_RMSE_TL_m2").iloc[0]["model"]
    best_params = ml.set_index("model").loc[best_name, "best_params"]
    return {"cols": cols, "tuning": pd.DataFrame(tuning), "comparison": comp, "best_name": best_name,
            "best_params": best_params, "oof": oofs, "groups": groups, "folds": fl}


def fit_final(df: pd.DataFrame, name: str, params: dict, cols: list[str], cv: dict, note: str = "") -> dict:
    X, y_log = df[cols].astype(float), np.log(df["unit_tl_m2"].values)
    m = make_model(name, params).fit(X, y_log)
    reg = registry()
    version = (max((v["version"] for v in reg), default=0) + 1)
    bundle = {"model": m, "model_name": name, "params": params, "features": cols,
              "smearing": smearing(y_log, m.predict(X)), "version": version,
              "trained_at": datetime.now().isoformat(timespec="seconds"), "n_train": len(df),
              "cv": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in cv.items()},
              "note": note}
    joblib.dump(bundle, MODELS / f"model_v{version}.joblib", compress=3)
    reg.append({k: bundle[k] for k in ("version", "model_name", "params", "trained_at", "n_train", "cv", "note")})
    (MODELS / "registry.json").write_text(json.dumps(reg, indent=1, default=str), encoding="utf-8")
    (MODELS / "CURRENT").write_text(str(version))
    return bundle


def oof_path(version: int):
    """Out-of-fold predictions of the training listings for a model version (used by the fair-price check)."""
    from .config import OUTPUTS
    (OUTPUTS / "predictions").mkdir(exist_ok=True)
    return OUTPUTS / "predictions" / f"listing_predictions_v{version}.csv"


def registry() -> list[dict]:
    p = MODELS / "registry.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def load_model(version: int | None = None) -> dict:
    if version is None:
        version = int((MODELS / "CURRENT").read_text().strip())
    return joblib.load(MODELS / f"model_v{version}.joblib")


def predict_tl(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    return np.exp(bundle["model"].predict(X[bundle["features"]].astype(float))) * bundle["smearing"]


# ----------------------------------------------------------------------------- SHAP
def _linear_shap(pipe, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Exact SHAP values of the imputer -> scaler -> ridge pipeline (missing-value indicators are added to their
    feature), relative to the mean prediction over X."""
    imp, sc, rr = (s for _, s in pipe.steps)
    Z = sc.transform(imp.transform(X))
    Zc = Z - Z.mean(0)
    contrib = Zc * rr.coef_
    idx = list(range(X.shape[1])) + (list(imp.indicator_.features_) if imp.indicator_ is not None else [])
    vals = np.zeros((len(X), X.shape[1]))
    for j, f in enumerate(idx):
        vals[:, f] += contrib[:, j]
    return vals, float(rr.intercept_ + Z.mean(0) @ rr.coef_)


def shap_values(model, X: pd.DataFrame):
    import shap
    if isinstance(model, RidgeResidualModel):
        lv, lb = _linear_shap(model.linear_, X)
        tv = shap.TreeExplainer(model.trees_)(X)
        return shap.Explanation(lv + tv.values, base_values=lb + np.asarray(tv.base_values), data=X.values,
                                feature_names=list(X.columns))
    if hasattr(model, "steps"):
        lv, lb = _linear_shap(model, X)
        return shap.Explanation(lv, base_values=np.full(len(X), lb), data=X.values, feature_names=list(X.columns))
    return shap.TreeExplainer(model)(X)


def shap_report(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    X = df[bundle["features"]].astype(float)
    sv = shap_values(bundle["model"], X)
    imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv.values).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(TABLES / "shap_importance.csv", index=False)
    plt.figure()
    shap.plots.beeswarm(sv, max_display=20, show=False)
    plt.title(f"SHAP values, {bundle['model_name']} (target: log TL/m²)")
    plt.savefig(FIGURES / "shap_beeswarm.png", bbox_inches="tight", dpi=150); plt.close("all")
    plt.figure()
    shap.plots.bar(sv, max_display=20, show=False)
    plt.title("Mean |SHAP value| (feature importance)")
    plt.savefig(FIGURES / "shap_bar.png", bbox_inches="tight", dpi=150); plt.close("all")
    top = imp.feature.head(4).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=130)
    for ax, f in zip(axes.ravel(), top):
        shap.plots.scatter(sv[:, f], ax=ax, show=False, color=sv[:, top[0] if f != top[0] else top[1]])
        ax.set_title(f)
    fig.tight_layout(); fig.savefig(FIGURES / "shap_dependence_top4.png", bbox_inches="tight"); plt.close("all")
    return imp
