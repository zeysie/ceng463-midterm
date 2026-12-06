"""
q3.py - Question 3: Numerical regression, regularization and generalization.

"""
import re
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score, learning_curve,
                                     train_test_split, validation_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import DATA_DIR, SEED, figures_dir, save_environment, save_table, tables_dir, use_section

TARGET = "SalePrice"
ID_COLS = ["Order", "PID", "Id"]                       # row identifiers carry no information
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = "neg_root_mean_squared_error"                # dollars (see make_model)
OUTLIER_COL, OUTLIER_LIMIT = "GrLivArea", 4000         # documented Ames outliers (De Cock, 2011)
KEEP_OUTLIERS = "--keep-outliers" in sys.argv          # python q3.py --keep-outliers  (sensitivity run)


# ============================================================================
# Q3a  Dataset, audit (missing data, target distribution, correlated predictors,
#      outliers), leakage-safe partitions and preprocessing.
# ============================================================================
def load_ames():
    files = sorted(DATA_DIR.glob("[Aa]mes*.csv"))
    if not files:
        raise FileNotFoundError("Copy the Kaggle Ames csv (e.g. AmesHousing.csv) into the data/ folder.")
    df = pd.read_csv(files[0])
    df.columns = [re.sub(r"[^0-9A-Za-z]", "", c) for c in df.columns]   # 'Gr Liv Area' -> 'GrLivArea'
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])
    df["MSSubClass"] = df["MSSubClass"].astype(str)     # numeric code of a building class = categorical
    return df


def make_splits(df):
    """60/20/20, seed 30. Stratified on target deciles so every part has the same price range."""
    y = df[TARGET]
    X = df.drop(columns=TARGET)
    bins = pd.qcut(y, 10, labels=False, duplicates="drop")
    X_tmp, X_test, y_tmp, y_test, b_tmp, _ = train_test_split(
        X, y, bins, test_size=0.2, stratify=bins, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=b_tmp, random_state=SEED)
    return dict(X_train=X_train, X_val=X_val, X_test=X_test,
                y_train=y_train, y_val=y_val, y_test=y_test)


def build_preprocessor(X, scale=True):
    """
    Leakage-safe, fitted on training data only (inside every CV fold):
      numeric    : median imputation + missing-indicator columns (+ standard scaling)
      categorical: missing -> its own level "None" (in Ames a missing category means the
                   feature is absent, e.g. no alley / no pool), one-hot with levels seen
                   fewer than 10 times grouped together, unknown levels ignored
    """
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="None")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                                                   sparse_output=False))]), cat_cols),
    ], sparse_threshold=0)


def _safe_expm1(z):                                      # inverse of log1p; clipped so that a wild
    return np.expm1(np.clip(z, None, 20))                # prediction cannot overflow to infinity


def make_model(X, reg, scale=True, extra_steps=()):
    """Pipeline(preprocessing -> [extra steps] -> regressor) fitted on log1p(price) and
    converted back, so that every error metric is in dollars."""
    steps = [("prep", build_preprocessor(X, scale))] + list(extra_steps) + [("reg", reg)]
    return TransformedTargetRegressor(regressor=Pipeline(steps), func=np.log1p,
                                      inverse_func=_safe_expm1)


def q3a_audit(df, s, big=None):
    X_tr, y_tr = s["X_train"], s["y_train"]
    num = df.drop(columns=TARGET).select_dtypes(include="number")

    # ---- dataset facts and column audit (descriptive, raw data) ----
    facts = pd.DataFrame([("rows analysed", len(df)),
                          (f"documented outliers ({OUTLIER_COL} > {OUTLIER_LIMIT}): "
                           + ("kept" if KEEP_OUTLIERS else "removed before splitting"),
                           0 if big is None else len(big)),
                          ("columns (excl. target)", df.shape[1] - 1),
                          ("numeric predictors", num.shape[1]),
                          ("categorical predictors", df.shape[1] - 1 - num.shape[1]),
                          ("duplicate rows", int(df.duplicated().sum())),
                          ("missing target values", int(df[TARGET].isna().sum()))],
                         columns=["item", "value"])
    save_table(facts, "q3_audit_facts", "Dataset-level facts (Ames Housing).")
    rows = []
    for c in df.columns:
        s_c = df[c]
        isnum = pd.api.types.is_numeric_dtype(s_c)
        rows.append({"column": c, "type": "numeric" if isnum else "categorical",
                     "unique": int(s_c.nunique()), "n_missing": int(s_c.isna().sum()),
                     "pct_missing": round(s_c.isna().mean() * 100, 2),
                     "min": s_c.min() if isnum else "", "max": s_c.max() if isnum else "",
                     "skew": round(s_c.skew(), 2) if isnum else ""})
    audit = pd.DataFrame(rows)
    save_table(audit[audit["n_missing"] > 0].sort_values("pct_missing", ascending=False),
               "q3_missing_values", "Columns with missing values (categorical NA = feature absent).")
    audit.to_csv(tables_dir() / "q3_audit_all_columns.csv", index=False)
    print("\n=== Q3a: facts ===\n", facts.to_string(index=False))
    print("\n=== Q3a: columns with missing values ===\n",
          audit[audit["n_missing"] > 0].sort_values("pct_missing", ascending=False).to_string(index=False))
    odd = audit[(audit["type"] == "numeric")][["column", "min", "max", "skew"]]
    print("\n=== Q3a: numeric ranges (look for impossible values, e.g. a year after 2010) ===\n",
          odd.to_string(index=False))

    # ---- target distribution (training part) ----
    lt = np.log1p(y_tr)
    stats = pd.DataFrame({"SalePrice ($)": [y_tr.mean(), y_tr.median(), y_tr.std(), y_tr.skew(), y_tr.kurt(),
                                            y_tr.min(), y_tr.quantile(.01), y_tr.quantile(.99), y_tr.max()],
                          "log(1+SalePrice)": [lt.mean(), lt.median(), lt.std(), lt.skew(), lt.kurt(),
                                               lt.min(), lt.quantile(.01), lt.quantile(.99), lt.max()]},
                         index=["mean", "median", "std", "skewness", "excess kurtosis",
                                "min", "1st percentile", "99th percentile", "max"]).round(3)
    save_table(stats, "q3_target_stats", "Target distribution on the training part.", index=True)
    print("\n=== Q3a: target distribution (train) ===\n", stats)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.hist(y_tr, bins=50); a.set_title("SalePrice ($)")
    b.hist(lt, bins=50); b.set_title("log(1 + SalePrice)")
    fig.tight_layout(); fig.savefig(figures_dir() / "q3_target_distribution.png", dpi=200); plt.close(fig)

    # ---- highly correlated predictors (training part) ----
    Xn = X_tr.select_dtypes(include="number")
    corr = Xn.corr()
    pairs = [(a_, b_, corr.loc[a_, b_]) for i, a_ in enumerate(corr.columns)
             for b_ in corr.columns[i + 1:] if abs(corr.loc[a_, b_]) >= 0.7]
    pairs = sorted(pairs, key=lambda t: -abs(t[2]))
    ct = pd.DataFrame([(a_, b_, round(r, 3), round(Xn[a_].corr(y_tr), 3), round(Xn[b_].corr(y_tr), 3))
                       for a_, b_, r in pairs],
                      columns=["feature_1", "feature_2", "pearson_r", "r_with_price_1", "r_with_price_2"])
    save_table(ct, "q3_high_correlation", "Predictor pairs with |r| >= 0.7 (training part).")
    print("\n=== Q3a: highly correlated predictor pairs ===\n", ct.to_string(index=False))
    top = Xn.corrwith(y_tr).abs().sort_values(ascending=False).index[:12]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(Xn[top].corr(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(top))); ax.set_xticklabels(top, rotation=75, ha="right", fontsize=8)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=8)
    fig.colorbar(im); ax.set_title("Correlation of the 12 numeric predictors most related to price")
    fig.tight_layout(); fig.savefig(figures_dir() / "q3_corr_heatmap.png", dpi=200); plt.close(fig)

    # ---- outliers (training part): IQR rule per numeric column + the known large-house cases ----
    out = []
    for c in Xn.columns:
        q1_, q3_ = Xn[c].quantile([.25, .75]); iqr = q3_ - q1_
        if iqr > 0:
            n = int(((Xn[c] < q1_ - 1.5 * iqr) | (Xn[c] > q3_ + 1.5 * iqr)).sum())
            out.append((c, n, round(n / len(Xn) * 100, 1)))
    ot = pd.DataFrame(out, columns=["column", "n_outliers_IQR", "pct"]).sort_values(
        "n_outliers_IQR", ascending=False).head(12)
    save_table(ot, "q3_outliers_iqr", "Numeric columns with most outliers by the 1.5 x IQR rule (training part).")
    print("\n=== Q3a: outliers by IQR rule ===\n", ot.to_string(index=False))
    if big is not None and len(big):
        bt = big[[c for c in (OUTLIER_COL, "SaleCondition", "OverallQual", TARGET) if c in big]].copy()
        bt["action"] = "kept" if KEEP_OUTLIERS else "removed before splitting"
        save_table(bt.rename_axis("row_id").reset_index(), "q3_outlier_rows",
                   f"Houses with {OUTLIER_COL} above {OUTLIER_LIMIT} sq ft (documented outliers; "
                   "the rule uses a predictor, not the price).")
        print(f"\n=== Q3a: {OUTLIER_COL} > {OUTLIER_LIMIT} ===\n", bt)

    sizes = pd.DataFrame({"part": ["train", "validation", "test"],
                          "n_rows": [len(s["X_train"]), len(s["X_val"]), len(s["X_test"])],
                          "mean_price": [s["y_train"].mean(), s["y_val"].mean(), s["y_test"].mean()],
                          "median_price": [s["y_train"].median(), s["y_val"].median(), s["y_test"].median()]}).round(0)
    save_table(sizes, "q3_partitions", "Partition sizes and price levels (stratified on price deciles, seed 30).")
    print("\n=== Q3a: partitions ===\n", sizes.to_string(index=False))


# ============================================================================
# Q3b  Dummy, OLS, Ridge, Lasso and a nonlinear model (random forest); scaling
#      is inside the pipelines (trees do not need it).
# ============================================================================
def metrics(y, pred):
    return dict(MAE=mean_absolute_error(y, pred), RMSE=float(np.sqrt(mean_squared_error(y, pred))),
                R2=r2_score(y, pred))


def define_models(X, ridge_alpha=1.0, lasso_alpha=0.001):
    return {
        "Dummy (mean)": DummyRegressor(strategy="mean"),                  # raw dollars, no pipeline
        "OLS": make_model(X, LinearRegression()),
        "Ridge": make_model(X, Ridge(alpha=ridge_alpha)),
        "Lasso": make_model(X, Lasso(alpha=lasso_alpha, max_iter=50000)),
        "Random forest": make_model(X, RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=0.33, n_jobs=-1,
            random_state=SEED), scale=False),
    }


def q3b_initial_models(s):
    models = define_models(s["X_train"])
    rows = []
    for name, m in models.items():
        Xt = s["X_train"].select_dtypes(include="number").fillna(0) if name.startswith("Dummy") else s["X_train"]
        m.fit(Xt, s["y_train"])
        Xv = s["X_val"].select_dtypes(include="number").fillna(0) if name.startswith("Dummy") else s["X_val"]
        tr, va = metrics(s["y_train"], m.predict(Xt)), metrics(s["y_val"], m.predict(Xv))
        rows.append({"model": name, "train_RMSE": tr["RMSE"], "val_MAE": va["MAE"],
                     "val_RMSE": va["RMSE"], "val_R2": va["R2"]})
    t = pd.DataFrame(rows).round(3)
    save_table(t, "q3_initial_models",
               "Initial fit with untuned regularisation (Ridge alpha=1, Lasso alpha=0.001); errors in dollars.")
    print("\n=== Q3b: initial models (validation) ===\n", t.to_string(index=False))


# ============================================================================
# Q3c  Under/overfitting: complexity curves (tree depth, number of features)
#      and a learning curve (training-set size); training vs CV-validation error.
# ============================================================================
def _plot_curve(x, tr, va, xlabel, title, fname, logx=False, logy=True):
    fig, ax = plt.subplots(figsize=(6, 4))
    for scores, lab in ((tr, "training"), (va, "validation (5-fold CV)")):
        m, sd = -scores.mean(axis=1), scores.std(axis=1)
        ax.plot(x, m, marker="o", label=lab)
        ax.fill_between(x, m - sd, m + sd, alpha=0.15)
    if logx: ax.set_xscale("log")
    if logy: ax.set_yscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel("RMSE ($)"); ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(figures_dir() / fname, dpi=200); plt.close(fig)


def q3c_complexity(s):
    X, y = s["X_train"], s["y_train"]
    rows = []

    depths = list(range(1, 21))
    tree = make_model(X, DecisionTreeRegressor(random_state=SEED), scale=False)
    tr, va = validation_curve(tree, X, y, param_name="regressor__reg__max_depth", param_range=depths,
                              cv=CV, scoring=SCORING, n_jobs=-1)
    _plot_curve(depths, tr, va, "max_depth of decision tree", "Tree depth: underfit to overfit",
                "q3_curve_tree_depth.png", logy=False)
    rows += [("tree max_depth", d, -a.mean(), -b.mean()) for d, a, b in zip(depths, tr, va)]

    n_feat = build_preprocessor(X).fit_transform(X).shape[1]
    ks = sorted({k for k in (5, 10, 20, 40, 80, 120, 160, 200, n_feat) if k <= n_feat})
    ols_k = make_model(X, LinearRegression(), extra_steps=[("sel", SelectKBest(f_regression))])
    tr, va = validation_curve(ols_k, X, y, param_name="regressor__sel__k", param_range=ks,
                              cv=CV, scoring=SCORING, n_jobs=-1)
    _plot_curve(ks, tr, va, "number of selected features (OLS)", "Number of features: underfit to overfit",
                "q3_curve_n_features.png", logx=True)
    rows += [("OLS n_features", k, -a.mean(), -b.mean()) for k, a, b in zip(ks, tr, va)]
    pd.DataFrame(rows, columns=["curve", "value", "train_RMSE", "cv_val_RMSE"]).round(0).to_csv(
        tables_dir() / "q3_complexity_curves.csv", index=False)
    print(f"\n=== Q3c: curves saved (encoded features: {n_feat}) ===")
    summary = pd.DataFrame(rows, columns=["curve", "value", "train_RMSE", "cv_val_RMSE"]).round(0)
    best = summary.loc[summary.groupby("curve")["cv_val_RMSE"].idxmin()]
    save_table(best, "q3_complexity_best", "Setting with the lowest cross-validated RMSE on each complexity curve.")
    print(best.to_string(index=False))

    sizes, tr, va = learning_curve(make_model(X, LinearRegression()), X, y,
                                   train_sizes=np.linspace(0.1, 1.0, 8), cv=CV, scoring=SCORING,
                                   n_jobs=-1, shuffle=True, random_state=SEED)
    _plot_curve(sizes, tr, va, "training examples", "Learning curve: OLS", "q3_learning_curve_ols.png")
    lc = pd.DataFrame({"train_size": sizes, "train_RMSE": -tr.mean(axis=1), "cv_val_RMSE": -va.mean(axis=1)}).round(0)
    save_table(lc, "q3_learning_curve_ols", "OLS learning curve: mean training and 5-fold validation RMSE (dollars) by training size.")
    print("\n=== Q3c: OLS learning curve ===\n", lc.to_string(index=False))

    # fold-by-fold CV RMSE of the full OLS model (shows whether the mean is driven by one fold) and the
    # largest errors in its worst fold
    ols = make_model(X, LinearRegression())
    fold_rmse = -cross_val_score(ols, X, y, cv=CV, scoring=SCORING, n_jobs=-1)
    ft = pd.DataFrame({"fold": np.arange(1, len(fold_rmse) + 1), "OLS_CV_RMSE": fold_rmse}).round(0)
    save_table(ft, "q3_ols_cv_folds", "Full OLS model: RMSE (dollars) of each of the five CV folds on the training part.")
    print("\n=== Q3c: OLS CV RMSE per fold ===\n", ft.to_string(index=False))
    tr_idx, va_idx = list(CV.split(X, y))[int(np.argmax(fold_rmse))]
    pred = clone(ols).fit(X.iloc[tr_idx], y.iloc[tr_idx]).predict(X.iloc[va_idx])
    worst = X.iloc[va_idx][["GrLivArea", "OverallQual", "Neighborhood", "SaleCondition"]].copy()
    worst["actual"], worst["predicted"] = y.iloc[va_idx].values, pred
    worst["error"] = worst["actual"] - worst["predicted"]
    worst = worst.reindex(worst["error"].abs().sort_values(ascending=False).index).head(5).round(0)
    save_table(worst.rename_axis("row_id").reset_index(), "q3_ols_worst_fold_errors",
               "Five largest absolute errors (dollars) in the worst CV fold of the full OLS model.")
    print("\n=== Q3c: largest errors in the worst fold ===\n", worst.to_string())
    return n_feat


# ============================================================================
# Q3d  Tune Ridge and Lasso by cross-validation; coefficient shrinkage, sparsity
#      and the effect of highly correlated predictors.
# ============================================================================
def q3d_tune_regularization(s):
    X, y = s["X_train"], s["y_train"]
    grids = {"Ridge": (Ridge(), np.logspace(-2, 3, 30)),
             "Lasso": (Lasso(max_iter=50000), np.logspace(-4, -0.5, 30))}
    best, rows = {}, []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (name, (reg, alphas)) in zip(axes, grids.items()):
        gs = GridSearchCV(make_model(X, reg), {"regressor__reg__alpha": alphas}, scoring=SCORING,
                          cv=CV, n_jobs=-1, refit=True).fit(X, y)
        i = gs.best_index_
        best[name] = gs
        rows.append({"model": name, "best_alpha": gs.best_params_["regressor__reg__alpha"],
                     "cv_RMSE_mean": -gs.cv_results_["mean_test_score"][i],
                     "cv_RMSE_std": gs.cv_results_["std_test_score"][i],
                     "alpha_range": f"{alphas[0]:.3g} to {alphas[-1]:.3g} (30 log-spaced)"})
        ax.errorbar(alphas, -gs.cv_results_["mean_test_score"], yerr=gs.cv_results_["std_test_score"], fmt="o-", ms=3)
        ax.axvline(rows[-1]["best_alpha"], color="r", ls=":")
        ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("CV RMSE ($)"); ax.set_title(name)
    fig.tight_layout(); fig.savefig(figures_dir() / "q3_tuning_curves.png", dpi=200); plt.close(fig)
    t = pd.DataFrame(rows).round(4)
    save_table(t, "q3_tuning_results", "Regularisation strength chosen by 5-fold CV on the training part (RMSE in dollars).")
    print("\n=== Q3d: tuning ===\n", t.to_string(index=False))
    return best


def q3d_shrinkage(s, best):
    """Coefficient paths, sparsity and the behaviour of correlated predictors (all fitted on TRAIN)."""
    X, y = s["X_train"], s["y_train"]
    prep = build_preprocessor(X).fit(X)
    Z = prep.transform(X)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    ly = np.log1p(y.to_numpy())

    alphas = {"Ridge": np.logspace(-2, 3, 40), "Lasso": np.logspace(-4, -0.5, 40)}
    cls = {"Ridge": lambda a: Ridge(alpha=a), "Lasso": lambda a: Lasso(alpha=a, max_iter=50000)}
    ols = LinearRegression().fit(Z, ly)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    path_nz = []
    for ax, name in zip(axes[:2], ("Ridge", "Lasso")):
        coefs = np.array([cls[name](a).fit(Z, ly).coef_ for a in alphas[name]])
        a_best = best[name].best_params_["regressor__reg__alpha"]
        top = np.argsort(-np.abs(cls[name](a_best).fit(Z, ly).coef_))[:10]
        for j in top:
            ax.plot(alphas[name], coefs[:, j], label=names[j])
        ax.axvline(a_best, color="k", ls=":")
        ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("coefficient (standardised features, log price)")
        ax.set_title(f"{name}: coefficient paths (10 largest at best alpha)"); ax.legend(fontsize=6)
        path_nz.append((name, alphas[name], (np.abs(coefs) > 1e-8).sum(axis=1)))
    for name, al, nz in path_nz:
        axes[2].plot(al, nz, label=name)
    axes[2].set_xscale("log"); axes[2].set_xlabel("alpha"); axes[2].set_ylabel("non-zero coefficients")
    axes[2].set_title("Sparsity vs alpha"); axes[2].legend()
    fig.tight_layout(); fig.savefig(figures_dir() / "q3_coef_paths.png", dpi=200); plt.close(fig)

    fits = {"OLS": ols}
    for name in ("Ridge", "Lasso"):
        fits[name] = cls[name](best[name].best_params_["regressor__reg__alpha"]).fit(Z, ly)
    rows = []
    for name, m in fits.items():
        c = m.coef_
        top5 = ", ".join(f"{names[j]} ({c[j]:+.3f})" for j in np.argsort(-np.abs(c))[:5])
        rows.append({"model": name, "n_features": len(c), "n_nonzero": int((np.abs(c) > 1e-8).sum()),
                     "L2_norm": np.linalg.norm(c), "max_abs_coef": np.abs(c).max(), "largest_5": top5})
    t = pd.DataFrame(rows).round(3)
    save_table(t, "q3_coef_summary", "Coefficient size and sparsity (fitted on training data; log-price scale).")
    print("\n=== Q3d: coefficient summary ===\n", t.to_string(index=False))

    # correlated pair: GarageCars/GarageArea if present, otherwise the strongest numeric pair
    num_names = [n for n in names if n in X.columns]
    cm = X[num_names].corr().abs().where(~np.eye(len(num_names), dtype=bool))
    pair = ("GarageCars", "GarageArea") if {"GarageCars", "GarageArea"} <= set(num_names) else \
        tuple(cm.stack().sort_values(ascending=False).index[0])
    r = X[pair[0]].corr(X[pair[1]])
    pt = pd.DataFrame([{"model": n, pair[0]: m.coef_[names.index(pair[0])],
                        pair[1]: m.coef_[names.index(pair[1])]} for n, m in fits.items()]).round(4)
    save_table(pt, "q3_correlated_pair",
               f"Coefficients of two highly correlated predictors ({pair[0]}, {pair[1]}; r = {r:.2f}).")
    print(f"\n=== Q3d: correlated pair (r={r:.3f}) ===\n", pt.to_string(index=False))


# ============================================================================
# Q3e  MAE, RMSE, R^2 on the validation part; predictions vs actual, residuals vs
#      predictions; >= 5 large validation residuals.
# ============================================================================
def q3e_evaluate(s, best):
    X_tr, y_tr, X_v, y_v = s["X_train"], s["y_train"], s["X_val"], s["y_val"]
    models = define_models(X_tr, best["Ridge"].best_params_["regressor__reg__alpha"],
                           best["Lasso"].best_params_["regressor__reg__alpha"])
    preds, rows = {}, []
    for name, m in models.items():
        dummy = name.startswith("Dummy")
        m.fit(X_tr.select_dtypes(include="number").fillna(0) if dummy else X_tr, y_tr)
        p = m.predict(X_v.select_dtypes(include="number").fillna(0) if dummy else X_v)
        preds[name] = p
        rows.append({"model": name, **metrics(y_v, p)})
    t = pd.DataFrame(rows).round(3)
    save_table(t, "q3_validation_metrics",
               f"Validation metrics (n={len(y_v)}). MAE and RMSE in US dollars; R2 unitless.")
    print("\n=== Q3e: validation metrics ===\n", t.to_string(index=False))

    plot_models = [n for n in models if not n.startswith("Dummy")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig2, axes2 = plt.subplots(1, 4, figsize=(16, 4))
    lim = [y_v.min(), y_v.max()]
    for a, a2, n in zip(axes, axes2, plot_models):
        a.scatter(y_v, preds[n], s=6, alpha=.5); a.plot(lim, lim, "r--")
        a.set_xlabel("actual ($)"); a.set_ylabel("predicted ($)"); a.set_title(n)
        a2.scatter(preds[n], y_v - preds[n], s=6, alpha=.5); a2.axhline(0, color="r", ls="--")
        a2.set_xlabel("predicted ($)"); a2.set_ylabel("residual = actual - predicted ($)"); a2.set_title(n)
    fig.tight_layout(); fig.savefig(figures_dir() / "q3_pred_vs_actual.png", dpi=200); plt.close(fig)
    fig2.tight_layout(); fig2.savefig(figures_dir() / "q3_residuals.png", dpi=200); plt.close(fig2)

    best_name = t[t["model"] != "Dummy (mean)"].sort_values("RMSE").iloc[0]["model"]
    res = y_v - preds[best_name]
    top = res.abs().sort_values(ascending=False).index[:8]
    cols = [c for c in ["OverallQual", "GrLivArea", "TotalBsmtSF", "YearBuilt", "Neighborhood",
                        "SaleCondition", "GarageArea"] if c in X_v.columns]
    ex = X_v.loc[top, cols].copy()
    ex.insert(0, "SalePrice", y_v.loc[top]); ex.insert(1, "predicted", pd.Series(preds[best_name], index=y_v.index).loc[top].round(0))
    ex.insert(2, "residual", res.loc[top].round(0)); ex.insert(3, "residual_pct", (res.loc[top] / y_v.loc[top] * 100).round(1))
    save_table(ex.rename_axis("row_id").reset_index(), "q3_large_residuals",
               f"The 8 largest validation residuals of {best_name} (lowest validation RMSE).")
    print(f"\n=== Q3e: large residuals ({best_name}) ===\n", ex)
    return best_name


# ============================================================================
# Final: frozen models, ONE evaluation on the untouched test part (no choice depends on it).
# ============================================================================
def q3_final_test(s, best):
    X_tr, y_tr, X_te, y_te = s["X_train"], s["y_train"], s["X_test"], s["y_test"]
    models = define_models(X_tr, best["Ridge"].best_params_["regressor__reg__alpha"],
                           best["Lasso"].best_params_["regressor__reg__alpha"])
    rows = []
    for name, m in models.items():
        dummy = name.startswith("Dummy")
        m.fit(X_tr.select_dtypes(include="number").fillna(0) if dummy else X_tr, y_tr)
        p = m.predict(X_te.select_dtypes(include="number").fillna(0) if dummy else X_te)
        rows.append({"model": name, **metrics(y_te, p)})
    t = pd.DataFrame(rows).round(3)
    save_table(t, "q3_final_test", f"Final test metrics (n={len(y_te)}), evaluated once.")
    print("\n=== Q3 final: test metrics (evaluated once) ===\n", t.to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    use_section("q3_with_outliers" if KEEP_OUTLIERS else "q3")   # outputs -> tables/<section>
    save_environment()
    df = load_ames()
    big = df[df[OUTLIER_COL] > OUTLIER_LIMIT]           # the 5 documented outliers (rule uses a predictor only)
    if not KEEP_OUTLIERS:
        df = df.drop(index=big.index)                   # removed BEFORE splitting, for all parts alike
    s = make_splits(df)                                 # split first: audit statistics use TRAIN only
    q3a_audit(df, s, big)                               # Q3a
    q3b_initial_models(s)                               # Q3b
    q3c_complexity(s)                                   # Q3c
    best = q3d_tune_regularization(s)                   # Q3d
    q3d_shrinkage(s, best)
    q3e_evaluate(s, best)                               # Q3e
    q3_final_test(s, best)                              # test part, once
    print("\nDone. See tables/ and figures/ (section folder printed above).")