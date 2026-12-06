"""
q4.py - Question 4: Decision trees, bagging and boosting.

"""
import json
import time
import warnings
from scipy import sparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, validation_curve
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import SEED, figures_dir, save_table, tables_dir, use_section
from q1 import build_preprocessor, get_data
from q2 import CLASS_NAMES, CV, SELECTION_METRIC, evaluate, q2a_define_models

REF_SUFFIX = " (Q2 reference)"


def dense(M):
    return M.toarray() if sparse.issparse(M) else np.asarray(M)


def feature_names(prep):
    return [n.split("__", 1)[1] for n in prep.get_feature_names_out()]


# ============================================================================
# Q4a  Models, search spaces and the strongest non-tree reference from Q2.
#      (Only the Q2 grids are re-run, with the same CV, to pick the reference.)
# ============================================================================
def tree_pipes(X):
    def prep():
        return build_preprocessor(X, scale=False)
    return {
        "Decision Tree": Pipeline([("prep", prep()),
                                   ("clf", DecisionTreeClassifier(random_state=SEED))]),
        "Random Forest": Pipeline([("prep", prep()),
                                   ("clf", RandomForestClassifier(random_state=SEED, n_jobs=1))]),
        "AdaBoost": Pipeline([("prep", prep()),
                              ("clf", AdaBoostClassifier(
                                  estimator=DecisionTreeClassifier(max_depth=1),
                                  random_state=SEED))]),
        "Gradient Boosting": Pipeline([("prep", prep()),
                                       ("clf", GradientBoostingClassifier(random_state=SEED))]),
    }


# 'log_loss' is identical to 'entropy' in scikit-learn trees, so only gini vs entropy is searched.
GRIDS = {
    "Decision Tree": {"clf__criterion": ["gini", "entropy"],
                      "clf__max_depth": [3, 5, 7, 10, 15, None],
                      "clf__min_samples_leaf": [1, 5, 10, 20, 50],
                      "clf__ccp_alpha": [0.0, 0.0005, 0.001, 0.002, 0.005]},
    "Random Forest": {"clf__n_estimators": [50, 100, 300],
                      "clf__max_depth": [5, 10, None],
                      "clf__max_features": ["sqrt", 0.3, 1.0]},
    "AdaBoost": {"clf__n_estimators": [25, 50, 100, 200, 400, 800],
                 "clf__learning_rate": [0.01, 0.1, 0.5, 1.0],
                 "clf__estimator__max_depth": [1, 2, 3]},
    "Gradient Boosting": {"clf__n_estimators": [50, 100, 200, 400],
                          "clf__learning_rate": [0.03, 0.1, 0.3],
                          "clf__max_depth": [2, 3, 4]},
}


def q4a_reference(s):
    """Strongest non-tree classifier of Q2, chosen by the same CV macro-F1 (not by validation/test)."""
    X, y = s["X_train"], s["y_train"]
    models = q2a_define_models(X)
    best = None
    for name in ("Logistic Regression", "Naive Bayes", "k-NN"):
        pipe, grid = models[name]
        gs = GridSearchCV(pipe, grid, scoring=SELECTION_METRIC, cv=CV, n_jobs=-1).fit(X, y)
        i = gs.best_index_
        mean, std = gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i]
        if best is None or mean > best[2]:
            best = (name, gs.best_estimator_, mean, std)
    print(f"\n=== Q4a: strongest non-tree reference: {best[0]} (CV macro-F1 {best[2]:.4f}) ===")
    return best


# ============================================================================
# Q4b/c/d  Tuning of the four tree-based models (same protocol for all).
# ============================================================================
def q4_tune(pipes, s):
    X, y = s["X_train"], s["y_train"]
    space, rows, gss, stats = [], [], {}, {}
    for name, pipe in pipes.items():
        grid = GRIDS[name]
        for k, vals in grid.items():
            space.append((name, k.replace("clf__", ""), ", ".join(str(v) for v in vals)))
        gs = GridSearchCV(pipe, grid, scoring=SELECTION_METRIC, cv=CV, n_jobs=-1,
                          refit=True, return_train_score=True)
        t0 = time.perf_counter()
        gs.fit(X, y)
        secs = time.perf_counter() - t0
        key = name.replace(" ", "_").lower()
        pd.DataFrame(gs.cv_results_).drop(columns=["params"]).to_csv(
            tables_dir() / f"q4_cv_results_{key}.csv", index=False)
        i = gs.best_index_
        mean, std = gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i]
        rows.append({"model": name,
                     "best_setting": ", ".join(f"{k.replace('clf__', '')}={v}"
                                               for k, v in gs.best_params_.items()),
                     "cv_macro_f1_mean": mean, "cv_macro_f1_std": std,
                     "train_macro_f1_mean": gs.cv_results_["mean_train_score"][i],
                     "n_settings": len(gs.cv_results_["params"]),
                     "search_seconds": round(secs, 1)})
        gss[name], stats[name] = gs, (mean, std)
        print(f"  tuned {name} in {secs:.0f}s: CV macro-F1 {mean:.4f}")
    save_table(pd.DataFrame(space, columns=["model", "hyperparameter", "values searched"]),
               "q4_search_space", "Search spaces for the tree-based models (5-fold stratified CV, macro-F1).")
    res = pd.DataFrame(rows).round(4)
    save_table(res, "q4_tuning_results", "Selected setting per tree-based model (5-fold CV on the training part).")
    print("\n=== Q4: tuning results ===\n", res.to_string(index=False))
    params = {n: {k: v for k, v in g.best_params_.items()} for n, g in gss.items()}
    (tables_dir() / "q4_best_params.json").write_text(
        json.dumps(params, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return gss, stats


# ============================================================================
# Q4b  Gini vs entropy, small visualised tree, three interpreted decision paths.
# ============================================================================
def q4b_criterion(gs):
    df = pd.DataFrame(gs.cv_results_)
    rows = []
    for crit, d in df.groupby("param_clf__criterion"):
        i = d["mean_test_score"].idxmax()
        rows.append({"criterion": crit,
                     "best_cv_macro_f1": df.loc[i, "mean_test_score"],
                     "std_at_best": df.loc[i, "std_test_score"],
                     "best_max_depth": "None" if pd.isna(df.loc[i, "param_clf__max_depth"]) else int(df.loc[i, "param_clf__max_depth"]),
                     "best_min_samples_leaf": df.loc[i, "param_clf__min_samples_leaf"],
                     "best_ccp_alpha": df.loc[i, "param_clf__ccp_alpha"],
                     "mean_over_whole_grid": d["mean_test_score"].mean()})
    t = pd.DataFrame(rows).round(4)
    save_table(t, "q4_dt_criterion", "Gini vs entropy: best CV macro-F1 and grid average per criterion.")
    print("\n=== Q4b: gini vs entropy ===\n", t.to_string(index=False))


def tree_paths(tree, names, numeric, class_names):
    t = tree.tree_
    out = []

    def rec(node, conds):
        if t.children_left[node] == -1:
            v = t.value[node][0]
            p = v / v.sum()
            out.append({"path": " AND ".join(conds) or "(root)",
                        "n_train": int(t.n_node_samples[node]),
                        "p(>50K)": round(float(p[1]), 3),
                        "predicts": class_names[int(np.argmax(p))]})
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        if f in numeric:
            left, right = f"{f} <= {thr:.1f}", f"{f} > {thr:.1f}"
        else:                                     # one-hot column: threshold 0.5
            left, right = f"NOT {f}", f"{f}"
        rec(t.children_left[node], conds + [left])
        rec(t.children_right[node], conds + [right])

    rec(0, [])
    return pd.DataFrame(out).sort_values("n_train", ascending=False)


def q4b_visualize(best_dt, s, depth=3):
    X, y = s["X_train"], s["y_train"]
    p = best_dt.get_params()
    prep = build_preprocessor(X, scale=False).fit(X)
    names, numeric = feature_names(prep), set(prep.transformers_[0][2])
    tree = DecisionTreeClassifier(criterion=p["clf__criterion"], max_depth=depth,
                                  min_samples_leaf=p["clf__min_samples_leaf"],
                                  random_state=SEED).fit(dense(prep.transform(X)), y)
    fig, ax = plt.subplots(figsize=(17, 7))
    plot_tree(tree, feature_names=names, class_names=CLASS_NAMES, filled=True,
              impurity=False, proportion=True, rounded=True, fontsize=7, ax=ax)
    ax.set_title(f"Small tree (depth {depth}, criterion={p['clf__criterion']}); "
                 "one-hot features: '<= 0.5' means the category is absent")
    fig.tight_layout()
    fig.savefig(figures_dir() / "q4_small_tree.png", dpi=200)
    plt.close(fig)
    paths = tree_paths(tree, names, numeric, CLASS_NAMES)
    save_table(paths, "q4_tree_paths", f"All leaves (decision paths) of the depth-{depth} tree.")
    print("\n=== Q4b: decision paths of the small tree ===\n", paths.to_string(index=False))


# ============================================================================
# Q4c  Random forest: training vs validation behaviour (n_trees, depth, max_features)
#      and the correlation between trees.
# ============================================================================
def q4c_rf_curves(best_rf, s):
    X, y = s["X_train"], s["y_train"]
    sweeps = {"n_estimators": [5, 10, 25, 50, 100, 200, 400, 600],
              "max_depth": [2, 4, 6, 8, 10, 14, 20, 30],
              "max_features": [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    rows = []
    for ax, (param, vals) in zip(axes, sweeps.items()):
        tr, va = validation_curve(clone(best_rf), X, y, param_name=f"clf__{param}",
                                  param_range=vals, cv=CV, scoring=SELECTION_METRIC, n_jobs=-1)
        for scores, lab in ((tr, "training"), (va, "validation (5-fold CV)")):
            m, sd = scores.mean(axis=1), scores.std(axis=1)
            ax.plot(vals, m, marker="o", label=lab)
            ax.fill_between(vals, m - sd, m + sd, alpha=0.15)
        ax.set_xlabel(param); ax.set_ylabel("macro-F1"); ax.legend(fontsize=8)
        ax.set_title(f"Random forest: {param} (others at best setting)")
        rows += [(param, v, a.mean(), b.mean()) for v, a, b in zip(vals, tr, va)]
    fig.tight_layout()
    fig.savefig(figures_dir() / "q4_rf_curves.png", dpi=200)
    plt.close(fig)
    t = pd.DataFrame(rows, columns=["parameter", "value", "train_macro_f1", "cv_macro_f1"]).round(4)
    save_table(t, "q4_rf_curves", "Random forest: one-at-a-time sweeps (training vs 5-fold CV macro-F1).")


def q4c_tree_correlation(best_rf, s):
    """Mean pairwise correlation of single-tree probabilities on validation data, for several
    max_features. max_features=1.0 is plain bagging; smaller values add feature randomisation."""
    X, y, Xv, yv = s["X_train"], s["y_train"], s["X_val"], s["y_val"]
    prep = build_preprocessor(X, scale=False).fit(X)
    Z, Zv = dense(prep.transform(X)), dense(prep.transform(Xv))
    rows = []
    for mf in ("sqrt", 0.3, 0.6, 1.0):
        rf = clone(best_rf.named_steps["clf"]).set_params(max_features=mf, n_jobs=-1).fit(Z, y)
        P = np.array([t.predict_proba(Zv)[:, 1] for t in rf.estimators_])
        with np.errstate(invalid="ignore"):
            C = np.corrcoef(P)
        single = np.mean([f1_score(yv, t.predict(Zv).astype(int), average="macro")
                          for t in rf.estimators_])
        rows.append({"max_features": mf, "n_trees": len(rf.estimators_),
                     "mean_tree_correlation": np.nanmean(C[np.triu_indices_from(C, 1)]),
                     "mean_single_tree_macro_f1": single,
                     "forest_macro_f1": f1_score(yv, rf.predict(Zv), average="macro")})
    t = pd.DataFrame(rows).round(4)
    save_table(t, "q4_rf_tree_correlation",
               "Bagging vs randomised feature selection: tree correlation and single-tree vs forest macro-F1 (validation).")
    print("\n=== Q4c: tree correlation ===\n", t.to_string(index=False))


# ============================================================================
# Q4d  Boosting: performance against number of estimators for each learning rate.
# ============================================================================
def q4d_boost_plot(gs, name, other_keys, fname):
    df = pd.DataFrame(gs.cv_results_)
    for k in other_keys:
        df = df[df[f"param_{k}"] == gs.best_params_[k]]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for j, (lr, d) in enumerate(df.groupby("param_clf__learning_rate")):
        d = d.sort_values("param_clf__n_estimators")
        x = d["param_clf__n_estimators"].astype(int)
        c = f"C{j}"
        ax.plot(x, d["mean_test_score"], "o-", color=c, label=f"validation (CV), lr={lr}")
        ax.plot(x, d["mean_train_score"], "o--", color=c, alpha=0.5, label=f"training, lr={lr}")
    ax.set_xlabel("number of estimators"); ax.set_ylabel("macro-F1")
    ax.set_title(f"{name}: performance vs ensemble size ("
                 + ", ".join(f"{k.replace('clf__', '')}={gs.best_params_[k]}" for k in other_keys) + ")")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(figures_dir() / fname, dpi=200)
    plt.close(fig)


# ============================================================================
# Q4e  Comparison table, built-in vs permutation importance, two pitfalls.
# ============================================================================
def q4e_compare(finals, stats, s):
    X_tr, y_tr, Xv, yv = s["X_train"], s["y_train"], s["X_val"], s["y_val"]
    fitted, rows = {}, []
    for name, est in finals.items():
        m = clone(est)
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            m.predict(Xv)
            times.append(time.perf_counter() - t0)
        e = evaluate(m, Xv, yv)
        rows.append({"model": name,
                     "cv_macro_f1": stats[name][0], "cv_std": stats[name][1],
                     "train_macro_f1": f1_score(y_tr, m.predict(X_tr), average="macro"),
                     "val_accuracy": e["accuracy"], "val_macro_f1": e["macro_f1"],
                     "val_roc_auc": e["roc_auc"], "val_pr_auc": e["pr_auc"],
                     "fit_seconds": fit_s,
                     "predict_ms_per_1000_rows": np.median(times) / len(Xv) * 1e6})
        fitted[name] = m
    t = pd.DataFrame(rows).round(4)
    save_table(t, "q4_comparison",
               "Validation comparison (fit time and inference time include preprocessing; single run on this machine).")
    print("\n=== Q4e: comparison ===\n", t.to_string(index=False))
    return fitted


def colname(feat, cols):
    for c in sorted(cols, key=len, reverse=True):
        if feat == c or feat.startswith(c + "_"):
            return c
    return feat


def builtin_importance(pipe, cols):
    names = feature_names(pipe.named_steps["prep"])
    imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
    return imp.groupby([colname(n, cols) for n in names]).sum().reindex(cols)


def q4e_importance(fitted, s):
    Xv, yv = s["X_val"], s["y_val"]
    cols = list(Xv.columns)
    tree_names = [n for n in fitted if not n.endswith(REF_SUFFIX)]
    long, top_rows, rho_rows = [], [], []
    fig, axes = plt.subplots(2, len(tree_names), figsize=(4.2 * len(tree_names), 7))
    for j, name in enumerate(fitted):
        m = fitted[name]
        pi = permutation_importance(m, Xv, yv, scoring=SELECTION_METRIC, n_repeats=10,
                                    random_state=SEED, n_jobs=-1)
        pm = pd.Series(pi.importances_mean, index=cols)
        ps = pd.Series(pi.importances_std, index=cols)
        if name in tree_names:
            b = builtin_importance(m, cols)
            rho = spearmanr(b, pm).correlation
            rho_rows.append({"model": name, "spearman_builtin_vs_permutation": round(rho, 3),
                             "top3_builtin": ", ".join(b.sort_values(ascending=False).index[:3]),
                             "top3_permutation": ", ".join(pm.sort_values(ascending=False).index[:3])})
            k = tree_names.index(name)
            for row, (ser, err, title) in enumerate(((b, None, "built-in (impurity) importance"),
                                                     (pm, ps, "permutation importance (validation)"))):
                o = ser.sort_values()
                axes[row, k].barh(o.index, o.values, xerr=None if err is None else err[o.index].values)
                axes[row, k].set_title(f"{name}\n{title}", fontsize=9)
                axes[row, k].tick_params(labelsize=7)
        else:
            b = pd.Series(np.nan, index=cols)
        rb, rp = b.rank(ascending=False), pm.rank(ascending=False)
        for c in cols:
            long.append({"model": name, "feature": c, "builtin": b[c], "builtin_rank": rb[c],
                         "perm_mean": pm[c], "perm_std": ps[c], "perm_rank": rp[c]})
    fig.tight_layout()
    fig.savefig(figures_dir() / "q4_importance.png", dpi=200)
    plt.close(fig)
    L = pd.DataFrame(long).round(4)
    L.to_csv(tables_dir() / "q4_importance_full.csv", index=False)
    top = (L.sort_values(["model", "perm_mean"], ascending=[True, False])
             .groupby("model").head(5))
    save_table(top, "q4_importance_top5", "Top 5 features per model by permutation importance (macro-F1 drop on validation, 10 repeats).")
    rho = pd.DataFrame(rho_rows)
    save_table(rho, "q4_importance_agreement", "Agreement between built-in and permutation importance (columns aggregated over one-hot levels).")
    print("\n=== Q4e: importance agreement ===\n", rho.to_string(index=False))
    print("\n=== Q4e: top-5 permutation importance per model ===\n", top.to_string(index=False))


def permutation_drop(model, X, y, cols, n_repeats=20):
    """Drop in macro-F1 when the given columns are shuffled TOGETHER (same row permutation)."""
    base = f1_score(y, model.predict(X), average="macro")
    rng = np.random.default_rng(SEED)
    drops = []
    for _ in range(n_repeats):
        Xp = X.copy()
        Xp[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
        drops.append(base - f1_score(y, model.predict(Xp), average="macro"))
    return float(np.mean(drops)), float(np.std(drops))


def q4e_pitfalls(rf_params, s, pair=("marital-status", "relationship")):
    """Two controlled cases where feature importance misleads (Random forest, best setting)."""
    X, y, Xv, yv = s["X_train"], s["y_train"], s["X_val"], s["y_val"]
    rng = np.random.default_rng(SEED)

    # Case 1: a pure-noise continuous column still receives impurity importance.
    Xa, Xva = X.copy(), Xv.copy()
    Xa["noise"] = rng.normal(size=len(Xa))
    Xva["noise"] = rng.normal(size=len(Xva))
    pipe = Pipeline([("prep", build_preprocessor(Xa, scale=False)),
                     ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))])
    pipe.set_params(**rf_params).fit(Xa, y)
    cols = list(Xa.columns)
    b = builtin_importance(pipe, cols)
    pi = permutation_importance(pipe, Xva, yv, scoring=SELECTION_METRIC, n_repeats=10,
                                random_state=SEED, n_jobs=-1)
    t1 = pd.DataFrame({"feature": cols, "builtin_importance": b.values,
                       "builtin_rank": b.rank(ascending=False).values,
                       "permutation_mean": pi.importances_mean,
                       "permutation_rank": pd.Series(pi.importances_mean).rank(ascending=False).values})
    t1 = t1.sort_values("builtin_rank").round(4)
    save_table(t1, "q4_pitfall_noise",
               "Case 1: random-noise column added to the data. Impurity importance rewards it, permutation importance on validation data does not.")
    print("\n=== Q4e pitfall 1: noise feature ===\n", t1.to_string(index=False))

    # Case 2: correlated predictors share (dilute) their importance when permuted one at a time.
    pipe2 = Pipeline([("prep", build_preprocessor(X, scale=False)),
                      ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))])
    pipe2.set_params(**rf_params).fit(X, y)
    rows = []
    for c in pair:
        m, sd = permutation_drop(pipe2, Xv, yv, [c])
        rows.append({"permuted": c, "macro_f1_drop": m, "std": sd})
    m, sd = permutation_drop(pipe2, Xv, yv, list(pair))
    rows.append({"permuted": " + ".join(pair) + " (jointly)", "macro_f1_drop": m, "std": sd})
    t2 = pd.DataFrame(rows).round(4)
    save_table(t2, "q4_pitfall_correlated",
               "Case 2: correlated predictors. The joint drop exceeds the sum of the individual drops' share of the signal when the model can substitute one for the other.")
    print("\n=== Q4e pitfall 2: correlated predictors ===\n", t2.to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    use_section("q4")                                        # outputs -> tables/q4, figures/q4
    s = get_data()                                           # same split as every question

    ref_name, ref_est, ref_mean, ref_std = q4a_reference(s)  # Q4a
    pipes = tree_pipes(s["X_train"])
    gss, stats = q4_tune(pipes, s)                           # Q4b-d tuning, same protocol

    q4b_criterion(gss["Decision Tree"])                      # Q4b
    q4b_visualize(gss["Decision Tree"].best_estimator_, s)
    q4c_rf_curves(gss["Random Forest"].best_estimator_, s)   # Q4c
    q4c_tree_correlation(gss["Random Forest"].best_estimator_, s)
    q4d_boost_plot(gss["AdaBoost"], "AdaBoost", ["clf__estimator__max_depth"],
                   "q4_adaboost_curve.png")                  # Q4d
    q4d_boost_plot(gss["Gradient Boosting"], "Gradient Boosting", ["clf__max_depth"],
                   "q4_gb_curve.png")

    finals = {f"{ref_name}{REF_SUFFIX}": ref_est}            # Q4e
    finals.update({n: g.best_estimator_ for n, g in gss.items()})
    stats[f"{ref_name}{REF_SUFFIX}"] = (ref_mean, ref_std)
    fitted = q4e_compare(finals, stats, s)
    q4e_importance(fitted, s)
    q4e_pitfalls({k: v for k, v in gss["Random Forest"].best_params_.items()}, s)
    print("\nDone. See tables/q4 and figures/q4.")