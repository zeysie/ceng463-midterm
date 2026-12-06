"""
q5.py - Question 5: Robustness, statistical comparison and model selection.

"""
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV

from common import SEED, TABLES, figures_dir, save_table, tables_dir, use_section
from q1 import get_data
from q2 import CV, SELECTION_METRIC, evaluate, q2a_define_models
from q4 import GRIDS, tree_pipes

BOOT_B = 5000                                   # bootstrap resamples
BOOT_CHUNK = 250                                # resamples per chunk (memory)
RATES = (0.10, 0.20, 0.30, 0.40)                # corruption severities (missing-cell rate)
N_DRAWS = 10                                    # independent corruption draws per severity

CRITERIA = ["performance", "robustness", "interpretability", "cost", "complexity"]
BASE_W = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15,
          "cost": 0.15, "complexity": 0.10}
PROFILES = {
    "base": BASE_W,
    "equal": {c: 0.2 for c in CRITERIA},
    "accuracy-first": {"performance": 0.70, "robustness": 0.10, "interpretability": 0.05,
                       "cost": 0.10, "complexity": 0.05},
    "interpretability-first": {"performance": 0.25, "robustness": 0.10, "interpretability": 0.40,
                               "cost": 0.10, "complexity": 0.15},
    "cost-first": {"performance": 0.25, "robustness": 0.10, "interpretability": 0.10,
                   "cost": 0.40, "complexity": 0.15},
}
# Judgement scores (1 = opaque, 5 = readable by a person); justified in the report.
INTERPRETABILITY = {"Logistic Regression": 4, "Naive Bayes": 3, "Decision Tree": 5,
                    "Random Forest": 2, "AdaBoost": 1, "Gradient Boosting": 1}


# ============================================================================
# Q5a  Frozen candidates and their cross-validation scores (mean and std over folds)
# ============================================================================
def _setting_text(params):
    out = []
    for k, v in params.items():
        if k == "prep":
            v = "binned (5 quantile bins)" if "bin" in v.transformers[0][1].named_steps else "min-max"
        out.append(f"{k.replace('clf__', '')}={v}")
    return ", ".join(out)


def build_candidates(s):
    """Unfitted pipelines with the hyperparameters chosen in Q2 / Q4 (re-derived with the same
    CV, which is deterministic, so the settings are identical to the earlier runs)."""
    X, y = s["X_train"], s["y_train"]
    cands, n_tuned, settings = {}, {}, {}
    q2_models = q2a_define_models(X)
    for name in ("Logistic Regression", "Naive Bayes"):
        pipe, grid = q2_models[name]
        gs = GridSearchCV(pipe, grid, scoring=SELECTION_METRIC, cv=CV, n_jobs=-1).fit(X, y)
        cands[name], n_tuned[name] = clone(gs.best_estimator_), len(grid)
        settings[name] = _setting_text(gs.best_params_)
    path = TABLES / "q4" / "q4_best_params.json"
    if not path.exists():
        raise FileNotFoundError("Run q4.py first: tables/q4/q4_best_params.json is missing.")
    params = json.loads(path.read_text())
    pipes = tree_pipes(X)
    for name in ("Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"):
        cands[name] = pipes[name].set_params(**params[name])
        n_tuned[name] = len(GRIDS[name])
        settings[name] = _setting_text(params[name])
    return cands, n_tuned, settings


def q5a_cv(cands, s):
    """Same 5 stratified folds for every candidate; keeps out-of-fold predictions for Q5c."""
    X, y = s["X_train"], s["y_train"]
    rows, oof_pred, fold_scores = [], {}, {}
    for name, est in cands.items():
        pred = np.zeros(len(y), dtype=int)
        scores, fits = [], []
        for tr, te in CV.split(X, y):
            m = clone(est)
            t0 = time.perf_counter()
            m.fit(X.iloc[tr], y.iloc[tr])
            fits.append(time.perf_counter() - t0)
            pred[te] = m.predict(X.iloc[te])
            scores.append(f1_score(y.iloc[te], pred[te], average="macro"))
        oof_pred[name], fold_scores[name] = pred, np.array(scores)
        rows.append({"model": name, "cv_macro_f1_mean": np.mean(scores),
                     "cv_macro_f1_std": np.std(scores, ddof=1),
                     "min_fold": np.min(scores), "max_fold": np.max(scores),
                     **{f"fold{i + 1}": v for i, v in enumerate(scores)},
                     "mean_fit_seconds_per_fold": np.mean(fits)})
    t = pd.DataFrame(rows).round(4)
    save_table(t, "q5_cv_scores", "5-fold stratified CV macro-F1 of the frozen candidates (training part); std over folds (ddof=1).")
    print("\n=== Q5a: cross-validation ===\n", t.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(fold_scores)
    ax.boxplot([fold_scores[n] for n in names], showmeans=True)
    for i, n in enumerate(names, 1):
        ax.scatter(np.full(5, i), fold_scores[n], s=14, color="k", zorder=3)
    ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.set_ylabel("macro-F1 per fold"); ax.set_title("Variation across the 5 CV folds")
    fig.tight_layout(); fig.savefig(figures_dir() / "q5_cv_folds.png", dpi=200); plt.close(fig)
    return t, oof_pred


def fit_candidates(cands, s):
    """Fit on the training part; record fit time, inference time and validation metrics."""
    X_tr, y_tr, Xv, yv = s["X_train"], s["y_train"], s["X_val"], s["y_val"]
    fitted, val_pred, rows = {}, {}, []
    for name, est in cands.items():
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
        fitted[name], val_pred[name] = m, e["pred"].astype(int)
        rows.append({"model": name, "val_accuracy": e["accuracy"], "val_macro_f1": e["macro_f1"],
                     "val_roc_auc": e["roc_auc"], "val_pr_auc": e["pr_auc"],
                     "fit_seconds": fit_s,
                     "predict_ms_per_1000_rows": np.median(times) / len(Xv) * 1e6})
    t = pd.DataFrame(rows).round(4)
    save_table(t, "q5_candidates_validation", "Frozen candidates fitted on the training part: validation metrics and cost.")
    print("\n=== Q5: candidates on validation ===\n", t.to_string(index=False))
    return fitted, val_pred, t


# ============================================================================
# Q5b  Robustness: random missing features at increasing rates (validation data).
#      The corrupted validation sets are generated once per (severity, draw) and
#      shared by ALL models. Imputers inside the pipelines were fitted on training data.
# ============================================================================
def q5b_robustness(fitted, s):
    Xv, yv = s["X_val"], s["y_val"]
    rows = []
    for rate in (0.0,) + RATES:
        for d in range(1 if rate == 0 else N_DRAWS):
            rng = np.random.default_rng(SEED + 1000 * int(round(rate * 100)) + d)
            mask = pd.DataFrame(rng.random(Xv.shape) < rate, index=Xv.index, columns=Xv.columns)
            Xc = Xv.mask(mask)                                  # same Xc for every model
            for name, m in fitted.items():
                rows.append({"model": name, "severity": rate, "draw": d,
                             "macro_f1": f1_score(yv, m.predict(Xc), average="macro")})
    long = pd.DataFrame(rows)
    long.to_csv(tables_dir() / "q5_robustness_draws.csv", index=False)
    agg = long.groupby(["model", "severity"])["macro_f1"].agg(["mean", "std"]).reset_index()
    wide = agg.pivot(index="model", columns="severity", values="mean").loc[list(fitted)]
    wide_sd = agg.pivot(index="model", columns="severity", values="std").loc[list(fitted)]
    retained = (wide.drop(columns=0.0).div(wide[0.0], axis=0)).mean(axis=1)
    out = wide.copy()
    out.columns = [f"missing {int(c * 100)}%" for c in out.columns]
    out["retained_fraction"] = retained
    save_table(out.round(4).reset_index(), "q5_robustness",
               f"Validation macro-F1 under random missing features (mean over {N_DRAWS} draws; same corrupted "
               "data for all models). retained_fraction = mean over corrupted severities of F1 / clean F1.")
    print("\n=== Q5b: robustness (macro-F1) ===\n", out.round(4).to_string())

    fig, ax = plt.subplots(figsize=(7, 4.4))
    for name in fitted:
        ax.errorbar(wide.columns * 100, wide.loc[name], yerr=wide_sd.loc[name].fillna(0),
                    marker="o", capsize=2, label=name)
    ax.set_xlabel("fraction of feature cells set to missing (%)"); ax.set_ylabel("macro-F1 (validation)")
    ax.set_title("Robustness to missing features"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figures_dir() / "q5_robustness.png", dpi=200); plt.close(fig)
    return retained


# ============================================================================
# Q5c  Paired bootstrap CI for macro-F1 differences. Sampling unit: one example
#      (row). The same resampled rows are used for both models in a pair.
# ============================================================================
def macro_f1_batch(y, p):
    f = []
    for c in (0, 1):
        tp = ((y == c) & (p == c)).sum(axis=1)
        fp = ((y != c) & (p == c)).sum(axis=1)
        fn = ((y == c) & (p != c)).sum(axis=1)
        f.append(2 * tp / np.maximum(2 * tp + fp + fn, 1))
    return (f[0] + f[1]) / 2


def bootstrap_macro_f1(y, preds, B=BOOT_B, chunk=BOOT_CHUNK, seed=SEED):
    y = np.asarray(y)
    P = {k: np.asarray(v) for k, v in preds.items()}
    rng = np.random.default_rng(seed)
    out = {k: [] for k in P}
    for _ in range(B // chunk):
        idx = rng.integers(0, len(y), size=(chunk, len(y)))
        yb = y[idx]
        for k, p in P.items():
            out[k].append(macro_f1_batch(yb, p[idx]))
    return {k: np.concatenate(v) for k, v in out.items()}


def paired_table(y, preds, ref, label):
    boot = bootstrap_macro_f1(y, preds)
    rows = []
    for k in preds:
        if k == ref:
            continue
        d = boot[ref] - boot[k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        point = f1_score(y, preds[ref], average="macro") - f1_score(y, preds[k], average="macro")
        rows.append({"sample": f"{label} (n={len(y)})", "comparison": f"{ref} minus {k}",
                     "resamples": BOOT_B, "diff_macro_f1": point, "ci95_low": lo, "ci95_high": hi,
                     "share_resamples_ref_better": (d > 0).mean(),
                     "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows).round(4), boot


def q5c_bootstrap(s, val_pred, oof_pred, cv_table):
    ref = cv_table.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]["model"]  # chosen by CV
    t_val, _ = paired_table(s["y_val"], val_pred, ref, "validation")
    t_oof, _ = paired_table(s["y_train"], oof_pred, ref, "out-of-fold, training part")
    t = pd.concat([t_val, t_oof], ignore_index=True)
    save_table(t, "q5_paired_bootstrap",
               f"Paired bootstrap (resampling examples, {BOOT_B} resamples, percentile 95% CI) of the macro-F1 "
               f"difference between {ref} (best CV mean) and each other candidate.")
    print(f"\n=== Q5c: paired bootstrap, reference = {ref} ===\n", t.to_string(index=False))
    return ref


# ============================================================================
# Q5d  Multi-criteria selection with a sensitivity analysis on the weights.
# ============================================================================
def minmax(x):
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else x * 0 + 1.0


def q5d_selection(cv_table, retained, cand_val, n_tuned):
    cv = cv_table.set_index("model")
    cv_val = cand_val.set_index("model")
    models = list(cv.index)
    shown = pd.DataFrame({
        "cv_macro_f1": cv["cv_macro_f1_mean"],
        "retained_fraction_under_missingness": retained.loc[models],
        "interpretability_score_1to5": pd.Series(INTERPRETABILITY).loc[models],
        "fit_seconds": cv_val.loc[models, "fit_seconds"],
        "predict_ms_per_1000": cv_val.loc[models, "predict_ms_per_1000_rows"],
        "n_tuned_hyperparameters": pd.Series(n_tuned).loc[models]})
    raw = pd.DataFrame({
        "performance": shown["cv_macro_f1"],
        "robustness": shown["retained_fraction_under_missingness"],
        "interpretability": shown["interpretability_score_1to5"],
        "cost": -(np.log10(shown["fit_seconds"]) + np.log10(shown["predict_ms_per_1000"])) / 2,
        "complexity": -shown["n_tuned_hyperparameters"].astype(float)})
    N = raw.apply(minmax)                                        # 0 = worst, 1 = best
    w = pd.Series(BASE_W)[CRITERIA]
    score = N[CRITERIA] @ w
    save_table(shown.round(4).reset_index(), "q5_criteria_raw",
               "Raw criterion values per candidate (cost = mean log10 of fit seconds and inference ms; lower is better).")
    tab = N.round(3).assign(weighted_score=score.round(3), rank=score.rank(ascending=False).astype(int))
    save_table(tab.reset_index(), "q5_selection_table",
               "Min-max normalised criteria (1 = best) and weighted score, base weights "
               + ", ".join(f"{k} {v:.2f}" for k, v in BASE_W.items()) + ".")
    print("\n=== Q5d: selection table (base weights) ===\n", tab.sort_values("rank").to_string())
    selected = score.idxmax()

    # (1) named weight profiles
    prof_rows = []
    for pname, pw in PROFILES.items():
        sc = N[CRITERIA] @ pd.Series(pw)[CRITERIA]
        prof_rows.append({"profile": pname, "winner": sc.idxmax(), "score": round(sc.max(), 3),
                          "runner_up": sc.drop(sc.idxmax()).idxmax(),
                          "ranking": " > ".join(sc.sort_values(ascending=False).index)})
    prof = pd.DataFrame(prof_rows)
    save_table(prof, "q5_sensitivity_profiles", "Winner under alternative weight profiles.")

    # (2) vary one weight 0..1, rescale the others proportionally
    sweep = []
    for wv in np.round(np.linspace(0, 1, 11), 1):
        row = {"weight_on_criterion": wv}
        for c in CRITERIA:
            others = {o: BASE_W[o] / (1 - BASE_W[c]) * (1 - wv) for o in CRITERIA if o != c}
            ww = pd.Series({**others, c: wv})[CRITERIA]
            row[c] = (N[CRITERIA] @ ww).idxmax()
        sweep.append(row)
    sweep = pd.DataFrame(sweep)
    save_table(sweep, "q5_sensitivity_one_at_a_time",
               "Winner when one criterion's weight is varied from 0 to 1 (other weights rescaled proportionally).")

    # (3) random weights from a flat Dirichlet
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet(np.ones(len(CRITERIA)), size=10000)
    S = W @ N[CRITERIA].to_numpy().T
    share = pd.Series(np.bincount(S.argmax(axis=1), minlength=len(models)) / len(W), index=models)
    sh = share.sort_values(ascending=False).round(4).rename("share_of_10000_random_weightings").reset_index()
    save_table(sh.rename(columns={"index": "model"}), "q5_sensitivity_random",
               "How often each model wins under 10,000 random weight vectors (flat Dirichlet).")
    print("\n=== Q5d: sensitivity (profiles) ===\n", prof.to_string(index=False))
    print("\n=== Q5d: sensitivity (one weight varied) ===\n", sweep.to_string(index=False))
    print("\n=== Q5d: sensitivity (random weights) ===\n", sh.to_string(index=False))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    score.sort_values().plot.barh(ax=a); a.set_title("Weighted score (base weights)")
    share.sort_values().plot.barh(ax=b); b.set_title("Win share under 10,000 random weightings")
    fig.tight_layout(); fig.savefig(figures_dir() / "q5_selection.png", dpi=200); plt.close(fig)
    return selected


# ============================================================================
# Q5e  Freeze, then ONE evaluation of all frozen candidates on the test part.
# ============================================================================
def q5e_final_test(fitted, selected, settings, s):
    frozen = {"seed": SEED, "split": "60/20/20 stratified, fitted on the training part only",
              "selection_rule": "highest weighted min-max score; base weights, criteria computed on "
                                "training-CV, validation and cost measurements (no test information)",
              "weights": BASE_W, "selected_model": selected, "settings": settings}
    (tables_dir() / "q5_frozen_config.json").write_text(json.dumps(frozen, indent=2, default=str))
    print(f"\n=== FROZEN: selected model = {selected}. Evaluating on the test part now (once). ===")

    X_te, y_te = s["X_test"], s["y_test"]
    ev, preds = {}, {}
    for name, m in fitted.items():
        ev[name] = evaluate(m, X_te, y_te)
        preds[name] = ev[name]["pred"].astype(int)
    boot = bootstrap_macro_f1(y_te, preds)
    rows = []
    for name, e in ev.items():
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        rows.append({"model": name, "selected": name == selected, "accuracy": e["accuracy"],
                     "macro_f1": e["macro_f1"], "macro_f1_ci95_low": lo, "macro_f1_ci95_high": hi,
                     "roc_auc": e["roc_auc"], "pr_auc": e["pr_auc"],
                     "precision_>50K": e["p"][1], "recall_>50K": e["r"][1],
                     "TN": e["tn"], "FP": e["fp"], "FN": e["fn"], "TP": e["tp"]})
    t = pd.DataFrame(rows).round(4)
    save_table(t, "q5_final_test", f"Final test metrics (n={len(y_te)}), evaluated once; 95% bootstrap CI over test examples.")
    print("\n=== Q5e: final test metrics ===\n", t.to_string(index=False))
    t_pair, _ = paired_table(y_te, preds, selected, "test")
    save_table(t_pair, "q5_test_paired_bootstrap",
               f"Paired bootstrap on the test part: {selected} minus each other model (informational; nothing was tuned on it).")
    print("\n=== Q5e: paired bootstrap on test ===\n", t_pair.to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    use_section("q5")                                        # outputs -> tables/q5, figures/q5
    s = get_data()                                           # same split as every question

    cands, n_tuned, settings = build_candidates(s)           # frozen Q2 / Q4 settings
    cv_table, oof_pred = q5a_cv(cands, s)                    # Q5a
    fitted, val_pred, cand_val = fit_candidates(cands, s)
    retained = q5b_robustness(fitted, s)                     # Q5b
    q5c_bootstrap(s, val_pred, oof_pred, cv_table)           # Q5c
    selected = q5d_selection(cv_table, retained, cand_val, n_tuned)   # Q5d
    q5e_final_test(fitted, selected, settings, s)            # Q5e (test part, once)
    print("\nDone. See tables/q5 and figures/q5.")