"""
q2.py - Question 2: Classification algorithms and error analysis.

"""
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder

from common import SEED, figures_dir, save_table, tables_dir, use_section
from q1 import build_preprocessor, get_data   # split + leakage-safe pipeline from Q1

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing")
CLASS_NAMES = ["<=50K", ">50K"]                      # class 0, class 1 (positive)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # same for ALL candidates
SELECTION_METRIC = "f1_macro"                        # same for ALL candidates


# ============================================================================
# Q2a  Models: Dummy baseline, Logistic Regression, Naive Bayes, k-NN.
#      Naive Bayes needs a compatible representation (non-negative features):
#      we use MultinomialNB on (i) min-max scaled numerics + one-hot categoricals
#      or (ii) quantile-binned numerics + one-hot categoricals. Which of the two is
#      used is one of the two tuned choices (see Q2b).
# ============================================================================
def build_binned_preprocessor(X, n_bins=5):
    """Naive-Bayes representation (ii): numeric columns -> quantile bins -> one-hot."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("bin", KBinsDiscretizer(n_bins=n_bins, encode="onehot",
                                                   strategy="quantile"))]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


def q2a_define_models(X):
    """Returns {name: (pipeline, parameter grid)}. Every pipeline starts with a
    preprocessor that is fitted on the training data only (inside each CV fold)."""
    return {
        "Dummy (majority)": (
            Pipeline([("prep", build_preprocessor(X, scale=False)),
                      ("clf", DummyClassifier(strategy="most_frequent"))]),
            {}),
        "Logistic Regression": (
            Pipeline([("prep", build_preprocessor(X, scale="standard")),
                      ("clf", LogisticRegression(max_iter=2000))]),
            {"clf__C": [0.01, 0.1, 1, 10, 100],
             "clf__class_weight": [None, "balanced"]}),
        "Naive Bayes": (
            Pipeline([("prep", build_preprocessor(X, scale="minmax")),
                      ("clf", MultinomialNB())]),
            {"prep": [build_preprocessor(X, scale="minmax"), build_binned_preprocessor(X)],
             "clf__alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]}),
        "k-NN": (
            Pipeline([("prep", build_preprocessor(X, scale="standard")),
                      ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [5, 11, 21, 41, 81],
             "clf__weights": ["uniform", "distance"]}),
    }


# ============================================================================
# Q2b  Tune >= 2 hyperparameters per non-dummy model, with the SAME protocol:
#      5-fold stratified CV on the training part, selection metric macro-F1,
#      refit of the best setting on the full training part.
# ============================================================================
def _label(key, value):
    if key == "prep":
        return "binned (5 quantile bins)" if "bin" in value.transformers[0][1].named_steps else "min-max"
    return value


def q2b_tune(models, s):
    X_tr, y_tr = s["X_train"], s["y_train"]
    space_rows, result_rows, fitted = [], [], {}
    for name, (pipe, grid) in models.items():
        for k, vals in grid.items():
            space_rows.append((name, k.replace("clf__", "").replace("prep", "representation"),
                               ", ".join(str(_label(k, v)) for v in vals)))
        gs = GridSearchCV(pipe, grid or {}, scoring=SELECTION_METRIC, cv=CV,
                          n_jobs=-1, refit=True)
        t0 = time.perf_counter()
        gs.fit(X_tr, y_tr)
        secs = time.perf_counter() - t0
        pd.DataFrame(gs.cv_results_).drop(columns=["params"]).to_csv(
            tables_dir() / f"q2_cv_results_{name.split()[0].lower()}.csv", index=False)
        i = gs.best_index_
        result_rows.append({
            "model": name,
            "best_setting": ", ".join(f"{k.replace('clf__', '')}={_label(k, v)}"
                                      for k, v in gs.best_params_.items()) or "none",
            "cv_macro_f1_mean": round(gs.cv_results_["mean_test_score"][i], 4),
            "cv_macro_f1_std": round(gs.cv_results_["std_test_score"][i], 4),
            "n_settings": len(gs.cv_results_["params"]),
            "search_seconds": round(secs, 1)})
        fitted[name] = gs.best_estimator_
    save_table(pd.DataFrame(space_rows, columns=["model", "hyperparameter", "values searched"]),
               "q2_search_space", "Search spaces (same 5-fold stratified CV on the training part for every model).")
    res = pd.DataFrame(result_rows)
    save_table(res, "q2_tuning_results",
               "Selected setting per model (selection metric: macro-F1, 5-fold CV on training part).")
    print("\n=== Q2b: tuning results ===\n", res.to_string(index=False))
    return fitted


# ============================================================================
# Q2c  Accuracy, Macro-F1, per-class precision/recall/F1, confusion matrices,
#      ROC-AUC and PR-AUC on the VALIDATION part.
# ============================================================================
def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(pred=pred, proba=proba, p=p, r=r, f=f, sup=sup,
                accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
                roc_auc=roc_auc_score(y, proba), pr_auc=average_precision_score(y, proba),
                tn=tn, fp=fp, fn=fn, tp=tp)


def q2c_evaluate(fitted, s):
    Xv, yv = s["X_val"], s["y_val"]
    ev = {name: evaluate(m, Xv, yv) for name, m in fitted.items()}
    overall = pd.DataFrame([{"model": n, "accuracy": e["accuracy"], "macro_f1": e["macro_f1"],
                             "roc_auc": e["roc_auc"], "pr_auc": e["pr_auc"]}
                            for n, e in ev.items()]).round(4)
    save_table(overall, "q2_validation_metrics",
               f"Validation metrics (n={len(yv)}, positive rate {yv.mean():.3f}). "
               "PR-AUC of a no-skill model equals the positive rate.")
    per_class = pd.DataFrame([{"model": n, "class": CLASS_NAMES[c], "precision": e["p"][c],
                               "recall": e["r"][c], "f1": e["f"][c], "support": int(e["sup"][c])}
                              for n, e in ev.items() for c in (0, 1)]).round(4)
    save_table(per_class, "q2_per_class", "Per-class precision, recall and F1 on the validation part.")
    counts = pd.DataFrame([{"model": n, "TN": e["tn"], "FP": e["fp"], "FN": e["fn"], "TP": e["tp"]}
                           for n, e in ev.items()])
    save_table(counts, "q2_confusion_counts",
               "Confusion counts on the validation part (positive class = >50K).")
    print("\n=== Q2c: validation metrics ===\n", overall.to_string(index=False))
    print("\n=== Q2c: per class ===\n", per_class.to_string(index=False))
    print("\n=== Q2c: confusion counts ===\n", counts.to_string(index=False))

    fig, axes = plt.subplots(1, len(ev), figsize=(4 * len(ev), 3.6))
    for ax, (n, e) in zip(np.atleast_1d(axes), ev.items()):
        ConfusionMatrixDisplay.from_predictions(yv, e["pred"], display_labels=CLASS_NAMES,
                                                colorbar=False, ax=ax)
        ax.set_title(n, fontsize=10)
    fig.tight_layout()
    fig.savefig(figures_dir() / "q2_confusion_matrices.png", dpi=200)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for n, e in ev.items():
        if n.startswith("Dummy"):
            continue
        RocCurveDisplay.from_predictions(yv, e["proba"], name=n, ax=a1)
        PrecisionRecallDisplay.from_predictions(yv, e["proba"], name=n, ax=a2)
    a1.plot([0, 1], [0, 1], "k:", label="no skill")
    a2.axhline(yv.mean(), color="k", ls=":", label="no skill")
    a1.set_title("ROC (validation)"); a2.set_title("Precision-recall (validation)")
    a1.legend(fontsize=8); a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir() / "q2_roc_pr_curves.png", dpi=200)
    plt.close(fig)
    return ev


# ============================================================================
# Q2d  Class imbalance: class-wise errors + controlled interventions.
#      Intervention 1: class_weight="balanced" (logistic regression only).
#      Intervention 2: training-only random oversampling of the minority class
#      (applies to every model; done INSIDE fit, so it never touches validation).
#      All other hyperparameters stay fixed at the values selected in Q2b.
# ============================================================================
class Oversampled(BaseEstimator, ClassifierMixin):
    """Wrap a model: on fit(), duplicate random minority rows until classes are 1:1."""
    def __init__(self, estimator, random_state=SEED):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        counts = np.bincount(y)
        minority = int(np.argmin(counts))
        pool = np.where(y == minority)[0]
        extra = np.random.default_rng(self.random_state).choice(
            pool, size=int(counts.max() - counts.min()), replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        Xr = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(Xr, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def q2d_imbalance(fitted, s):
    X_tr, y_tr, Xv, yv = s["X_train"], s["y_train"], s["X_val"], s["y_val"]
    rows = []

    def run(model_name, variant, est):
        est = clone(est).fit(X_tr, y_tr)
        e = evaluate(est, Xv, yv)
        rows.append({"model": model_name, "variant": variant, "accuracy": e["accuracy"],
                     "macro_f1": e["macro_f1"], "recall_>50K": e["r"][1],
                     "precision_>50K": e["p"][1], "f1_>50K": e["f"][1],
                     "FN": e["fn"], "FP": e["fp"], "pr_auc": e["pr_auc"]})

    run("Dummy (majority)", "none", fitted["Dummy (majority)"])
    for name in ("Logistic Regression", "Naive Bayes", "k-NN"):
        base = clone(fitted[name])
        if name == "Logistic Regression":
            base.set_params(clf__class_weight=None)       # controlled baseline: no weighting
        run(name, "none", base)
        if name == "Logistic Regression":
            weighted = clone(base).set_params(clf__class_weight="balanced")
            run(name, "class_weight=balanced", weighted)
        run(name, "oversample minority (train only)", Oversampled(base))
    table = pd.DataFrame(rows).round(4)
    save_table(table, "q2_imbalance_study",
               "Effect of imbalance interventions on the validation part (hyperparameters fixed at Q2b values).")
    print("\n=== Q2d: imbalance study ===\n", table.to_string(index=False))


# ============================================================================
# Q2e  >= 10 misclassified VALIDATION examples of a finalized candidate:
#      categorize the errors, connect them to input characteristics, propose fixes.
#      (The test labels are never inspected.)
# ============================================================================
def q2e_error_analysis(fitted, tuning_best, s, n_each=6):
    Xv, yv = s["X_val"], s["y_val"]
    name = tuning_best                                   # best CV macro-F1 among non-dummy models
    model = fitted[name]
    proba = model.predict_proba(Xv)[:, 1]
    pred = model.predict(Xv)
    y = yv.to_numpy()
    wrong = pred != y
    err_size = np.abs(y - proba)                         # probability given to the wrong class
    cols = ["age", "education-num", "marital-status", "occupation",
            "hours-per-week", "capital-gain", "sex"]

    parts = []
    for kind, mask in (("false negative (true >50K)", wrong & (y == 1)),
                       ("false positive (true <=50K)", wrong & (y == 0))):
        idx = np.where(mask)[0]
        top = idx[np.argsort(-err_size[idx])[:n_each]]   # most confident mistakes of each kind
        part = Xv.iloc[top][cols].copy()
        part.insert(0, "error_type", kind)
        part["p(>50K)"] = proba[top].round(3)
        parts.append(part)
    examples = pd.concat(parts).rename_axis("row_id").reset_index()
    save_table(examples, "q2_error_examples",
               f"{2 * n_each} validation mistakes of {name}: the {n_each} most confident of each type.")
    print(f"\n=== Q2e: error examples ({name}) ===\n", examples.to_string(index=False))

    tags = {
        "married (Married-civ-spouse)": Xv["marital-status"] == "Married-civ-spouse",
        "capital-gain > 0": Xv["capital-gain"] > 0,
        "hours-per-week >= 45": Xv["hours-per-week"] >= 45,
        "hours-per-week < 35": Xv["hours-per-week"] < 35,
        "age < 30": Xv["age"] < 30,
        "age >= 50": Xv["age"] >= 50,
        "education-num >= 13 (bachelor+)": Xv["education-num"] >= 13,
        "occupation missing": Xv["occupation"].isna(),
        "sex = Female": Xv["sex"] == "Female",
    }
    rows = [{"group": "ALL validation rows", "n_rows": len(y), "error_rate": wrong.mean(),
             "FN": int((wrong & (y == 1)).sum()), "FP": int((wrong & (y == 0)).sum())}]
    for t, m in tags.items():
        m = m.to_numpy()
        rows.append({"group": t, "n_rows": int(m.sum()), "error_rate": wrong[m].mean() if m.any() else np.nan,
                     "FN": int((wrong & m & (y == 1)).sum()), "FP": int((wrong & m & (y == 0)).sum())})
    table = pd.DataFrame(rows).round(4)
    save_table(table, "q2_error_tags",
               f"Error rate of {name} on the validation part, by input characteristic.")
    print("\n=== Q2e: error rate by input characteristic ===\n", table.to_string(index=False))


if __name__ == "__main__":
    use_section("q2")                                    # outputs -> tables/q2, figures/q2
    s = get_data()                                       # same split as every question
    models = q2a_define_models(s["X_train"])             # Q2a
    fitted = q2b_tune(models, s)                         # Q2b
    ev = q2c_evaluate(fitted, s)                         # Q2c
    q2d_imbalance(fitted, s)                             # Q2d

    tuning = pd.read_csv(tables_dir() / "q2_tuning_results.csv")
    tuning = tuning[~tuning["model"].str.startswith("Dummy")]
    best_name = tuning.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]["model"]
    q2e_error_analysis(fitted, best_name, s)             # Q2e (candidate chosen by CV, not by test)
    print("\nDone. See tables/q2 and figures/q2.")