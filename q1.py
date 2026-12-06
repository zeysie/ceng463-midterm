"""
q1.py - Question 1: Data Preparation, Leakage, and Experimental Design.

"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from common import (DATA_DIR, POSITIVE, SEED, TABLES, TARGET, figures_dir,
                    save_environment, save_table, use_section)

N_SUBSAMPLE = 10_000                 # compute budget: one consistent subsample for Q1-Q5
DROP_COLS = ["education", "fnlwgt"]  # decided in Q1a (see audit); rationale in report


# ============================================================================
# Q1a  Select a dataset; describe it; identify missing values, duplicates,
#      anomalous values and potentially problematic predictors.
#      (The audit is done on the RAW data, before any cleaning.)
# ============================================================================
def load_raw():
    """Adult / Census Income (UCI id 2): features + income. Downloaded once, cached in data/."""
    cache = DATA_DIR / "adult_raw.csv"
    if cache.exists():
        return pd.read_csv(cache)
    from ucimlrepo import fetch_ucirepo
    adult = fetch_ucirepo(id=2)
    df = adult.data.features.copy()
    df[TARGET] = adult.data.targets[TARGET]
    df.to_csv(cache, index=False)
    return df


def q1a_audit(raw):
    rows = []
    for c in raw.columns:
        s = raw[c]
        num = pd.api.types.is_numeric_dtype(s)
        n_nan = int(s.isna().sum())
        n_qm = 0 if num else int((s.astype(str).str.strip() == "?").sum())   # '?' placeholder
        rows.append({
            "column": c,
            "role": "target" if c == TARGET else "feature",
            "type": "numeric" if num else "categorical",
            "unique": int(s.nunique()),
            "n_NaN": n_nan,
            "n_question_mark": n_qm,
            "pct_missing_total": round((n_nan + n_qm) / len(s) * 100, 2),
            "pct_zero": round((s == 0).mean() * 100, 1) if num else "",
            "min": s.min() if num else "",
            "max": s.max() if num else "",
        })
    audit = pd.DataFrame(rows)
    save_table(audit, "audit_columns", "Column-level audit of the raw Adult data.")

    cg = raw[raw["capital-gain"] == 99999]
    merged = merge_label_spellings(raw)      # same labels as after cleaning, duplicates still in
    cleaned = clean(raw)
    facts = pd.DataFrame([
        ("rows (raw)", len(raw)),
        ("duplicate rows, original label spellings", int(raw.duplicated().sum())),
        ("duplicate rows, after merging label spellings", int(merged.duplicated().sum())),
        ("label spellings in raw data", ", ".join(f"{k}: {v}" for k, v in raw[TARGET].value_counts().items())),
        ("class distribution (labels merged)", ", ".join(
            f"{k}: {v:.3f}" for k, v in cleaned[TARGET].value_counts(normalize=True).items())),
        ("missing values stored as NaN (all columns)", int(raw.isna().sum().sum())),
        ("missing values hidden as '?' strings (all columns)",
         int(sum((raw[c].astype(str).str.strip() == "?").sum() for c in raw.columns
                 if not pd.api.types.is_numeric_dtype(raw[c])))),
        ("rows with capital-gain == 99999", len(cg)),
        ("  ... of which labelled >50K", int((cg[TARGET].astype(str).str.startswith(">50K")).sum())),
    ], columns=["item", "value"])
    save_table(facts, "audit_facts", "Dataset-level audit facts.")
    print("\n=== Q1a: column audit ===\n", audit.to_string(index=False))
    print("\n=== Q1a: dataset facts ===\n", facts.to_string(index=False))


def merge_label_spellings(df):
    """'<=50K.' -> '<=50K' (the original test file writes labels with a trailing dot)."""
    df = df.copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.rstrip(".")
    return df


def with_true_missing(df):
    """The raw data store missing values in TWO ways: NaN and the string '?'.
    Convert every '?' to NaN so that all missing values are treated the same way."""
    df = df.copy()
    for c in df.columns:
        if c != TARGET and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].str.strip().replace("?", np.nan)
    return df


def clean(df):
    """Action taken for the audit findings: '?' -> NaN, merge label spellings, THEN drop duplicates."""
    return merge_label_spellings(with_true_missing(df)).drop_duplicates().reset_index(drop=True)


# ============================================================================
# Q1b  Justified train/validation/test partitions; compare stratified and
#      ordinary random sampling (class-proportion deviations; when each fails).
# ============================================================================
def subsample(df):
    """One seeded, class-stratified subsample, taken before splitting (compute budget)."""
    if N_SUBSAMPLE is None or N_SUBSAMPLE >= len(df):
        return df
    sub, _ = train_test_split(df, train_size=N_SUBSAMPLE, stratify=df[TARGET],
                              random_state=SEED)
    return sub


def q1_cleaning_summary(raw, cleaned, df_sub):
    merged = merge_label_spellings(raw)
    steps = pd.DataFrame([
        ("merge label spellings", len(raw), len(merged),
         f"{raw[TARGET].nunique()} to {merged[TARGET].nunique()} label values"),
        ("drop duplicate rows", len(merged), len(cleaned),
         f"{len(merged) - len(cleaned)} rows removed"),
        ("stratified subsample", len(cleaned), len(df_sub), f"seed {SEED}"),
        ("drop columns", len(df_sub), len(df_sub), ", ".join(DROP_COLS)),
    ], columns=["step", "rows_before", "rows_after", "detail"])
    save_table(steps, "cleaning_summary", "Cleaning decisions applied before splitting.")
    print("\n=== Cleaning summary ===\n", steps.to_string(index=False))


def q1b_split_study(df_sub, n_repeats=100):
    """Random vs stratified test parts of size 20% / 5% / 1%, 100 seeds each."""
    overall = (df_sub[TARGET] == POSITIVE).mean()
    rows = []
    for test_size in (0.20, 0.05, 0.01):             # big, small and tiny test sets
        n_test = int(round(len(df_sub) * test_size))
        for method in ("random", "stratified"):
            for s in range(n_repeats):                # repeat over many different seeds
                _, te = train_test_split(
                    df_sub, test_size=test_size,
                    stratify=df_sub[TARGET] if method == "stratified" else None,
                    random_state=s)
                dev = abs((te[TARGET] == POSITIVE).mean() - overall)
                rows.append({"test_size": test_size, "n_test": n_test,
                             "method": method, "abs_deviation": dev})
    res = pd.DataFrame(rows)
    summary = (res.groupby(["test_size", "n_test", "method"])["abs_deviation"]
                  .agg(mean_dev="mean", max_dev="max").round(5).reset_index())
    save_table(summary, "split_study",
               f"Absolute deviation of the positive-class rate in the test part from the "
               f"full data ({overall:.3f}); {n_repeats} random seeds per cell.")
    print("\n=== Q1b: random vs stratified (deviation of positive rate) ===\n",
          summary.to_string(index=False))


def make_splits(df_sub):
    """
    The partitions used by EVERY question: 60% train / 20% validation / 20% test,
    all stratified on the target, seed from common.py. Done before any transformation.
    """
    data = df_sub.drop(columns=DROP_COLS)
    y = (data[TARGET] == POSITIVE).astype(int)
    X = data.drop(columns=TARGET)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
    return dict(X_train=X_train, X_val=X_val, X_test=X_test,
                y_train=y_train, y_val=y_val, y_test=y_test)


def get_data():
    """Load -> clean -> subsample -> split. Every question calls this function."""
    s = make_splits(subsample(clean(load_raw())))
    ids = pd.concat([pd.DataFrame({"row_id": s[f"X_{p}"].index, "part": p})
                     for p in ("train", "val", "test")])
    (TABLES / "q1").mkdir(exist_ok=True)
    ids.to_csv(TABLES / "q1" / "split_row_ids.csv", index=False)   # which row went where
    return s


def q1b_partitions(s):
    """Report exactly what make_splits() created (sizes and class rates)."""
    sizes = pd.DataFrame({
        "part": ["train", "validation", "test"],
        "n_rows": [len(s["X_train"]), len(s["X_val"]), len(s["X_test"])],
        "positive_rate": [round(s["y_train"].mean(), 4), round(s["y_val"].mean(), 4),
                          round(s["y_test"].mean(), 4)]})
    save_table(sizes, "partition_sizes", "Exact partition sizes and positive-class rates.")
    print("\n=== Q1b: partitions actually used (stratified, seed %d) ===\n" % SEED,
          sizes.to_string(index=False))


# ============================================================================
# Q1c  Leakage-safe preprocessing pipeline: numeric (missingness, scaling),
#      categorical (encoding, unknown categories); which transformations
#      are relevant for which model family.
# ============================================================================
def build_preprocessor(X, scale=True):
    """
    Everything is learned from the data passed to .fit() (i.e. the training fold only).
      numeric    : median imputation (+ optional scaling, see below)
      categorical: most-frequent imputation + one-hot (unknown categories -> all zeros)
    scale (depends on the model family):
      True / "standard" -> StandardScaler        (logistic regression, k-NN)
      "minmax"          -> MinMaxScaler, clipped to [0, 1] (Naive Bayes: needs non-negative input)
      False / None      -> no scaling            (tree models, invariant to scaling)
    """
    if scale not in (True, False, None, "standard", "minmax"):
        raise ValueError(f"unknown scale option: {scale!r}")
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale is True or scale == "standard":
        num_steps.append(("scale", StandardScaler()))
    elif scale == "minmax":
        num_steps.append(("scale", MinMaxScaler(clip=True)))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


def q1c_show_pipeline(s):
    prep = build_preprocessor(s["X_train"]).fit(s["X_train"])
    n_out = prep.transform(s["X_train"]).shape[1]
    num_cols, cat_cols = prep.transformers_[0][2], prep.transformers_[1][2]
    table = pd.DataFrame([("numeric input columns", len(num_cols), ", ".join(num_cols)),
                          ("categorical input columns", len(cat_cols), ", ".join(cat_cols)),
                          ("features after encoding (fitted on train)", n_out, "")],
                         columns=["item", "count", "columns"])
    save_table(table, "pipeline_features", "Columns entering and leaving the preprocessing pipeline.")
    print("\n=== Q1c: pipeline ===\n", table.to_string(index=False))


# ============================================================================
# Q1d  Controlled leakage demonstration: a valid pipeline vs a deliberately
#      INVALID procedure, with the effect on cross-validation results.
# ============================================================================
def q1d_leakage_demo(s):
    X_train, y_train = s["X_train"], s["y_train"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr = lambda: LogisticRegression(max_iter=1000)
    results = []

    # ---- Demo A: imputation + scaling fitted on all training rows before CV ----
    valid_pipe = Pipeline([("prep", build_preprocessor(X_train)), ("clf", lr())])
    sc_valid = cross_val_score(valid_pipe, X_train, y_train, cv=cv, scoring="f1_macro")
    Xt_all = build_preprocessor(X_train).fit_transform(X_train)        # INVALID: sees all folds
    sc_bad = cross_val_score(lr(), Xt_all, y_train, cv=cv, scoring="f1_macro")
    results += [("A: preprocessing fitted inside each fold", "VALID", sc_valid),
                ("A: preprocessing fitted on all rows first", "INVALID (demo only)", sc_bad)]

    # ---- Demo B: feature selection on all rows (pure-noise features, small sample) ----
    n_small = 400
    idx = np.random.default_rng(SEED).choice(len(X_train), n_small, replace=False)
    y_small = y_train.iloc[idx].to_numpy()
    noise = np.random.default_rng(SEED + 1).normal(size=(n_small, 1000))  # no real signal
    sel_pipe = Pipeline([("sel", SelectKBest(f_classif, k=20)), ("clf", lr())])
    sc_valid_b = cross_val_score(sel_pipe, noise, y_small, cv=cv, scoring="f1_macro")
    chosen = SelectKBest(f_classif, k=20).fit_transform(noise, y_small)  # INVALID: used all labels
    sc_bad_b = cross_val_score(lr(), chosen, y_small, cv=cv, scoring="f1_macro")
    results += [("B: top-20 of 1000 noise features chosen inside each fold", "VALID", sc_valid_b),
                ("B: top-20 of 1000 noise features chosen on all rows", "INVALID (demo only)", sc_bad_b)]

    table = pd.DataFrame([{"procedure": name, "status": status,
                           "cv_macro_f1_mean": round(sc.mean(), 4),
                           "cv_macro_f1_std": round(sc.std(), 4)} for name, status, sc in results])
    save_table(table, "leakage_demo",
               "5-fold CV macro-F1: valid pipeline vs deliberately invalid procedure.")
    print("\n=== Q1d: leakage demonstration ===\n", table.to_string(index=False))


# ============================================================================
# Q1e  Dataset audit table and experimental-protocol diagram
#      (failure modes are discussed in the report).
# ============================================================================
def q1e_audit_log(raw, cleaned, df_sub, s, max_rate_dev=0.005):
    """
    End-to-end audit log. Every row follows one issue from the raw finding, through
    the action taken, to a verification computed from the data.
    """
    X_tr, X_va, X_te = s["X_train"], s["X_val"], s["X_test"]
    y_tr, y_va, y_te = s["y_train"], s["y_val"], s["y_test"]
    rows = []

    def add(dimension, finding, action, verification, passed):
        rows.append({"dimension": dimension, "initial_finding": finding,
                     "action_taken": action, "verification": verification,
                     "passed": bool(passed)})

    # 1 duplicates
    exact = int(raw.duplicated().sum())
    removed = len(raw) - len(cleaned)
    left = int(cleaned.duplicated().sum())
    add("Duplicate rows",
        f"{exact} exact duplicates in raw; {removed - exact} more after merging labels and converting '?' to NaN "
        f"({removed} total)",
        "Dropped before subsampling and splitting",
        f"{left} duplicates remain ({len(cleaned):,} rows)",
        left == 0)

    # 2 label spellings
    n_raw, n_clean = raw[TARGET].nunique(), cleaned[TARGET].nunique()
    add("Label spellings",
        f"{n_raw} distinct target values in raw (trailing-dot variants)",
        "Stripped whitespace and trailing dot",
        f"{n_clean} distinct values: " + ", ".join(sorted(cleaned[TARGET].unique())),
        n_clean == 2)

    # 3 missing values
    miss = with_true_missing(raw).isna().sum()
    miss = miss[miss > 0]
    prep = build_preprocessor(X_tr).fit(X_tr)

    def nan_count(M):
        M = M.data if sparse.issparse(M) else np.asarray(M, dtype=float)
        return int(np.isnan(M).sum())

    nan_tr, nan_va = nan_count(prep.transform(X_tr)), nan_count(prep.transform(X_va))
    add("Missing values",
        "raw: " + "; ".join(f"{c} {n} rows ({n / len(raw) * 100:.2f}%: {int(raw[c].isna().sum())} NaN + "
                            f"{n - int(raw[c].isna().sum())} '?')" for c, n in miss.items()),
        "'?' converted to NaN; median (numeric) / most-frequent (categorical) imputation, fitted on training data only",
        f"NaN after transform: train {nan_tr}, validation {nan_va}; '?' left in training X: "
        f"{int((X_tr.select_dtypes(exclude='number') == '?').sum().sum())}",
        nan_tr == 0 and nan_va == 0 and not (X_tr.select_dtypes(exclude='number') == '?').any().any())

    # 4 class balance
    rate_clean = (cleaned[TARGET] == POSITIVE).mean()
    rates = {"train": y_tr.mean(), "validation": y_va.mean(), "test": y_te.mean()}
    overall = pd.concat([y_tr, y_va, y_te]).mean()
    dev = max(abs(r - overall) for r in rates.values())
    add("Class balance",
        f"positive-class share {rate_clean:.3f} after cleaning (imbalanced)",
        "Stratified subsample and stratified 60/20/20 split",
        "positive rate: " + ", ".join(f"{k} {v:.4f}" for k, v in rates.items())
        + f"; max deviation from subsample {dev:.4f}",
        dev < max_rate_dev)

    # 5 dropped columns
    one_to_one = (raw.groupby("education")["education-num"].nunique().max() == 1 and
                  raw.groupby("education-num")["education"].nunique().max() == 1)
    still_in = [c for c in DROP_COLS if c in X_tr.columns]
    target_in = TARGET in X_tr.columns
    add("Dropped columns",
        f"education and education-num one-to-one: {one_to_one}; fnlwgt is a census weight",
        "Dropped: " + ", ".join(DROP_COLS) + " (rationale in report)",
        f"dropped columns still in X: {len(still_in)}; target in X: {target_in}",
        not still_in and not target_in)

    # 6 unseen categories
    cat_cols = X_tr.select_dtypes(exclude="number").columns
    unseen = [(c, v) for c in cat_cols for v in set(X_va[c].dropna()) - set(X_tr[c].dropna())]
    try:
        prep.transform(X_va)
        ok, msg = True, "transform of validation ran without error"
    except Exception as e:                       # a crash here would be a real finding
        ok, msg = False, f"FAILED: {type(e).__name__}"
    shown = ", ".join(f"{c}={v}" for c, v in unseen[:5])
    add("Unseen categories",
        f"{len(unseen)} validation category level(s) not seen in training"
        + (f" ({shown})" if unseen else ""),
        "OneHotEncoder with handle_unknown=ignore (unseen level becomes all zeros)",
        msg, ok)

    # 7 split integrity
    ids = {"train": set(X_tr.index), "val": set(X_va.index), "test": set(X_te.index)}
    overlap = (len(ids["train"] & ids["val"]) + len(ids["train"] & ids["test"])
               + len(ids["val"] & ids["test"]))
    covers = set().union(*ids.values()) == set(df_sub.index)
    add("Split integrity",
        "A row must belong to exactly one part; test part kept separate",
        f"Single stratified split, seed {SEED}: {len(X_tr):,} / {len(X_va):,} / {len(X_te):,}",
        f"rows shared between parts: {overlap}; parts cover the subsample exactly: {covers}",
        overlap == 0 and covers)

    table = pd.DataFrame(rows)
    save_table(table, "audit_log",
               "End-to-end audit log: finding, action and computed verification per issue.")
    print("\n=== Q1e: audit log ===\n", table.to_string(index=False))


def q1e_protocol_diagram(n_raw, n_clean, s):
    n_sub = len(s["X_train"]) + len(s["X_val"]) + len(s["X_test"])
    steps = [
        f"Raw Adult data\n{n_raw:,} rows",
        f"Clean\nmerge label spellings,\ndrop duplicates\n{n_clean:,} rows",
        f"Stratified\nsubsample (seed {SEED})\n{n_sub:,} rows",
        f"Split ONCE\ntrain {len(s['X_train']):,}\nvalidation {len(s['X_val']):,}\ntest {len(s['X_test']):,}",
        "Tune on train\n(CV folds, pipeline\nrefit in every fold)\n+ validation set",
        "Freeze models\nand settings",
        "TEST SET\nevaluate ONCE\n(never used to tune)",
    ]
    fig, ax = plt.subplots(figsize=(15, 2.8))
    ax.set_xlim(0, len(steps) * 2.1)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, text in enumerate(steps):
        x = i * 2.1 + 0.05
        ax.add_patch(FancyBboxPatch((x, 0.3), 1.8, 1.4, boxstyle="round,pad=0.03",
                                    fill=False, linewidth=2 if i == len(steps) - 1 else 1))
        ax.text(x + 0.9, 1.0, text, ha="center", va="center", fontsize=8)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.1, 1.0), xytext=(x + 1.85, 1.0),
                        arrowprops=dict(arrowstyle="->"))
    fig.tight_layout()
    fig.savefig(figures_dir() / "protocol_diagram.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    use_section("q1")                                  # outputs -> tables/q1, figures/q1
    save_environment()

    raw = load_raw()                                   # Q1a
    q1a_audit(raw)
    cleaned = clean(raw)
    df_sub = subsample(cleaned)
    q1_cleaning_summary(raw, cleaned, df_sub)

    q1b_split_study(df_sub)                            # Q1b
    s = get_data()
    q1b_partitions(s)

    q1c_show_pipeline(s)                               # Q1c
    q1d_leakage_demo(s)                                # Q1d
    q1e_audit_log(raw, cleaned, df_sub, s)             # Q1e
    q1e_protocol_diagram(len(raw), len(cleaned), s)
    print("\nDone. See tables/q1 and figures/q1.")