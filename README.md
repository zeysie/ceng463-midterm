# CENG 463 Machine Learning: Take-Home Midterm

Code, tables and figures for the five questions of the CENG 463 take-home midterm. Everything is reproducible with one fixed random seed (30).

| Question | Topic | Script | Data |
|---|---|---|---|
| Q1 | Data preparation, leakage, experimental design | `q1.py` | Adult (UCI) |
| Q2 | Classification algorithms and error analysis | `q2.py` | Adult |
| Q3 | Numerical regression, regularization, generalization | `q3.py` | Ames Housing |
| Q4 | Decision trees, bagging, boosting | `q4.py` | Adult |
| Q5 | Robustness, statistical comparison, model selection | `q5.py` | Adult |

## Repository layout

```
common.py          seed, paths, table export helper, environment summary (no modelling code)
q1.py ... q5.py    one script per question; each sub-question (a-e) has its own labelled section
requirements.txt   Python packages
tables/qN/         every result table as .csv and as LaTeX .tex
figures/qN/        every figure as .png
data/              datasets (not stored in the repository, see below)
```

## 1. Setup

Python 3.12 was used. The pinned package versions need Python 3.11 or newer.

## 2. Data

The `data/` folder is created automatically on the first run.

* **Adult (Census Income), UCI id 2, used in Q1, Q2, Q4, Q5.**  `q1.py` downloads it
  with the `ucimlrepo` package on its first run (internet needed once) and caches it as
  `data/adult_raw.csv`.
* **Ames Housing, used in Q3.** This one must be downloaded by hand:
  1. Download the "Ames Housing Dataset" from Kaggle:
     <https://www.kaggle.com/datasets/shashanknecrothapa/ames-housing-dataset> (free login required).
  2. Unzip it and copy the csv (`AmesHousing.csv`) into the `data/` folder, next to where `q3.py` runs.
  3. The file has 2,930 rows and 82 columns. `q3.py` finds the file in `data/`.

## 3. Running the experiments

Run the scripts **in this order** from the project folder (Q2 needs Q1's code, Q4 needs Q2, Q5 needs Q4):

```bash
python q1.py                    # Q1: audit, split study, pipeline, leakage demo, protocol diagram
python q2.py                    # Q2: classifiers, tuning, metrics, imbalance study, error analysis
python q3.py                    # Q3: regression on Ames (removes the 5 documented outliers)
python q3.py --keep-outliers    # Q3 sensitivity run: same analysis with the outliers kept
python q4.py                    # Q4: trees, random forest, AdaBoost, gradient boosting, importance
python q5.py                    # Q5: CV comparison, robustness, bootstrap, selection, final test
```

Each script prints its tables to the console and saves them to `tables/qN/` and `figures/qN/`
(the `--keep-outliers` run writes to `tables/q3_with_outliers/` and `figures/q3_with_outliers/`).
Q4 and Q5 are the slowest (grid searches, 5,000 bootstrap resamples, repeated corruption draws).
The scripts are deterministic, so running them again reproduces the same files.

## 4. Experimental protocol (summary)

* **Seed:** 30 for subsampling, splits, cross-validation, noise generation and bootstrap.
* **Adult (Q1, Q2, Q4, Q5):** 48,842 rows, cleaned (label spellings merged, `?` and NaN unified as
  missing, duplicates removed), one class-stratified subsample of 10,000 rows, then **one** stratified
  split: 6,000 train / 2,000 validation / 2,000 test. `education` and `fnlwgt` are dropped (rationale in the report).
* **Ames (Q3):** 60/20/20 split stratified on price deciles.
* **No leakage:** imputation, scaling, encoding, binning and feature selection are fitted on training data only
  (inside each cross-validation fold, as part of the model pipeline).
* **Tuning:** grid search with 5-fold stratified cross-validation on the training part (macro-F1 for
  classification, RMSE for regression). The validation part is for comparison and error analysis.
* **Test part:** never used for any choice. It is evaluated once, after all settings are frozen (end of `q5.py`
  for classification, end of `q3.py` for regression).

## 5. Notes on the data

* **Adult stores missing values in two ways** (NaN and the string `?`). The audit in `q1.py` counts both
  and the cleaning step converts every `?` to NaN.
* **Ames outliers (Q3):** houses with `GrLivArea > 4000` sq ft are documented by the dataset's author as
  unusual sales. The rule uses a predictor, not the price, and is applied before splitting. The sensitivity run
  (`--keep-outliers`) shows the effect of keeping them.

## 6. Environment used for the reported results

| Component | Value |
|---|---|
| OS | Windows 11 (10.0.26300) |
| CPU | AMD64 Family 25 Model 116, 16 logical cores |
| RAM | 16.4 GB |
| Python | 3.12.6 |
| numpy / pandas / scipy | 2.3.3 / 2.3.3 / 1.16.3 |
| scikit-learn / matplotlib | 1.9.1 / 3.10.7 |
| Random seed | 30 |

## 7. Data sources and references

* Becker, B. and Kohavi, R. (1996). *Adult*. UCI Machine Learning Repository. <https://doi.org/10.24432/C5XW20>
* De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.
  *Journal of Statistics Education*, 19(3).
* Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830.

The LLM usage disclosure is in the report (Section 8).
