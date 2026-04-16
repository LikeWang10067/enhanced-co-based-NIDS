# ECO-TS-RF for Imbalance-Aware NIDS Feature Selection

This project reproduces the core idea of the paper `A novel combinatorial optimization based feature selection method for network intrusion detection` and extends it with imbalance-aware learning for minority attack detection on `UNSW-NB15`.

The codebase contains two main experiment scripts:

- `src/ts_rf_reproduction.py`: baseline TS-RF reproduction.
- `src/eco_nids_extension.py`: our extended ECO-TS-RF framework with cost-sensitive RF, SMOTE/SMOTENC, a minority-aware objective, result export, and report figures.

## 1. Project Goal

The original TS-RF pipeline uses:

- `Tabu Search` to explore feature subsets.
- `Random Forest` to evaluate each subset.
- A scalar objective built from classification error, false positive rate, and number of selected features.

Our extension keeps the same wrapper-search structure, but changes how candidate subsets are evaluated:

- `ECO-TS-RF-CS`: cost-sensitive Random Forest.
- `ECO-TS-RF-SMOTE`: SMOTE/SMOTENC inside subset evaluation.
- `ECO-TS-RF-Hybrid`: both cost-sensitive RF and SMOTE/SMOTENC.
- A new `eco_cost` objective that explicitly rewards minority-class recall.

## 2. Repository Layout

```text
project/
├── src/
│   ├── ts_rf_reproduction.py
│   └── eco_nids_extension.py
├── raw_data/
│   ├── unsw_train.parquet
│   └── unsw_test.parquet
├── results/
│   ├── ts_rf_reproduction_results.json
│   ├── tabu_search_history.csv
│   ├── eco_ts_rf_results.json
│   └── eco_ts_rf_search_history.csv
├── report/
│   ├── eco-nids.tex
│   ├── eco-nids.pdf
│   ├── ref.bib
│   └── figures/
└── README.md
```

## 3. Data Requirements

The code expects the official `UNSW-NB15` train/test split to already be converted into parquet files:

- `raw_data/unsw_train.parquet`
- `raw_data/unsw_test.parquet`

Important assumptions:

- The target multiclass label column must be named `attack_cat`.
- The binary label column must be named `label`.
- The scripts expect `42` usable input features after excluding `attack_cat` and `label`.
- The categorical features are assumed to include `proto`, `service`, and `state`.

This repository currently does **not** include a separate raw-data preprocessing script. If you start from CSV files, you need to convert them to the parquet files above before running the experiments.

## 4. Python Environment

The scripts were written for Python `3.10+`.

Create a virtual environment and install the required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn pyarrow
```

Main dependencies used by the project:

- `pandas`, `numpy`
- `scikit-learn`
- `imbalanced-learn`
- `matplotlib`, `seaborn`
- `pyarrow`

## 5. Code Logic

### 5.1 Baseline reproduction: `src/ts_rf_reproduction.py`

This script approximates the original TS-RF paper.

Main logic:

1. Load `unsw_train.parquet` and `unsw_test.parquet`.
2. Build a preprocessing-and-model pipeline:
   - ordinal encoding for categorical columns
   - `RandomForestClassifier`
3. Define the paper objective:
   - `cost = 0.333 * error + 0.333 * n_features + 0.333 * fpr`
4. Run `TabuSearchRF`:
   - start from the full feature set
   - generate neighbors by flipping one feature at a time
   - cache previously evaluated masks
   - maintain a tabu list and aspiration criterion
5. Re-evaluate the best subset on the full official split.
6. Save metrics and search history under `results/`.

Important implementation detail:

- The search phase can run on a stratified subset for speed, but the final evaluation is always recomputed on the full split.

### 5.2 Extended method: `src/eco_nids_extension.py`

This is the main script for our project report.

Main additions over the baseline:

1. `SchemeConfig`
   - defines which scheme is currently active
   - controls `use_smote`, `use_cost_sensitive`, and the search objective

2. Categorical encoding outside a scikit-learn pipeline
   - the extension explicitly encodes `proto`, `service`, and `state`
   - this is necessary because `SMOTENC` needs mixed-type feature indices

3. Minority class detection
   - the code identifies minority classes from the official training split
   - with the current threshold, the minority set is:
     - `Analysis`
     - `Backdoor`
     - `Shellcode`
     - `Worms`

4. Cost-sensitive learning
   - the script first computes `class_weight="balanced"`
   - then multiplies minority-class weights by an extra boost factor

5. SMOTE/SMOTENC integration
   - if categorical features are present in the current subset, it uses `SMOTENC`
   - otherwise it uses standard `SMOTE`

6. Minority-aware objective
   - besides the paper cost, the extension defines:

```text
eco_cost =
    0.25 * error
  + 0.15 * n_features
  + 0.20 * fpr
  + 0.40 * minority_error
```

where:

- `error = 100 - accuracy`
- `minority_error = 100 - minority_macro_recall`

7. Multi-scheme execution
   - `TS-RF`
   - `ECO-TS-RF-CS`
   - `ECO-TS-RF-SMOTE`
   - `ECO-TS-RF-Hybrid`

8. Automated outputs
   - JSON summary
   - search history CSV
   - plots
   - confusion matrix
   - flowchart figure
   - synced report assets for LaTeX

## 6. How the Experiment Runs

When you run `src/eco_nids_extension.py`, the high-level flow is:

1. Load the official train/test split.
2. Encode categorical columns.
3. Identify minority classes from the training set.
4. Build four `SchemeConfig` experiment settings.
5. For each scheme:
   - run `EcoTabuSearchRF`
   - search for a good subset using a restricted search budget
   - re-evaluate the best subset on the full split
6. Save figures and metrics.
7. Copy figure assets into `report/figures/`.

The best scheme in the current saved results is selected by highest `minority_macro_recall`.

## 7. Reproducing the Saved Results in This Project

The report results currently stored in `results/eco_ts_rf_results.json` were produced with this lightweight search budget:

```text
iterations        = 3
neighbors         = 3
tabu_size         = 7
aspiration        = 0.05
search_train_rows = 12000
search_test_rows  = 5000
search_estimators = 30
final_estimators  = 80
random_state      = 42
```

To reproduce those same ECO-TS-RF results as closely as possible, run:

```bash
python src/eco_nids_extension.py \
  --iterations 3 \
  --neighbors 3 \
  --tabu-size 7 \
  --aspiration 0.05 \
  --search-train-rows 12000 \
  --search-test-rows 5000 \
  --search-estimators 30 \
  --final-estimators 80 \
  --random-state 42
```

Expected main output files:

- `results/eco_ts_rf_results.json`
- `results/eco_ts_rf_search_history.csv`
- `report/figures/overall_metrics.png`
- `report/figures/minority_recall_by_class.png`
- `report/figures/search_history.png`
- `report/figures/feature_count_comparison.png`
- `report/figures/best_scheme_confusion_matrix.png`
- `report/figures/eco_ts_rf_flowchart.png`

## 8. Reproducing the Baseline TS-RF Comparison

The saved baseline reproduction under `results/ts_rf_reproduction_results.json` used:

```text
iterations        = 20
neighbors         = 6
tabu_size         = 7
aspiration        = 0.05
search_train_rows = 30000
search_test_rows  = 15000
n_estimators      = 100
random_state      = 42
```

Run:

```bash
python src/ts_rf_reproduction.py \
  --iterations 20 \
  --neighbors 6 \
  --tabu-size 7 \
  --aspiration 0.05 \
  --random-state 42 \
  --n-estimators 100 \
  --search-train-rows 30000 \
  --search-test-rows 15000
```

Expected baseline output files:

- `results/ts_rf_reproduction_results.json`
- `results/tabu_search_history.csv`

## 9. Compile the Report

After generating the figures, compile the report from the `report/` directory:

```bash
cd report
pdflatex -interaction=nonstopmode eco-nids.tex
bibtex eco-nids
pdflatex -interaction=nonstopmode eco-nids.tex
pdflatex -interaction=nonstopmode eco-nids.tex
```

This produces:

- `report/eco-nids.pdf`

## 10. Interpreting the Main Result Files

### `results/eco_ts_rf_results.json`

Contains:

- dataset shape
- class distribution
- search configuration
- selected features for each scheme
- search-time evaluation
- final full-split evaluation
- figure paths

### `results/eco_ts_rf_search_history.csv`

Contains one row per iteration and per scheme, including:

- iteration number
- selected feature count
- current selection cost
- best selection cost so far
- accuracy, Macro-F1, and minority recall traces

### `report/figures/*.png`

These are the figures referenced by the LaTeX report.

## 11. Notes on Reproducibility

- The code fixes `random_state=42` in the saved experiments.
- Search-time evaluation and final evaluation intentionally use different budgets.
- Final metrics should always be read from `final_eval`, not from `search_eval`.
- The extension script uses a smaller search budget than the baseline reproduction because SMOTE-based evaluators are substantially slower.
- The current scripts are designed for reproducibility on a workstation, not for exact byte-for-byte replication of the original paper.

## 12. Quick Start

If you already have the parquet files in `raw_data/`, the shortest path is:

```bash
source .venv/bin/activate
python src/eco_nids_extension.py \
  --iterations 3 \
  --neighbors 3 \
  --tabu-size 7 \
  --aspiration 0.05 \
  --search-train-rows 12000 \
  --search-test-rows 5000 \
  --search-estimators 30 \
  --final-estimators 80 \
  --random-state 42

cd report
pdflatex -interaction=nonstopmode eco-nids.tex
bibtex eco-nids
pdflatex -interaction=nonstopmode eco-nids.tex
pdflatex -interaction=nonstopmode eco-nids.tex
```
