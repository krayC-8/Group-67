# Group 67 – Predicting Machine Maintenance

**EGT309 project.** We predict whether a machine needs maintenance (`maintenance_required`) from its sensor readings, using an end-to-end pipeline that loads, cleans, engineers features, trains three tuned models and evaluates them on held-out future data.

| | |
|---|---|
| Group name | Group 67 |
| Members | Jincheng, Louis, Krittitee |
| Dataset | `data/proj_machine_readings.csv`: 100,000 readings, 50 machines, 13 columns |
| Models | Logistic regression (with splines), random forest, XGBoost |
| Headline result | Every model catches **100% of the maintenance cases the sensors can detect, with zero false alarms** (precision 1.00, MCC 0.594, PR AUC 0.618 vs 0.20 for random guessing). The remaining cases cannot be predicted from the sensors; [section 8](#8-what-limits-the-scores) explains why. |

---

## Contents

1. [Who wrote what](#1-who-wrote-what)
2. [Repository structure](#2-repository-structure)
3. [How to run](#3-how-to-run)
4. [EDA: key findings](#4-eda-key-findings)
5. [Data cleaning and engineered features](#5-data-cleaning-and-engineered-features)
6. [Model choices and tuning](#6-model-choices-and-tuning)
7. [Evaluation: metrics and results](#7-evaluation-metrics-and-results)
8. [What limits the scores](#8-what-limits-the-scores)
9. [Use of generative AI](#9-use-of-generative-ai)

---

## 1. Who wrote what

Each member wrote at least one `.py` file for the code-quality assessment.

| File | Purpose | Author |
|---|---|---|
| `src/Group-67_EDA.ipynb` | Exploratory data analysis | Krittitee |
| `src/config.py` | All settings: paths, dtypes, expected ranges, features, thresholds | [member] |
| `src/data_pipeline.py` | `DataPipeline` class: load, clean, engineer features, chronological split, leakage guard | [member] |
| `src/utils.py` | Shared tuning (`tune_and_fit`), model saving and loading | [member] |
| `src/train_logisticregression.py` | Logistic regression pipeline and CLI | [member] |
| `src/train_randomforest.py` | Random forest pipeline and CLI | [member] |
| `src/train_xgboost.py` | XGBoost pipeline, CLI and feature importance | [member] |
| `src/evaluate.py` | Shared evaluation and the model comparison report | [member] |
| `src/*_report.py`, `src/report_plots.py` | Per-model figures and metrics in `docs/<Model>/` | [member] |
| `run.py` | Runs the whole pipeline in order | [member] |

---

## 2. Repository structure

```
Group-67/
├── data/proj_machine_readings.csv   raw dataset
├── src/
│   ├── Group-67_EDA.ipynb           EDA notebook
│   ├── config.py                    every setting in one place
│   ├── data_pipeline.py             ingestion, cleaning, features, split
│   ├── train_*.py                   one training script per model
│   ├── utils.py                     shared tuning and model I/O
│   ├── evaluate.py                  shared evaluation + model comparison
│   └── *_report.py, report_plots.py per-model reports
├── saved_model/                     fitted models (*.joblib)
├── docs/
│   ├── EDA/                         EDA write-up and figures
│   ├── LogisticRegression/, RandomForest/, XGBoost/   per-model reports + metrics JSON
│   └── Model_Comparison/            side-by-side comparison of the three models
├── run.py                           run the full pipeline
├── server_Dockerfile, compose.yaml  Docker environment
├── requirements.txt                 Python dependencies
└── prompts/, CLAUDE.md, .claude/    GenAI prompt log (see section 9)
```

Pipeline flow:

```
CSV ─► DataPipeline (load → set dtypes → |vibration| → threshold flags + missing flag → range/category checks → leakage guard → chronological 80/20 split)
    ─► train_*.py (impute inside the model pipeline → grid search CV → threshold tuning CV → save model)
    ─► evaluate.py (score every saved model on the same test set → docs/Model_Comparison/)
```

---

## 3. How to run

### 3.1 Start the Docker environment

Everything runs in one container based on `quay.io/jupyter/scipy-notebook`, so every member and the marker get the same environment.

Prerequisite: Docker with Docker Compose.

```sh
cp .env.example .env              # then set JUPYTER_PASSWORD in .env
docker compose up -d --build      # build the image and start the container
```

The repository is mounted at `/home/jovyan/work`, so edits on the host appear in the container immediately. Open <http://localhost:8888> and log in with your password to use JupyterLab and the EDA notebook.

After changing `server_requirements.txt` or `server_Dockerfile`, run `docker compose up -d --build` again.

### 3.2 Run the pipeline

From the repository root, inside the container:

```sh
docker compose exec jupyter python run.py
```

`run.py` trains the three models, rebuilds each model's report in `docs/<Model>/`, and writes the comparison to `docs/Model_Comparison/`. It stops at the first step that fails.

| Option | Effect |
|---|---|
| `python run.py --skip-train` | Reuse the models in `saved_model/`; rebuild the reports and comparison only |
| `python run.py --skip-reports` | Train and compare, without the per-model reports |
| `python run.py --dry-run` | Print the steps without running them |

### 3.3 Change settings without editing code

- **Shared settings** (file path, test size, random seed, thresholds, feature list) live in `src/config.py`.
- **Model settings** are dataclasses (`LogRegConfig`, `XGBConfig`) and command-line options:

```sh
python src/train_xgboost.py --no-tune --max-depth 3 --learning-rate 0.1
python src/train_logisticregression.py --n-knots 10 --threshold-metric f1
python src/train_randomforest.py --use-machine-id --no-save
python src/train_xgboost.py --help      # every option
```

`--threshold-metric` accepts `mcc` (default), `f1`, `f2`, `balanced_accuracy`, `recall`, `precision` or `none` (keep the 0.5 cut-off).

---

## 4. EDA: key findings

Full analysis: `src/Group-67_EDA.ipynb`; write-up with every figure: [`docs/EDA/EDA_Presentation.md`](docs/EDA/EDA_Presentation.md).

| # | Finding | Evidence | What we did |
|---|---|---|---|
| 1 | **Four columns leak the label.** `machine_status`, `failure_type`, `anomaly_flag` and `predicted_remaining_life` reproduce `maintenance_required` with 100% agreement; `downtime_risk` duplicates `anomaly_flag`. | A rule on these columns matches the label on all 100,000 rows. Sensor means barely differ between failure types (e.g. “Overheating” 74.8 °C vs Normal 75.0 °C), so they are outcomes, not measurements. | Excluded. `check_no_leakage()` refuses to train if any is configured as a feature. |
| 2 | **The label is a step, not a trend.** | Maintenance rate is ~14% at every temperature up to 90 °C, then 100% above it; ~18% for vibration within ±80 mm/s, 100% beyond. | Two threshold flags (section 5). |
| 3 | **Humidity, pressure and energy carry no signal.** | Maintenance rate stays at 19–20% in every range; permutation importance ≤ 0. | Dropped. |
| 4 | **Classes are imbalanced (19.7% positive).** | Predicting “no” every time scores 80.3% accuracy. | Balanced class weights; accuracy not used. |
| 5 | **14% of temperatures are missing, completely at random.** | No link to machine, time, condition or label (χ² p = 0.31–0.90). | Median imputation fitted on training rows only, plus a missing flag. |
| 6 | **6.7% of vibration readings have a flipped sign.** | Negative readings have the same magnitude (49.9 vs 50.0) and maintenance rate (19.6% vs 19.7%) as positive ones. | Use the absolute value. |
| 7 | **No time effects.** | No trend, seasonality or daily pattern; lag-1 correlation < 0.006; rolling and lag features added nothing. | Chronological split; no time features. |
| 8 | **Only ~41% of maintenance cases show up in the sensors.** | 7,989 of 19,697 cases have an extreme reading. | Sets the expected recall ceiling (section 8). |

---

## 5. Data cleaning and engineered features

### 5.1 Null and error handling

| Issue | Treatment | Why |
|---|---|---|
| Missing temperature (14%) | Median imputation **inside each model's pipeline**, fitted after the split; XGBoost keeps NaN and learns where it goes | Imputing before the split would leak test rows into the median. Median was tested against alternatives by hiding known values: MAE 8.09 °C (same as mean, robust to outliers) vs 10.01 for linear interpolation (which also uses future data) and 11.41 for forward fill. |
| Negative vibration (6.7%) | `vibration_magnitude = |vibration|` | The sign is a recording error; the magnitude is real. |
| Outliers | Kept | They are the most informative readings (54% maintenance rate vs 19.5%). |
| Leaky columns | Blocked by `check_no_leakage()` | They are only known after the fact. |
| Wrong ranges or categories | `_warn_numcol_ranges()` and `_warn_catcol_categories()` check against `config.py`; `strict=True` raises instead of warning | Catches bad new data before training. |
| Duplicates | Checked in the EDA: none | `_dedupe()` kept as a placeholder step. |

### 5.2 Model features

| Feature | Type | Justification |
|---|---|---|
| `temperature` | raw | Strongest single sensor (r = 0.28 with the label). |
| `vibration_magnitude` | engineered: `|vibration|` | Fixes the sign error; a strongly negative reading triggers maintenance exactly like a strongly positive one. |
| `high_temperature_flag` | engineered: `temperature > 90` | Encodes the step directly. A linear model cannot learn a step on its own: the flags raised logistic regression's PR AUC from 0.49 to 0.60 in the EDA. |
| `high_vibration_flag` | engineered: `|vibration| > 80` | Same reason, for vibration. |
| `temperature_missing` | engineered: 1 if temperature is NaN | 922 anomalies have no temperature, so a missing value may hide a high reading. Must be created before imputation. |

Each flag uses only its own row, so creating them before the split leaks nothing. Thresholds are set in `config.py` (`HIGH_TEMPERATURE_THRESHOLD`, `HIGH_VIBRATION_THRESHOLD`).

Tested and rejected: rolling means, lags, change and deviation features, hour and weekday, machine averages, and `machine_id` (p = 0.24). None improved PR AUC.

---

## 6. Model choices and tuning

### 6.1 Why these three models

| Model | Why we chose it | Key settings |
|---|---|---|
| **Logistic regression + splines** | Interpretable baseline. Spline features and the threshold flags let a linear model learn a step while every effect stays explainable. | Median impute → `SplineTransformer` → `LogisticRegression(class_weight="balanced")` |
| **Random forest** | Learns thresholds and non-linear effects by itself; robust to outliers; no scaling needed. | 200 trees, `min_samples_leaf=50` (prevents memorising single rows; also scored best), balanced class weights |
| **XGBoost** | Handles missing values natively, so it also tests whether imputation was hurting; built-in imbalance handling. Shallow trees match the single-feature thresholds found in the EDA. | `scale_pos_weight` = negatives / positives ≈ 4.1, tuned depth / learning rate / trees |

All three use the same features, the same split and the same evaluation code (`evaluate.py`), so the comparison is fair.

### 6.2 Tuning: two stages, training data only

Both stages run in `utils.tune_and_fit()` with the same 5-fold stratified cross-validation on the training set. The test set is never seen during tuning.

**Stage 1 – hyperparameters** (`GridSearchCV`, scored by PR AUC):

| Model | Grid | CV PR AUC range | Chosen |
|---|---|---|---|
| Logistic regression | `C` ∈ {0.1, 1, 10} × knots ∈ {10, 20} | 0.6118 – 0.6128 | C = 0.1, 10 knots |
| Random forest | `min_samples_leaf` ∈ {1, 5, 20, 50} × with/without `machine_id` (in `randomforest_report.py`) | 0.593 – 0.610 | leaf 50, no `machine_id` |
| XGBoost | `max_depth` ∈ {1, 2, 3} × `learning_rate` ∈ {0.05, 0.1} × trees ∈ {200, 400} | 0.561 – 0.611 | depth 2, 0.1, 400 |

PR AUC is the tuning score because it measures how well the model ranks the rare class, independent of any cut-off.

**Stage 2 – decision threshold** (`TunedThresholdClassifierCV`, scored by MCC). The default cut-off of 0.5 is arbitrary, especially with balanced class weights, which push many normal readings just above 0.5. Tuning it removed every false alarm:

| Model | Default 0.5: false alarms / precision / MCC | Tuned: threshold / false alarms / precision / MCC |
|---|---|---|
| Logistic regression | 13 / 0.992 / 0.592 | 0.55 / **0** / **1.000** / 0.594 |
| Random forest | 690 / 0.720 / 0.488 | 0.78 / **0** / **1.000** / **0.594** |
| XGBoost | 19 / 0.988 / 0.591 | 0.60 / **0** / **1.000** / 0.594 |

For the random forest this traded 159 borderline catches (recall 0.445 → 0.405) for 690 fewer false alarms.

---

## 7. Evaluation: metrics and results

### 7.1 Method

- **Chronological split:** the earliest 80% of readings train, the latest 20% (20,000 rows, 3,981 positive) test. This matches real use (train on the past, predict the future). The EDA found no drift: the positive rate is 19.6% in training vs 19.9% in test.
- **Test set used once,** after all tuning.

### 7.2 Why these metrics

| Metric | Role | Why |
|---|---|---|
| **PR AUC** | Model selection (stage 1) | Threshold-free ranking quality on the rare class. Random guessing scores 0.20, the positive rate. |
| **MCC** | Threshold selection (stage 2) | Uses all four cells of the confusion matrix, so imbalance cannot inflate it. |
| **Precision and recall** | Reported separately | Precision = share of alerts that are real; recall = share of maintenance cases caught. |
| **Recall by case type** | Diagnosis | Separates cases the sensors can see from those they cannot. |
| Accuracy | Not used | Predicting “no” for everything scores 80.3%. |

**Why MCC rather than recall for the threshold.** A missed maintenance case is costly, so recall matters. But about 60% of cases carry no sensor signal (section 8), so pushing recall higher only lowers the threshold until almost every reading is flagged: with F2 or recall as the target, MCC falls to about 0 and the alerts become useless. MCC keeps every catchable case (100% recall on them) while producing no false alarms. `--threshold-metric f2` is available if the cost of a missed case is judged much higher than an inspection.

### 7.3 Results on the test set

| Model | Threshold | PR AUC | ROC AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.550 | 0.618 | 0.723 | 1.000 | 0.405 | 0.576 | 0.594 |
| Random forest | 0.781 | 0.616 | 0.726 | 1.000 | 0.405 | 0.576 | 0.594 |
| **XGBoost** | 0.603 | **0.618** | **0.727** | 1.000 | **0.405** | **0.577** | **0.594** |

Recall by case type (same for all three models, ±1 row):

| Case | Maintenance cases | Caught |
|---|---:|---:|
| Extreme reading (> 90 °C or |vibration| > 80) | 1,612 | **1,612 (100%)** |
| Anomaly hidden by a missing temperature | 199 | 0 |
| No sensor signal | 2,170 | 1 (XGBoost) |

**Recommended model: XGBoost**, by a small margin: it is best or tied on every metric and needs no imputation. Logistic regression is an equally valid choice where explainability matters most.

Figures: confusion matrices, ROC and PR curves in [`docs/Model_Comparison/`](docs/Model_Comparison/model_comparison.md); threshold trade-off, feature importance and error analysis for each model in `docs/<Model>/`.

---

## 8. What limits the scores

The three models score almost identically. This is a property of the data, not a bug.

1. **About 40% of maintenance cases follow a fixed rule:** temperature above 90 or |vibration| above 80 always needs maintenance. Every model learns it, helped by the two flag features, so all three flag the same rows: they agree on 19,999 of the 20,000 test rows (XGBoost flags one extra, correct case) and reach 100% recall on these cases with no false alarms. The plain rule alone gives the same precision (1.00), recall (0.405) and MCC (0.594).
2. **The other ~60% cannot be predicted from the sensors.** They come from `failure_type` and `machine_status`, which we must exclude because they give the answer away. Those columns are independent of every sensor reading (AUC ≈ 0.49). Even a model with 70 extra time-series features reached only AUC 0.53 on these rows.
3. **So the scores are capped** for every model: recall at about 0.41, precision near 1.0, PR AUC about 0.61. The small differences between models come from how they rank rows that are essentially random.
4. **The information exists, but not in the sensors.** A model allowed to use the leaky columns scores PR AUC 1.00 (stored as `leaky_model` in each metrics JSON). No model uses early stopping, so it is not an under-training effect.

**Implication:** a better algorithm will not raise these scores. New information would: maintenance logs, more sensor types, or the conditions behind `failure_type`. The 90 °C and 80 mm/s thresholds should also be confirmed with domain experts.

---

## 9. Use of generative AI

We used Claude Code during development. For traceability, every prompt is recorded automatically in `prompts/<developer>.jsonl` by a hook (`.claude/settings.json` → `.claude/prompt_log.py`) and committed with the code it produced. Details: [`docs/prompt_log.md`](docs/prompt_log.md). Individual GenAI declarations are submitted separately as required.
