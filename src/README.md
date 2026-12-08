<!-- Copy of the repository README (../README.md), with links adjusted for this folder. Edit ../README.md, then copy it here. -->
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
| `eda.ipynb` | Exploratory data analysis | Krittitee |
| `src/config.py` | All settings: paths, dtypes, expected ranges, features, thresholds, error costs | Louis |
| `src/data_pipeline.py` | `DataPipeline` class: load, clean, engineer features, chronological split, leakage guard | Louis |
| `src/utils.py` | Shared `TrainConfig` base class and CLI options, tuning (`tune_and_fit`, time-ordered CV folds, cost scorer), the train → evaluate → save loop, model saving and loading | Louis |
| `src/train_logisticregression.py` | Logistic regression pipeline, grid and CLI | Jincheng |
| `src/train_randomforest.py` | Random forest pipeline, grid and CLI | Louis |
| `src/train_xgboost.py` | XGBoost pipeline, grid, CLI and feature importance | Krittitee |
| `src/evaluate.py` | Shared evaluation and the model comparison report (rule baseline, bootstrap intervals, cost) | Jincheng |
| `src/*_report.py`, `src/report_plots.py` | Per-model figures and metrics in `docs/<Model>/` | Krittitee |
| `run.sh`, `run.py` | Run the whole pipeline in order | Louis |
| `Dockerfile`, `compose.yaml` | Pipeline (deployment) and Jupyter (development) containers | Louis |

---

## 2. Repository structure

```
Group-67/
├── data/proj_machine_readings.csv   raw dataset
├── eda.ipynb                        EDA notebook
├── src/
│   ├── config.py                    every setting in one place
│   ├── data_pipeline.py             ingestion, cleaning, features, split
│   ├── train_*.py                   one training script per model
│   ├── utils.py                     shared config base class, tuning, training loop, model I/O
│   ├── evaluate.py                  shared evaluation + model comparison
│   └── *_report.py, report_plots.py per-model reports
├── saved_model/                     fitted models (*.joblib)
├── docs/
│   ├── EDA/                         EDA write-up and figures
│   ├── LogisticRegression/, RandomForest/, XGBoost/   per-model reports + metrics JSON
│   └── Model_Comparison/            side-by-side comparison of the three models
├── run.sh                           run the full pipeline (calls run.py)
├── run.py                           the pipeline steps, in order
├── Dockerfile                       pipeline image (deployment)
├── server_Dockerfile                Jupyter image (development)
├── compose.yaml                     both services: pipeline and jupyter
├── requirements.txt                 pinned Python dependencies
├── requirements-dev.txt             + notebook packages, for running eda.ipynb outside Docker
└── prompts/, CLAUDE.md, .claude/    GenAI prompt log (see section 9)
```

Pipeline flow:

```
CSV ─► DataPipeline (load → set dtypes → |vibration| → threshold flags + missing flag → range/category checks → leakage guard → chronological 80/20 split)
    ─► train_*.py (impute inside the model pipeline → grid search CV → threshold tuning CV → save model; CV folds are time-ordered)
    ─► evaluate.py (score every saved model and the rule baseline on the same test set, bootstrap PR AUC → docs/Model_Comparison/)
```

---

## 3. How to run

Prerequisite: Docker with Docker Compose. `compose.yaml` defines two services, one for deployment and one for development. Both install the same pinned `requirements.txt`, so a model trained in one loads in the other.

### 3.1 Deployment: run the pipeline in Docker

The `pipeline` service (`Dockerfile`, based on `python:3.15-slim`) has the code and data built in. It runs the whole pipeline once and exits, with no Jupyter and no `.env` needed:

```sh
docker compose run --rm --build pipeline                  # train → reports → comparison
docker compose run --rm pipeline --skip-train             # reuse the saved models
```

`saved_model/` and `docs/` are mounted into the container, so the models and reports it writes appear in the repository. Rebuild (`--build`) after changing the code or data, because they are copied into the image.

### 3.2 Development: JupyterLab in Docker

The `jupyter` service (`server_Dockerfile`, based on `quay.io/jupyter/scipy-notebook`) mounts the whole repository at `/home/jovyan/work`, so edits on the host appear in the container immediately.

```sh
cp .env.example .env              # then set JUPYTER_PASSWORD in .env
docker compose up -d --build      # build the image and start JupyterLab
```

Open <http://localhost:8888>, log in with your password and open `eda.ipynb`. To run the pipeline in this container: `docker compose exec jupyter ./run.sh`. After changing `requirements.txt` or `server_Dockerfile`, run `docker compose up -d --build` again.

### 3.3 The pipeline script

`run.sh` (which calls `run.py`) trains the three models, rebuilds each model's report in `docs/<Model>/`, and writes the comparison to `docs/Model_Comparison/`. It stops at the first step that fails. Options are passed through:

| Option | Effect |
|---|---|
| `./run.sh --skip-train` | Reuse the models in `saved_model/`; rebuild the reports and comparison only |
| `./run.sh --skip-reports` | Train and compare, without the per-model reports |
| `./run.sh --dry-run` | Print the steps without running them |

Without Docker: `pip install -r requirements.txt`, then `./run.sh` (or `python run.py` on Windows). The versions are pinned because the saved `.joblib` models only load with the same scikit-learn and XGBoost versions; after an upgrade, retrain with `./run.sh`.

### 3.4 Change settings without editing code

- **Shared settings** (file path, test size, random seed, thresholds, feature list, CV folds, tuning and threshold metrics, error costs) live in `src/config.py`.
- **Model defaults and grids** live in the `LOGISTIC_REGRESSION`, `RANDOM_FOREST` and `XGBOOST` sections of `src/config.py`; the training scripts hold no hard-coded settings.
- **Per-run overrides** go through each model's config dataclass (`LogRegConfig`, `RFConfig`, `XGBConfig`, all subclasses of `utils.TrainConfig`) and its command-line options:

```sh
python src/train_xgboost.py --no-tune --max-depth 3 --learning-rate 0.1
python src/train_logisticregression.py --n-knots 10 --threshold-metric f1
python src/train_randomforest.py --no-tune --min-samples-leaf 20 --use-machine-id --no-save
python src/train_xgboost.py --help      # every option
```

`--threshold-metric` accepts `mcc` (default), `f1`, `f2`, `balanced_accuracy`, `recall`, `precision`, `cost` (lowest error cost, using `COST_MISSED_FAILURE` and `COST_FALSE_ALARM` in `src/config.py`) or `none` (keep the 0.5 cut-off).

### 3.5 Build the submission zip

Build the zip from git, so only tracked files go in. This leaves out `.venv/` (about 590 MB, and Windows-only), `__pycache__/` and `.env`:

```sh
git archive --format=zip --prefix=Group-67/ -o ../Group-67.zip HEAD
```

Commit first: `git archive` packs the last commit, not uncommitted changes.

---

## 4. EDA: key findings

Full analysis: [`eda.ipynb`](../eda.ipynb); write-up with every figure: [`docs/EDA/EDA_Presentation.md`](../docs/EDA/EDA_Presentation.md).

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
| **Random forest** | Learns thresholds and non-linear effects by itself; robust to outliers; no scaling needed. | 200 trees, balanced class weights, tuned leaf size (50 chosen: large leaves stop trees memorising single rows) |
| **XGBoost** | Handles missing values natively, so it also tests whether imputation was hurting; built-in imbalance handling. Shallow trees match the single-feature thresholds found in the EDA. | `scale_pos_weight` = negatives / positives ≈ 4.1, tuned depth / learning rate / trees |

All three use the same features, the same split and the same evaluation code (`evaluate.py`), so the comparison is fair.

### 6.2 Tuning: two stages, training data only

Both stages run in `utils.tune_and_fit()`, called from each model's `train_*.py`, with the same 5 time-ordered cross-validation folds on the training set (`TimeSeriesSplit` via `utils.make_cv()`): each fold trains on earlier readings and validates on the readings that follow, the same way the final model is tested. The test set is never seen during tuning.

**Stage 1 – hyperparameters** (`GridSearchCV`, scored by PR AUC):

| Model | Grid | CV PR AUC range | Chosen |
|---|---|---|---|
| Logistic regression | `C` ∈ {0.1, 1, 10} × knots ∈ {10, 20} | 0.6129 – 0.6138 | C = 0.1, 10 knots |
| Random forest | `min_samples_leaf` ∈ {1, 5, 20, 50} × with/without `machine_id` | 0.591 – 0.610 | leaf 50, with `machine_id`* |
| XGBoost | `max_depth` ∈ {1, 2, 3} × `learning_rate` ∈ {0.05, 0.1} × trees ∈ {200, 400} | 0.565 – 0.611 | depth 2, 0.1, 400 |

\* With `machine_id` scored 0.610 and without it 0.608, a gap far smaller than the spread across folds (± 0.008). This agrees with the EDA finding that `machine_id` carries no signal: the grid's pick between the two is noise.

PR AUC is the tuning score because it measures how well the model ranks the rare class, independent of any cut-off.

**Stage 2 – decision threshold** (`TunedThresholdClassifierCV`, scored by MCC). The default cut-off of 0.5 is arbitrary, especially with balanced class weights, which push many normal readings just above 0.5. Tuning it removed every false alarm:

| Model | Default 0.5: false alarms / precision / MCC | Tuned: threshold / false alarms / precision / MCC |
|---|---|---|
| Logistic regression | 13 / 0.992 / 0.592 | 0.55 / **0** / **1.000** / **0.594** |
| Random forest | 364 / 0.824 / 0.532 | 0.67 / **0** / **1.000** / **0.594** |
| XGBoost | 19 / 0.988 / 0.591 | 0.63 / **0** / **1.000** / **0.594** |

For the random forest this traded 93 borderline catches (recall 0.428 → 0.405) for 364 fewer false alarms.

---

## 7. Evaluation: metrics and results

### 7.1 Method

- **Chronological split:** the earliest 80% of readings train, the latest 20% (20,000 rows, 3,981 positive) test. This matches real use (train on the past, predict the future). The EDA found no drift: the positive rate is 19.6% in training vs 19.9% in test.
- **Time-ordered cross-validation:** tuning validates each fold on readings later than the ones it trained on, consistent with the split.
- **Test set used once,** after all tuning.
- **Rule baseline:** the fixed EDA rule (flag if temperature > 90 or |vibration| > 80) is scored next to the models, to show what the models add beyond it.
- **Bootstrap intervals:** test PR AUC is recomputed on 1,000 resamples of the test rows. The same resamples score every model, so their differences can be tested too.

### 7.2 Why these metrics

| Metric | Role | Why |
|---|---|---|
| **PR AUC** | Model selection (stage 1) | Threshold-free ranking quality on the rare class. Random guessing scores 0.20, the positive rate. |
| **MCC** | Threshold selection (stage 2) | Uses all four cells of the confusion matrix, so imbalance cannot inflate it. |
| **Precision and recall** | Reported separately | Precision = share of alerts that are real; recall = share of maintenance cases caught. |
| **Recall by case type** | Diagnosis | Separates cases the sensors can see from those they cannot. |
| **Error cost** | Business view | 10 per missed maintenance case + 1 per unneeded inspection, per 1,000 readings. The 10 : 1 ratio is our assumption, set in `config.py`. |
| Accuracy | Not used | Predicting “no” for everything scores 80.3%. |

**Why MCC rather than recall for the threshold.** A missed maintenance case is costly, so recall matters. But about 60% of cases carry no sensor signal (section 8), so pushing recall higher only lowers the threshold until almost every reading is flagged: with F2 or recall as the target, MCC falls to about 0 and the alerts become useless. MCC keeps every catchable case (100% recall on them) while producing no false alarms.

**Choosing the threshold by cost instead.** `--threshold-metric cost` picks the threshold with the lowest total cost of missed failures and unneeded inspections, using `COST_MISSED_FAILURE` and `COST_FALSE_ALARM` in `src/config.py`. The right ratio is a business decision, and the answer flips at about 7 : 1:

- Below the tuned threshold, the models cannot tell readings apart: only 12.9% of the unflagged test readings (2,369 of 18,388) need maintenance. Every extra alert is therefore correct about 13% of the time, and lowering the threshold pays off only if a missed failure costs more than about 7 inspections (0.871 / 0.129).
- **At or below 7 : 1**, the MCC threshold is also the cheapest: alert on the 1,612 extreme readings only.
- **Above 7 : 1**, for example the 10 : 1 we assumed in `config.py`, cost tuning picks a threshold of 0.03 for XGBoost and flags every reading. That costs 801 per 1,000 readings, against 1,184.5 at the MCC threshold. In other words, if failures are that expensive, the plant should inspect everything on schedule, and no sensor model changes that.

The comparison table reports each model's cost at the assumed 10 : 1 ratio and its tuned (MCC) threshold.

### 7.3 Results on the test set

| Model | Threshold | PR AUC [95% CI] | ROC AUC | Precision | Recall | F1 | MCC | Cost / 1,000 readings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule baseline (no model) | – | 0.523 [0.511, 0.536] | 0.702 | 1.000 | 0.405 | 0.576 | 0.594 | 1,184.5 |
| Logistic regression | 0.547 | 0.618 [0.603, 0.631] | 0.723 | 1.000 | 0.405 | 0.576 | 0.594 | 1,184.5 |
| Random forest | 0.670 | 0.615 [0.601, 0.629] | 0.721 | 1.000 | 0.405 | 0.576 | 0.594 | 1,184.5 |
| **XGBoost** | 0.628 | **0.618** [0.604, 0.632] | **0.727** | 1.000 | 0.405 | 0.576 | 0.594 | 1,184.5 |

**The rule matches every model at the decision threshold.** All three models flag exactly the 1,612 readings the rule flags, so precision, recall, F1, MCC and cost are identical. The models only beat the rule on PR AUC and ROC AUC: they rank the unflagged readings, while the rule gives all of them the same score. That ranking is barely better than chance (section 8).

**The model differences are noise.** In the paired bootstrap, XGBoost's PR AUC lead is +0.0007 [-0.0030, +0.0045] over logistic regression and +0.0031 [-0.0014, +0.0076] over the random forest. Both intervals contain 0, so the test set cannot tell the three models apart.

Recall by case type (identical for all three models):

| Case | Maintenance cases | Caught |
|---|---:|---:|
| Extreme reading (> 90 °C or |vibration| > 80) | 1,612 | **1,612 (100%)** |
| Anomaly hidden by a missing temperature | 199 | 0 |
| No sensor signal | 2,170 | 0 |

**Recommended model: XGBoost.** It is not chosen for its scores, which are statistically tied with the others. It handles missing temperatures itself (no imputation step) and its file is small (0.1 MB vs 11 MB for the forest). Logistic regression is an equally valid choice where explainability matters most.

Figures: confusion matrices, ROC and PR curves in [`docs/Model_Comparison/`](../docs/Model_Comparison/model_comparison.md); threshold trade-off, feature importance and error analysis for each model in `docs/<Model>/`.

---

## 8. What limits the scores

The three models score almost identically. This is a property of the data, not a bug.

1. **About 40% of maintenance cases follow a fixed rule:** temperature above 90 or |vibration| above 80 always needs maintenance. Every model learns it, helped by the two flag features, so all three flag exactly the same 1,612 test rows as the rule baseline: 100% recall on these cases with no false alarms. The plain rule alone gives the same precision (1.00), recall (0.405) and MCC (0.594).
2. **The other ~60% cannot be predicted from the sensors.** They come from `failure_type` and `machine_status`, which we must exclude because they give the answer away. Those columns are independent of every sensor reading (AUC ≈ 0.49). Even a model with 70 extra time-series features reached only AUC 0.53 on these rows.
3. **So the scores are capped** for every model: recall at about 0.41, precision near 1.0, PR AUC about 0.62. The bootstrap intervals confirm that the small differences between models (0.615 – 0.618) are noise: they come from how each model ranks rows that are essentially random.
4. **The information exists, but not in the sensors.** A model allowed to use the leaky columns scores PR AUC 1.00 (stored as `leaky_model` in each metrics JSON). No model uses early stopping, so it is not an under-training effect.

**Implication:** a better algorithm will not raise these scores. New information would: maintenance logs, more sensor types, or the conditions behind `failure_type`. The 90 °C and 80 mm/s thresholds should also be confirmed with domain experts.

---

## 9. Use of generative AI

We used Claude Code during development. For traceability, every prompt is recorded automatically in `prompts/<developer>.jsonl` by a hook (`.claude/settings.json` → `.claude/prompt_log.py`) and committed with the code it produced. Details: [`docs/prompt_log.md`](../docs/prompt_log.md). Individual GenAI declarations are submitted separately as required.
