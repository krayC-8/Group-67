# EGT309 Group 67 – Logistic Regression Model

**Predicting machine maintenance from sensor readings with a spline-based logistic regression**

| | |
|---|---|
| Model | Logistic regression (`LogisticRegression`) on spline features, in a scikit-learn pipeline |
| Training code | [`src/train_logisticregression.py`](../../src/train_logisticregression.py) |
| Report code | [`src/logisticregression_report.py`](../../src/logisticregression_report.py), which generates every figure and number below |
| Raw numbers | [`logisticregression_metrics.json`](logisticregression_metrics.json) |
| Builds on | [EDA presentation](../EDA/EDA_Presentation.md) |
| Compare with | [XGBoost presentation](../XGBoost/XGBoost_Presentation.md), [Random Forest presentation](../RandomForest/RandomForest_Presentation.md), [Model comparison](../Model_Comparison/model_comparison.md) |

**Flow:** 1 Setup → 2 Model design → 3 Hyperparameter tuning → 4 Threshold tuning → 5 Test performance → 6 Feature importance → 7 Error analysis → 8 Leakage check → 9 Conclusions

---

## Key Takeaways

1. **Test PR-AUC is 0.615**, against 0.197 for a random classifier. This is level with XGBoost (0.616).
2. **Precision is 99.7%**: only **5 false alarms** among 20,000 test readings, the fewest of the three models.
3. **Recall is 40.6%**, at the ceiling of **40.7%**: the share of maintenance cases that show an extreme sensor reading.
4. **Splines are essential.** A plain logistic regression (a straight line per feature) only reaches CV PR-AUC 0.491. With splines it reaches 0.611, because it can learn the step at 90°C and 80 mm/s.
5. **Temperature** (PR-AUC drop 0.368) and **vibration** (0.112) drive the predictions. Humidity, pressure and energy add nothing.
6. **Leakage is blocked by design.** With the leaky columns included, the model would score a near-perfect but meaningless 1.000.

---

## 1. Setup

**Purpose:** Train on the clean features selected in the EDA, using the shared team pipeline.

| Item | Setting |
|---|---|
| Data | `data_pipeline.load_train_test(impute=False)` |
| Split | Random stratified 80/20 (`RANDOM_STATE` = 67): **80,000 train / 20,000 test** |
| Test positives | 3,939 (19.7%) |
| Features | temperature, vibration (already converted to absolute value by `run_clean`), humidity, pressure, energy_consumption |
| Excluded | `machine_id` (no signal) and the 5 leaky columns |
| Missing temperature | **Median-imputed inside the pipeline** (after the split), plus a 0/1 "was missing" column |
| Class imbalance | `class_weight="balanced"` |

**→ Next:** explain why the model is configured this way.

---

## 2. Model Design

**Purpose:** Turn the EDA findings into model choices.

| EDA finding | Design choice |
|---|---|
| Maintenance follows single-feature thresholds (> 90°C, > 80 mm/s), flat below them | **Spline features** (`SplineTransformer`): each feature gets a flexible curve, so a step can be learned while the model stays linear |
| Temperature missing at random, but sometimes hiding high readings | **Impute inside the pipeline** (no leakage from the test set) and add a **missing-value indicator** |
| Values outside the training range | Splines use `extrapolation="constant"`, so predictions do not shoot off at the edges |
| `machine_id` has a ~20% maintenance rate on every machine | Left out: 50 one-hot columns of noise would only add variance |
| 4:1 class imbalance | `class_weight="balanced"` |
| Accuracy is misleading | Tune on **PR-AUC**; choose the decision threshold by **MCC** |

All tuning uses **5-fold cross-validation on the training set only**. The test set is used once, for the final evaluation.

**→ Next:** choose the hyperparameters.

---

## 3. Hyperparameter Tuning

**Purpose:** Find the regularisation strength (`C`) and number of spline knots with the best cross-validated PR-AUC.

![Hyperparameter grid](logisticregression_figures/01_hyperparameter_grid_cv_pr_auc.png)

| C | Spline knots | CV PR-AUC |
|---|---|---|
| **10** | **20** | **0.611 ± 0.003** ✅ |
| 1 | 20 | 0.610 |
| 10 | 10 | 0.609 |
| 0.1 | 20 | 0.609 |
| 1 | 10 | 0.607 |
| 0.1 | 10 | 0.605 |
| *No splines (original model)* | *–* | *0.491* |

**Findings**
- All 6 spline settings score between **0.605 and 0.611**, so the model is **not sensitive** to tuning. 20 knots is slightly better than 10, because the curve can bend more sharply at the thresholds.
- Dropping the splines costs **0.12 PR-AUC**. A straight line cannot express "nothing happens until 90°C, then maintenance is certain".

**→ Next:** choose the probability cut-off that turns predictions into alerts.

---

## 4. Decision Threshold Tuning

**Purpose:** Pick the probability above which a reading is flagged for maintenance.

![Threshold trade-off](logisticregression_figures/05_threshold_tradeoff.png)

| Threshold | Precision | Recall | F1 | MCC | Alerts | False alarms |
|---|---|---|---|---|---|---|
| Default 0.5 | 0.779 | 0.429 | 0.553 | 0.510 | 2,170 | 480 |
| **Tuned 0.850** (CV MCC = 0.590) | **0.997** | **0.406** | **0.577** | **0.594** | **1,603** | **5** |

**Findings**
- The tuned threshold **cuts false alarms from 480 to 5** and misses only 92 more cases.
- The default 0.5 is a poor cut-off for this model: `class_weight="balanced"` pushes the probabilities up, so many normal readings land just above 0.5.
- Between about 0.55 and 0.95, recall stays flat at about 41%, while precision keeps rising. Below about 0.35, almost every reading is flagged.
- The threshold is a **business decision**: MCC gives balanced alerts. `--threshold-metric f2` or `recall` gives recall-heavy alerts at the cost of many false alarms.

**→ Next:** evaluate the final model on the untouched test set.

---

## 5. Test Set Performance

**Purpose:** Measure the final model once, on 20,000 unseen readings.

![Confusion matrix](logisticregression_figures/02_confusion_matrix.png)

| | Predicted: No | Predicted: Yes |
|---|---|---|
| **Actual: No** | 16,056 | **5** (false alarms) |
| **Actual: Yes** | **2,341** (missed) | 1,598 |

| Metric | Score | Meaning |
|---|---|---|
| **PR-AUC** | **0.615** | 3.1× the random baseline (0.197) |
| ROC-AUC | 0.725 | |
| **Precision** | **0.997** | 99.7% of alerts are real |
| **Recall** | **0.406** | 40.6% of maintenance cases are caught |
| F1 | 0.577 | |
| F2 | 0.460 | Recall-weighted |
| MCC | 0.594 | |
| Balanced accuracy | 0.703 | |
| Accuracy | 0.883 | Misleading, because always predicting "no" gives 0.803 |

![Precision-recall curve](logisticregression_figures/03_precision_recall_curve.png)
![ROC curve](logisticregression_figures/04_roc_curve.png)
![Probability distribution](logisticregression_figures/06_probability_distribution.png)

**Findings**
- The PR curve holds **near-perfect precision up to about 40% recall**, then drops sharply.
- The predicted probabilities form a **high-confidence group near 1.0**, almost all real maintenance cases, and a large **mixed group between 0.2 and 0.55**, where both classes overlap and cannot be separated. The tuned threshold sits just below the high-confidence group.

**→ Next:** check which features the model relies on.

---

## 6. Feature Importance

**Purpose:** Show what drives the predictions, as the problem statement requires.

With 20+ spline coefficients per feature, single coefficients cannot be read on their own. Instead, importance is measured by **permutation** (how much test PR-AUC drops when a column is shuffled), and the shape of each effect by **partial dependence** (the average prediction as one feature is swept across its range).

![Feature importance](logisticregression_figures/07_feature_importance.png)

| Feature | Permutation importance (PR-AUC drop) |
|---|---|
| **temperature** | **0.368** |
| **vibration** | **0.112** |
| machine_id | 0.000 (not used) |
| pressure | -0.001 |
| humidity | -0.001 |
| energy_consumption | -0.001 |

![Learned feature effects](logisticregression_figures/09_learned_feature_effects.png)

**Findings**
- **Temperature and vibration are the only useful features.** Shuffling temperature alone drops PR-AUC by 0.368.
- The splines learned the EDA thresholds: the average prediction jumps from about **0.35 to 1.0 at about 90°C**, and at about **80 mm/s** for vibration.
- Humidity, pressure and energy produce only small wiggles (0.38–0.48), which is noise. Their permutation importance is zero, which confirms the EDA (Section 12).
- The slight fall-off above about 110°C and 100 mm/s comes from the spline edges, where there is little training data. It does not change any alert, because predictions there stay well above the threshold.

**→ Next:** find out which maintenance cases are missed, and why.

---

## 7. Error Analysis

**Purpose:** Explain the 2,341 missed maintenance cases.

![Recall by case type](logisticregression_figures/08_recall_by_case_type.png)

| Type of maintenance case (test set) | Cases | Caught | Recall |
|---|---|---|---|
| **Extreme reading** (> 90°C or > 80 mm/s) | 1,604 | 1,597 | **99.6%** |
| Anomaly hidden by missing temperature | 192 | 1 | 0.5% |
| No sensor signal (normal readings) | 2,143 | 0 | 0.0% |

**Findings**
- The model **almost perfectly detects every case visible in the sensors**.
- **The misses are not model errors.** 2,143 cases have completely normal readings, and their maintenance label comes only from the leaky columns (status, failure type, remaining life).
- In the 192 hidden cases, the reading that would reveal the problem is missing. The missing-value indicator does not help, because only about 9% of missing-temperature rows are anomalies.
- **Maximum achievable recall** from these sensors ≈ 1,604 / 3,939 = **40.7%**. The model reaches **40.6%**.

**→ Next:** confirm that leaving out the leaky columns was necessary.

---

## 8. Leakage Check

**Purpose:** Show what would happen if the leaky columns were used.

| Model inputs | PR-AUC | Precision | Recall |
|---|---|---|---|
| Sensors only (this model) | 0.615 | 0.997 | 0.406 |
| Sensors + leaky columns *(for this demonstration only)* | **1.000** | 0.953 | **1.000** |

**Findings**
- The leaky columns give a **near-perfect score**, because they are part of how the label is defined (EDA Section 12), not signals that come *before* a failure.
- That model would be useless in practice: `machine_status = 2` *is* the failure. The training script only uses the sensor columns in `config.LIST_NUMERIC_FEATURES`, so this cannot happen by accident.

**→ Next:** summarise the results and next steps.

---

## 9. Conclusions and Recommendations

| Area | Conclusion |
|---|---|
| Performance | PR-AUC 0.615; precision 99.7%; recall 40.6%, at the sensor ceiling of about 40.7% |
| Behaviour | Learns the 90°C and 80 mm/s thresholds through splines; only 5 false alarms |
| Drivers | Temperature, then vibration; the other sensors are irrelevant |
| Robustness | Insensitive to `C` and knot count; splines are what matters |
| Leakage | Leaky columns are never configured as features; a leaky model would score a meaningless 1.000 |

**How to use it:** treat the model as a **high-precision alert system**. When it fires, maintenance is almost certainly needed. It cannot detect the roughly 60% of maintenance cases that leave no trace in temperature or vibration.

**Compared with the other models:** it matches XGBoost on PR-AUC (0.615 vs 0.616) with slightly fewer false alarms, and it is the simplest of the three to explain. See the [model comparison](../Model_Comparison/model_comparison.md).

**Limitations**
- The shared pipeline uses a **random** stratified split, while the EDA recommended a **chronological** split. The EDA found no drift over time, so the impact is expected to be small, but a chronological check is advisable.
- The recall ceiling comes from the data, not the model. Higher recall needs **new information**, such as maintenance logs, operator reports or higher-frequency sensor data.
- Unlike `train_xgboost.py`, `train_logisticregression.py` does not call `check_no_leakage`, so leakage is prevented only by the feature list in `config.py`.

**Next steps**
1. Agree the alert policy with stakeholders: the balanced MCC threshold or a recall-heavy threshold.
2. Add `data_pipeline.check_no_leakage` to `fit_model`, as in the XGBoost script.
3. Confirm the 90°C and 80 mm/s thresholds the model learned with domain experts.

### Reproduce

```bash
python src/train_logisticregression.py               # train, evaluate and save (tuned)
python src/logisticregression_report.py              # regenerate figures and logisticregression_metrics.json
```
