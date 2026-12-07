# EGT309 Group 67 – XGBoost Model

**Predicting machine maintenance from sensor readings with gradient-boosted trees**

| | |
|---|---|
| Model | XGBoost (`XGBClassifier`) in a scikit-learn pipeline |
| Training code | [`src/train_xgboost.py`](../../src/train_xgboost.py) |
| Report code | [`src/xgboost_report.py`](../../src/xgboost_report.py), which generates every figure and number below |
| Raw numbers | [`xgboost_metrics.json`](xgboost_metrics.json) |
| Builds on | [EDA presentation](../EDA/EDA_Presentation.md) |

**Flow:** 1 Setup → 2 Model design → 3 Hyperparameter tuning → 4 Threshold tuning → 5 Test performance → 6 Feature importance → 7 Error analysis → 8 Leakage check → 9 Conclusions

---

## Key Takeaways

1. **Test PR-AUC is 0.616**, against 0.197 for a random classifier. This matches the EDA's estimate of about 0.61.
2. **Precision is 99.4%**: only **9 false alarms** among 20,000 test readings.
3. **Recall is 40.5%**, which is almost the ceiling of **40.7%**: the share of maintenance cases that show an extreme sensor reading.
4. The model catches **99.3%** of maintenance cases with an extreme reading and almost none of the cases without one.
5. **Temperature (64% of gain)** and **vibration (34%)** drive almost all predictions. Humidity, pressure and energy add nothing.
6. **Leakage is blocked by design.** With the leaky columns included, the model would score a perfect but meaningless 1.000.

---

## 1. Setup

**Purpose:** Train on the clean features selected in the EDA, using the shared team pipeline.

| Item | Setting |
|---|---|
| Data | `data_pipeline.load_train_test(impute=False)` |
| Split | Random stratified 80/20 (`RANDOM_STATE` = 67): **80,000 train / 20,000 test** |
| Test positives | 3,939 (19.7%) |
| Features | temperature, vibration (already converted to absolute value by `run_clean`), humidity, pressure, energy_consumption |
| Excluded | `machine_id` (no signal) and the 5 leaky columns (blocked by `check_no_leakage`) |
| Missing temperature | **Not imputed**: XGBoost learns a branch for missing values itself |
| Class imbalance | `scale_pos_weight` = negatives / positives = **4.08** |

**→ Next:** explain why the model is configured this way.

---

## 2. Model Design

**Purpose:** Turn the EDA findings into model choices.

| EDA finding | Design choice |
|---|---|
| Maintenance follows single-feature thresholds (> 90°C, > 80 mm/s) | **Shallow trees** (depth 1–3): one split per threshold, with no need for interactions |
| Temperature missing at random, but sometimes hiding high readings | **Native missing-value handling**: no imputation, and no leakage from imputing |
| Vibration sign is a recording error | Uses the cleaned absolute value. An optional `--abs-vibration` step exists for uncleaned input |
| Leaky columns reproduce the target | `check_no_leakage` **refuses to train** if any of them is configured |
| 4:1 class imbalance | `scale_pos_weight` ≈ 4.08 |
| Accuracy is misleading | Tune on **PR-AUC**; choose the decision threshold by **MCC** |

All tuning uses **5-fold cross-validation on the training set only**. The test set is used once, for the final evaluation.

**→ Next:** choose the hyperparameters.

---

## 3. Hyperparameter Tuning

**Purpose:** Find the tree depth, learning rate and number of trees with the best cross-validated PR-AUC.

![Hyperparameter grid](xgboost_figures/01_hyperparameter_grid_cv_pr_auc.png)

| max_depth | learning_rate | n_estimators | CV PR-AUC |
|---|---|---|---|
| **3** | **0.05** | **200** | **0.613 ± 0.005** ✅ |
| 1 | 0.1 | 400 | 0.613 |
| 2 | 0.05 | 400 | 0.612 |
| 2 | 0.1 | 200 | 0.612 |
| … | … | … | … |
| 1 | 0.05 | 200 | 0.564 (underfits) |
| *6 (previous default)* | *0.05* | *200* | *0.610* |

**Findings**
- 11 of the 12 settings score between **0.608 and 0.613**, so the model is **not sensitive** to tuning.
- Only the weakest setting (depth 1 with a slow learning rate and few trees) underfits.
- Shallow trees match or beat the previous **depth-6** default (0.610), which supports the EDA finding that the signal is simple thresholds.

**→ Next:** choose the probability cut-off that turns predictions into alerts.

---

## 4. Decision Threshold Tuning

**Purpose:** Pick the probability above which a reading is flagged for maintenance.

![Threshold trade-off](xgboost_figures/05_threshold_tradeoff.png)

| Threshold | Precision | Recall | F1 | MCC | Alerts | False alarms |
|---|---|---|---|---|---|---|
| Default 0.5 | 0.944 | 0.412 | 0.574 | 0.576 | 1,719 | 96 |
| **Tuned 0.856** (CV MCC = 0.589) | **0.994** | **0.405** | **0.575** | **0.592** | **1,603** | **9** |

**Findings**
- The tuned threshold **cuts false alarms from 96 to 9** and misses only 29 more cases.
- Between about 0.5 and 0.95, recall stays flat at about 40%, because the cases the model *can* detect are detected with high confidence.
- Lowering the threshold to **about 0.40** raises recall to about 54%, but precision falls below 50%. Below 0.35, almost every reading is flagged.
- The threshold is a **business decision**: MCC gives balanced alerts. `--threshold-metric f2` or `recall` gives recall-heavy alerts at the cost of many false alarms.

**→ Next:** evaluate the final model on the untouched test set.

---

## 5. Test Set Performance

**Purpose:** Measure the final model once, on 20,000 unseen readings.

![Confusion matrix](xgboost_figures/02_confusion_matrix.png)

| | Predicted: No | Predicted: Yes |
|---|---|---|
| **Actual: No** | 16,052 | **9** (false alarms) |
| **Actual: Yes** | **2,345** (missed) | 1,594 |

| Metric | Score | Meaning |
|---|---|---|
| **PR-AUC** | **0.616** | 3.1× the random baseline (0.197) |
| ROC-AUC | 0.724 | |
| **Precision** | **0.994** | 99.4% of alerts are real |
| **Recall** | **0.405** | 40.5% of maintenance cases are caught |
| F1 | 0.575 | |
| F2 | 0.459 | Recall-weighted |
| MCC | 0.592 | |
| Balanced accuracy | 0.702 | |
| Accuracy | 0.882 | Misleading, because always predicting "no" gives 0.803 |

![Precision-recall curve](xgboost_figures/03_precision_recall_curve.png)
![ROC curve](xgboost_figures/04_roc_curve.png)
![Probability distribution](xgboost_figures/06_probability_distribution.png)

**Findings**
- The PR curve holds **near-perfect precision up to about 40% recall**, then drops sharply.
- The predicted probabilities split into two groups with **nothing between 0.72 and 0.94**: a **high-confidence group above 0.94**, almost all of which are real maintenance cases, and a large **mixed group between 0.2 and 0.72**, where both classes overlap and cannot be separated. This is why any threshold in the gap gives the same result.

**→ Next:** check which features the model relies on.

---

## 6. Feature Importance

**Purpose:** Show what drives the predictions, as the problem statement requires.

![Feature importance](xgboost_figures/07_feature_importance.png)

| Feature | Gain share | Permutation importance (PR-AUC drop) |
|---|---|---|
| **temperature** | **64.0%** | **0.375** |
| **vibration** | **33.7%** | **0.091** |
| humidity | 0.8% | 0.000 |
| pressure | 0.7% | -0.001 |
| energy_consumption | 0.7% | -0.001 |
| machine_id | not used | 0.000 |

**Findings**
- **Temperature and vibration account for 98% of the gain.** Shuffling temperature alone drops PR-AUC by 0.375.
- Humidity, pressure and energy have **no measurable effect**, which confirms the EDA (Section 12).
- The two importance methods agree, so the result is robust.

**→ Next:** find out which maintenance cases are missed, and why.

---

## 7. Error Analysis

**Purpose:** Explain the 2,345 missed maintenance cases.

![Recall by case type](xgboost_figures/08_recall_by_case_type.png)

| Type of maintenance case (test set) | Cases | Caught | Recall |
|---|---|---|---|
| **Extreme reading** (> 90°C or > 80 mm/s) | 1,604 | 1,592 | **99.3%** |
| Anomaly hidden by missing temperature | 192 | 1 | 0.5% |
| No sensor signal (normal readings) | 2,143 | 1 | 0.05% |

**Findings**
- The model **almost perfectly detects every case visible in the sensors**.
- **The misses are not model errors.** 2,143 cases have completely normal readings, and their maintenance label comes only from the leaky columns (status, failure type, remaining life).
- In the 192 hidden cases, the reading that would reveal the problem is missing. Only about 9% of missing-temperature rows are anomalies, so flagging all of them would create many false alarms.
- **Maximum achievable recall** from these sensors ≈ 1,604 / 3,939 = **40.7%**. The model reaches **40.5%**.

**→ Next:** confirm that blocking the leaky columns was necessary.

---

## 8. Leakage Check

**Purpose:** Show what would happen without the leakage guard.

| Model inputs | PR-AUC | Precision | Recall |
|---|---|---|---|
| Sensors only (this model) | 0.616 | 0.994 | 0.405 |
| Sensors + leaky columns *(guard bypassed for this demonstration)* | **1.000** | **1.000** | **1.000** |

**Findings**
- The leaky columns give a **perfect score**, because they are part of how the label is defined (EDA Section 12), not signals that come *before* a failure.
- That model would be useless in practice: `machine_status = 2` *is* the failure. `check_no_leakage` prevents this mistake.

**→ Next:** summarise the results and next steps.

---

## 9. Conclusions and Recommendations

| Area | Conclusion |
|---|---|
| Performance | PR-AUC 0.616; precision 99.4%; recall 40.5%, at the sensor ceiling of about 40.7% |
| Behaviour | Learns the 90°C and 80 mm/s thresholds; very few false alarms |
| Drivers | Temperature, then vibration; the other sensors are irrelevant |
| Robustness | Insensitive to hyperparameters; shallow trees are sufficient |
| Leakage | Prevented by `check_no_leakage`; a leaky model would score a meaningless 1.000 |

**How to use it:** treat the model as a **high-precision alert system**. When it fires, maintenance is almost certainly needed. It cannot detect the roughly 60% of maintenance cases that leave no trace in temperature or vibration.

**Limitations**
- The shared pipeline uses a **random** stratified split, while the EDA recommended a **chronological** split. The EDA found no drift over time, so the impact is expected to be small, but a chronological check is advisable.
- The recall ceiling comes from the data, not the model. Higher recall needs **new information**, such as maintenance logs, operator reports or higher-frequency sensor data.
- The 90°C and 80 mm/s thresholds the model learned should be confirmed with domain experts.

**Next steps**
1. Compare against Logistic Regression and Random Forest using the same split and `utils.evaluate()`.
2. Agree the alert policy with stakeholders: the balanced MCC threshold or a recall-heavy threshold.
3. Save the model for the UI with `--save-model saved_model/xgb.joblib`.

### Reproduce

```bash
python src/train_xgboost.py                           # train and evaluate (tuned)
python src/train_xgboost.py --save-model saved_model/xgb.joblib
python src/xgboost_report.py                          # regenerate figures and xgboost_metrics.json
```
