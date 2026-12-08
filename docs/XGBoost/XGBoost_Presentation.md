# EGT309 Group 67 – XGBoost Model

**Predicting machine maintenance from sensor readings with gradient-boosted trees**

| | |
|---|---|
| Model | XGBoost (`XGBClassifier`) in a scikit-learn pipeline |
| Training code | [`src/train_xgboost.py`](../../src/train_xgboost.py) |
| Report code | [`src/xgboost_report.py`](../../src/xgboost_report.py), which generates every figure and number below |
| Raw numbers | [`xgboost_metrics.json`](xgboost_metrics.json) |
| Builds on | [EDA presentation](../EDA/EDA_Presentation.md) |
| Compare with | [Logistic Regression presentation](../LogisticRegression/LogisticRegression_Presentation.md), [Random Forest presentation](../RandomForest/RandomForest_Presentation.md), [Model comparison](../Model_Comparison/model_comparison.md) |

**Flow:** 1 Setup → 2 Model design → 3 Hyperparameter tuning → 4 Threshold tuning → 5 Test performance → 6 Feature importance → 7 Error analysis → 8 Leakage check → 9 Conclusions

---

## Key Takeaways

1. **Test PR-AUC is 0.618** (bootstrap 95% CI 0.604–0.632), against 0.199 for a random classifier. This matches the EDA's estimate of about 0.61, and ties with logistic regression for the best of the three models. The lead over the other two is within the bootstrap noise.
2. **Precision is 100%**: **no false alarms** among 20,000 test readings.
3. **Recall is 40.5%**, which is the ceiling: 40.5% of maintenance cases show an extreme sensor reading, and the model catches every one of them.
4. **The two threshold flags drive the model** (99% of gain). They encode the EDA's 90°C and 80 mm/s thresholds directly, so the raw readings add very little.
5. **Leakage is blocked by design.** With the leaky columns included, the model would score a perfect but meaningless 1.000.

---

## 1. Setup

**Purpose:** Train on the features selected in the EDA, using the shared team pipeline.

| Item | Setting |
|---|---|
| Data | `data_pipeline.load_train_test()` |
| Split | **Chronological** 80/20, as the EDA recommends: the earliest **80,000** readings (1 Jan – 25 Feb 2025) train, the latest **20,000** (25 Feb – 11 Mar) test |
| Test positives | 3,981 (19.9%) |
| Features | The EDA's five: `temperature`, `vibration_magnitude` (\|vibration\|), `high_temperature_flag` (> 90°C), `high_vibration_flag` (> 80 mm/s), `temperature_missing` |
| Excluded | `machine_id`, humidity, pressure and energy (no signal), and the 5 leaky columns (blocked by `check_no_leakage`) |
| Missing temperature | **Not imputed**: XGBoost learns a branch for missing values itself |
| Class imbalance | `scale_pos_weight` = negatives / positives = **4.09** |

**→ Next:** explain why the model is configured this way.

---

## 2. Model Design

**Purpose:** Turn the EDA findings into model choices.

| EDA finding | Design choice |
|---|---|
| Maintenance follows single-feature thresholds (> 90°C, > 80 mm/s) | **Shallow trees** (depth 1–3): one split per threshold, with no need for interactions. The threshold flags make each rule a single split on a 0/1 column |
| Temperature missing at random, but sometimes hiding high readings | **Native missing-value handling**: no imputation, and no leakage from imputing |
| Vibration sign is a recording error | Uses `vibration_magnitude` from the data pipeline |
| Leaky columns reproduce the target | `check_no_leakage` **refuses to load or train** if any of them is configured |
| 4:1 class imbalance | `scale_pos_weight` ≈ 4.09 |
| Accuracy is misleading | Tune on **PR-AUC**; choose the decision threshold by **MCC** |

All tuning uses **5 time-ordered cross-validation folds on the training set only** (`TimeSeriesSplit`: each fold trains on earlier readings and validates on later ones, like the chronological test split). The test set is used once, for the final evaluation.

**→ Next:** choose the hyperparameters.

---

## 3. Hyperparameter Tuning

**Purpose:** Find the tree depth, learning rate and number of trees with the best cross-validated PR-AUC.

![Hyperparameter grid](xgboost_figures/01_hyperparameter_grid_cv_pr_auc.png)

| max_depth | learning_rate | n_estimators | CV PR-AUC |
|---|---|---|---|
| **2** | **0.1** | **400** | **0.611 ± 0.009** ✅ |
| 3 | 0.1 | 200 | 0.611 |
| 3 | 0.05 | 400 | 0.611 |
| 2 | 0.05 | 400 | 0.611 |
| … | … | … | … |
| 1 | 0.05 | 200 | 0.565 (underfits) |
| *6 (reference)* | *0.05* | *200* | *0.610* |

**Findings**
- 11 of the 12 settings score between **0.597 and 0.611**, so the model is **not sensitive** to tuning. The top seven are within 0.003 of each other, well inside the fold-to-fold spread of ±0.009.
- Only the weakest setting (depth 1 with a slow learning rate and few trees) underfits.
- Shallow trees match the **depth-6** reference (0.610), which supports the EDA finding that the signal is simple thresholds.
- The XGBoost defaults in `src/config.py` (`XGB_MAX_DEPTH` etc.: depth 3, rate 0.05, 200 trees) were chosen on the earlier feature set. Training tunes by default, so the saved model uses the grid's best setting.

**→ Next:** choose the probability cut-off that turns predictions into alerts.

---

## 4. Decision Threshold Tuning

**Purpose:** Pick the probability above which a reading is flagged for maintenance.

![Threshold trade-off](xgboost_figures/05_threshold_tradeoff.png)

| Threshold | Precision | Recall | F1 | MCC | Alerts | False alarms |
|---|---|---|---|---|---|---|
| Default 0.5 | 0.988 | 0.407 | 0.577 | 0.591 | 1,639 | 19 |
| **Tuned 0.628** (CV MCC = 0.596) | **1.000** | **0.405** | **0.576** | **0.594** | **1,612** | **0** |

**Findings**
- The tuned threshold **removes all 19 false alarms** and misses only 8 more cases.
- Between about 0.62 and 0.99, every metric is flat: the cases the model *can* detect get a probability of 1.0, and everything else stays below 0.62.
- Lowering the threshold to **0.40** raises recall to about 55%, but precision falls to 44%. Below 0.35, almost every reading is flagged.
- The threshold is a **business decision**: MCC gives balanced alerts. `--threshold-metric f2` or `recall` gives recall-heavy alerts at the cost of many false alarms. `--threshold-metric cost` picks the cheapest threshold for given error costs: at the assumed 10 : 1 cost of a missed failure vs an inspection, it chooses 0.03 and flags every reading (see the README, section 7.2).

**→ Next:** evaluate the final model on the untouched test set.

---

## 5. Test Set Performance

**Purpose:** Measure the final model once, on 20,000 unseen readings from the latest two weeks.

![Confusion matrix](xgboost_figures/02_confusion_matrix.png)

| | Predicted: No | Predicted: Yes |
|---|---|---|
| **Actual: No** | 16,019 | **0** (false alarms) |
| **Actual: Yes** | **2,369** (missed) | 1,612 |

| Metric | Score | Meaning |
|---|---|---|
| **PR-AUC** | **0.618** | 3.1× the random baseline (0.199); bootstrap 95% CI 0.604–0.632 |
| ROC-AUC | 0.727 | |
| **Precision** | **1.000** | Every alert is real |
| **Recall** | **0.405** | 40.5% of maintenance cases are caught |
| F1 | 0.576 | |
| F2 | 0.460 | Recall-weighted |
| MCC | 0.594 | |
| Balanced accuracy | 0.702 | |
| Accuracy | 0.882 | Misleading, because always predicting "no" gives 0.801 |

![Precision-recall curve](xgboost_figures/03_precision_recall_curve.png)
![ROC curve](xgboost_figures/04_roc_curve.png)
![Probability distribution](xgboost_figures/06_probability_distribution.png)

**Findings**
- The PR curve holds **perfect precision up to about 40% recall**, then drops sharply.
- The predicted probabilities split into two groups with **nothing between 0.62 and 1.0**: 1,612 readings at **1.0**, all real maintenance cases, and a large **mixed group between 0.19 and 0.62**, where both classes overlap and cannot be separated. This is why any threshold in the gap gives the same result.
- **The fixed rule alone does as well at the threshold.** Flagging every reading above 90°C or 80 mm/s gives the same 1,612 alerts, precision and recall. The model adds only a ranking of the remaining readings (PR-AUC 0.618 vs 0.523 for the rule; see the [model comparison](../Model_Comparison/model_comparison.md)).

**→ Next:** check which features the model relies on.

---

## 6. Feature Importance

**Purpose:** Show what drives the predictions, as the problem statement requires.

![Feature importance](xgboost_figures/07_feature_importance.png)

| Feature | Gain share | Permutation importance (PR-AUC drop) |
|---|---|---|
| **high_temperature_flag** | **67.1%** | **0.205** |
| **high_vibration_flag** | **31.9%** | **0.077** |
| temperature | 0.8% | 0.024 |
| vibration_magnitude | 0.2% | 0.001 |
| temperature_missing | 0.0% | 0.000 |
| machine_id | not used | 0.000 |

![Learned feature effects](xgboost_figures/09_learned_feature_effects.png)

The partial-dependence plot shows the average prediction as one column is changed while the others keep their real values.

**Findings**
- **The two threshold flags account for 99% of the gain.** The model reproduces the EDA's two rules almost exactly: either flag lifts the average prediction from about **0.39–0.41 to 1.0**.
- The raw readings add only a **small step at 90°C and 80 mm/s** (0.40 → 0.54 for temperature). That is the same threshold again, so it adds no new information.
- `temperature_missing` has **no effect** (flat at 0.42): XGBoost already sends missing temperatures down their own branch, so the indicator is redundant for this model.
- Gain and permutation importance agree on the order, so the result is robust. Humidity, pressure and energy are no longer inputs, as the EDA recommended (Section 12).

**→ Next:** find out which maintenance cases are missed, and why.

---

## 7. Error Analysis

**Purpose:** Explain the 2,369 missed maintenance cases.

![Recall by case type](xgboost_figures/08_recall_by_case_type.png)

| Type of maintenance case (test set) | Cases | Caught | Recall |
|---|---|---|---|
| **Extreme reading** (> 90°C or > 80 mm/s) | 1,612 | 1,612 | **100%** |
| Anomaly hidden by missing temperature | 199 | 0 | 0.0% |
| No sensor signal (normal readings) | 2,170 | 0 | 0.0% |

**Findings**
- The model **detects every case visible in the sensors**.
- **The misses are not model errors.** 2,170 cases have completely normal readings, and their maintenance label comes only from the leaky columns (status, failure type, remaining life).
- In the 199 hidden cases, the reading that would reveal the problem is missing. Only about 9% of missing-temperature rows are anomalies, so flagging all of them would create many false alarms.
- **Maximum achievable recall** from these sensors ≈ 1,612 / 3,981 = **40.5%**. The model reaches **40.5%**.

**→ Next:** confirm that blocking the leaky columns was necessary.

---

## 8. Leakage Check

**Purpose:** Show what would happen without the leakage guard. The demonstration model uses the same class balancing (`scale_pos_weight`), so it differs only in its inputs.

| Model inputs | PR-AUC | Precision | Recall |
|---|---|---|---|
| Sensor features only (this model) | 0.618 | 1.000 | 0.405 |
| Sensor features + leaky columns *(guard bypassed for this demonstration)* | **1.000** | **1.000** | **1.000** |

**Findings**
- The leaky columns give a **perfect score**, because they are part of how the label is defined (EDA Section 12), not signals that come *before* a failure.
- That model would be useless in practice: `machine_status = 2` *is* the failure. `check_no_leakage` prevents this mistake.

**→ Next:** summarise the results and next steps.

---

## 9. Conclusions and Recommendations

| Area | Conclusion |
|---|---|
| Performance | PR-AUC 0.618 (95% CI 0.604–0.632); precision 100%; recall 40.5%, at the sensor ceiling of 40.5% |
| Behaviour | Reproduces the 90°C and 80 mm/s rules through the threshold flags; no false alarms |
| Drivers | The high-temperature flag, then the high-vibration flag; raw readings add little |
| Robustness | Insensitive to hyperparameters; shallow trees are sufficient |
| Leakage | Prevented by `check_no_leakage`; a leaky model would score a meaningless 1.000 |

**How to use it:** treat the model as a **high-precision alert system**. When it fires, maintenance is needed. It cannot detect the roughly 60% of maintenance cases that leave no trace in temperature or vibration.

**Compared with the other models:** level with logistic regression on PR-AUC (0.618) and the random forest (0.615). The paired bootstrap puts its lead at +0.0007 [−0.003, +0.005] over logistic regression and +0.003 [−0.001, +0.008] over the random forest: both intervals contain 0, so the differences are noise. All three raise the same alerts at their tuned thresholds, the same as the fixed rule. See the [model comparison](../Model_Comparison/model_comparison.md).

**Limitations**
- The recall ceiling comes from the data, not the model. Higher recall needs **new information**, such as maintenance logs, operator reports or higher-frequency sensor data.
- The 90°C and 80 mm/s thresholds in the flags were found on the full dataset in the EDA. They should be confirmed with domain experts.
- The model has no early stopping. With shallow trees and a cross-validated number of trees, overfitting is unlikely, but the EDA lists it as a risk.

**Next steps**
1. Agree the alert policy with stakeholders: the balanced MCC threshold or a recall-heavy threshold.
2. Update the `XGB_` defaults in `src/config.py` to the grid's best setting, so `--no-tune` runs match the tuned model.

### Reproduce

```bash
.venv/Scripts/python.exe src/train_xgboost.py     # train, evaluate and save to saved_model/xgboost.joblib
.venv/Scripts/python.exe src/xgboost_report.py    # regenerate figures and xgboost_metrics.json
./run.sh                                          # or: retrain all models and rebuild every report
```
