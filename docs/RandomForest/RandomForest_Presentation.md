# EGT309 Group 67 – Random Forest Model

**Predicting machine maintenance from sensor readings with a random forest**

| | |
|---|---|
| Model | Random forest (`RandomForestClassifier`, 200 trees) in a scikit-learn pipeline |
| Training code | [`src/train_randomforest.py`](../../src/train_randomforest.py) |
| Report code | [`src/randomforest_report.py`](../../src/randomforest_report.py), which generates every figure and number below |
| Raw numbers | [`randomforest_metrics.json`](randomforest_metrics.json) |
| Builds on | [EDA presentation](../EDA/EDA_Presentation.md) |
| Compare with | [XGBoost presentation](../XGBoost/XGBoost_Presentation.md), [Logistic Regression presentation](../LogisticRegression/LogisticRegression_Presentation.md), [Model comparison](../Model_Comparison/model_comparison.md) |

**Flow:** 1 Setup → 2 Model design → 3 Settings check → 4 Threshold tuning → 5 Test performance → 6 Feature importance → 7 Error analysis → 8 Leakage check → 9 Conclusions

---

## Key Takeaways

1. **Test PR-AUC is 0.616**, against 0.199 for a random classifier. This is level with XGBoost and logistic regression (both 0.618).
2. **Precision is 100%**: **no false alarms** among 20,000 test readings, with the decision threshold tuned like the other two models.
3. **The threshold still has to be tuned, but its exact value hardly matters.** At the default 0.5 the model would raise **690 false alarms**; the tuned threshold of 0.781 removes all of them, and so would any threshold between 0.64 and 0.99.
4. **Recall is 40.5%**, which is the ceiling: 40.5% of maintenance cases show an extreme sensor reading, and the model catches every one of them.
5. **The high-temperature flag** (PR-AUC drop 0.128) drives the predictions, well ahead of temperature (0.031) and vibration magnitude (0.029).
6. **Leakage would give a perfect but meaningless 1.000**, as for the other models.

---

## 1. Setup

**Purpose:** Train on the features selected in the EDA, using the shared team pipeline.

| Item | Setting |
|---|---|
| Data | `data_pipeline.load_train_test()` |
| Split | **Chronological** 80/20, as the EDA recommends: the earliest **80,000** readings (1 Jan – 25 Feb 2025) train, the latest **20,000** (25 Feb – 11 Mar) test |
| Test positives | 3,981 (19.9%) |
| Features | The EDA's five: `temperature`, `vibration_magnitude` (\|vibration\|), `high_temperature_flag` (> 90°C), `high_vibration_flag` (> 80 mm/s), `temperature_missing` |
| Excluded | `machine_id` (dropped by default; `--use-machine-id` adds it), humidity, pressure and energy (no signal), and the 5 leaky columns (blocked by `check_no_leakage`) |
| Missing temperature | **Median-imputed inside the pipeline** (after the split, so the median comes from training rows only) |
| Class imbalance | `class_weight="balanced"` |

**→ Next:** explain why the model is configured this way.

---

## 2. Model Design

**Purpose:** Show how the training script turns the EDA findings into model choices.

| EDA finding | Design choice |
|---|---|
| Maintenance follows single-feature thresholds (> 90°C, > 80 mm/s) | **Decision trees** split on thresholds directly; no scaling needed |
| Temperature missing at random | **Median-impute inside the pipeline**, as the EDA recommends (as accurate as the mean, and robust to outliers) |
| Single readings can be noisy | `min_samples_leaf=50`: every leaf averages at least 50 rows, so trees cannot memorise single rows. Raised from 5 after the settings check (Section 3) |
| 4:1 class imbalance | `class_weight="balanced"` |
| `machine_id` has no signal | **Dropped**, as in the other two models; Section 3 checks whether it matters |
| Accuracy is misleading | Choose the decision threshold by **cross-validated MCC** on the training set, as for the other two models |

The forest uses **fixed settings** (no grid search). Section 3 checks them with 5-fold cross-validation on the training set, **for this report only**. The saved model is exactly the one `train_randomforest.py` produces.

**→ Next:** check whether the fixed settings are reasonable.

---

## 3. Settings Check

**Purpose:** Check `min_samples_leaf` and the use of `machine_id` against cross-validated PR-AUC.

![Hyperparameter grid](randomforest_figures/01_hyperparameter_grid_cv_pr_auc.png)

| min_samples_leaf | machine_id | CV PR-AUC |
|---|---|---|
| 50 | included | 0.610 ± 0.006 (best) |
| **50** | **excluded** | **0.607 ± 0.007** ✅ (setting used) |
| 20 | included | 0.606 |
| 20 | excluded | 0.604 |
| 5 | included | 0.603 |
| 5 | excluded | 0.600 (previous setting) |
| 1 | included | 0.597 |
| 1 | excluded | 0.593 |

**Findings**
- **Larger leaves are better.** Averaging over more rows per leaf smooths out noise, which suits a signal made of simple thresholds. This is why the leaf size was raised from 5 to 50 (+0.006 PR-AUC). The score is still rising at 50, the largest size checked, so larger leaves may be better still.
- **machine_id makes no real difference**: about 0.003 at every leaf size, within the fold-to-fold spread (± 0.006–0.009). This agrees with the EDA, which excludes it.
- The whole range (0.593–0.610) is narrow, so the model is **not very sensitive** to these settings.

**→ Next:** choose the probability cut-off that turns predictions into alerts.

---

## 4. Decision Threshold Tuning

**Purpose:** Pick the probability above which a reading is flagged for maintenance.

![Threshold trade-off](randomforest_figures/05_threshold_tradeoff.png)

| Threshold | Precision | Recall | F1 | MCC | Alerts | False alarms |
|---|---|---|---|---|---|---|
| Default 0.5 | 0.720 | 0.445 | 0.550 | 0.488 | 2,461 | 690 |
| **Tuned 0.781** (CV MCC = 0.595) | **1.000** | **0.405** | **0.576** | **0.594** | **1,612** | **0** |

**Findings**
- At 0.5, **more than a quarter of all alerts would be false** (690 of 2,461). The tuned threshold removes all of them. It misses 159 more cases, but those were caught by chance, not signal: at 0.5 the model also flags hundreds of normal readings.
- **Precision rises steeply between 0.4 and 0.6** and reaches 1.000 just above 0.6 (4 false alarms at 0.6, none from 0.64). From there to 0.99 every metric is flat, because no reading scores in that range (Section 5). The tuned 0.781 sits in the middle of this gap, so small changes to it make no difference.
- The threshold is a **business decision**: MCC gives balanced alerts. `--threshold-metric f2` or `recall` gives recall-heavy alerts at the cost of many false alarms.

**→ Next:** evaluate the final model on the untouched test set.

---

## 5. Test Set Performance

**Purpose:** Measure the final model once, on 20,000 unseen readings from the latest two weeks.

![Confusion matrix](randomforest_figures/02_confusion_matrix.png)

| | Predicted: No | Predicted: Yes |
|---|---|---|
| **Actual: No** | 16,019 | **0** (false alarms) |
| **Actual: Yes** | **2,369** (missed) | 1,612 |

| Metric | Score | Meaning |
|---|---|---|
| **PR-AUC** | **0.616** | 3.1× the random baseline (0.199) |
| ROC-AUC | 0.726 | |
| **Precision** | **1.000** | Every alert is real |
| **Recall** | **0.405** | 40.5% of maintenance cases are caught |
| F1 | 0.576 | |
| F2 | 0.460 | Recall-weighted |
| MCC | 0.594 | |
| Balanced accuracy | 0.702 | |
| Accuracy | 0.882 | Misleading, because always predicting "no" gives 0.801 |

![Precision-recall curve](randomforest_figures/03_precision_recall_curve.png)
![ROC curve](randomforest_figures/04_roc_curve.png)
![Probability distribution](randomforest_figures/06_probability_distribution.png)

**Findings**
- The PR curve holds **perfect precision up to about 40% recall**, then drops sharply.
- The predicted probabilities fall into **two clearly separated groups**: the 1,612 extreme-reading cases all score above 0.99, and every other reading, normal or maintenance, scores below 0.64. 99% of normal readings score below 0.56. Nothing falls in between, which is why the exact threshold hardly matters.
- PR-AUC and ROC-AUC are now **level with the other two models** (PR-AUC 0.616 vs 0.618; ROC-AUC 0.726, between logistic regression's 0.723 and XGBoost's 0.727).

**→ Next:** check which features the model relies on.

---

## 6. Feature Importance

**Purpose:** Show what drives the predictions, as the problem statement requires.

![Feature importance](randomforest_figures/07_feature_importance.png)

| Feature | Impurity importance (share) | Permutation importance (PR-AUC drop) |
|---|---|---|
| **high_temperature_flag** | 30.3% | **0.128** |
| **temperature** | **35.1%** | 0.031 |
| **vibration_magnitude** | 23.4% | 0.029 |
| temperature_missing | 1.1% | 0.016 |
| high_vibration_flag | 10.1% | 0.003 |
| machine_id | not used | 0.000 |

![Learned feature effects](randomforest_figures/09_learned_feature_effects.png)

The partial-dependence plot shows the average prediction as one column is changed while the others keep their real values.

**Findings**
- **The high-temperature flag carries the temperature signal.** Shuffling it costs 0.128 PR-AUC, four times as much as shuffling the raw temperature. For vibration it is the other way round: the raw magnitude matters more than its flag (0.029 vs 0.003). Each flag and its raw reading carry the same threshold, so the trees can split on either one. Each flag alone lifts the average prediction from about 0.40 to 0.66–0.72.
- **The two importance methods disagree.** Impurity importance ranks raw temperature first (35%), but shuffling it costs only 0.031 PR-AUC. Impurity importance is measured on the training data and rewards every split, including splits below the thresholds that only fit noise. Permutation importance, measured on the test set, is the reliable view.
- Partial dependence shows **sharp steps at 90°C and 80 mm/s** (to about 0.68 and 0.78). Below the thresholds the curves wiggle between about 0.32 and 0.48. This is the remaining noise-fitting described above, and it is why ordinary readings spread between 0.15 and 0.64 (Section 5).

**→ Next:** find out which maintenance cases are missed, and why.

---

## 7. Error Analysis

**Purpose:** Explain the 2,369 missed maintenance cases.

![Recall by case type](randomforest_figures/08_recall_by_case_type.png)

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

**→ Next:** confirm that leaving out the leaky columns was necessary.

---

## 8. Leakage Check

**Purpose:** Show what would happen if the leaky columns were used.

| Model inputs | PR-AUC | Precision | Recall |
|---|---|---|---|
| Sensor features only (this model) | 0.616 | 1.000 | 0.405 |
| Sensor features + leaky columns *(for this demonstration only)* | **1.000** | **1.000** | **1.000** |

**Findings**
- The leaky columns give a **perfect score**, because they are part of how the label is defined (EDA Section 12), not signals that come *before* a failure.
- That model would be useless in practice: `machine_status = 2` *is* the failure. `data_pipeline.load_train_test` calls `check_no_leakage` for every model, so this cannot happen by accident.

**→ Next:** summarise the results and next steps.

---

## 9. Conclusions and Recommendations

| Area | Conclusion |
|---|---|
| Performance | PR-AUC 0.616; precision 100%; recall 40.5%, at the sensor ceiling of 40.5% |
| Behaviour | Learns the 90°C and 80 mm/s thresholds; catches 100% of extreme-reading cases |
| Drivers | The high-temperature flag, then temperature and vibration magnitude |
| Weak point | The largest model of the three (about 15 MB saved, vs under 0.1 MB for the others) and the slowest to check, with no gain in performance |
| Leakage | Blocked by `check_no_leakage` for every model; a leaky model would score a meaningless 1.000 |

**How to use it:** with the tuned threshold, the model is a **high-precision alert system**, like the other two. It cannot detect the roughly 60% of maintenance cases that leave no trace in temperature or vibration.

**Compared with the other models:** at their tuned thresholds all three raise the same alerts, and since the leaf size was raised the forest ranks readings about as well as the others (PR-AUC 0.616 vs 0.618). It offers no advantage to make up for its larger file. See the [model comparison](../Model_Comparison/model_comparison.md).

**Limitations**
- The recall ceiling comes from the data, not the model. Higher recall needs **new information**, such as maintenance logs, operator reports or higher-frequency sensor data.
- The saved model file is about **15 MB**, because it stores 200 full trees. Leaf size 50 shrank it from about 80 MB at leaf size 5.
- The forest's probabilities are not calibrated, which the EDA lists as a known limitation of random forests. The tuned threshold works around this for alerting.

**Next steps (changes to `train_randomforest.py`)**
1. Settle the leaf size. The value of 50 is marked as temporary in `train_randomforest.py`, and Section 3 shows the score still rising at 50, so check larger leaves (for example 100 and 200) or add `min_samples_leaf` to a small grid search.
2. Agree the alert policy with stakeholders: the balanced MCC threshold or a recall-heavy threshold.

### Reproduce

```bash
.venv/Scripts/python.exe src/train_randomforest.py      # train, evaluate and save (threshold tuned)
.venv/Scripts/python.exe src/randomforest_report.py     # regenerate figures and randomforest_metrics.json
.venv/Scripts/python.exe run.py                         # or: retrain all models and rebuild every report
```
