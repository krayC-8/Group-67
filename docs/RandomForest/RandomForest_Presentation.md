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

1. **Test PR-AUC is 0.605**, against 0.199 for a random classifier. This is slightly below XGBoost and logistic regression (both 0.618).
2. **Precision is 100%**: **no false alarms** among 20,000 test readings, now that the decision threshold is tuned like the other two models.
3. **Threshold tuning is essential for this model.** At the default 0.5 it would raise **1,886 false alarms**; the tuned threshold of 0.949 removes all of them.
4. **Recall is 40.5%**, which is the ceiling: 40.5% of maintenance cases show an extreme sensor reading, and the model catches every one of them.
5. **Temperature and the high-temperature flag** (PR-AUC drop 0.113 and 0.098) drive the predictions, followed by vibration magnitude (0.051).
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
| Single readings can be noisy | `min_samples_leaf=5` stops trees memorising single rows |
| 4:1 class imbalance | `class_weight="balanced"` |
| `machine_id` has no signal | **Dropped**, as in the other two models; Section 3 checks whether it matters |
| Accuracy is misleading | Choose the decision threshold by **cross-validated MCC** on the training set, as for the other two models |

The forest uses **fixed settings** (no grid search). Section 3 checks them with 5-fold cross-validation on the training set, **for this report only**. The saved model is exactly the one `train_randomforest.py` produces.

**→ Next:** check whether the fixed settings are reasonable.

---

## 3. Settings Check

**Purpose:** Check `min_samples_leaf` and the use of `machine_id` against cross-validated PR-AUC.

![Settings check](randomforest_figures/01_settings_check_cv_pr_auc.png)

| min_samples_leaf | machine_id | CV PR-AUC |
|---|---|---|
| **50** | included | **0.610 ± 0.006** (best) |
| 50 | excluded | 0.607 |
| 20 | included | 0.606 |
| 20 | excluded | 0.604 |
| 5 | included | 0.603 |
| **5** | **excluded** | **0.600** ✅ (setting used) |
| 1 | included | 0.597 |
| 1 | excluded | 0.593 |

**Findings**
- **Larger leaves are better.** Averaging over more rows per leaf smooths out noise, which suits a signal made of simple thresholds. Leaf size 50 would add about 0.006 PR-AUC over the current 5.
- **machine_id makes no real difference**: about 0.003 at every leaf size, within the fold-to-fold spread (± 0.006–0.009). This agrees with the EDA, which excludes it.
- The setting used is reasonable but not the best. The whole range (0.593–0.610) is narrow, so the model is **not very sensitive** to these settings.

**→ Next:** choose the probability cut-off that turns predictions into alerts.

---

## 4. Decision Threshold Tuning

**Purpose:** Pick the probability above which a reading is flagged for maintenance.

![Threshold trade-off](randomforest_figures/05_threshold_tradeoff.png)

| Threshold | Precision | Recall | F1 | MCC | Alerts | False alarms |
|---|---|---|---|---|---|---|
| Default 0.5 | 0.508 | 0.490 | 0.499 | 0.377 | 3,836 | 1,886 |
| **Tuned 0.949** (CV MCC = 0.595) | **1.000** | **0.405** | **0.577** | **0.594** | **1,613** | **0** |

**Findings**
- At 0.5, **half of all alerts would be false** (1,886 of 3,836). The tuned threshold removes all of them. It misses 337 more cases, but those were caught by chance, not signal: at 0.5 the model also flags thousands of normal readings.
- Unlike the other two models, **precision rises gradually** with the threshold (0.88 at 0.7, 0.98 at 0.8, 1.00 at 0.95), while recall falls slowly to 40.5%. The forest spreads the normal readings over a wide range of probabilities (see Section 5), so it needs a high cut-off.
- The threshold is a **business decision**: MCC gives balanced alerts. `--threshold-metric f2` or `recall` gives recall-heavy alerts at the cost of many false alarms.

**→ Next:** evaluate the final model on the untouched test set.

---

## 5. Test Set Performance

**Purpose:** Measure the final model once, on 20,000 unseen readings from the latest two weeks.

![Confusion matrix](randomforest_figures/02_confusion_matrix.png)

| | Predicted: No | Predicted: Yes |
|---|---|---|
| **Actual: No** | 16,019 | **0** (false alarms) |
| **Actual: Yes** | **2,368** (missed) | 1,613 |

| Metric | Score | Meaning |
|---|---|---|
| **PR-AUC** | **0.605** | 3.0× the random baseline (0.199) |
| ROC-AUC | 0.708 | |
| **Precision** | **1.000** | Every alert is real |
| **Recall** | **0.405** | 40.5% of maintenance cases are caught |
| F1 | 0.577 | |
| F2 | 0.460 | Recall-weighted |
| MCC | 0.594 | |
| Balanced accuracy | 0.703 | |
| Accuracy | 0.882 | Misleading, because always predicting "no" gives 0.801 |

![Precision-recall curve](randomforest_figures/03_precision_recall_curve.png)
![ROC curve](randomforest_figures/04_roc_curve.png)
![Probability distribution](randomforest_figures/06_probability_distribution.png)

**Findings**
- The PR curve holds **near-perfect precision up to about 40% recall**, then drops sharply.
- The predicted probabilities have a **small gap between 0.92 and 0.96**: 1,616 readings above it (1,613 real maintenance cases) and everything else spread **from 0 to 0.92**. One in a hundred normal readings scores above 0.73. The other two models keep all normal readings below about 0.6, which is why their thresholds are lower and less critical.
- PR-AUC and ROC-AUC are slightly lower than for the other two models: within the mixed group, the forest ranks the rows a little less well.

**→ Next:** check which features the model relies on.

---

## 6. Feature Importance

**Purpose:** Show what drives the predictions, as the problem statement requires.

![Feature importance](randomforest_figures/07_feature_importance.png)

| Feature | Impurity importance (share) | Permutation importance (PR-AUC drop) |
|---|---|---|
| **temperature** | **38.4%** | **0.113** |
| **high_temperature_flag** | 15.5% | **0.098** |
| **vibration_magnitude** | **40.1%** | **0.051** |
| temperature_missing | 0.6% | 0.009 |
| high_vibration_flag | 5.3% | 0.007 |
| machine_id | not used | 0.000 |

![Learned feature effects](randomforest_figures/09_learned_feature_effects.png)

The partial-dependence plot shows the average prediction as one column is changed while the others keep their real values.

**Findings**
- **The forest splits the credit between each flag and its raw reading.** Both carry the same threshold, so the trees split on either one. That is why the flags matter less here than in the other two models, and why each flag alone only lifts the average prediction to about 0.63–0.68.
- **The two importance methods disagree.** Impurity importance ranks vibration magnitude first (40%), but shuffling it costs only 0.051 PR-AUC. Impurity importance is measured on the training data and rewards every split, including splits below the thresholds that only fit noise. Permutation importance, measured on the test set, is the reliable view.
- Partial dependence shows **sharp steps at 90°C and 80 mm/s** (to about 0.70 and 0.80). Below the thresholds the curves wiggle between about 0.25 and 0.50. This is the noise-fitting described above, and the reason the forest's probabilities are spread widely (Section 5).

**→ Next:** find out which maintenance cases are missed, and why.

---

## 7. Error Analysis

**Purpose:** Explain the 2,368 missed maintenance cases.

![Recall by case type](randomforest_figures/08_recall_by_case_type.png)

| Type of maintenance case (test set) | Cases | Caught | Recall |
|---|---|---|---|
| **Extreme reading** (> 90°C or > 80 mm/s) | 1,612 | 1,612 | **100%** |
| Anomaly hidden by missing temperature | 199 | 1 | 0.5% |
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
| Sensor features only (this model) | 0.605 | 1.000 | 0.405 |
| Sensor features + leaky columns *(for this demonstration only)* | **1.000** | **1.000** | **1.000** |

**Findings**
- The leaky columns give a **perfect score**, because they are part of how the label is defined (EDA Section 12), not signals that come *before* a failure.
- That model would be useless in practice: `machine_status = 2` *is* the failure. `data_pipeline.load_train_test` calls `check_no_leakage` for every model, so this cannot happen by accident.

**→ Next:** summarise the results and next steps.

---

## 9. Conclusions and Recommendations

| Area | Conclusion |
|---|---|
| Performance | PR-AUC 0.605; precision 100%; recall 40.5%, at the sensor ceiling of 40.5% |
| Behaviour | Learns the 90°C and 80 mm/s thresholds; catches 100% of extreme-reading cases |
| Drivers | Temperature and the high-temperature flag, then vibration magnitude |
| Weak point | Widely spread probabilities: it needs a high, tuned threshold (0.949) to avoid false alarms |
| Leakage | Blocked by `check_no_leakage` for every model; a leaky model would score a meaningless 1.000 |

**How to use it:** with the tuned threshold, the model is a **high-precision alert system**, like the other two. It cannot detect the roughly 60% of maintenance cases that leave no trace in temperature or vibration.

**Compared with the other models:** at their tuned thresholds all three raise the same alerts, but the forest ranks readings slightly less well (PR-AUC 0.605 vs 0.618) and depends most on getting the threshold right. See the [model comparison](../Model_Comparison/model_comparison.md).

**Limitations**
- The recall ceiling comes from the data, not the model. Higher recall needs **new information**, such as maintenance logs, operator reports or higher-frequency sensor data.
- The saved model file is large (about **80 MB** compressed, close to GitHub's 100 MB file limit), because it stores 200 full trees.
- The forest's probabilities are not calibrated, which the EDA lists as a known limitation of random forests. The tuned threshold works around this for alerting.

**Next steps (changes to `train_randomforest.py`)**
1. Raise `min_samples_leaf` to 20–50, or add it to a small grid search. Larger leaves score better (Section 3), smooth the probabilities and shrink the model file.
2. Agree the alert policy with stakeholders: the balanced MCC threshold or a recall-heavy threshold.

### Reproduce

```bash
.venv/Scripts/python.exe src/train_randomforest.py      # train, evaluate and save (threshold tuned)
.venv/Scripts/python.exe src/randomforest_report.py     # regenerate figures and randomforest_metrics.json
```
