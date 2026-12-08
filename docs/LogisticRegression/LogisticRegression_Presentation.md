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

1. **Test PR-AUC is 0.618** (bootstrap 95% CI 0.603–0.631), against 0.199 for a random classifier. This is level with XGBoost (0.618) and the random forest (0.615): the differences are within the bootstrap noise.
2. **Precision is 100%**: **no false alarms** among 20,000 test readings.
3. **Recall is 40.5%**, which is the ceiling: 40.5% of maintenance cases show an extreme sensor reading, and the model catches every one of them.
4. **The threshold flags now do the work the splines used to do.** Without splines the model scores CV PR-AUC 0.614, the same as with them. Before the EDA's flags were added, splines were worth 0.12 PR-AUC.
5. **The high-temperature flag** (PR-AUC drop 0.248) and **the high-vibration flag** (0.045) drive the predictions.
6. **Leakage is blocked by design.** With the leaky columns included, the model would score a near-perfect but meaningless 1.000.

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
| Missing temperature | **Median-imputed inside the pipeline** (after the split, so the median comes from training rows only). The `temperature_missing` flag comes from the data pipeline |
| Class imbalance | `class_weight="balanced"` |

**→ Next:** explain why the model is configured this way.

---

## 2. Model Design

**Purpose:** Turn the EDA findings into model choices.

| EDA finding | Design choice |
|---|---|
| Maintenance follows single-feature thresholds (> 90°C, > 80 mm/s), flat below them | The **threshold flags** turn each rule into a 0/1 column a linear model can use directly. **Spline features** (`SplineTransformer`) also give each column a flexible curve |
| Temperature missing at random, but sometimes hiding high readings | **Median-impute inside the pipeline** (no leakage from the test set); the **`temperature_missing` flag** keeps the fact that a value was missing |
| Values outside the training range | Splines use `extrapolation="constant"`, so predictions do not shoot off at the edges |
| `machine_id` has a ~20% maintenance rate on every machine | Left out: 50 one-hot columns of noise would only add variance |
| 4:1 class imbalance | `class_weight="balanced"` |
| Accuracy is misleading | Tune on **PR-AUC**; choose the decision threshold by **MCC** |

All tuning uses **5 time-ordered cross-validation folds on the training set only** (`TimeSeriesSplit`: each fold trains on earlier readings and validates on later ones, like the chronological test split). The test set is used once, for the final evaluation.

**→ Next:** choose the hyperparameters.

---

## 3. Hyperparameter Tuning

**Purpose:** Find the regularisation strength (`C`) and number of spline knots with the best cross-validated PR-AUC.

![Hyperparameter grid](logisticregression_figures/01_hyperparameter_grid_cv_pr_auc.png)

| C | Spline knots | CV PR-AUC |
|---|---|---|
| **0.1** | **10** | **0.614 ± 0.009** ✅ |
| 0.1 | 20 | 0.614 |
| 10 | 20 | 0.614 |
| 1 | 20 | 0.613 |
| 1 | 10 | 0.613 |
| 10 | 10 | 0.613 |
| *No splines (scaled features only)* | *–* | *0.614* |

**Findings**
- All 6 spline settings score between **0.6129 and 0.6138**, far inside the fold-to-fold spread (± 0.009), so the model is **not sensitive** to tuning.
- **Dropping the splines costs nothing** (0.6142 without vs 0.6138 with: if anything slightly better). The threshold flags already give the linear model the steps at 90°C and 80 mm/s, which is what the splines were added for. This matches the EDA (Section 11), where the flags alone lifted a plain logistic regression by about 0.10 PR-AUC.

**→ Next:** choose the probability cut-off that turns predictions into alerts.

---

## 4. Decision Threshold Tuning

**Purpose:** Pick the probability above which a reading is flagged for maintenance.

![Threshold trade-off](logisticregression_figures/05_threshold_tradeoff.png)

| Threshold | Precision | Recall | F1 | MCC | Alerts | False alarms |
|---|---|---|---|---|---|---|
| Default 0.5 | 0.992 | 0.406 | 0.577 | 0.592 | 1,631 | 13 |
| **Tuned 0.547** (CV MCC = 0.596) | **1.000** | **0.405** | **0.576** | **0.594** | **1,612** | **0** |

**Findings**
- The tuned threshold **removes all 13 false alarms** and misses only 6 more cases.
- Between about 0.55 and 0.95, every metric is flat: the cases the model *can* detect get probabilities above 0.98, and everything else stays below 0.52.
- Lowering the threshold to **0.40** raises recall to about 54%, but precision falls to 46%. At 0.30 and below, every reading is flagged.
- The threshold is a **business decision**: MCC gives balanced alerts. `--threshold-metric f2` or `recall` gives recall-heavy alerts at the cost of many false alarms.

**→ Next:** evaluate the final model on the untouched test set.

---

## 5. Test Set Performance

**Purpose:** Measure the final model once, on 20,000 unseen readings from the latest two weeks.

![Confusion matrix](logisticregression_figures/02_confusion_matrix.png)

| | Predicted: No | Predicted: Yes |
|---|---|---|
| **Actual: No** | 16,019 | **0** (false alarms) |
| **Actual: Yes** | **2,369** (missed) | 1,612 |

| Metric | Score | Meaning |
|---|---|---|
| **PR-AUC** | **0.618** | 3.1× the random baseline (0.199); bootstrap 95% CI 0.603–0.631 |
| ROC-AUC | 0.723 | |
| **Precision** | **1.000** | Every alert is real |
| **Recall** | **0.405** | 40.5% of maintenance cases are caught |
| F1 | 0.576 | |
| F2 | 0.460 | Recall-weighted |
| MCC | 0.594 | |
| Balanced accuracy | 0.702 | |
| Accuracy | 0.882 | Misleading, because always predicting "no" gives 0.801 |

![Precision-recall curve](logisticregression_figures/03_precision_recall_curve.png)
![ROC curve](logisticregression_figures/04_roc_curve.png)
![Probability distribution](logisticregression_figures/06_probability_distribution.png)

**Findings**
- The PR curve holds **perfect precision up to about 40% recall**, then drops sharply.
- The predicted probabilities split into two groups with **nothing between 0.52 and 0.98**: 1,612 readings **above 0.98**, all real maintenance cases, and a large **mixed group between 0.33 and 0.52**, where both classes overlap and cannot be separated. The tuned threshold sits in the gap.
- **The fixed rule alone does as well at the threshold.** Flagging every reading above 90°C or 80 mm/s gives the same 1,612 alerts, precision and recall. The model adds only a ranking of the remaining readings (PR-AUC 0.618 vs 0.523 for the rule; see the [model comparison](../Model_Comparison/model_comparison.md)).

**→ Next:** check which features the model relies on.

---

## 6. Feature Importance

**Purpose:** Show what drives the predictions, as the problem statement requires.

With 12 spline coefficients per feature (10 knots, cubic), single coefficients cannot be read on their own. Instead, importance is measured by **permutation** (how much test PR-AUC drops when a column is shuffled), and the shape of each effect by **partial dependence** (the average prediction as one column is changed while the others keep their real values).

![Feature importance](logisticregression_figures/07_feature_importance.png)

| Feature | Permutation importance (PR-AUC drop) |
|---|---|
| **high_temperature_flag** | **0.248** |
| **high_vibration_flag** | **0.045** |
| temperature_missing | 0.026 |
| temperature | 0.005 |
| vibration_magnitude | 0.001 |
| machine_id | 0.000 (not used) |

![Learned feature effects](logisticregression_figures/09_learned_feature_effects.png)

**Findings**
- **The threshold flags carry the signal.** Either flag lifts the average prediction from about **0.39–0.41 to 0.99**. Shuffling the high-temperature flag alone drops PR-AUC by 0.248.
- **`temperature_missing` matters more here than in the tree models** (0.026, third place): it raises the average prediction from 0.41 to 0.51. A linear model cannot tell an imputed 75°C from a real one without it.
- The raw readings add little (0.005 and 0.001). Their curves show a smooth bump around 100°C and 90 mm/s. This is the spline partly repeating the flag's step. Partial dependence sets a high temperature while leaving each row's flag as recorded, which never happens in real data, so the bump is not a separate effect and does not change any alert.

**→ Next:** find out which maintenance cases are missed, and why.

---

## 7. Error Analysis

**Purpose:** Explain the 2,369 missed maintenance cases.

![Recall by case type](logisticregression_figures/08_recall_by_case_type.png)

| Type of maintenance case (test set) | Cases | Caught | Recall |
|---|---|---|---|
| **Extreme reading** (> 90°C or > 80 mm/s) | 1,612 | 1,612 | **100%** |
| Anomaly hidden by missing temperature | 199 | 0 | 0.0% |
| No sensor signal (normal readings) | 2,170 | 0 | 0.0% |

**Findings**
- The model **detects every case visible in the sensors**.
- **The misses are not model errors.** 2,170 cases have completely normal readings, and their maintenance label comes only from the leaky columns (status, failure type, remaining life).
- In the 199 hidden cases, the reading that would reveal the problem is missing. The `temperature_missing` flag raises their probability, but not past the threshold, because only about 9% of missing-temperature rows are anomalies.
- **Maximum achievable recall** from these sensors ≈ 1,612 / 3,981 = **40.5%**. The model reaches **40.5%**.

**→ Next:** confirm that leaving out the leaky columns was necessary.

---

## 8. Leakage Check

**Purpose:** Show what would happen if the leaky columns were used.

| Model inputs | PR-AUC | Precision | Recall |
|---|---|---|---|
| Sensor features only (this model) | 0.618 | 1.000 | 0.405 |
| Sensor features + leaky columns *(for this demonstration only)* | **1.000** | 0.954 | **1.000** |

**Findings**
- The leaky columns give a **near-perfect score**, because they are part of how the label is defined (EDA Section 12), not signals that come *before* a failure.
- That model would be useless in practice: `machine_status = 2` *is* the failure. `data_pipeline.load_train_test` calls `check_no_leakage` for every model, so this cannot happen by accident.

**→ Next:** summarise the results and next steps.

---

## 9. Conclusions and Recommendations

| Area | Conclusion |
|---|---|
| Performance | PR-AUC 0.618 (95% CI 0.603–0.631); precision 100%; recall 40.5%, at the sensor ceiling of 40.5% |
| Behaviour | Reproduces the 90°C and 80 mm/s rules through the threshold flags; no false alarms |
| Drivers | The high-temperature flag, then the high-vibration flag and `temperature_missing` |
| Robustness | Insensitive to `C`, knot count and even to removing the splines |
| Leakage | Blocked by `check_no_leakage` for every model; a leaky model would score a meaningless 1.000 |

**How to use it:** treat the model as a **high-precision alert system**. When it fires, maintenance is needed. It cannot detect the roughly 60% of maintenance cases that leave no trace in temperature or vibration.

**Compared with the other models:** level with XGBoost on PR-AUC (0.618) and the random forest (0.615); the paired bootstrap puts XGBoost's lead at +0.0007 [−0.003, +0.005], so the difference is noise. All three raise the same alerts at their tuned thresholds, the same as the fixed rule. It is the simplest of the three to explain. See the [model comparison](../Model_Comparison/model_comparison.md).

**Limitations**
- The recall ceiling comes from the data, not the model. Higher recall needs **new information**, such as maintenance logs, operator reports or higher-frequency sensor data.
- The splines make the coefficients unreadable, although they no longer improve the score.
- The 90°C and 80 mm/s thresholds in the flags were found on the full dataset in the EDA. They should be confirmed with domain experts.

**Next steps**
1. Agree the alert policy with stakeholders: the balanced MCC threshold or a recall-heavy threshold.
2. Consider making `--no-splines` the default. The EDA recommends a plain standardised logistic regression as the transparent baseline, and with the threshold flags it scores the same (CV PR-AUC 0.614), while each feature gets one readable coefficient.

### Reproduce

```bash
.venv/Scripts/python.exe src/train_logisticregression.py     # train, evaluate and save (tuned)
.venv/Scripts/python.exe src/logisticregression_report.py    # regenerate figures and logisticregression_metrics.json
./run.sh                                                     # or: retrain all models and rebuild every report
```
