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

**Flow:** 1 Setup → 2 Model design → 3 Settings check → 4 Decision threshold → 5 Test performance → 6 Feature importance → 7 Error analysis → 8 Leakage check → 9 Conclusions

---

## Key Takeaways

1. **Test PR-AUC is 0.601**, against 0.197 for a random classifier. This is slightly below XGBoost (0.616) and logistic regression (0.615).
2. **Precision is 92.1%** with **140 false alarms**, because this model uses the default 0.5 threshold. The other two models tune their threshold and raise fewer than 10.
3. **Recall is 41.2%**, at the ceiling of **40.7%** plus a few lucky catches: the model catches **every one** of the 1,604 maintenance cases with an extreme sensor reading.
4. **Threshold tuning would fix the false alarms.** The CV-tuned MCC threshold (0.762) gives **0 false alarms** on the test set and misses only 19 more cases.
5. **Temperature** (PR-AUC drop 0.362) and **vibration** (0.104) drive the predictions. Humidity, pressure, energy and `machine_id` add nothing, even though the forest's built-in importance gives them 6–10% each.
6. **Leakage would give a perfect but meaningless 1.000**, as for the other models.

---

## 1. Setup

**Purpose:** Train on the clean features selected in the EDA, using the shared team pipeline.

| Item | Setting |
|---|---|
| Data | `data_pipeline.load_train_test(impute=False)` |
| Split | Random stratified 80/20 (`RANDOM_STATE` = 67): **80,000 train / 20,000 test** |
| Test positives | 3,939 (19.7%) |
| Features | temperature, vibration (already converted to absolute value by `run_clean`), humidity, pressure, energy_consumption, **machine_id** (one-hot encoded) |
| Excluded | The 5 leaky columns |
| Missing temperature | **Mean-imputed inside the pipeline** (after the split) |
| Class imbalance | `class_weight="balanced"` |

**→ Next:** explain why the model is configured this way.

---

## 2. Model Design

**Purpose:** Show how the training script turns the EDA findings into model choices.

| EDA finding | Design choice |
|---|---|
| Maintenance follows single-feature thresholds (> 90°C, > 80 mm/s) | **Decision trees** split on thresholds directly; no scaling needed |
| Temperature missing at random | **Impute inside the pipeline**, so the mean comes from the training rows only |
| Single readings can be noisy | `min_samples_leaf=5` stops trees memorising single rows |
| 4:1 class imbalance | `class_weight="balanced"` |
| `machine_id` has no signal | **Still included** in this script (unlike the other two models); Section 3 checks whether it matters |

The script uses **fixed settings** (no grid search) and the **default 0.5 threshold**. Sections 3 and 4 check both choices with 5-fold cross-validation on the training set, **for this report only**. The saved model is exactly the one `train_randomforest.py` produces.

**→ Next:** check whether the fixed settings are reasonable.

---

## 3. Settings Check

**Purpose:** Check `min_samples_leaf` and the use of `machine_id` against cross-validated PR-AUC.

![Settings check](randomforest_figures/01_settings_check_cv_pr_auc.png)

| min_samples_leaf | machine_id | CV PR-AUC |
|---|---|---|
| **50** | included | **0.611 ± 0.005** (best) |
| 50 | excluded | 0.610 |
| 20 | included | 0.609 |
| 20 | excluded | 0.608 |
| **5** | **included** | **0.606** ✅ (setting used) |
| 5 | excluded | 0.605 |
| 1 | excluded | 0.601 |
| 1 | included | 0.598 |

**Findings**
- **Larger leaves are better.** Averaging over more rows per leaf smooths out noise, which suits a signal made of simple thresholds. Leaf size 50 would add about 0.005 PR-AUC over the current 5.
- **machine_id makes no real difference**: at most 0.003 either way, within the fold-to-fold spread (± 0.005–0.007). This agrees with the EDA.
- The setting used is reasonable but not the best. The whole range (0.598–0.611) is narrow, so the model is **not very sensitive** to these settings.

**→ Next:** check the decision threshold.

---

## 4. Decision Threshold

**Purpose:** Check the default 0.5 cut-off against the CV-tuned MCC threshold the other two models use.

![Threshold trade-off](randomforest_figures/05_threshold_tradeoff.png)

| Threshold | Precision | Recall | F1 | MCC | Alerts | False alarms |
|---|---|---|---|---|---|---|
| **Default 0.5** (used) | **0.921** | **0.412** | **0.570** | **0.566** | **1,764** | **140** |
| CV-tuned 0.762 (CV MCC = 0.595, *not used*) | 1.000 | 0.407 | 0.579 | 0.596 | 1,605 | 0 |

**Findings**
- At 0.5, the model raises **140 false alarms**. Raising the threshold to the CV-tuned 0.762 would remove **all of them** and miss only **19** more cases.
- Between about 0.55 and 0.95, every metric is flat: the cases the model can detect get probabilities above 0.86, and everything else stays below about 0.7.
- `train_randomforest.py` does not tune the threshold yet. Using `utils.tune_and_fit` as the other two scripts do would close most of the gap to them.

**→ Next:** evaluate the model as trained on the untouched test set.

---

## 5. Test Set Performance

**Purpose:** Measure the model once, on 20,000 unseen readings.

![Confusion matrix](randomforest_figures/02_confusion_matrix.png)

| | Predicted: No | Predicted: Yes |
|---|---|---|
| **Actual: No** | 15,921 | **140** (false alarms) |
| **Actual: Yes** | **2,315** (missed) | 1,624 |

| Metric | Score | Meaning |
|---|---|---|
| **PR-AUC** | **0.601** | 3.1× the random baseline (0.197) |
| ROC-AUC | 0.708 | |
| **Precision** | **0.921** | 92.1% of alerts are real |
| **Recall** | **0.412** | 41.2% of maintenance cases are caught |
| F1 | 0.570 | |
| F2 | 0.463 | Recall-weighted; the highest of the three models |
| MCC | 0.566 | |
| Balanced accuracy | 0.702 | |
| Accuracy | 0.877 | Misleading, because always predicting "no" gives 0.803 |

![Precision-recall curve](randomforest_figures/03_precision_recall_curve.png)
![ROC curve](randomforest_figures/04_roc_curve.png)
![Probability distribution](randomforest_figures/06_probability_distribution.png)

**Findings**
- The PR curve holds **near-perfect precision up to about 40% recall**, then drops sharply.
- The predicted probabilities split into two groups with a **gap between about 0.7 and 0.86**: a **high-confidence group above 0.86**, all real maintenance cases, and a large **mixed group between 0.1 and 0.7**, where both classes overlap. The 0.5 threshold cuts into the top of the mixed group, which is where the 140 false alarms come from.
- PR-AUC and ROC-AUC are slightly lower than for the other two models: within the mixed group, the forest ranks the rows a little less well.

**→ Next:** check which features the model relies on.

---

## 6. Feature Importance

**Purpose:** Show what drives the predictions, as the problem statement requires.

![Feature importance](randomforest_figures/07_feature_importance.png)

| Feature | Impurity importance (share) | Permutation importance (PR-AUC drop) |
|---|---|---|
| **temperature** | **43.8%** | **0.362** |
| **vibration** | **22.7%** | **0.104** |
| humidity | 9.5% | -0.002 |
| pressure | 8.8% | -0.003 |
| energy_consumption | 8.8% | -0.002 |
| machine_id (50 columns summed) | 6.4% | -0.004 |

![Learned feature effects](randomforest_figures/09_learned_feature_effects.png)

**Findings**
- **Temperature and vibration are the only useful features.** Shuffling temperature alone drops PR-AUC by 0.362.
- **The two importance methods disagree on the noise features.** Impurity importance gives humidity, pressure, energy and machine_id 33% between them, but shuffling them does not lower test PR-AUC at all. Impurity importance is measured on the training data and rewards any split the trees make, including splits that only fit noise. Permutation importance, measured on the test set, is the reliable view.
- Partial dependence shows the forest learned **sharp steps at 90°C and 80 mm/s**, from about 0.33 to 0.98. The other features stay flat at about 0.37.

**→ Next:** find out which maintenance cases are missed, and why.

---

## 7. Error Analysis

**Purpose:** Explain the 2,315 missed maintenance cases.

![Recall by case type](randomforest_figures/08_recall_by_case_type.png)

| Type of maintenance case (test set) | Cases | Caught | Recall |
|---|---|---|---|
| **Extreme reading** (> 90°C or > 80 mm/s) | 1,604 | 1,604 | **100%** |
| Anomaly hidden by missing temperature | 192 | 4 | 2.1% |
| No sensor signal (normal readings) | 2,143 | 16 | 0.7% |

**Findings**
- The model **detects every case visible in the sensors**.
- The 20 extra cases it catches beyond that come from the low 0.5 threshold. They cost 140 false alarms, so they are mostly luck, not signal.
- **The misses are not model errors.** 2,143 cases have completely normal readings, and their maintenance label comes only from the leaky columns (status, failure type, remaining life).
- **Maximum achievable recall** from these sensors ≈ 1,604 / 3,939 = **40.7%**. The model reaches **41.2%**.

**→ Next:** confirm that leaving out the leaky columns was necessary.

---

## 8. Leakage Check

**Purpose:** Show what would happen if the leaky columns were used.

| Model inputs | PR-AUC | Precision | Recall |
|---|---|---|---|
| Sensors + machine_id (this model) | 0.601 | 0.921 | 0.412 |
| Sensors + leaky columns *(for this demonstration only)* | **1.000** | **1.000** | **1.000** |

**Findings**
- The leaky columns give a **perfect score**, because they are part of how the label is defined (EDA Section 12), not signals that come *before* a failure.
- That model would be useless in practice: `machine_status = 2` *is* the failure. The training script only uses the columns in `config.LIST_NUMERIC_FEATURES` and `config.LIST_CATEGORICAL_FEATURES`, so this cannot happen by accident.

**→ Next:** summarise the results and next steps.

---

## 9. Conclusions and Recommendations

| Area | Conclusion |
|---|---|
| Performance | PR-AUC 0.601; precision 92.1%; recall 41.2%, at the sensor ceiling of about 40.7% |
| Behaviour | Learns the 90°C and 80 mm/s thresholds exactly; catches 100% of extreme-reading cases |
| Drivers | Temperature, then vibration; the other sensors and machine_id are irrelevant |
| Weak point | The untuned 0.5 threshold causes 140 false alarms |
| Leakage | Leaky columns are never configured as features; a leaky model would score a meaningless 1.000 |

**How to use it:** with the default threshold, the model is a **good but noisier alert system** than the other two: about 1 in 13 alerts is a false alarm. It cannot detect the roughly 60% of maintenance cases that leave no trace in temperature or vibration.

**Compared with the other models:** slightly lower PR-AUC (0.601 vs 0.615–0.616) and more false alarms, but the highest recall and F2. With a tuned threshold its test precision and MCC would be on par with the others. See the [model comparison](../Model_Comparison/model_comparison.md).

**Limitations**
- The shared pipeline uses a **random** stratified split, while the EDA recommended a **chronological** split. The EDA found no drift over time, so the impact is expected to be small, but a chronological check is advisable.
- The recall ceiling comes from the data, not the model. Higher recall needs **new information**, such as maintenance logs, operator reports or higher-frequency sensor data.
- The saved model file is large (about 29 MB compressed), because it stores 200 full trees.

**Next steps (changes to `train_randomforest.py`)**
1. Tune the decision threshold with `utils.tune_and_fit(threshold_metric="mcc")`, as the other two scripts do.
2. Raise `min_samples_leaf` to 20–50, or add it to a small grid search.
3. Drop `machine_id`, as the other two models do: it adds 50 columns and no signal.
4. Call `data_pipeline.check_no_leakage` before fitting, as in the XGBoost script.

### Reproduce

```bash
python src/train_randomforest.py                     # train, evaluate and save
python src/randomforest_report.py                    # regenerate figures and randomforest_metrics.json
```
