# EGT309 Group 67 – Exploratory Data Analysis

**Predicting machine maintenance from sensor readings**

| | |
|---|---|
| Dataset | `data/proj_machine_readings.csv` |
| Records | 100,000 readings from 50 machines, 13 columns |
| Target | `maintenance_required` (0 = No, 1 = Yes) |
| Objective | Predict whether a machine needs maintenance, to prevent failures and reduce unplanned downtime |
| Full analysis | [`src/Group-67_EDA.ipynb`](../../src/Group-67_EDA.ipynb) |

**EDA flow:** 1 Overview → 2 Data quality → 3 Target → 4 Single features → 5 Categorical features → 6 Feature vs target → 7 Correlation → 8 Time → 9 Outliers → 10 Missing values → 11 Feature engineering → 12 Feature selection → 13 Recommendations

---

## Key Takeaways

1. **The target leaks.** `machine_status`, `failure_type`, `anomaly_flag` and `predicted_remaining_life` together reproduce `maintenance_required` with **100% agreement**, so they are excluded.
2. **Only temperature and vibration carry signal**, and both work through thresholds: above **90°C** or beyond **±80 mm/s**, every reading requires maintenance.
3. **Data quality:** 14% of temperature readings are missing at random, and 6.7% of vibration readings have a flipped (negative) sign.
4. **No time effects.** There are no trends, seasonality or dependence on previous readings.
5. **Final features:** `temperature`, `vibration_magnitude`, `high_temperature_flag`, `high_vibration_flag` and `temperature_missing`.
6. **Expected performance:** a PR-AUC of about **0.61**, against **0.20** for random guessing. Only about 41% of maintenance cases show an extreme sensor reading, which limits recall.

---

## 1. Dataset Overview

**Purpose:** Understand the structure, data types and value ranges.

| Column type | Columns |
|---|---|
| Continuous | temperature, vibration, humidity, pressure, energy_consumption, predicted_remaining_life, downtime_risk |
| Categorical / encoded | machine_id, machine_status, anomaly_flag, failure_type, maintenance_required |
| Time | timestamp |

| Feature | Min | Mean | Max |
|---|---|---|---|
| temperature (°C) | 35.55 | 75.03 | 121.94 |
| vibration (mm/s) | **-106.98** | 43.32 | 113.80 |
| humidity (%) | 30.00 | 55.00 | 80.00 |
| pressure (bar) | 1.00 | 3.00 | 5.00 |
| energy_consumption (kWh) | 0.50 | 2.75 | 5.00 |
| predicted_remaining_life (h) | 1 | 234.27 | 499 |

**Findings**
- `timestamp` was converted from text to datetime, and `machine_id` was converted to a category because it is an identifier, not a measurement.
- **Temperature** has only 86,000 non-null values, so 14% are missing.
- **Vibration** has negative values, which are unusual for a magnitude.
- The target mean is **0.197**, which suggests class imbalance.

**→ Next:** check these data-quality issues in detail.

---

## 2. Data Quality Assessment

**Purpose:** Find missing, duplicate and invalid values before analysis.

![Missing values by column](eda_figures/02_missing_values_by_column.png)

| Check | Result |
|---|---|
| Missing values | Only `temperature`: **14,000 (14%)** |
| Duplicate rows | 0 |
| Duplicate timestamps | 0 |
| Records per machine | 1,906 – 2,092, so roughly balanced |
| Negative vibration | Present (minimum -106.98) |

| Category | Distribution |
|---|---|
| machine_status | Running 80,091 · Failure 10,057 · Idle 9,852 |
| anomaly_flag | No 91,084 · Yes 8,916 |
| failure_type | Normal 91,899 · Vibration 3,129 · Overheating 1,989 · Pressure Drop 1,969 · Electrical 1,014 |

**Findings:** The data is clean apart from **missing temperatures** and **negative vibration**, both investigated later (Sections 9 and 10).

**→ Next:** examine the target distribution.

---

## 3. Target Variable Analysis

**Purpose:** Check the class balance of `maintenance_required`.

| Class | Count | % |
|---|---|---|
| 0 – No maintenance | 80,303 | 80.3% |
| 1 – Maintenance | 19,697 | 19.7% |

![Target count](eda_figures/03_target_count.png)
![Target percentage](eda_figures/03_target_percentage.png)

**Findings**
- The classes are imbalanced at about **4:1**. A model that always predicts "no maintenance" would score 80.3% accuracy while catching no maintenance cases.
- Models should therefore be judged on **recall, precision, F1 and PR-AUC**, not accuracy.

**→ Next:** look at each numerical feature on its own.

---

## 4. Univariate Feature Analysis

**Purpose:** Understand the distribution, spread and outliers of each numerical feature.

![Histograms](eda_figures/04_histograms.png)
![Boxplots](eda_figures/04_boxplots.png)

| Feature | IQR bounds | Outliers | Skewness | Shape |
|---|---|---|---|---|
| temperature | 48.03 – 102.03 | 649 (0.75%) | -0.01 | Bell-shaped |
| vibration | 4.17 – 92.30 | **6,999 (7.00%)** | **-2.19** | Main peak plus a separate negative group |
| humidity | 5.05 – 104.97 | 0 | 0.00 | Uniform |
| pressure | -1.00 – 7.00 | 0 | 0.00 | Uniform |
| energy_consumption | -1.73 – 7.23 | 0 | 0.01 | Uniform |
| predicted_remaining_life | -305 – 767 | 0 | 0.09 | Uniform, with a spike at 0–50 h (16,518 records) |

**Findings**
- **Vibration** is the only skewed feature, because of its negative readings.
- **Temperature** has a small number of outliers at both ends.
- The outliers are **not removed yet**, because they may be genuine readings (see Section 9).

**→ Next:** examine the categorical features and their link to the target.

---

## 5. Categorical Feature Analysis

**Purpose:** Check how the machine condition labels relate to maintenance.

![Categorical distributions](eda_figures/05_categorical_distributions.png)

| Feature | Value | Maintenance rate |
|---|---|---|
| machine_status | Idle / Running | 10.92% / 10.69% |
| | **Failure (2)** | **100%** |
| failure_type | Normal | 12.62% |
| | **All non-normal types** | **100%** |
| anomaly_flag | 0 | 11.84% |
| | **1** | **100%** |

![Maintenance by remaining life](eda_figures/05_maintenance_by_remaining_life.png)

| Predicted remaining life | Maintenance rate |
|---|---|
| **0 – 50 h** | **68.68%** |
| 50 – 500 h (each range) | 9.67% – 10.42% |

**Findings**
- Failure status, non-normal failure types and anomalies **always** lead to maintenance.
- A very low remaining life sharply raises the maintenance rate.
- These perfect relationships suggest **possible data leakage**, which is confirmed in Section 12.

**→ Next:** compare the sensor readings between the two target classes.

---

## 6. Bivariate Analysis

**Purpose:** Find which sensor readings separate maintenance from non-maintenance records.

| Feature | Mean (No) | Mean (Yes) | Difference (std) |
|---|---|---|---|
| temperature | 73.63 | 80.75 | **0.71** |
| vibration | 42.58 | 46.34 | 0.13 |
| humidity | 55.02 | 54.88 | -0.01 |
| pressure | 3.00 | 3.00 | -0.01 |
| energy_consumption | 2.75 | 2.75 | 0.00 |
| predicted_remaining_life | 259.76 | 130.34 | -0.86 *(leakage)* |

![Boxplots by target](eda_figures/06_boxplots_by_target.png)

![Maintenance rate by sensor range](eda_figures/06_maintenance_rate_by_sensor_range.png)

| Sensor range | Maintenance rate |
|---|---|
| Temperature ≤ 90°C | 13.8% – 14.0% |
| **Temperature > 90°C** | **100%** (5,832 readings) |
| Vibration between -80 and 80 mm/s | 17.4% – 18.0% |
| **Vibration beyond ±80 mm/s** | **100%** (2,284 readings) |
| Humidity / pressure / energy, any range | 19.2% – 20.3%, which is flat |

![Sensor scatter plots](eda_figures/06_sensor_scatter_plots.png)

**Findings**
- **Temperature and vibration** act through **thresholds**, not gradual trends.
- Large **negative** vibration readings behave exactly like large positive ones, so the **sign does not matter**.
- **Humidity, pressure and energy** show no relationship with maintenance.
- Below the thresholds, 14–18% of records still require maintenance with no visible sensor difference, which makes them hard to predict.

**→ Next:** quantify these relationships and check for redundancy.

---

## 7. Correlation Analysis

**Purpose:** Measure linear relationships and check for redundant features.

![Correlation heatmap](eda_figures/07_correlation_heatmap.png)

| Correlation with target | r |
|---|---|
| anomaly_flag / downtime_risk | 0.632 |
| machine_status | 0.504 |
| predicted_remaining_life | -0.343 |
| temperature | 0.283 |
| vibration | 0.051 |
| humidity, pressure, energy | ≈ 0 |

**Findings**
- **`downtime_risk` duplicates `anomaly_flag`** (r = 1.000, with 100% agreement after rounding), so it is redundant.
- The sensors are **uncorrelated with each other** (VIF = 1.0 for all), so there is **no multicollinearity**.
- Linear correlation **understates** temperature and vibration because of their threshold behaviour.
- Correlation does not imply causation.

**→ Next:** check whether readings change over time.

---

## 8. Time-Series Analysis

**Purpose:** Look for trends and patterns over time, and choose a train-test split strategy.

| Property | Result |
|---|---|
| Time span | 1 Jan – 11 Mar 2025 (69 days) |
| Frequency | Exactly 1 reading per minute, each from a single machine |
| Interval per machine | Irregular, median 35 min (1 – 514 min) |

![Daily records and maintenance rate](eda_figures/08_daily_records_and_maintenance_rate.png)
![Daily sensor means](eda_figures/08_daily_sensor_means.png)
![Hourly and weekly maintenance rate](eda_figures/08_hourly_weekly_maintenance_rate.png)
![Machine comparison](eda_figures/08_machine_comparison.png)

| Check | Result |
|---|---|
| Daily maintenance rate | 16.8% – 22.2%, no trend |
| Daily mean temperature | 74.3 – 75.6°C, stable |
| Hourly / weekday rate | 18.7% – 21.0% / 19.3% – 20.0% |
| Rate per machine | 17.3% – 21.5% |
| Lag-1 correlation (same machine) | < 0.006 for every sensor |
| P(maintenance \| previous maintenance) | 20.2% vs 19.6% |
| Earliest 80% vs latest 20% maintenance rate | 19.6% vs 19.9% |

**Findings**
- There are **no trends, seasonality, or daily or weekly patterns**, and all machines behave similarly.
- **Readings do not depend on the previous reading**, so history-based features are unlikely to help.
- Use a **chronological split** (earliest 80% for training): it matches real-world use and prevents future information leaking into training.

**→ Next:** decide how to treat the unusual values from Section 4.

---

## 9. Outlier Analysis

**Purpose:** Decide whether the outliers are genuine, erroneous or informative.

| | Temperature | Vibration |
|---|---|---|
| Low / high outliers | 351 / 298 | 6,772 / 227 |
| Maintenance rate (outliers vs others) | 54.1% vs 19.5% | 22.2% vs 19.5% |
| Machines affected | All 50 | All 50 |

![Negative vs positive vibration magnitude](eda_figures/09_negative_vibration_magnitude.png)

| Negative vibration evidence | Result |
|---|---|
| Count | 6,703 (6.70%) |
| Mean magnitude (negative vs positive) | 49.91 vs 50.02 mm/s, the same |
| Maintenance rate (negative vs positive) | 19.59% vs 19.70%, the same |
| P(negative \| previous negative) | 6.42% vs 6.72%, random and isolated |
| Outliers after taking the absolute value | 6,999 → **714 (0.71%)** |

| Anomaly check | Result |
|---|---|
| Max temperature without an anomaly flag | exactly **90.00°C** |
| Max \|vibration\| without an anomaly flag | exactly **80.00 mm/s** |
| Readings above either threshold | 7,989, all anomalies and all requiring maintenance |

**Findings and decisions**

| Issue | Decision | Reason |
|---|---|---|
| Temperature outliers | **Retain** | Plausible values; high readings signal maintenance |
| Negative vibration | **Convert to absolute value** | The sign is a recording error; the magnitude is genuine |
| Large vibration | **Retain** | Strongly linked to maintenance |

- `anomaly_flag` appears to be a **threshold rule**: temperature > 90°C or |vibration| > 80 mm/s.
- Nothing is removed, because removing outliers would delete the most informative records.

**→ Next:** handle the missing temperature readings.

---

## 10. Missing Value Analysis and Treatment

**Purpose:** Find out why 14% of temperature readings are missing, and choose a treatment.

![Missing by machine](eda_figures/10_missing_by_machine.png)
![Missing over time](eda_figures/10_missing_over_time.png)

| Missingness vs | Result | Chi-square p-value |
|---|---|---|
| Machine | 12.6% – 15.7% | 0.899 |
| Day / hour | 13.9% – 14.0% / 13.3% – 14.7% | – |
| machine_status / failure_type / anomaly | ~14% each | 0.83 / 0.41 / 0.53 |
| Target | 14.06% vs 13.77% | 0.31 |

| Observation | Result |
|---|---|
| Negative vibration when temperature is missing | 9.57% vs 6.24% (same magnitude), possibly a shared logging fault |
| Anomaly rate (missing vs present) | 8.77% vs 8.94% |
| Hidden high temperatures | 922 anomalies with missing temperature, likely above 90°C |

| Imputation (14% of known values hidden for testing) | MAE |
|---|---|
| **Mean / Median / Machine median** | **8.09** |
| Linear interpolation | 10.01 *(uses future data)* |
| Forward fill | 11.41 |

**Findings and decisions**
- The values are **missing completely at random**: there is no link to machine, time, condition or target.
- Use **median imputation**: it is as accurate as the mean and robust to outliers. **Fit it on the training data only.**
- Add a **`temperature_missing` indicator**, because some missing readings hide high temperatures.
- **Don't drop rows**: that would lose 14% of the data, and missing values will also occur in real use.

**→ Next:** create features that capture these findings.

---

## 11. Feature Engineering

**Purpose:** Create useful features using only current and past readings, with no future data and no leakage.

| Feature | Reason |
|---|---|
| `vibration_magnitude` | Fixes the sign error (Section 9) |
| `high_temperature_flag` (> 90°C) | Captures the temperature threshold (Section 6) |
| `high_vibration_flag` (> 80 mm/s) | Captures the vibration threshold (Section 6) |
| `temperature_missing` | Captures hidden high temperatures (Section 10) |
| `hour`, `day_of_week` | Tests for time patterns |
| Rolling mean (5), change, deviation | Tests for recent behaviour, using `shift(1)` per machine |
| `temperature_machine_mean` | Machine's historical average |

| Feature | Correlation with target | Mutual information |
|---|---|---|
| high_temperature_flag | **0.50** | **0.106** |
| high_vibration_flag | **0.31** | 0.038 |
| vibration_magnitude | 0.11 (raw: 0.05) | 0.038 |
| temperature_deviation / change | 0.25 / 0.20 | 0.052 / 0.018 |
| Rolling means, machine mean, hour, day | ≈ 0 | ≈ 0 |

**Test PR-AUC with a chronological split** (random classifier = 0.199):

| Feature set | Logistic Regression | Random Forest |
|---|---|---|
| Raw sensors | 0.499 | 0.611 |
| + vibration magnitude | 0.493 | 0.610 |
| **+ threshold flags** | **0.596** | 0.612 |
| + all engineered | 0.615 | 0.607 |

**Findings**
- The **threshold flags add about 0.10 PR-AUC to Logistic Regression**, because linear models cannot learn thresholds on their own.
- Random Forest learns the thresholds itself, so the flags change little.
- **History-based and time features add nothing**, as expected from Section 8.
- The change and deviation features only repeat the current temperature.

**→ Next:** select the final features and confirm the leakage.

---

## 12. Feature Selection

**Purpose:** Keep features that are available at prediction time, informative and not redundant.

**Leakage confirmed.** The following rule reproduces the target with **100% agreement** and no exceptions:

> Maintenance = `machine_status` = 2 **or** `failure_type` ≠ Normal **or** `anomaly_flag` = 1 **or** `predicted_remaining_life` < 20

| Evidence | Result |
|---|---|
| Remaining life < 20 h | 100% maintenance (5,332 records) |
| Every anomaly | Has a remaining life < 50 h, so remaining life is derived from the anomaly status |
| Sensor means by machine_status / failure_type | Almost identical ("Overheating" mean temperature 74.8°C vs Normal 75.0°C), so these labels are outcomes, not sensor-based conditions |
| machine_id vs target | p = 0.24, not significant |

![Permutation importance](eda_figures/12_permutation_importance.png)

| Top features (permutation importance, PR-AUC drop) | |
|---|---|
| temperature | 0.070 |
| high_temperature_flag | 0.034 |
| vibration_magnitude | 0.024 |
| temperature_missing | 0.009 |
| humidity, pressure, energy, time, rolling features | **≤ 0 (noise)** |

| Feature set check | Logistic Regression | Random Forest |
|---|---|---|
| All 17 candidates | 0.615 | 0.607 |
| **Final 5 features** | **0.614** | **0.611** |
| Final + humidity, pressure, energy | 0.617 | 0.613 |
| Final + machine_id | 0.620 | 0.609 |

**Final decisions**

| Retain ✅ | Exclude ❌ |
|---|---|
| temperature | machine_status, failure_type, anomaly_flag, downtime_risk, predicted_remaining_life (**leakage**) |
| vibration_magnitude | humidity, pressure, energy_consumption (no signal) |
| high_temperature_flag | machine_id, hour, day_of_week (no signal) |
| high_vibration_flag | Rolling, change and deviation features (no added value) |
| temperature_missing | Raw vibration (replaced by its magnitude), timestamp (used only for the split) |

Five features match the performance of all 17. Adding the excluded features changes PR-AUC by less than 0.01.

**→ Next:** combine everything into modelling recommendations.

---

## 13. EDA Summary and Modelling Recommendations

### Preprocessing Pipeline

| Step | Decision |
|---|---|
| 1. Data types | `timestamp` → datetime, `machine_id` → category |
| 2. Leakage | Drop the 5 leakage-prone columns |
| 3. Vibration | Take the absolute value → `vibration_magnitude` |
| 4. Outliers | Keep all, with no capping |
| 5. Split | **Chronological**: earliest 80% for training, latest 20% for testing |
| 6. Missing temperature | Median imputation **fitted on the training set**, plus a `temperature_missing` indicator |
| 7. Feature engineering | Add `high_temperature_flag` and `high_vibration_flag` |
| 8. Scaling | Standardise for Logistic Regression only |
| 9. Class imbalance | `class_weight="balanced"`, or XGBoost `scale_pos_weight` ≈ 4.08 |

### Recommended Models

| Model | Advantages | Limitations |
|---|---|---|
| **Logistic Regression** | Simple, fast, interpretable; a transparent baseline | Linear only, so it needs the threshold flags; needs scaling |
| **Random Forest** | Learns thresholds and non-linear relationships; robust to outliers; no scaling needed | Less interpretable; slower; probabilities may need calibration |
| **XGBoost** | Often the best on tabular data; handles missing values; built-in imbalance handling | Many hyperparameters; can overfit; needs SHAP to explain |

### Evaluation Metrics

| Metric | Why it matters |
|---|---|
| **Recall** | **Most important**: a missed maintenance case can mean an unexpected failure |
| Precision | Avoids unnecessary inspections |
| F1-score | Balances precision and recall |
| **PR-AUC** | Threshold-independent and focused on the minority class (random = 0.20) |
| Confusion matrix | Shows missed cases and false alarms directly |

Tune the decision threshold on validation data instead of using the default of 0.5. **Do not rely on accuracy.**

### Expected Performance and Limitations
- The exploratory models reach a PR-AUC of about **0.61**, against **0.20** for random guessing.
- Only **7,989 of the 19,697 maintenance cases (40.6%)** have an extreme sensor reading. The rest have normal or missing readings and are defined only by the leakage-prone labels.
- **Recall well below 100% is expected.** This reflects a limit of the data, not of the models.
- The thresholds (90°C, 80 mm/s) and the treatment of vibration signs should be **confirmed with domain experts**.

### Conclusion
The dataset is generally clean, but three issues need handling: **missing temperatures**, **flipped vibration signs** and **five leakage-prone columns**. After addressing them, **temperature and vibration**, through clear thresholds, are the only useful signals. The modelling stage should use the **five selected features**, a **chronological split** and **training-only preprocessing**, and compare Logistic Regression, Random Forest and XGBoost using **recall, precision, F1 and PR-AUC**.
