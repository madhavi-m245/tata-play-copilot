# Tata Play - Data Analysis (Part A)

## Project Overview
Cleaned Tata Play subscribers, recharges, and plans data and loaded it into a SQLite database.

## Files
- `generate_data.py` - Generates raw data (2400 subscribers, 12985 recharges)
- `clean.py` - Cleaning: date conversion, duplicate removal, amount rebuild
- `load_to_db.py` - Loads clean CSVs into `tataplay.db`
- `queries.sql` - 10 SQL queries
- `data/tataplay.db` - SQLite Database (3 tables)

## Cleaning Steps (Part A)
1. Converted all dates to YYYY-MM-DD format
2. Removed duplicate rows (18 duplicates)
3. Rebuilt 364 missing amounts in recharges using `monthly_recharge_inr`
4. **Did NOT fill missing values** - Age (104 missing), Payment Mode (114 missing) kept as NULL, will be handled in Part B
5. No values were changed / imputed in Part A

## How to Run
python generate_data.py
python clean.py
python load_to_db.py
## Tables
- subscribers (2400 rows)
- recharges (12985 rows)
- plans
## Task 7: Final Model - Results

**Model:** RandomForest (GridSearchCV, 5-fold CV)
**Best Params:** n_estimators=100, max_depth=10, min_samples_leaf=1
**Best CV F1:** 0.381 +/- 0.020
**Grid Search Logistic:** Best CV F1 0.454 +/- 0.050 (Best: C=10.0)
**Threshold:** 0.30 (selected on TRAIN cost, not test)

**Test Results @ 0.30 (480 rows):**
- Cost = 66,900
- No-action cost = 103 x 1200 = 1,23,600
- 60% target = 74,160 -> 66,900 < 74,160 PASS
- Recall = 0.621 (>= 0.55) PASS
- F1 = 0.547 (>= 0.50) PASS

**Top 5 Features:**
1. support_calls_90d - 0.287
2. tenure_months - 0.155
3. age - 0.121
4. total_spent - 0.086
5. avg_recharge - 0.066

**Leakage Excluded:** closure_request_logged, next_cycle_recharge_inr
**Preprocessing:** Imputer + Scaler + OneHot fit ONLY on train
**Leakage Safety:** No imputer, scaler, encoder or threshold search saw test rows. Order used: fit on train -> tune threshold on validation -> final evaluate on test only.
**Outputs:** outputs/churn_model.joblib, outputs/test_scores.csv (480 rows)