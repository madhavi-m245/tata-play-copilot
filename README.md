# Tata Play - Data Analysis 

(Part A)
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

## Part B Churn Prediction: Final Model - Results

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
## Files : churn_model.py - Churn model training (Random Forest)
             app.py - Churn prediction app
             analysis.py - Data analysis
Model: RandomForest, Threshold 0.30...

## Part C - Segmentation & Spend Model

- **K=4** selected (Elbow: Inertia 2813 -> 2193)
- Segments: Light Users (593), Stable Core (543), Premium Loyal (480), At-Risk New (784)
- **New customer (4, 15, 520) -> Segment 3 - At-Risk New**
- **Spend Model: Ridge α=10, R²=0.9920, MAE=21.61**
## File: `segment_spend.py` | Output: `outputs/segments.csv`

###Part D - Policy Assistant (RAG) + Evaluation

What was built:
Policy PDFs were split into 14 chunks, embedded with sentence-transformers, and stored in a FAISS index. For a user question, top-3 chunks are retrieved by cosine similarity and passed to the LLM as policy context. If best similarity is below threshold, the system replies "Not found in policy".
## File : python policy_assistant.py
Evaluation setup:
10 test questions created: 8 Answerable, 2 Unanswerable
Metric 1: Top-1 / Top-3 accuracy - is the correct chunk in top 1 / top 3?
Metric 2: Calibration - can similarity score separate Answerable vs Unanswerable?
Threshold = midpoint between mean Answerable similarity and mean Unanswerable similarity
Results : Metric Result Total chunks-14, Answerable questions- 8 , Unanswerable questions-2, Top-1 accuracy-6/8 = 75%, Top-3 accuracy-7/8 = 87.5% ,Keyword baseline Top-1-6/8 = 75% , Answerable similarity range-0.156 to 0.470 , Answerable similarity mean - 0.255 , Unanswerable similarity-[0.338, 0.398], Threshold-0.277, Margin-0.241 - NARROW.
Interpretation:
Retrieval works well - correct policy is found in top-3 in 87.5% cases, same as keyword baseline for Top-1. However calibration is NARROW / poor. Unanswerable questions got higher similarity (0.338, 0.398) than some Answerable questions (lowest 0.156). This means a single similarity threshold cannot cleanly separate "I know" vs "I don't know", so the system may answer unanswerable questions with wrong policy.
Limitation / Future work:
Small test set (10 questions, 14 chunks). Threshold needs tuning on larger data, or add an LLM-based "answerable / not answerable" check instead of only similarity threshold.
