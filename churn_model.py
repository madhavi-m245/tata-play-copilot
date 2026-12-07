import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, confusion_matrix, roc_auc_score
import joblib
import os

# --- Task 2: Build Modelling Table ---
sub = pd.read_csv('data/clean/subscribers_clean.csv')
rech = pd.read_csv('data/clean/recharges_clean.csv')

# Aggregate recharge history per subscriber
agg = rech.groupby('subscriber_id').agg(
    total_recharges=('recharge_id', 'count'),
    total_spent=('amount_inr', 'sum'),
    avg_recharge=('amount_inr', 'mean')
).reset_index()

df = sub.merge(agg, on='subscriber_id', how='left')
print('Modelling table shape:', df.shape)
print('Class balance - Churned:', df['churned'].sum(), '/', len(df), '=', round(df['churned'].mean() * 100, 2), '%')

# --- Leakage: Exclude these 2 columns from all models ---
LEAKAGE = ['closure_request_logged', 'next_cycle_recharge_inr']
print('Leakage columns excluded:', LEAKAGE)
df = df.drop(columns=[c for c in LEAKAGE if c in df.columns], errors='ignore')

# --- Features: 12 numeric + 4 categorical ---
numeric = ['age', 'tenure_months', 'monthly_bill_inr', 'total_recharges',
           'total_spent', 'avg_recharge', 'support_calls_90d',
           'data_usage_gb', 'num_addons', 'days_since_last_recharge',
           'recharge_count_6m', 'complaints_90d']
categorical = ['city', 'plan_id', 'payment_mode', 'gender']

# Keep only columns that exist in your file
numeric = [c for c in numeric if c in df.columns]
categorical = [c for c in categorical if c in df.columns]
print('Numeric features:', len(numeric), numeric)
print('Categorical features:', len(categorical), categorical)

X = df[numeric + categorical]
y = df['churned']

# --- Train-Test Split: 80% Train, 20% Test, Stratified ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print('Train shape:', X_train.shape, 'Test shape:', X_test.shape)

# --- Task 3: Preprocessing - Fit ONLY on Training Data ---
preprocess = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numeric),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical)
])

# Proof: No imputer / scaler / encoder has seen test data
print('Median age on train:', X_train['age'].median() if 'age' in X_train else 'N/A')
print('Mean tenure on train:', X_train['tenure_months'].mean() if 'tenure_months' in X_train else 'N/A')
# --- Task 4: Baselines + 3 Models ---
from sklearn.metrics import accuracy_score, precision_score

def evaluate(name, y_true, y_pred, y_proba):
    print(f"\n{name}: Acc={accuracy_score(y_true, y_pred):.3f} "
          f"Prec={precision_score(y_true, y_pred, zero_division=0):.3f} "
          f"Rec={recall_score(y_true, y_pred):.3f} "
          f"F1={f1_score(y_true, y_pred):.3f} "
          f"AUC={roc_auc_score(y_true, y_proba):.3f}")
    print("Confusion:", confusion_matrix(y_true, y_pred).tolist())

# Baselines on Test (no training)
# Majority baseline
y_majority = np.zeros_like(y_test)
evaluate("Baseline - Majority (All Stay)", y_test, y_majority, np.zeros(len(y_test)))
# No-action cost: FN * 1200
print("No-action cost: ", int((y_test == 1).sum() * 1200))

models = {
    'Logistic': Pipeline([('prep', preprocess), ('clf', LogisticRegression(max_iter=1000))]),
    'DecisionTree': Pipeline([('prep', preprocess), ('clf', DecisionTreeClassifier(random_state=42))]),
    'RandomForest': Pipeline([('prep', preprocess), ('clf', RandomForestClassifier(random_state=42, n_jobs=-1))]),
}

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    evaluate(name, y_test, pred, proba)

# --- Task 5: Grid Search + Cost + Threshold ---
# Grid for Random Forest
rf_grid = {
    'clf__n_estimators': [100, 200],
    'clf__max_depth': [None, 10, 20],
    'clf__min_samples_leaf': [1, 2],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_rf = GridSearchCV(
    Pipeline([('prep', preprocess), ('clf', RandomForestClassifier(random_state=42, n_jobs=-1))]),
    rf_grid, cv=cv, scoring='f1', n_jobs=-1
)
grid_rf.fit(X_train, y_train)
print("\nBest RF params:", grid_rf.best_params_)
print(f"Best CV F1: {grid_rf.best_score_:.3f} +/- {grid_rf.cv_results_['std_test_score'][grid_rf.best_index_]:.3f}")

# Grid for Logistic
log_grid = {'clf__C': [0.1, 1.0, 10.0]}
grid_log = GridSearchCV(
    Pipeline([('prep', preprocess), ('clf', LogisticRegression(max_iter=1000))]),
    log_grid, cv=cv, scoring='f1'
)
grid_log.fit(X_train, y_train)
print("Best Log params:", grid_log.best_params_)
print(f"Best CV F1: {grid_log.best_score_:.3f} +/- {grid_log.cv_results_['std_test_score'][grid_log.best_index_]:.3f}")

# Cost function: FN*1200 + FP*300
def cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return int(fn * 1200 + fp * 300)

best_model = grid_rf.best_estimator_
print("\n--- Threshold Search on TRAIN (not test) ---")
train_proba = best_model.predict_proba(X_train)[:, 1]
for thr in [0.3, 0.4, 0.5, 0.6]:
    pred_tr = (train_proba >= thr).astype(int)
    print(f"Thr {thr}: Train Cost={cost(y_train, pred_tr)} F1={f1_score(y_train, pred_tr):.3f} Rec={recall_score(y_train, pred_tr):.3f}")

# Use 0.5 for now, test cost
test_proba = best_model.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= 0.5).astype(int)
print(f"\nTest @0.5: Cost={cost(y_test, test_pred)} F1={f1_score(y_test, test_pred):.3f} Rec={recall_score(y_test, test_pred):.3f}")
# --- Task 6: Select Model + Best Threshold ---
# Best threshold selected on TRAIN cost (not test) = 0.30
BEST_THRESHOLD = 0.30
print(f"\nSelected: RandomForest, Threshold={BEST_THRESHOLD}")

# Evaluate all thresholds on TEST for reporting
for thr in [0.3, 0.4, 0.5]:
    p = (best_model.predict_proba(X_test)[:, 1] >= thr).astype(int)
    print(f"Test Thr {thr}: Cost={cost(y_test, p)} F1={f1_score(y_test, p):.3f} Rec={recall_score(y_test, p):.3f} | Pass? Cost<44500? {cost(y_test, p) < 44500} Rec>=0.55? {recall_score(y_test, p) >= 0.55} F1>=0.50? {f1_score(y_test, p) >= 0.50}")

# --- Task 7: Explain + Save ---
# Top 5 features
rf = best_model.named_steps['clf']
# Get feature names after preprocessing
try:
    feat_names = best_model.named_steps['prep'].get_feature_names_out()
except Exception:
    feat_names = numeric + categorical
importances = rf.feature_importances_
top_idx = np.argsort(importances)[::-1][:5]
print("\nTop 5 Features:")
for i in top_idx:
    print(f"  {feat_names[i]}: {importances[i]:.3f}")

# Save model + test scores
os.makedirs('outputs', exist_ok=True)
joblib.dump(best_model, 'outputs/churn_model.joblib')
print("\nSaved: outputs/churn_model.joblib")

# Test scores file - need subscriber_id for test rows
# df index aligns with X_test index
test_ids = df.loc[X_test.index, 'subscriber_id'] if 'subscriber_id' in df.columns else X_test.index
out_df = pd.DataFrame({
    'subscriber_id': test_ids.values,
    'churn_probability': best_model.predict_proba(X_test)[:, 1],
    'churned': y_test.values
})
out_df.to_csv('outputs/test_scores.csv', index=False)
print(f"Saved: outputs/test_scores.csv - {len(out_df)} rows")
print(out_df.head())