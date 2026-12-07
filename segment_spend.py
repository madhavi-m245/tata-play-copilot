import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv('data/clean/subscribers_clean.csv')

features = ['tenure_months', 'hours_watched_per_week', 'monthly_recharge_inr']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("K | Inertia | Silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    print(f"{k} | {km.inertia_:.1f} | {sil:.4f}")
    # --- Task 2: K=4 Final ---
kmeans_final = KMeans(n_clusters=4, random_state=42, n_init=10)
df['segment'] = kmeans_final.fit_predict(X_scaled)

# Profile table
profile = df.groupby('segment').agg(
    size=('subscriber_id','count'),
    tenure=('tenure_months','mean'),
    hours=('hours_watched_per_week','mean'),
    recharge=('monthly_recharge_inr','mean'),
    churn_rate=('churned','mean')
).round(2)
print("\n--- Segment Profile K=4 ---")
print(profile)

# Save segments.csv - 2400 rows
df[['subscriber_id','tenure_months','hours_watched_per_week','monthly_recharge_inr','segment']].to_csv('outputs/segments.csv', index=False)
print("\nSaved outputs/segments.csv, rows:", len(df))

# --- New subscriber: 4 months, 15 hrs, 520 INR ---
import numpy as np
new = np.array([[4, 15, 520]])
new_scaled = scaler.transform(new)
print("\nScaled new point:", new_scaled)

# By hand - distance to each centroid
for i, center in enumerate(kmeans_final.cluster_centers_):
    dist = np.sqrt(((new_scaled - center)**2).sum())
    print(f"Distance to Segment {i}: {dist:.4f}")

print("predict() result:", kmeans_final.predict(new_scaled))
# --- Task 3: Spend Model ---
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# Non-churned only
df_nc = df[df['churned']==0].copy()
preds = ['tenure_months','hours_watched_per_week','monthly_recharge_inr','support_calls_90d','add_on_count']

print("\n--- Correlation Matrix ---")
print(df_nc[preds].corr().round(2))

X2 = df_nc[preds]
y2 = df_nc['next_cycle_recharge_inr']
X_train, X_test, y_train, y_test = train_test_split(X2, y2, test_size=0.2, random_state=42)

scaler2 = StandardScaler()
Xtr = scaler2.fit_transform(X_train)
Xte = scaler2.transform(X_test)

def evaluate(model, name):
    model.fit(Xtr, y_train)
    p = model.predict(Xte)
    print(f"{name} | R2={r2_score(y_test,p):.4f} | MAE={mean_absolute_error(y_test,p):.2f} | RMSE={np.sqrt(mean_squared_error(y_test,p)):.2f} | Coef={np.round(model.coef_,2)}")
    return model

print("\n--- Models ---")
evaluate(LinearRegression(), "Linear")
for a in [0.1, 1.0, 10.0, 100.0]:
    evaluate(Ridge(alpha=a), f"Ridge a={a}")
for a in [0.1, 1.0, 10.0, 100.0]:
    evaluate(Lasso(alpha=a, max_iter=5000), f"Lasso a={a}")