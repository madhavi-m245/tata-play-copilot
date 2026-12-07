import pandas as pd

for name in ["subscribers", "recharges"]:
    df = pd.read_csv(f"data/raw/{name}.csv", dtype=str)
    print(f"\n===== {name} =====")
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nMissing per column:")
    for c in df.columns:
        miss = df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum()
        print(f"{c}: missing={miss}, pct={miss/len(df)*100:.2f}%")
    print("Exact duplicate rows:", df.duplicated().sum())
    print("Distinct IDs:", df.iloc[:,0].nunique())

sub = pd.read_csv("data/raw/subscribers.csv", dtype=str)
rec = pd.read_csv("data/raw/recharges.csv", dtype=str)
print("\n--- subscribers extra ---")
print("Distinct city:", sub['city'].nunique())
print("Distinct auto_renew:", sub['auto_renew'].nunique(), list(sub['auto_renew'].dropna().unique()))
age = pd.to_numeric(sub['age'], errors='coerce')
print("Age outside 10-100:", ((age < 10) | (age > 100)).sum())
print("\n--- recharges extra ---")
print("Recharges with subscriber_id NOT in subscribers:", (~rec['subscriber_id'].isin(sub['subscriber_id'])).sum())