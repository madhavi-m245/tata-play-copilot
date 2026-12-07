import pandas as pd

sub = pd.read_csv('data/clean/subscribers_clean.csv')
rech = pd.read_csv('data/clean/recharges_clean.csv')

print('--- OVERALL CHURN ---')
print('Total:', len(sub))
print('Churned:', sub['churned'].sum())
print('Churn Rate %:', round(sub['churned'].mean()*100, 2))

print('\n--- CITY-WISE CHURN % ---')
print(sub.groupby('city')['churned'].mean().mul(100).round(2).sort_values(ascending=False))

print('\n--- PLAN-WISE CHURN % ---')
print(sub.groupby('plan_id')['churned'].mean().mul(100).round(2).sort_values(ascending=False))

print('\n--- PAYMENT MODE-WISE CHURN % ---')
print(sub.groupby('payment_mode')['churned'].mean().mul(100).round(2).sort_values(ascending=False))

print('\n--- AVG MONTHLY RECHARGE: Churned vs Stayed ---')
print(sub.groupby('churned')['monthly_recharge_inr'].mean().round(2))

print('\n--- AVG TENURE: Churned vs Stayed ---')
print(sub.groupby('churned')['tenure_months'].mean().round(2))