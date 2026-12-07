import pandas as pd

sub = pd.read_csv('data/raw/subscribers.csv')
city_map = {
    'madras': 'Chennai', 'chennai': 'Chennai',
    'hyd': 'Hyderabad', 'hyderabad': 'Hyderabad',
    'bangalore': 'Bengaluru', 'bengaluru': 'Bengaluru',
    'pune': 'Pune', 'mumbai': 'Mumbai', 'delhi': 'Delhi'
}
sub['city'] = sub['city'].str.strip().str.lower().map(city_map).fillna(sub['city'].str.strip().str.title())
rech = pd.read_csv('data/raw/recharges.csv')

# 1. Duplicates
sub = sub.drop_duplicates()
rech = rech.drop_duplicates()

# 2. Amount clean - INR teesesi number
rech['amount_inr'] = rech['amount_inr'].astype(str).str.replace('INR','', regex=False).str.strip()
rech['amount_inr'] = pd.to_numeric(rech['amount_inr'], errors='coerce')

# 364 amounts rebuild - monthly_recharge_inr tho
rech['amount_inr'] = rech['amount_inr'].fillna(rech['subscriber_id'].map(sub.set_index('subscriber_id')['monthly_recharge_inr']))
# 3. Recharge date
rech['recharge_date'] = pd.to_datetime(rech['recharge_date'], errors='coerce')

# 5. Wrong subscriber_id unna recharge rows teeseyadam
rech = rech[rech['subscriber_id'].isin(sub['subscriber_id'])]

# 6. Save
sub.to_csv('data/clean/subscribers_clean.csv', index=False)
rech.to_csv('data/clean/recharges_clean.csv', index=False)
tick = pd.read_csv('data/raw/tickets.csv')
tick = tick.drop_duplicates()
tick.to_csv('data/clean/tickets_clean.csv', index=False)
print('Subscribers:', sub.shape)
print('Recharges:', rech.shape)
print("Tickets:", tick.shape)
print('Missing left:', sub.isna().sum().sum(), rech.isna().sum().sum())