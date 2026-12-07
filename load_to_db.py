import pandas as pd
import sqlite3

sub = pd.read_csv('data/clean/subscribers_clean.csv')
rech = pd.read_csv('data/clean/recharges_clean.csv')
plans = pd.read_csv('data/raw/plans.csv')
tick = pd.read_csv('data/clean/tickets_clean.csv')
conn = sqlite3.connect('data/tataplay.db')
sub.to_sql('subscribers', conn, if_exists='replace', index=False)
rech.to_sql('recharges', conn, if_exists='replace', index=False)
tick.to_sql('tickets', conn, if_exists='replace', index=False)
plans.to_sql('plans', conn, if_exists='replace', index=False)
conn.close()
print("DB created!")