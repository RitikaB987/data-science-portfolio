# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

print("=" * 55)
print("  PROJECT 2 — STEP 1: GENERATE DATA")
print("=" * 55)

N_USERS        = 1000
N_TRANSACTIONS = 50000
START_DATE     = datetime(2023, 1, 1)
END_DATE       = datetime(2024, 12, 31)

CATEGORIES = ['Food', 'Transport', 'Shopping', 'Bills', 'Entertainment', 'Healthcare', 'Transfer']
TX_TYPES   = ['Debit', 'Credit', 'Transfer']
CITIES     = ['Mumbai', 'Delhi', 'Bengaluru', 'Hyderabad', 'Chennai', 'Pune', 'Kolkata']

print("🔄 Generating user profiles...")
users = pd.DataFrame({
    'user_id'      : [f'U{i:05d}' for i in range(1, N_USERS+1)],
    'age'          : np.random.randint(18, 65, N_USERS),
    'city'         : np.random.choice(CITIES, N_USERS),
    'account_type' : np.random.choice(['Regular','Premium','Business'], N_USERS, p=[0.70, 0.20, 0.10]),
    'balance'      : np.random.uniform(500, 50000, N_USERS).round(2),
    'kyc_status'   : np.random.choice(['Verified','Pending','Rejected'], N_USERS, p=[0.88, 0.09, 0.03]),
    'join_date'    : [START_DATE - timedelta(days=int(d)) for d in np.random.randint(0, 730, N_USERS)]
})

print("🔄 Generating transactions...")
date_range = (END_DATE - START_DATE).days
hour_probs = ([0.005]*6 + [0.04]*3 + [0.065]*6 + [0.04]*6 + [0.02]*3)
hour_probs = [p/sum(hour_probs) for p in hour_probs]

transactions = pd.DataFrame({
    'transaction_id'   : [f'TXN{i:07d}' for i in range(1, N_TRANSACTIONS+1)],
    'user_id'          : np.random.choice(users['user_id'], N_TRANSACTIONS),
    'date'             : [START_DATE + timedelta(days=random.randint(0, date_range)) for _ in range(N_TRANSACTIONS)],
    'amount'           : np.abs(np.random.exponential(scale=500, size=N_TRANSACTIONS)).round(2),
    'category'         : np.random.choice(CATEGORIES, N_TRANSACTIONS, p=[0.25,0.15,0.20,0.15,0.10,0.05,0.10]),
    'transaction_type' : np.random.choice(TX_TYPES, N_TRANSACTIONS, p=[0.65, 0.25, 0.10]),
    'merchant'         : [f'Merchant_{random.randint(1, 200)}' for _ in range(N_TRANSACTIONS)],
    'status'           : np.random.choice(['Success','Failed','Pending'], N_TRANSACTIONS, p=[0.93, 0.04, 0.03]),
    'device'           : np.random.choice(['Android','iOS','Web'], N_TRANSACTIONS, p=[0.55, 0.35, 0.10]),
    'hour'             : np.random.choice(range(24), N_TRANSACTIONS, p=hour_probs),
    'ip_country'       : np.random.choice(['India','India','India','India','Other'], N_TRANSACTIONS, p=[0.25]*4+[0.0])
})
transactions['ip_country'] = np.random.choice(['India','Other'], N_TRANSACTIONS, p=[0.96, 0.04])

# ── Inject Anomalies (simulate fraud) ────────────────────
print("⚠️  Injecting anomaly patterns...")
anomaly_idx = np.random.choice(N_TRANSACTIONS, 600, replace=False)
# Pattern 1: Huge amounts
transactions.loc[anomaly_idx[:200], 'amount'] *= np.random.uniform(15, 60, 200)
# Pattern 2: Late night transactions
transactions.loc[anomaly_idx[200:400], 'hour'] = np.random.randint(1, 4, 200)
# Pattern 3: Foreign transactions
transactions.loc[anomaly_idx[400:500], 'ip_country'] = 'Other'
# Pattern 4: Rapid failed transactions
transactions.loc[anomaly_idx[500:], 'status'] = 'Failed'

# ── Merge & Save ──────────────────────────────────────────
df = transactions.merge(users[['user_id','age','city','account_type','balance']], on='user_id', how='left')
df['date'] = pd.to_datetime(df['date'])

os.makedirs('../data', exist_ok=True)
df.to_csv('../data/ewallet_transactions.csv', index=False)
users.to_csv('../data/users.csv', index=False)

print(f"\n✅ Generated {N_TRANSACTIONS:,} transactions for {N_USERS:,} users")
print(f"✅ Injected ~600 anomalies across 4 fraud patterns")
print(f"📁 Saved → data/ewallet_transactions.csv")
print(f"📁 Saved → data/users.csv")
print("\n✅ Step 1 complete! Run anomaly_detection.py next.")
