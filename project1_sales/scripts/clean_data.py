# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd
import numpy as np
import os

print("=" * 55)
print("  PROJECT 1 — STEP 1: DATA CLEANING")
print("=" * 55)

# ── Generate sample data if CSV not found ──────────────────
DATA_PATH = '../data/train.csv'
if not os.path.exists(DATA_PATH):
    print("[!] train.csv not found -- generating sample sales data...")
    np.random.seed(42)
    n = 5000
    categories = ['Furniture', 'Technology', 'Office Supplies']
    sub_cats = {
        'Furniture': ['Chairs', 'Tables', 'Bookcases', 'Furnishings'],
        'Technology': ['Phones', 'Accessories', 'Machines', 'Copiers'],
        'Office Supplies': ['Paper', 'Binders', 'Art', 'Labels']
    }
    regions = ['West', 'East', 'Central', 'South']
    segments = ['Consumer', 'Corporate', 'Home Office']
    ships = ['Standard Class', 'Second Class', 'First Class', 'Same Day']

    cat_list = np.random.choice(categories, n)
    sub_list = [np.random.choice(sub_cats[c]) for c in cat_list]
    sales_vals = np.abs(np.random.lognormal(mean=4.5, sigma=1.2, size=n)).round(2)
    qty = np.random.randint(1, 15, n)
    disc = np.random.choice([0, 0.1, 0.2, 0.3, 0.4, 0.5], n, p=[0.4,0.2,0.15,0.1,0.1,0.05])
    profit = (sales_vals * (0.3 - disc) + np.random.normal(0, 20, n)).round(2)

    base_date = pd.Timestamp('2020-01-01')
    order_dates = [base_date + pd.Timedelta(days=int(d)) for d in np.random.randint(0, 1460, n)]
    ship_dates  = [d + pd.Timedelta(days=int(x)) for d, x in zip(order_dates, np.random.randint(1, 8, n))]

    df = pd.DataFrame({
        'Row ID': range(1, n+1),
        'Order ID': [f'CA-{2020+i//1250}-{100000+i}' for i in range(n)],
        'Order Date': [d.strftime('%d/%m/%Y') for d in order_dates],
        'Ship Date': [d.strftime('%d/%m/%Y') for d in ship_dates],
        'Ship Mode': np.random.choice(ships, n),
        'Customer ID': [f'CG-{np.random.randint(10000,99999)}' for _ in range(n)],
        'Customer Name': [f'Customer_{i}' for i in np.random.randint(1, 500, n)],
        'Segment': np.random.choice(segments, n, p=[0.5, 0.3, 0.2]),
        'Country': 'United States',
        'City': np.random.choice(['New York','Los Angeles','Chicago','Houston','Phoenix'], n),
        'State': np.random.choice(['California','New York','Texas','Illinois','Arizona'], n),
        'Region': np.random.choice(regions, n),
        'Product ID': [f'FUR-{np.random.randint(1000,9999)}' for _ in range(n)],
        'Category': cat_list,
        'Sub-Category': sub_list,
        'Product Name': [f'Product_{np.random.randint(1,300)}' for _ in range(n)],
        'Sales': sales_vals,
        'Quantity': qty,
        'Discount': disc,
        'Profit': profit
    })
    os.makedirs('../data', exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"[OK] Sample data generated: {n} rows\n")
else:
    df = pd.read_csv(DATA_PATH)

print(f"[>>] Loaded: {df.shape[0]} rows x {df.shape[1]} columns")

# ── Basic Info ─────────────────────────────────────────────
print("\n[DATA] First 5 rows:")
print(df.head().to_string())
print("\n[INFO] Data Types:")
print(df.dtypes)
print("\n[CHECK] Missing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0] if df.isnull().sum().any() else "  None found [OK]")

# ── Clean: Duplicates ──────────────────────────────────────
before = df.shape[0]
df = df.drop_duplicates()
print(f"\n[DEL] Removed {before - df.shape[0]} duplicate rows")

# ── Clean: Missing Values ──────────────────────────────────
df['Sales']    = df['Sales'].fillna(df['Sales'].median())
df['Profit']   = df['Profit'].fillna(0)
df['Quantity'] = df['Quantity'].fillna(df['Quantity'].mode()[0])

# ── Clean: Date Columns ────────────────────────────────────
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=True)
df['Year']      = df['Order Date'].dt.year
df['Month']     = df['Order Date'].dt.month
df['MonthName'] = df['Order Date'].dt.strftime('%b')
df['Quarter']   = df['Order Date'].dt.quarter

# ── Feature Engineering ────────────────────────────────────
df['Profit_Margin']   = (df['Profit'] / df['Sales'].replace(0, np.nan) * 100).round(2)
df['Revenue_per_Unit'] = (df['Sales'] / df['Quantity']).round(2)
df['Days_to_Ship']    = (df['Ship Date'] - df['Order Date']).dt.days

# ── Remove Outliers (IQR) ──────────────────────────────────
Q1, Q3 = df['Sales'].quantile(0.25), df['Sales'].quantile(0.75)
IQR = Q3 - Q1
before_out = len(df)
df = df[(df['Sales'] >= Q1 - 1.5*IQR) & (df['Sales'] <= Q3 + 1.5*IQR)]
print(f"[OUT] Removed {before_out - len(df)} outlier rows (IQR method)")

# ── Save ───────────────────────────────────────────────────
os.makedirs('../output', exist_ok=True)
df.to_csv('../output/sales_cleaned.csv', index=False)

print(f"\n[DONE] Cleaned data saved -> output/sales_cleaned.csv")
print(f"[INFO] Final shape: {df.shape}")
print("\n[STATS] Summary Stats:")
print(df[['Sales', 'Profit', 'Quantity', 'Profit_Margin']].describe().round(2))
print("\n[OK] Step 1 complete! Run sql_queries.py next.")
