# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import sqlite3
import os

print("=" * 55)
print("  PROJECT 1 — STEP 2: SQL ANALYSIS")
print("=" * 55)

df = pd.read_csv('../output/sales_cleaned.csv')
print(f"✅ Loaded cleaned data: {len(df):,} rows\n")

# ── SQLite In-Memory DB ────────────────────────────────────
conn = sqlite3.connect(':memory:')
df.to_sql('sales', conn, index=False, if_exists='replace')
print("✅ SQLite DB ready\n")

def run_query(title, query):
    print(f"{'═'*55}")
    print(f"  📌 {title}")
    print(f"{'═'*55}")
    result = pd.read_sql_query(query, conn)
    print(result.to_string(index=False))
    print()
    return result

# ── Q1: Top 10 Products ────────────────────────────────────
run_query("Top 10 Products by Revenue", """
    SELECT "Product Name",
           ROUND(SUM(Sales), 2)          AS Total_Revenue,
           SUM(Quantity)                 AS Units_Sold,
           ROUND(AVG(Profit_Margin), 1)  AS Avg_Margin_Pct
    FROM   sales
    GROUP  BY "Product Name"
    ORDER  BY Total_Revenue DESC
    LIMIT  10
""")

# ── Q2: Monthly Sales Trend ────────────────────────────────
monthly = run_query("Monthly Sales Trend", """
    SELECT Year, Month, MonthName,
           ROUND(SUM(Sales), 2)  AS Monthly_Revenue,
           ROUND(SUM(Profit), 2) AS Monthly_Profit,
           COUNT(*)              AS Orders
    FROM   sales
    GROUP  BY Year, Month
    ORDER  BY Year, Month
""")

# ── Q3: Category Performance ───────────────────────────────
run_query("Category vs Sub-Category Performance", """
    SELECT Category, "Sub-Category",
           ROUND(SUM(Sales), 2)          AS Revenue,
           ROUND(SUM(Profit), 2)         AS Profit,
           ROUND(AVG(Profit_Margin), 1)  AS Margin_Pct,
           SUM(Quantity)                 AS Units
    FROM   sales
    GROUP  BY Category, "Sub-Category"
    ORDER  BY Revenue DESC
""")

# ── Q4: Regional Analysis ──────────────────────────────────
run_query("Regional Sales & Profitability", """
    SELECT Region,
           ROUND(SUM(Sales), 2)              AS Revenue,
           ROUND(SUM(Profit), 2)             AS Profit,
           COUNT(DISTINCT "Customer ID")     AS Customers,
           ROUND(AVG(Discount), 3)           AS Avg_Discount
    FROM   sales
    GROUP  BY Region
    ORDER  BY Revenue DESC
""")

# ── Q5: Customer Segment ───────────────────────────────────
run_query("Customer Segment Analysis", """
    SELECT Segment,
           COUNT(DISTINCT "Customer ID")  AS Customers,
           ROUND(SUM(Sales), 2)           AS Revenue,
           ROUND(AVG(Sales), 2)           AS Avg_Order_Value,
           ROUND(SUM(Profit), 2)          AS Profit
    FROM   sales
    GROUP  BY Segment
    ORDER  BY Revenue DESC
""")

# ── Q6: Quarterly Trend ────────────────────────────────────
run_query("Quarterly Revenue by Year", """
    SELECT Year, Quarter,
           ROUND(SUM(Sales), 2)  AS Revenue,
           ROUND(SUM(Profit), 2) AS Profit,
           COUNT(*)              AS Orders
    FROM   sales
    GROUP  BY Year, Quarter
    ORDER  BY Year, Quarter
""")

# ── Save monthly for Project 3 ─────────────────────────────
monthly.to_csv('../output/monthly_sales.csv', index=False)
print("✅ monthly_sales.csv saved → will be used by Project 3!")
print("✅ Step 2 complete! Run dashboard.py next.")
conn.close()
