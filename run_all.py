# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
# ╔══════════════════════════════════════════════════════╗
# ║       RUN ALL 3 PROJECTS IN ONE GO                  ║
# ║       Usage: python run_all.py                       ║
# ╚══════════════════════════════════════════════════════╝

import subprocess
import sys
import os
import time

def run_script(path, label):
    print(f"\n{'='*60}")
    print(f"  🚀 {label}")
    print(f"{'='*60}\n")
    result = subprocess.run(
        [sys.executable, os.path.basename(path)],
        cwd=os.path.dirname(path),
        capture_output=False
    )
    if result.returncode == 0:
        print(f"\n✅ {label} — SUCCESS")
    else:
        print(f"\n❌ {label} — FAILED (check errors above)")
        sys.exit(1)
    time.sleep(1)

BASE = os.path.dirname(os.path.abspath(__file__))

print("\n" + "🌟"*30)
print("  DATA SCIENCE PORTFOLIO — FULL RUN")
print("🌟"*30)

# Project 1
run_script(f"{BASE}/project1_sales/scripts/clean_data.py",   "P1 Step 1 — Data Cleaning")
run_script(f"{BASE}/project1_sales/scripts/sql_queries.py",  "P1 Step 2 — SQL Analysis")
run_script(f"{BASE}/project1_sales/scripts/dashboard.py",    "P1 Step 3 — Dashboard")

# Project 2
run_script(f"{BASE}/project2_wallet/scripts/generate_data.py",      "P2 Step 1 — Generate Data")
run_script(f"{BASE}/project2_wallet/scripts/anomaly_detection.py",   "P2 Step 2 — Anomaly Detection")

# Project 3
run_script(f"{BASE}/project3_forecast/scripts/forecast.py",  "P3 — Revenue Forecasting")

print("\n" + "🎉"*30)
print("  ALL 3 PROJECTS COMPLETE!")
print("  Check output/ folders for PNG dashboards & CSVs")
print("🎉"*30 + "\n")
