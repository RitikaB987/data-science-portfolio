# 📊 Data Science Portfolio

> End-to-end data analysis projects covering retail sales analytics, fraud detection, and revenue forecasting using Python, SQL, and Machine Learning.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.0-green?style=flat&logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat&logo=scikit-learn)
![SQLite](https://img.shields.io/badge/SQL-SQLite-lightblue?style=flat&logo=sqlite)

---

## 🗂 Projects Overview

| # | Project | Tools | Key Skills |
|---|---------|-------|-----------|
| 1 | 🛒 Retail Sales Analysis | Pandas, SQLite, Matplotlib | Data Cleaning, SQL, EDA, Visualization |
| 2 | 💳 E-Wallet Anomaly Detection | Scikit-learn, Seaborn | ML, Clustering, Anomaly Detection |
| 3 | 📈 Revenue Forecasting | Scikit-learn, Matplotlib | Regression, Time Series, Model Evaluation |

---

## 🛒 Project 1 — Retail Sales Analysis

**Objective:** Analyze 5,000+ retail transactions to uncover revenue trends, product performance, and regional insights.

**Tech Stack:** `Python` `Pandas` `NumPy` `SQLite` `Matplotlib` `Seaborn`

### What I Did:
- Cleaned and preprocessed raw sales data: removed duplicates, handled null values, parsed date columns, and applied IQR-based outlier removal
- Engineered new features: `Profit_Margin`, `Revenue_per_Unit`, `Days_to_Ship`
- Wrote **6 SQL queries** on an in-memory SQLite DB to extract KPIs:
  - Top 10 products by revenue
  - Monthly & quarterly sales trends
  - Category vs sub-category performance
  - Regional profitability analysis
  - Customer segment breakdown
- Built a **6-panel Matplotlib dashboard** with trend lines, pie charts, scatter plots, and bar charts
- **Key Insight:** Discounts above 30% result in consistent negative profit margins

### Files:
```
project1_sales/
├── scripts/
│   ├── clean_data.py     ← Data cleaning & feature engineering
│   ├── sql_queries.py    ← 6 SQL queries via SQLite
│   └── dashboard.py      ← 6-panel Matplotlib dashboard
└── output/
    ├── sales_cleaned.csv
    ├── monthly_sales.csv
    └── sales_dashboard.png
```

---

## 💳 Project 2 — E-Wallet Transaction Anomaly Detection

**Objective:** Detect fraudulent users and segment normal users by behavior from 50,000 e-wallet transactions.

**Tech Stack:** `Python` `Pandas` `NumPy` `Scikit-learn` `Seaborn` `Matplotlib`

### What I Did:
- Generated **50,000 realistic transactions** for 1,000 users with injected fraud patterns (huge amounts, 2–4 AM activity, foreign IPs, repeated failures)
- Engineered 10 behavioral features per user: `avg_txn_amount`, `night_txn_pct`, `failed_pct`, `foreign_pct`, etc.
- Applied **Isolation Forest** (contamination=5%) to detect anomalous users
  - Detected **50 anomalous users** with avg transaction ₹1,598 (3x normal)
- Applied **K-Means Clustering** (k=4) to segment normal users:
  - Casual (320) · Regular (319) · Power User (250) · High Value (61)
- Visualized hourly fraud patterns, category volumes, and segment distribution

### Files:
```
project2_wallet/
├── scripts/
│   ├── generate_data.py      ← 50K synthetic transactions with fraud
│   └── anomaly_detection.py  ← IsolationForest + KMeans + plots
└── output/
    ├── user_anomalies.csv
    ├── user_segments.csv
    └── wallet_analysis.png
```

---

## 📈 Project 3 — Revenue Forecasting

**Objective:** Build and compare Linear and Polynomial Regression models to forecast next 3 months of revenue.

**Tech Stack:** `Python` `Pandas` `NumPy` `Scikit-learn` `Matplotlib`

### What I Did:
- Used monthly sales data (48 records) from Project 1 as time-series input
- Trained **Linear Regression** and **Polynomial Regression (degree=3)** models
- Evaluated models using RMSE, R², and MAPE metrics
- Validated using **5-fold Cross-Validation**
- Generated **3-month revenue forecast** with 90% confidence interval
- Plotted residual analysis, model comparison, and forecast dashboard

### Model Results:

| Model | RMSE | R² | MAPE |
|-------|------|----|------|
| Linear Regression | $1,699 | 0.0006 | 13.2% |
| Polynomial (deg=3) | $1,648 | 0.06 | 12.7% |

### Files:
```
project3_forecast/
├── scripts/
│   └── forecast.py   ← Regression + CV + forecast + dashboard
└── output/
    ├── revenue_forecast.csv
    └── forecast_dashboard.png
```

---

## 🛠 Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.10 |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn (IsolationForest, KMeans, LinearRegression, PolynomialFeatures) |
| Database | SQLite3 (in-memory SQL queries) |
| Version Control | Git, GitHub |

---

## ⚙️ Setup & Run

### 1. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
```

### 2. Run Individual Projects
```bash
# Project 1 — Sales Analysis
cd project1_sales/scripts
python clean_data.py
python sql_queries.py
python dashboard.py

# Project 2 — E-Wallet Analysis
cd project2_wallet/scripts
python generate_data.py
python anomaly_detection.py

# Project 3 — Forecasting
cd project3_forecast/scripts
python forecast.py
```

### 3. Run Everything at Once
```bash
python run_all.py
```

---

## 📬 Contact

**[Your Name]**
- 📧 [your.email@gmail.com]
- 💼 [LinkedIn Profile URL]
- 🐙 [GitHub Profile URL]

---

*Built with ❤️ using Python & open-source libraries*
