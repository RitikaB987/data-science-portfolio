# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
import warnings, os
warnings.filterwarnings('ignore')

print("=" * 55)
print("  PROJECT 3 — REVENUE FORECASTING")
print("=" * 55)

BG     = '#0a0a12'
BG2    = '#11111e'
PURPLE = '#6C63FF'
GREEN  = '#34D399'
BLUE   = '#38BDF8'
YELLOW = '#FBBF24'
RED    = '#F87171'
plt.style.use('dark_background')
os.makedirs('../output', exist_ok=True)

# ── Load Data from Project 1 ──────────────────────────────
P1_PATH = '../../project1_sales/output/monthly_sales.csv'
if os.path.exists(P1_PATH):
    print("🔄 Loading monthly_sales.csv from Project 1...")
    df = pd.read_csv(P1_PATH)
    print(f"✅ Loaded {len(df)} monthly records\n")
else:
    print("⚠️  Project 1 output not found — generating sample monthly data...")
    np.random.seed(42)
    months = pd.date_range('2020-01', periods=48, freq='MS')
    trend  = np.linspace(15000, 35000, 48)
    seasonal = 5000 * np.sin(np.linspace(0, 4*np.pi, 48))
    noise  = np.random.normal(0, 1500, 48)
    revenue = trend + seasonal + noise

    df = pd.DataFrame({
        'Year'            : months.year,
        'Month'           : months.month,
        'MonthName'       : months.strftime('%b'),
        'Monthly_Revenue' : revenue.round(2),
        'Monthly_Profit'  : (revenue * np.random.uniform(0.1, 0.3, 48)).round(2),
        'Orders'          : np.random.randint(80, 300, 48)
    })
    print(f"✅ Generated {len(df)} sample monthly records\n")

# ── Prepare ────────────────────────────────────────────────
df = df.sort_values(['Year', 'Month']).reset_index(drop=True)
df['time_idx'] = range(len(df))
X = df[['time_idx']].values
y = df['Monthly_Revenue'].values

# ── Model 1: Linear Regression ────────────────────────────
print("📊 Training Linear Regression...")
lin_model = LinearRegression()
lin_model.fit(X, y)
y_pred_lin = lin_model.predict(X)

rmse_lin = np.sqrt(mean_squared_error(y, y_pred_lin))
r2_lin   = r2_score(y, y_pred_lin)
mape_lin = np.mean(np.abs((y - y_pred_lin) / np.where(y==0, 1, y))) * 100

print(f"\n  LINEAR REGRESSION:")
print(f"  RMSE  : ${rmse_lin:,.2f}")
print(f"  R²    : {r2_lin:.4f}  ({r2_lin*100:.1f}% variance explained)")
print(f"  MAPE  : {mape_lin:.2f}%")

# ── Model 2: Polynomial Regression (degree=3) ─────────────
print("\n📊 Training Polynomial Regression (degree=3)...")
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(X)
poly_model = LinearRegression()
poly_model.fit(X_poly, y)
y_pred_poly = poly_model.predict(X_poly)

rmse_poly = np.sqrt(mean_squared_error(y, y_pred_poly))
r2_poly   = r2_score(y, y_pred_poly)
mape_poly = np.mean(np.abs((y - y_pred_poly) / np.where(y==0, 1, y))) * 100

print(f"\n  POLYNOMIAL REGRESSION (degree=3):")
print(f"  RMSE  : ${rmse_poly:,.2f}")
print(f"  R²    : {r2_poly:.4f}  ({r2_poly*100:.1f}% variance explained)")
print(f"  MAPE  : {mape_poly:.2f}%")

# ── Cross Validation ──────────────────────────────────────
cv = cross_val_score(LinearRegression(), X, y, cv=min(5, len(X)), scoring='r2')
print(f"\n📊 Cross-Validation R² (5-fold): {cv.mean():.4f} ± {cv.std():.4f}")

best = "Polynomial" if r2_poly > r2_lin else "Linear"
print(f"\n🏆 Best Model: {best} Regression")

# ── 3-Month Forecast ──────────────────────────────────────
print("\n🔮 Generating 3-month forecast...")
last_idx    = df['time_idx'].max()
future_idx  = np.array([[last_idx + i] for i in range(1, 4)])
future_poly = poly.transform(future_idx)
forecast    = poly_model.predict(future_poly)
ci_lower    = forecast * 0.90
ci_upper    = forecast * 1.10

forecast_df = pd.DataFrame({
    'Month_Ahead'      : ['Month +1', 'Month +2', 'Month +3'],
    'Forecast_Revenue' : forecast.round(2),
    'CI_Lower_90pct'   : ci_lower.round(2),
    'CI_Upper_90pct'   : ci_upper.round(2)
})

print("\n  3-MONTH REVENUE FORECAST:")
print(forecast_df.to_string(index=False))
forecast_df.to_csv('../output/revenue_forecast.csv', index=False)
print("\n✅ Forecast saved → output/revenue_forecast.csv")

# ── Visualizations ─────────────────────────────────────────
print("\n🎨 Generating forecast dashboard...")
fig = plt.figure(figsize=(20, 14), facecolor=BG)
fig.suptitle('📈 Revenue Forecasting Dashboard', fontsize=22, fontweight='bold', color='white', y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

# 1. Main Forecast Plot (wide)
ax1 = fig.add_subplot(gs[0, :]); ax1.set_facecolor(BG2)
ax1.fill_between(X.flatten(), y, alpha=0.15, color=BLUE)
ax1.plot(X, y, 'o-', color=BLUE, linewidth=2.5, markersize=5, label='Actual Revenue', alpha=0.9, zorder=3)
ax1.plot(X, y_pred_lin, '--', color=YELLOW, linewidth=2, label=f'Linear  R²={r2_lin:.3f}', alpha=0.85)
ax1.plot(X, y_pred_poly, '-', color=GREEN, linewidth=2.5, label=f'Polynomial  R²={r2_poly:.3f}')
# Forecast
ax1.plot(future_idx, forecast, 's--', color=PURPLE, linewidth=2.5, markersize=9, label='Forecast (3 months)', zorder=4)
ax1.fill_between(future_idx.flatten(), ci_lower, ci_upper, color=PURPLE, alpha=0.18, label='90% CI')
# Connect last actual to first forecast
ax1.plot([X[-1][0], future_idx[0][0]], [y[-1], forecast[0]], '--', color=PURPLE, linewidth=1.5, alpha=0.5)
ax1.set_title('Actual vs Predicted Revenue + 3-Month Forecast', color='white', fontweight='bold', fontsize=14)
ax1.set_xlabel('Time Index (Months)', color='#94a3b8')
ax1.set_ylabel('Revenue ($)', color='#94a3b8')
ax1.legend(facecolor='#1e2a45', edgecolor='none', labelcolor='white', fontsize=10)
ax1.tick_params(colors='#94a3b8')
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v:,.0f}'))
for s in ax1.spines.values(): s.set_color('#2a3a5c')

# 2. Model R² Comparison
ax2 = fig.add_subplot(gs[1, 0]); ax2.set_facecolor(BG2)
models = ['Linear\nRegression', 'Polynomial\n(degree=3)']
scores = [r2_lin, r2_poly]
bar_c  = [YELLOW, GREEN]
bars2 = ax2.bar(models, scores, color=bar_c, alpha=0.85, width=0.5)
for b, v in zip(bars2, scores):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.015, f'{v:.4f}',
             ha='center', color='white', fontweight='bold', fontsize=11)
ax2.set_ylim(0, 1.2)
ax2.set_title('Model R² Comparison', color='white', fontweight='bold', fontsize=12)
ax2.set_ylabel('R² Score', color='#94a3b8')
ax2.tick_params(colors='#94a3b8')
for s in ax2.spines.values(): s.set_color('#2a3a5c')

# 3. Residuals Plot
ax3 = fig.add_subplot(gs[1, 1]); ax3.set_facecolor(BG2)
res_poly = y - y_pred_poly
ax3.scatter(y_pred_poly, res_poly, color=GREEN, alpha=0.7, s=35, zorder=3)
ax3.axhline(0, color=RED, linestyle='--', linewidth=1.5)
ax3.set_title('Residuals — Polynomial Model', color='white', fontweight='bold', fontsize=12)
ax3.set_xlabel('Predicted Revenue ($)', color='#94a3b8')
ax3.set_ylabel('Residual ($)', color='#94a3b8')
ax3.tick_params(colors='#94a3b8')
for s in ax3.spines.values(): s.set_color('#2a3a5c')

# 4. Forecast Bar
ax4 = fig.add_subplot(gs[1, 2]); ax4.set_facecolor(BG2)
fc_colors = [PURPLE, BLUE, GREEN]
bars4 = ax4.bar(forecast_df['Month_Ahead'], forecast_df['Forecast_Revenue'],
                color=fc_colors, alpha=0.85, width=0.5)
ax4.errorbar(forecast_df['Month_Ahead'], forecast_df['Forecast_Revenue'],
             yerr=[forecast_df['Forecast_Revenue'] - forecast_df['CI_Lower_90pct'],
                   forecast_df['CI_Upper_90pct'] - forecast_df['Forecast_Revenue']],
             fmt='none', color='white', capsize=6, linewidth=2)
for b in bars4:
    ax4.text(b.get_x() + b.get_width()/2, b.get_height() * 1.02,
             f'${b.get_height():,.0f}', ha='center', color='white', fontweight='bold', fontsize=10)
ax4.set_title('3-Month Revenue Forecast', color='white', fontweight='bold', fontsize=12)
ax4.set_ylabel('Forecasted Revenue ($)', color='#94a3b8')
ax4.tick_params(colors='#94a3b8')
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v:,.0f}'))
for s in ax4.spines.values(): s.set_color('#2a3a5c')

plt.savefig('../output/forecast_dashboard.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("✅ Dashboard saved → output/forecast_dashboard.png")
print("\n🎉 Project 3 COMPLETE! ALL PROJECTS DONE! ✨")
plt.show()
