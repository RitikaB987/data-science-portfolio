# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import os

print("=" * 55)
print("  PROJECT 1 — STEP 3: DASHBOARD")
print("=" * 55)

# ── Style ───────────────────────────────────────────────────
plt.style.use('dark_background')
BG     = '#0a0a12'
BG2    = '#11111e'
PURPLE = '#6C63FF'
GREEN  = '#34D399'
BLUE   = '#38BDF8'
YELLOW = '#FBBF24'
PINK   = '#F472B6'
RED    = '#F87171'

df = pd.read_csv('../output/sales_cleaned.csv', parse_dates=['Order Date'])
os.makedirs('../output', exist_ok=True)
print(f"✅ Loaded {len(df):,} rows\n")

fig = plt.figure(figsize=(20, 14), facecolor=BG)
fig.suptitle('📊 Retail Sales Analysis Dashboard', fontsize=24,
             fontweight='bold', color='white', y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.4)

# ── Plot 1: Monthly Revenue Trend (full width) ─────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor(BG2)
monthly = df.groupby(['Year', 'Month'])['Sales'].sum().reset_index()
monthly['Period'] = monthly['Year'].astype(str) + '-' + monthly['Month'].astype(str).str.zfill(2)
x = range(len(monthly))
ax1.fill_between(x, monthly['Sales'], alpha=0.25, color=PURPLE)
ax1.plot(x, monthly['Sales'], color=PURPLE, linewidth=2.5, marker='o', markersize=5)
ax1.set_title('Monthly Revenue Trend', color='white', fontsize=13, fontweight='bold', pad=10)
ax1.set_xticks(x)
ax1.set_xticklabels(monthly['Period'], rotation=45, fontsize=8, color='#94a3b8')
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v:,.0f}'))
ax1.tick_params(colors='#94a3b8')
for spine in ax1.spines.values(): spine.set_color('#2a3a5c')

# ── Plot 2: Top 10 Products ────────────────────────────────
ax2 = fig.add_subplot(gs[1, :2])
ax2.set_facecolor(BG2)
top10 = df.groupby('Product Name')['Sales'].sum().nlargest(10).reset_index()
colors_bar = [GREEN if i < 3 else BLUE for i in range(10)]
bars = ax2.barh(top10['Product Name'].str[:28], top10['Sales'], color=colors_bar, alpha=0.85)
ax2.set_title('Top 10 Products by Revenue', color='white', fontsize=12, fontweight='bold')
ax2.invert_yaxis()
ax2.tick_params(colors='#94a3b8', labelsize=9)
ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v:,.0f}'))
for spine in ax2.spines.values(): spine.set_color('#2a3a5c')

# ── Plot 3: Category Pie ───────────────────────────────────
ax3 = fig.add_subplot(gs[1, 2])
ax3.set_facecolor(BG2)
cat = df.groupby('Category')['Sales'].sum()
wedges, texts, autotexts = ax3.pie(
    cat, labels=cat.index, autopct='%1.1f%%',
    colors=[PURPLE, GREEN, BLUE], startangle=90,
    wedgeprops=dict(edgecolor=BG, linewidth=2)
)
for t in texts + autotexts: t.set_color('white')
ax3.set_title('Sales by Category', color='white', fontsize=12, fontweight='bold')

# ── Plot 4: Region Bar ─────────────────────────────────────
ax4 = fig.add_subplot(gs[2, 0])
ax4.set_facecolor(BG2)
region = df.groupby('Region')['Sales'].sum().sort_values(ascending=False)
region_colors = [PURPLE, BLUE, GREEN, YELLOW]
ax4.bar(region.index, region.values, color=region_colors, alpha=0.85, width=0.6)
ax4.set_title('Revenue by Region', color='white', fontsize=12, fontweight='bold')
ax4.tick_params(colors='#94a3b8')
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v:,.0f}'))
for spine in ax4.spines.values(): spine.set_color('#2a3a5c')

# ── Plot 5: Sales vs Profit Scatter ───────────────────────
ax5 = fig.add_subplot(gs[2, 1])
ax5.set_facecolor(BG2)
profitable = df[df['Profit'] >= 0]
loss = df[df['Profit'] < 0]
ax5.scatter(profitable['Sales'], profitable['Profit'], alpha=0.4, c=GREEN, s=12, label='Profit')
ax5.scatter(loss['Sales'], loss['Profit'], alpha=0.5, c=RED, s=12, label='Loss')
ax5.axhline(0, color='#64748b', linestyle='--', alpha=0.6)
ax5.set_title('Sales vs Profit', color='white', fontsize=12, fontweight='bold')
ax5.set_xlabel('Sales ($)', color='#94a3b8', fontsize=9)
ax5.set_ylabel('Profit ($)', color='#94a3b8', fontsize=9)
ax5.legend(facecolor='#1e2a45', edgecolor='none', labelcolor='white', fontsize=9)
ax5.tick_params(colors='#94a3b8')
for spine in ax5.spines.values(): spine.set_color('#2a3a5c')

# ── Plot 6: Discount Impact ────────────────────────────────
ax6 = fig.add_subplot(gs[2, 2])
ax6.set_facecolor(BG2)
disc_bins = pd.cut(df['Discount'],
    bins=[-0.01, 0, 0.1, 0.2, 0.3, 1.0],
    labels=['0%', '1-10%', '11-20%', '21-30%', '>30%'])
disc_profit = df.groupby(disc_bins, observed=True)['Profit'].mean()
bar_colors = [GREEN if v > 0 else RED for v in disc_profit.values]
ax6.bar(disc_profit.index, disc_profit.values, color=bar_colors, alpha=0.85)
ax6.axhline(0, color='#64748b', linestyle='--', alpha=0.6)
ax6.set_title('Avg Profit by Discount %', color='white', fontsize=12, fontweight='bold')
ax6.set_xlabel('Discount Range', color='#94a3b8', fontsize=9)
ax6.set_ylabel('Avg Profit ($)', color='#94a3b8', fontsize=9)
ax6.tick_params(colors='#94a3b8')
for spine in ax6.spines.values(): spine.set_color('#2a3a5c')

plt.savefig('../output/sales_dashboard.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("✅ Dashboard saved → output/sales_dashboard.png")
print("✅ Project 1 COMPLETE! ✨\n")
plt.show()
