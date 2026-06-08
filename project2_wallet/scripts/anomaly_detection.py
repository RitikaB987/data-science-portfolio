# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings, os
warnings.filterwarnings('ignore')

print("=" * 55)
print("  PROJECT 2 — STEP 2: ANOMALY DETECTION & SEGMENTATION")
print("=" * 55)

BG     = '#0a0a12'
BG2    = '#11111e'
PURPLE = '#6C63FF'
RED    = '#F87171'
GREEN  = '#34D399'
BLUE   = '#38BDF8'
YELLOW = '#FBBF24'
PINK   = '#F472B6'
plt.style.use('dark_background')
os.makedirs('../output', exist_ok=True)

print("🔄 Loading transaction data...")
df = pd.read_csv('../data/ewallet_transactions.csv', parse_dates=['date'])
print(f"✅ Loaded {len(df):,} transactions\n")

# ── Feature Engineering ────────────────────────────────────
df['day_of_week'] = df['date'].dt.dayofweek
df['is_weekend']  = (df['day_of_week'] >= 5).astype(int)
df['is_night']    = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
df['log_amount']  = np.log1p(df['amount'])
df['is_foreign']  = (df['ip_country'] == 'Other').astype(int)

# ── Per-User Aggregates ────────────────────────────────────
print("📊 Computing user-level features...")
user_stats = df.groupby('user_id').agg(
    avg_txn_amount  = ('amount',         'mean'),
    max_txn_amount  = ('amount',         'max'),
    std_txn_amount  = ('amount',         'std'),
    total_txns      = ('transaction_id', 'count'),
    night_txn_pct   = ('is_night',       'mean'),
    weekend_pct     = ('is_weekend',     'mean'),
    failed_pct      = ('status',         lambda x: (x=='Failed').mean()),
    unique_merch    = ('merchant',       'nunique'),
    foreign_pct     = ('is_foreign',     'mean'),
    avg_log_amount  = ('log_amount',     'mean'),
).reset_index().fillna(0)

# ── Isolation Forest ───────────────────────────────────────
print("🤖 Running Isolation Forest...")
features = ['avg_txn_amount', 'max_txn_amount', 'std_txn_amount',
            'total_txns', 'night_txn_pct', 'failed_pct', 'foreign_pct']
scaler = StandardScaler()
X = scaler.fit_transform(user_stats[features])

clf = IsolationForest(contamination=0.05, random_state=42, n_estimators=200)
user_stats['anomaly_label'] = clf.fit_predict(X)
user_stats['is_anomalous']  = (user_stats['anomaly_label'] == -1)
user_stats['anomaly_score'] = clf.score_samples(X)

anomalies = user_stats[user_stats['is_anomalous']]
normal    = user_stats[~user_stats['is_anomalous']]

print(f"\n🚨 ANOMALY DETECTION RESULTS:")
print(f"   Total users     : {len(user_stats):,}")
print(f"   Anomalous users : {len(anomalies):,} ({len(anomalies)/len(user_stats)*100:.1f}%)")
print(f"   Normal users    : {len(normal):,}")
print(f"   Avg anomaly txn : ₹{anomalies['avg_txn_amount'].mean():,.2f}")
print(f"   Avg night txn % : {anomalies['night_txn_pct'].mean()*100:.1f}%")
print(f"   Avg failed %    : {anomalies['failed_pct'].mean()*100:.1f}%\n")

# ── K-Means Segmentation ───────────────────────────────────
print("🔵 Running K-Means Clustering (k=4)...")
seg_features = ['avg_txn_amount', 'total_txns', 'night_txn_pct', 'failed_pct', 'unique_merch']
X_seg = scaler.fit_transform(normal[seg_features])

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
normal = normal.copy()
normal['cluster'] = kmeans.fit_predict(X_seg)

# ── Label clusters by avg spend ───────────────────────────
cluster_means = normal.groupby('cluster')['avg_txn_amount'].mean().sort_values()
label_map = {
    cluster_means.index[0]: 'Casual',
    cluster_means.index[1]: 'Regular',
    cluster_means.index[2]: 'Power User',
    cluster_means.index[3]: 'High Value'
}
normal['segment'] = normal['cluster'].map(label_map)

print("\n👥 USER SEGMENTS:")
seg_summary = normal.groupby('segment').agg(
    Users       = ('user_id', 'count'),
    Avg_Amount  = ('avg_txn_amount', lambda x: round(x.mean(), 2)),
    Avg_Txns    = ('total_txns', lambda x: round(x.mean(), 1)),
    Night_Pct   = ('night_txn_pct', lambda x: f"{x.mean()*100:.1f}%")
).reindex(['Casual','Regular','Power User','High Value'])
print(seg_summary.to_string())

# ── Save results ───────────────────────────────────────────
user_stats.to_csv('../output/user_anomalies.csv', index=False)
normal.to_csv('../output/user_segments.csv', index=False)

# ── Visualizations ─────────────────────────────────────────
print("\n🎨 Generating visualizations...")
fig = plt.figure(figsize=(20, 14), facecolor=BG)
fig.suptitle('💳 E-Wallet Transaction Analysis', fontsize=22, fontweight='bold', color='white', y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

# 1. Anomaly Scatter
ax1 = fig.add_subplot(gs[0, :2]); ax1.set_facecolor(BG2)
ax1.scatter(normal['avg_txn_amount'], normal['night_txn_pct'],
            c=BLUE, alpha=0.35, s=18, label='Normal Users', zorder=2)
ax1.scatter(anomalies['avg_txn_amount'], anomalies['night_txn_pct'],
            c=RED, alpha=0.85, s=55, label='🚨 Anomaly', marker='X', zorder=3)
ax1.set_xlabel('Avg Transaction Amount (₹)', color='#94a3b8')
ax1.set_ylabel('Night Transaction Ratio', color='#94a3b8')
ax1.set_title('Anomaly Detection — Isolation Forest', color='white', fontweight='bold', fontsize=13)
ax1.legend(facecolor='#1e2a45', edgecolor='none', labelcolor='white')
ax1.tick_params(colors='#94a3b8')
for s in ax1.spines.values(): s.set_color('#2a3a5c')

# 2. User Segments Pie
ax2 = fig.add_subplot(gs[0, 2]); ax2.set_facecolor(BG2)
seg_counts = normal['segment'].value_counts().reindex(['Casual','Regular','Power User','High Value'])
wedges, texts, auto = ax2.pie(seg_counts, labels=seg_counts.index, autopct='%1.1f%%',
    colors=[BLUE, GREEN, YELLOW, PURPLE], startangle=90,
    wedgeprops=dict(edgecolor=BG, linewidth=2))
for t in texts + auto: t.set_color('white')
ax2.set_title('User Segments (K-Means)', color='white', fontweight='bold', fontsize=13)

# 3. Category Volume
ax3 = fig.add_subplot(gs[1, 0]); ax3.set_facecolor(BG2)
cat_vol = df.groupby('category')['amount'].sum().sort_values()
bar_colors = [PURPLE, BLUE, GREEN, YELLOW, PINK, '#FB923C', RED]
ax3.barh(cat_vol.index, cat_vol.values, color=bar_colors, alpha=0.85)
ax3.set_title('Transaction Volume by Category', color='white', fontweight='bold', fontsize=12)
ax3.tick_params(colors='#94a3b8')
ax3.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'₹{v/1e6:.1f}M'))
for s in ax3.spines.values(): s.set_color('#2a3a5c')

# 4. Hourly Pattern
ax4 = fig.add_subplot(gs[1, 1]); ax4.set_facecolor(BG2)
hourly = df.groupby('hour')['transaction_id'].count()
ax4.bar(hourly.index, hourly.values, color=GREEN, alpha=0.75, width=0.85)
ax4.axvspan(-0.5, 4.5, alpha=0.12, color=RED, label='Suspicious (0-4 AM)')
ax4.axvspan(21.5, 23.5, alpha=0.12, color=RED)
ax4.set_xlabel('Hour of Day', color='#94a3b8')
ax4.set_ylabel('Transactions', color='#94a3b8')
ax4.set_title('Transaction Volume by Hour', color='white', fontweight='bold', fontsize=12)
ax4.legend(facecolor='#1e2a45', edgecolor='none', labelcolor='white', fontsize=9)
ax4.tick_params(colors='#94a3b8')
for s in ax4.spines.values(): s.set_color('#2a3a5c')

# 5. Segment Avg Amount
ax5 = fig.add_subplot(gs[1, 2]); ax5.set_facecolor(BG2)
seg_amounts = normal.groupby('segment')['avg_txn_amount'].mean().reindex(['Casual','Regular','Power User','High Value'])
seg_bar_colors = [BLUE, GREEN, YELLOW, PURPLE]
bars5 = ax5.bar(seg_amounts.index, seg_amounts.values, color=seg_bar_colors, alpha=0.85)
for b in bars5:
    ax5.text(b.get_x() + b.get_width()/2, b.get_height() + 20,
             f'₹{b.get_height():,.0f}', ha='center', color='white', fontweight='bold', fontsize=10)
ax5.set_title('Avg Spend by User Segment', color='white', fontweight='bold', fontsize=12)
ax5.set_ylabel('Avg Transaction Amount (₹)', color='#94a3b8')
ax5.tick_params(colors='#94a3b8')
for s in ax5.spines.values(): s.set_color('#2a3a5c')

plt.savefig('../output/wallet_analysis.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("✅ Saved → output/wallet_analysis.png")
print("✅ Project 2 COMPLETE! ✨\n")
plt.show()
