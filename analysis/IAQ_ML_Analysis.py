# Indoor Air Quality ML Analysis Pipeline

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time as time_module
from pathlib import Path
warnings.filterwarnings('ignore')

from scipy import stats
from scipy.stats import pearsonr, spearmanr

from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    average_precision_score, roc_auc_score,
    f1_score, precision_score, recall_score
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    RandomForestClassifier
)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize
from sklearn.multioutput import MultiOutputRegressor
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.inspection import permutation_importance

from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import pickle

print("All imports successful.")


# Data loading

DATA_PATH = Path("data/IAQ_Classification_Subset.csv")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "IAQ_Classification_Subset.csv not found. "
        "Place it in the data/ directory."
    )

df = pd.read_csv(DATA_PATH)
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)

print(f"Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Date range: {df['Timestamp'].iloc[0]} to {df['Timestamp'].iloc[-1]}")
print(f"Duration: {(df['Timestamp'].iloc[-1] - df['Timestamp'].iloc[0]).days} days")

if 'Prediction' in df.columns:
    df.drop(columns=['Prediction'], inplace=True)
before = len(df)
df.dropna(subset=['PM2.5'], inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"Final dataset after cleaning: {len(df):,} rows")

df_raw = df.copy()


# Chronological split

SPLIT_RATIO = 0.80
split_idx = int(len(df) * SPLIT_RATIO)
print(f"Train rows: {split_idx:,} | Test rows: {len(df)-split_idx:,}")


# Training-period outlier capping

print("\n=== Outlier Capping (3xIQR from TRAINING period only) ===")

cap_cols = ['PM2.5', 'TVOC (ppb)', 'eCO2 (ppm)', 'VOC Index', 'PPM',
            'Gas Resistance (Ohms)']
cap_bounds = {}
cap_summary = []
df_train_raw = df.iloc[:split_idx]

for col in cap_cols:
    Q1 = df_train_raw[col].quantile(0.25)
    Q3 = df_train_raw[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 3.0 * IQR
    upper = Q3 + 3.0 * IQR
    cap_bounds[col] = (lower, upper)

    n_below_train = (df.iloc[:split_idx][col] < lower).sum()
    n_above_train = (df.iloc[:split_idx][col] > upper).sum()
    n_below_test = (df.iloc[split_idx:][col] < lower).sum()
    n_above_test = (df.iloc[split_idx:][col] > upper).sum()

    df[col] = df[col].clip(lower=lower, upper=upper)

    cap_summary.append({
        'Feature': col,
        'Lower Cap': round(lower, 2),
        'Upper Cap': round(upper, 2),
        'Train capped': n_below_train + n_above_train,
        'Test capped': n_below_test + n_above_test,
    })
    print(f"  {col}: caps=[{lower:.1f}, {upper:.1f}] "
          f"train_capped={n_below_train+n_above_train} "
          f"test_capped={n_below_test+n_above_test}")

print()
print(pd.DataFrame(cap_summary).to_string(index=False))


# Diurnal patterns — revised publication figure (Fig. 3)

print('\n=== Diurnal IAQ Pattern Analysis ===')
df['hour'] = df['Timestamp'].dt.hour
df['date'] = df['Timestamp'].dt.date
df_raw['hour'] = df_raw['Timestamp'].dt.hour
df_raw['date'] = df_raw['Timestamp'].dt.date

hourly = df_raw.groupby('hour')[
    ['TVOC (ppb)', 'eCO2 (ppm)', 'VOC Index', 'PPM']
].mean()

# These are time-window means, not mathematical peak/trough extrema.
active_hours = df_raw[df_raw['hour'].between(8, 18)]
predawn_hours = df_raw[df_raw['hour'].between(1, 6)]

tvoc_active_mean = active_hours['TVOC (ppb)'].mean()
tvoc_predawn_mean = predawn_hours['TVOC (ppb)'].mean()
tvoc_ratio = tvoc_active_mean / tvoc_predawn_mean

# Publication-facing labels only; analytical column names remain unchanged.
FIG_LABELS = {
    'Temperature (C)': 'Temperature (°C)',
    'Humidity (%)': 'Humidity (%)',
    'Gas Resistance (kOhm)': 'Gas Resistance (kΩ)',
    'TVOC (ppb)': 'TVOC (ppb)',
    'eCO2 (ppm)': 'eCO₂ (ppm)',
    'VOC Index': 'VOC Index',
    'PPM': 'MQ-135 relative PPM indicator',
}

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))
axes = axes.flatten()

cols = ['TVOC (ppb)', 'eCO2 (ppm)', 'VOC Index', 'PPM']
panel_titles = [
    'SGP30 TVOC',
    'SGP30 eCO₂',
    'SGP40 VOC Index',
    'MQ-135 Relative PPM Indicator'
]
ylabels = [
    'TVOC (ppb)',
    'eCO₂ (ppm)',
    'VOC Index',
    'Relative PPM indicator'
]
colors = ['#e74c3c', '#3498db', '#e67e22', '#2ecc71']

for ax, col, panel_title, ylabel, color in zip(
        axes, cols, panel_titles, ylabels, colors):
    ax.plot(
        hourly.index, hourly[col],
        color=color, linewidth=2.0,
        marker='o', markersize=4
    )
    ax.axvspan(
        8, 18, alpha=0.12, color='#f39c12',
        label='Laboratory active hours (08:00–18:00)'
    )
    ax.set_xlabel('Hour of day')
    ax.set_ylabel(ylabel)
    ax.set_title(panel_title)
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

fig.suptitle(
    'Mean Hourly Sensor Outputs Across the 8-Day Deployment\n'
    f'TVOC active-hours/pre-dawn mean ratio = {tvoc_ratio:.2f}× '
    '(08:00–18:00 vs 01:00–06:00)',
    fontsize=12
)
fig.tight_layout(rect=[0, 0, 1, 0.94])

fig.savefig('fig_diurnal_patterns.png', dpi=600, bbox_inches='tight')
fig.savefig('fig_diurnal_patterns.pdf', bbox_inches='tight')
plt.show()

print('\nLaboratory active-hours vs pre-dawn time-window means:')
for col in ['TVOC (ppb)', 'eCO2 (ppm)', 'VOC Index']:
    active_mean = active_hours[col].mean()
    predawn_mean = predawn_hours[col].mean()
    print(
        f'  {FIG_LABELS[col]:<28} '
        f'Active={active_mean:.1f}  '
        f'Pre-dawn={predawn_mean:.1f}  '
        f'Ratio={active_mean/predawn_mean:.2f}×  '
        f'Diff={((active_mean-predawn_mean)/predawn_mean*100):+.1f}%'
    )

print(
    f'\nTVOC active-hours mean = {tvoc_active_mean:.1f} ppb; '
    f'pre-dawn mean = {tvoc_predawn_mean:.1f} ppb; '
    f'ratio = {tvoc_ratio:.2f}×'
)
print('Saved: fig_diurnal_patterns.png and fig_diurnal_patterns.pdf')

# Sensor temporal patterns

print("\n=== Sensor Temporal Response Patterns -- 8-Day Deployment ===")
daily = df_raw.groupby('date')[
    ['Gas Resistance (Ohms)', 'TVOC (ppb)', 'eCO2 (ppm)', 'PPM', 'VOC Index']
].mean()
daily['Gas Resistance (kOhm)'] = daily['Gas Resistance (Ohms)'] / 1000

print(daily[['Gas Resistance (kOhm)', 'TVOC (ppb)',
             'eCO2 (ppm)', 'PPM']].round(1).to_string())

gas_first = daily['Gas Resistance (kOhm)'].iloc[0]
gas_last = daily['Gas Resistance (kOhm)'].iloc[-1]
ppm_first = daily['PPM'].iloc[0]
ppm_last = daily['PPM'].iloc[-1]

print(f"\nGas Resistance: {daily.index[0]} = {gas_first:.0f} kOhm -> "
      f"{daily.index[-1]} = {gas_last:.0f} kOhm "
      f"({((gas_last-gas_first)/gas_first*100):+.1f}%)")
print(f"MQ-135 PPM: {daily.index[0]} = {ppm_first:.0f} -> "
      f"{daily.index[-1]} = {ppm_last:.0f} "
      f"({((ppm_last-ppm_first)/ppm_first*100):+.1f}%)")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
daily['Gas Resistance (kOhm)'].plot(
    ax=axes[0], marker='o', color='#e67e22', linewidth=2)
axes[0].set_title("Gas Resistance -- Temporal Pattern (BME688)\n"
                  "Increasing trend over deployment period")
axes[0].set_ylabel("Gas Resistance (kOhm)")
axes[0].set_xlabel("Date")
axes[0].grid(True, alpha=0.3)

daily['PPM'].plot(ax=axes[1], marker='o', color='#9b59b6', linewidth=2)
axes[1].set_title("MQ-135 PPM -- Temporal Pattern\n"
                  "Strong overall decline; relative indicator only")
axes[1].set_ylabel("PPM")
axes[1].set_xlabel("Date")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("fig_sensor_drift.png", dpi=150)
plt.show()
print("Saved: fig_sensor_drift.png")


# Descriptive statistics

print("\n=== Post-Cleaning Descriptive Statistics ===")
sensor_cols = ['Temperature (C)', 'Humidity (%)', 'Pressure (hPa)',
               'Gas Resistance (Ohms)', 'PM2.5', 'TVOC (ppb)',
               'eCO2 (ppm)', 'VOC Index', 'PPM']
print(df[sensor_cols].describe().T.round(3).to_string())


# Cross-sensor consistency

print("\n=== Cross-Sensor Consistency Validation ===")
df_raw_train = pd.read_csv(DATA_PATH)
df_raw_train['Timestamp'] = pd.to_datetime(df_raw_train['Timestamp'])
df_raw_train = df_raw_train.sort_values('Timestamp').reset_index(drop=True)
df_raw_train.dropna(subset=['PM2.5'], inplace=True)
df_raw_train = df_raw_train.iloc[:split_idx]

print(f"{'TVOC Threshold':>22}  {'N rows':>8}  "
      f"{'VOC Index ratio':>16}  {'eCO2 ratio':>12}  {'PPM ratio':>10}")

for pct in [75, 90]:
    thresh = df_raw_train['TVOC (ppb)'].quantile(pct / 100)
    high_tvoc = df_raw[df_raw['TVOC (ppb)'] >= thresh]
    if len(high_tvoc) == 0:
        print(f"  >=P{pct} ({thresh:.0f} ppb): 0 rows -- threshold equals cap, skipping")
        continue
    vi_r = high_tvoc['VOC Index'].mean() / df_raw['VOC Index'].mean()
    co2_r = high_tvoc['eCO2 (ppm)'].mean() / df_raw['eCO2 (ppm)'].mean()
    ppm_r = high_tvoc['PPM'].mean() / df_raw['PPM'].mean()
    print(f"  >=P{pct} ({thresh:.0f} ppb): "
          f"{len(high_tvoc):>8,}  "
          f"{vi_r:>14.2f}x  {co2_r:>10.2f}x  {ppm_r:>8.2f}x")


# Correlation matrix

plt.figure(figsize=(10, 8))
corr_all = df[sensor_cols].corr(method='pearson')
sns.heatmap(corr_all, annot=True, cmap='coolwarm', fmt='.2f',
            square=True, linewidths=0.5)
plt.title("Pearson Correlation Matrix -- All Sensor Channels", fontsize=13)
plt.tight_layout()
plt.savefig("fig_correlation_matrix.png", dpi=150)
plt.show()

corr_train = df.iloc[:split_idx][sensor_cols].corr(method='pearson')

print("\n=== Correlation-Based Regression Target Selection ===")
potential = ['PM2.5', 'TVOC (ppb)', 'eCO2 (ppm)']
feat_corr = ['Temperature (C)', 'Humidity (%)',
             'Gas Resistance (Ohms)', 'VOC Index', 'PPM']
for target in potential:
    mc = corr_train.loc[target, feat_corr].abs().max()
    bf = corr_train.loc[target, feat_corr].abs().idxmax()
    print(f"  {target:<15}: max r={mc:.2f} (with {bf})")
print("  (correlations computed from training period only)")


# Features and targets

df['Gas Resistance (kOhm)'] = df['Gas Resistance (Ohms)'] / 1000

FEATURES = ['Temperature (C)', 'Humidity (%)',
            'Gas Resistance (kOhm)', 'VOC Index', 'PPM']
REGRESSION_TARGETS = ['TVOC (ppb)', 'eCO2 (ppm)']
SCORING_COLS = ['PM2.5', 'TVOC (ppb)', 'eCO2 (ppm)', 'VOC Index', 'PPM']

print(f"Features ({len(FEATURES)}): {FEATURES}")
print(f"Regression targets: {REGRESSION_TARGETS}")

X = df[FEATURES]
X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]

print(f"\nTrain: {len(X_train):,} rows ({df['Timestamp'].iloc[0]} "
      f"to {df['Timestamp'].iloc[split_idx-1]})")
print(f"Test:  {len(X_test):,} rows ({df['Timestamp'].iloc[split_idx]} "
      f"to {df['Timestamp'].iloc[-1]})")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)


# Temporal autocorrelation

print("\n=== Temporal Autocorrelation ===")
lag_map = {'5 sec (lag-1)': 1, '1 min (lag-12)': 12,
           '10 min (lag-120)': 120, '1 hr (lag-720)': 720}

header = f"{'Feature':<20}" + "".join(f"  {k:>20}" for k in lag_map)
print(header)

for col in ['TVOC (ppb)', 'eCO2 (ppm)', 'VOC Index', 'PPM']:
    row_str = f"{col:<20}"
    for lag in lag_map.values():
        r, _ = pearsonr(df[col].iloc[:-lag], df[col].iloc[lag:])
        row_str += f"  {r:>20.3f}"
    print(row_str)


# IAQ labeling

print("\n=== IAQ Labeling Strategy Comparison ===")

def classify_original(row):
    if row['PM2.5'] > 100 or row['TVOC (ppb)'] > 1000 or \
       row['eCO2 (ppm)'] > 2000 or row['VOC Index'] > 250 or row['PPM'] > 30:
        return 'Unhealthy'
    s = 0
    s += 2 if row['PM2.5'] > 35 else 1 if row['PM2.5'] > 12 else 0
    s += 2 if row['TVOC (ppb)'] > 300 else 1 if row['TVOC (ppb)'] > 150 else 0
    s += 2 if row['eCO2 (ppm)'] > 1000 else 1 if row['eCO2 (ppm)'] > 800 else 0
    s += 2 if row['VOC Index'] > 150 else 1 if row['VOC Index'] > 100 else 0
    s += 2 if row['PPM'] > 10 else 1 if row['PPM'] > 3 else 0
    return 'Moderate' if s >= 6 else 'Good'


def classify_strict(row):
    s = 0
    s += 2 if row['PM2.5'] > 35 else 1 if row['PM2.5'] > 12 else 0
    s += 2 if row['TVOC (ppb)'] > 660 else 1 if row['TVOC (ppb)'] > 220 else 0
    s += 2 if row['eCO2 (ppm)'] > 1500 else 1 if row['eCO2 (ppm)'] > 800 else 0
    s += 2 if row['VOC Index'] > 200 else 1 if row['VOC Index'] > 100 else 0
    s += 2 if row['PPM'] > 500 else 1 if row['PPM'] > 350 else 0
    if s >= 6:
        return 'Unhealthy'
    elif s >= 3:
        return 'Moderate'
    else:
        return 'Good'


def classify_hybrid(row):
    s = 0
    s += 2 if row['PM2.5'] > 35 else 1 if row['PM2.5'] > 12 else 0
    s += 2 if row['TVOC (ppb)'] > 660 else 1 if row['TVOC (ppb)'] > 220 else 0
    s += 2 if row['eCO2 (ppm)'] > 1000 else 1 if row['eCO2 (ppm)'] > 600 else 0
    s += 2 if row['VOC Index'] > 200 else 1 if row['VOC Index'] > 100 else 0
    s += 2 if row['PPM'] > 450 else 1 if row['PPM'] > 300 else 0
    if s >= 5:
        return 'Unhealthy'
    elif s >= 2:
        return 'Moderate'
    else:
        return 'Good'


df['label_original'] = df_raw.apply(classify_original, axis=1)
df['label_strict'] = df_raw.apply(classify_strict, axis=1)
df['IAQ Label'] = df_raw.apply(classify_hybrid, axis=1)

print("Original:", dict(df['label_original'].value_counts()))
print("Strict:", dict(df['label_strict'].value_counts()))
print("Hybrid:", dict(df['IAQ Label'].value_counts()))

df['iaq_score'] = df_raw.apply(lambda r:
    (2 if r['PM2.5'] > 35 else 1 if r['PM2.5'] > 12 else 0) +
    (2 if r['TVOC (ppb)'] > 660 else 1 if r['TVOC (ppb)'] > 220 else 0) +
    (2 if r['eCO2 (ppm)'] > 1000 else 1 if r['eCO2 (ppm)'] > 600 else 0) +
    (2 if r['VOC Index'] > 200 else 1 if r['VOC Index'] > 100 else 0) +
    (2 if r['PPM'] > 450 else 1 if r['PPM'] > 300 else 0), axis=1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sc = df['iaq_score'].value_counts().sort_index()
cols_bar = ['#2ecc71' if s <= 1 else '#f39c12' if s <= 4 else '#e74c3c'
            for s in sc.index]
axes[0].bar(sc.index, sc.values, color=cols_bar, edgecolor='white')
axes[0].axvline(1.5, color='#2ecc71', linestyle='--', lw=1.5, label='Good/Moderate')
axes[0].axvline(4.5, color='#e74c3c', linestyle='--', lw=1.5, label='Moderate/Unhealthy')
axes[0].set_xlabel("Composite IAQ Score (0-10)")
axes[0].set_ylabel("Observations")
axes[0].set_title("Score Distribution with Class Boundaries")
axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3, axis='y')

approaches = ['Original\nRule-Based', 'Fixed\nEPA/WHO',
              'Hybrid\nStd-Informed\n(Chosen)']

def class_pcts(series):
    p = series.value_counts(normalize=True) * 100
    return p.get('Good', 0), p.get('Moderate', 0), p.get('Unhealthy', 0)


g_orig, m_orig, u_orig = class_pcts(df['label_original'])
g_str, m_str, u_str = class_pcts(df['label_strict'])
g_hyb, m_hyb, u_hyb = class_pcts(df['IAQ Label'])

g_pct = [g_orig, g_str, g_hyb]
m_pct = [m_orig, m_str, m_hyb]
u_pct = [u_orig, u_str, u_hyb]
x, w = np.arange(3), 0.25
axes[1].bar(x-w, g_pct, w, label='Good', color='#2ecc71', edgecolor='w')
axes[1].bar(x, m_pct, w, label='Moderate', color='#f39c12', edgecolor='w')
axes[1].bar(x+w, u_pct, w, label='Unhealthy', color='#e74c3c', edgecolor='w')
axes[1].set_xticks(x)
axes[1].set_xticklabels(approaches, fontsize=9)
axes[1].set_ylabel("Percentage of Dataset (%)")
axes[1].set_title("Class Distribution Across Labeling Strategies")
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3, axis='y')
plt.suptitle("IAQ Labeling Strategy Evaluation", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("fig_labeling_strategy_comparison.png", dpi=150)
plt.show()
print("Saved: fig_labeling_strategy_comparison.png")

le = LabelEncoder()
df['IAQ Encoded'] = le.fit_transform(df['IAQ Label'])
y_cls = df['IAQ Encoded']
y_cls_train = y_cls.iloc[:split_idx]
y_cls_test = y_cls.iloc[split_idx:]

print(f"\nLabel encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train_sc, y_cls_train)
print("\n=== SMOTE: Class Distribution Before -> After ===")
before = pd.Series(y_cls_train).value_counts().sort_index()
after = pd.Series(y_train_sm).value_counts().sort_index()
for i, cls in enumerate(le.classes_):
    b, a = before.get(i, 0), after.get(i, 0)
    synth = 100 * (a-b) / a if a > 0 else 0
    print(f"  {cls}: {b:,} -> {a:,} ({synth:.1f}% synthetic)")


# Regression

print("\n=== Regression Analysis ===")
reg_models = {
    "Mean Baseline": DummyRegressor(strategy='mean'),
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100,
                                             random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "XGBoost": XGBRegressor(random_state=42, verbosity=0, n_jobs=-1),
    "LightGBM": LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
}

reg_results = []
trained_reg = {}
for target in REGRESSION_TARGETS:
    y_train_r = df[target].iloc[:split_idx]
    y_test_r = df[target].iloc[split_idx:]
    print(f"\n--- Target: {target} ---")
    for name, template in reg_models.items():
        model = clone(template)
        model.fit(X_train_sc, y_train_r)
        yp = model.predict(X_test_sc)
        mae = mean_absolute_error(y_test_r, yp)
        rmse = np.sqrt(mean_squared_error(y_test_r, yp))
        r2 = r2_score(y_test_r, yp)
        reg_results.append({"Target": target, "Model": name,
                            "MAE": round(mae, 3), "RMSE": round(rmse, 3),
                            "R2": round(r2, 4)})
        print(f"  {name:<22} MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.4f}")
        trained_reg[f"{target}_{name}"] = model

reg_df = pd.DataFrame(reg_results)
print("\n=== Regression Summary ===")
print(reg_df.sort_values(['Target', 'R2'], ascending=[True, False]).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, target in zip(axes, REGRESSION_TARGETS):
    bname = reg_df[reg_df['Target'] == target].sort_values(
        'R2', ascending=False).iloc[0]['Model']
    yp = trained_reg[f"{target}_{bname}"].predict(X_test_sc)
    yt = df[target].iloc[split_idx:].reset_index(drop=True)
    N = min(300, len(yt))
    ax.plot(yt[:N].values, label='Actual', color='#2c3e50', lw=1.2)
    ax.plot(yp[:N], label='Predicted', color='#e74c3c', linestyle='--', lw=1.2)
    ax.set_title(f"{target} -- Best: {bname}")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel(target)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
plt.suptitle("Prediction vs Actual -- Best Model per Regression Target", fontsize=13)
plt.tight_layout()
plt.savefig("fig_prediction_vs_actual.png", dpi=150)
plt.show()


# Regression temporal cross-validation

print("\n=== Regression CV (TimeSeriesSplit, 5 folds; training period only) ===")
tscv_reg = TimeSeriesSplit(n_splits=5)

cv_reg_models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100,
                                           random_state=42, n_jobs=-1),
    'XGBoost': XGBRegressor(random_state=42, verbosity=0, n_jobs=-1),
    'LightGBM': LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
}

cv_reg_results = []
for target in REGRESSION_TARGETS:
    y_train_cv = df[target].iloc[:split_idx].reset_index(drop=True)
    for name, template in cv_reg_models.items():
        r2s, rmses = [], []
        for tr_idx, val_idx in tscv_reg.split(X_train):
            scaler_cv = StandardScaler()
            Xtr_cv = scaler_cv.fit_transform(X_train.iloc[tr_idx])
            Xval_cv = scaler_cv.transform(X_train.iloc[val_idx])
            model_cv = clone(template)
            model_cv.fit(Xtr_cv, y_train_cv.iloc[tr_idx])
            yp_cv = model_cv.predict(Xval_cv)
            r2s.append(r2_score(y_train_cv.iloc[val_idx], yp_cv))
            rmses.append(np.sqrt(mean_squared_error(y_train_cv.iloc[val_idx], yp_cv)))

        cv_reg_results.append({
            'Target': target,
            'Model': name,
            'R2 mean': round(np.mean(r2s), 4),
            'R2 std': round(np.std(r2s), 4),
            'RMSE mean': round(np.mean(rmses), 3),
            'RMSE std': round(np.std(rmses), 3),
        })
        print(f"  {target} | {name:<17} "
              f"R2={np.mean(r2s):.4f}+-{np.std(r2s):.4f}  "
              f"RMSE={np.mean(rmses):.3f}+-{np.std(rmses):.3f}")

cv_reg_df = pd.DataFrame(cv_reg_results)


# PM2.5 regression

print("\n=== PM2.5 Regression ===")
y_pm_tr = df['PM2.5'].iloc[:split_idx]
y_pm_te = df['PM2.5'].iloc[split_idx:]
pm25_res = []
for name, template in reg_models.items():
    model = clone(template)
    model.fit(X_train_sc, y_pm_tr)
    yp = model.predict(X_test_sc)
    pm25_res.append({
        "Model": name,
        "MAE": round(mean_absolute_error(y_pm_te, yp), 3),
        "RMSE": round(np.sqrt(mean_squared_error(y_pm_te, yp)), 3),
        "R2": round(r2_score(y_pm_te, yp), 4)
    })
    print(f"  {name:<22} MAE={pm25_res[-1]['MAE']}  R2={pm25_res[-1]['R2']}")
pm25_df = pd.DataFrame(pm25_res)
best_pm25_r2 = pm25_df['R2'].max()
print(f"Best PM2.5 R2={best_pm25_r2:.4f}")


# Regression feature importance — revised publication figure (Fig. 4)

print("\n=== Feature Importance -- Random Forest Regression ===")
imp_df = pd.DataFrame(index=FEATURES)

for target in REGRESSION_TARGETS:
    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_sc, df[target].iloc[:split_idx])
    imp_df[target] = rf.feature_importances_

print(imp_df.round(4).to_string())

feature_display = {
    'Temperature (C)': 'Temperature (°C)',
    'Humidity (%)': 'Humidity (%)',
    'Gas Resistance (kOhm)': 'Gas Resistance (kΩ)',
    'VOC Index': 'VOC Index',
    'PPM': 'MQ-135 relative PPM'
}
target_display = {
    'TVOC (ppb)': 'TVOC',
    'eCO2 (ppm)': 'eCO₂'
}

imp_plot = imp_df.rename(index=feature_display, columns=target_display)

fig, ax = plt.subplots(figsize=(9.0, 4.8))
sns.heatmap(
    imp_plot.T,
    annot=True,
    cmap='YlGnBu',
    fmt='.3f',
    linewidths=0.5,
    linecolor='white',
    cbar_kws={'label': 'Random Forest feature importance'},
    ax=ax
)
ax.set_title('Random Forest Regression Feature Importance')
ax.set_xlabel('Predictor')
ax.set_ylabel('Regression target')
ax.tick_params(axis='x', rotation=25)
ax.tick_params(axis='y', rotation=0)

fig.tight_layout()
fig.savefig('fig_feature_importance_regression.png', dpi=600, bbox_inches='tight')
fig.savefig('fig_feature_importance_regression.pdf', bbox_inches='tight')
plt.show()

print('Saved: fig_feature_importance_regression.png and .pdf')

# Multi-output regression

print("\n=== Multi-Output Regression (TVOC + eCO2 jointly) ===")
Y_train = df[REGRESSION_TARGETS].iloc[:split_idx]
Y_test = df[REGRESSION_TARGETS].iloc[split_idx:]
mo_models = {
    'Random Forest': RandomForestRegressor(random_state=42, n_jobs=-1),
    'XGBoost': MultiOutputRegressor(XGBRegressor(random_state=42,
                                                 verbosity=0, n_jobs=-1)),
    'LightGBM': MultiOutputRegressor(LGBMRegressor(random_state=42,
                                                   n_jobs=-1, verbose=-1)),
}
mo_results = []
for name, model in mo_models.items():
    model.fit(X_train_sc, Y_train)
    Yp = model.predict(X_test_sc)
    for i, target in enumerate(REGRESSION_TARGETS):
        yt = Y_test.iloc[:, i]
        yp = Yp[:, i]
        mo_results.append({
            "Model": name,
            "Target": target,
            "MAE": round(mean_absolute_error(yt, yp), 3),
            "RMSE": round(np.sqrt(mean_squared_error(yt, yp)), 3),
            "R2": round(r2_score(yt, yp), 4)
        })
        print(f"  {name} | {target}: "
              f"MAE={mo_results[-1]['MAE']}  R2={mo_results[-1]['R2']}")
mo_df = pd.DataFrame(mo_results)


# Classification

print("\n=== Classification Analysis ===")
cls_models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(eval_metric='mlogloss', random_state=42, n_jobs=-1),
    'LightGBM': LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
    'SVM': SVC(probability=True),
    'MLP': MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42),
}

cls_results = []
for name, model in cls_models.items():
    print(f"\n--- {name} ---")
    model.fit(X_train_sm, y_train_sm)
    y_pred = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)
    print(classification_report(y_cls_test, y_pred, target_names=le.classes_))

    cm = confusion_matrix(y_cls_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"{name} -- Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"fig_cm_{name.replace(' ', '_')}.png", dpi=150)
    plt.show()

    report = classification_report(
        y_cls_test, y_pred, target_names=le.classes_, output_dict=True
    )
    weighted = report['weighted avg']
    roc_auc = roc_auc_score(y_cls_test, y_proba,
                            multi_class='ovr', average='macro')
    cls_results.append({
        'Model': name,
        'Accuracy': round(report['accuracy'], 4),
        'Precision': round(weighted['precision'], 4),
        'Recall': round(weighted['recall'], 4),
        'F1-Score': round(weighted['f1-score'], 4),
        'ROC-AUC': round(roc_auc, 4),
        'Unh Recall': round(report['Unhealthy']['recall'], 4),
        'Mod Recall': round(report['Moderate']['recall'], 4),
    })

cls_df = pd.DataFrame(cls_results)
print("\n=== Classification Summary (ranked by F1-Score) ===")
print(cls_df.sort_values('F1-Score', ascending=False).to_string(index=False))


# Classification feature importance — revised publication figure (Fig. 5)

print("\n=== Feature Importance -- XGBoost Classification ===")
xgb_cls = cls_models['XGBoost']

xgb_imp = pd.Series(
    xgb_cls.feature_importances_,
    index=FEATURES
).sort_values(ascending=False)

print(xgb_imp.round(4))

print("\n=== Permutation Feature Importance -- MLP ===")
mlp_model = cls_models['MLP']

perm = permutation_importance(
    mlp_model,
    X_test_sc,
    y_cls_test.values,
    n_repeats=10,
    random_state=42,
    n_jobs=-1,
    scoring='f1_weighted'
)

perm_df = pd.Series(
    perm.importances_mean,
    index=FEATURES
).sort_values(ascending=False)

perm_std = pd.Series(
    perm.importances_std,
    index=FEATURES
)

for feat in perm_df.index:
    print(
        f"  {feat:<28} "
        f"{perm_df[feat]:>8.4f} ± {perm_std[feat]:.4f}"
    )

feature_display = {
    'Temperature (C)': 'Temperature (°C)',
    'Humidity (%)': 'Humidity (%)',
    'Gas Resistance (kOhm)': 'Gas Resistance (kΩ)',
    'VOC Index': 'VOC Index',
    'PPM': 'MQ-135 relative PPM'
}

perm_plot = perm_df.rename(index=feature_display)
perm_std_plot = perm_std.rename(index=feature_display)
xgb_plot = xgb_imp.rename(index=feature_display)

# Rank comparison is retained as a numerical diagnostic.
mlp_rank = perm_df.rank(ascending=False).astype(int)
xgb_rank = xgb_imp.rank(ascending=False).astype(int)

rho_imp, p_imp = spearmanr(
    mlp_rank.reindex(FEATURES),
    xgb_rank.reindex(FEATURES)
)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

perm_order = perm_plot.index[::-1]
axes[0].barh(
    perm_order,
    perm_plot.reindex(perm_order).values,
    xerr=perm_std_plot.reindex(perm_order).values,
    color='#e74c3c',
    edgecolor='white',
    capsize=4,
    height=0.60
)
axes[0].axvline(0, color='black', linewidth=0.7)
axes[0].set_title('MLP Permutation Importance')
axes[0].set_xlabel('Mean decrease in weighted F1')
axes[0].grid(True, alpha=0.25, axis='x')

xgb_order = xgb_plot.index[::-1]
axes[1].barh(
    xgb_order,
    xgb_plot.reindex(xgb_order).values,
    color='#3498db',
    edgecolor='white',
    height=0.60
)
axes[1].set_title('XGBoost Native Gain Importance')
axes[1].set_xlabel('Feature importance (gain)')
axes[1].grid(True, alpha=0.25, axis='x')

fig.suptitle(
    'Classification Feature Importance: '
    'MLP Permutation vs XGBoost Native Gain',
    fontsize=12
)
fig.tight_layout(rect=[0, 0, 1, 0.95])

fig.savefig('fig_feature_importance_mlp_xgb.png', dpi=600, bbox_inches='tight')
fig.savefig('fig_feature_importance_mlp_xgb.pdf', bbox_inches='tight')
plt.show()

comp_imp = pd.DataFrame({
    'MLP Perm Rank': mlp_rank,
    'XGBoost Native Rank': xgb_rank
})
comp_imp['Agree'] = (
    comp_imp['MLP Perm Rank'] ==
    comp_imp['XGBoost Native Rank']
)

print("\nFeature ranking comparison:")
print(comp_imp.to_string())
print(f"Spearman rho = {rho_imp:.2f}; p = {p_imp:.3f}")
print('Saved: fig_feature_importance_mlp_xgb.png and .pdf')

# ROC curves — revised publication figure (Fig. 6)

print("\n=== ROC Curves ===")

y_test_bin = label_binarize(y_cls_test, classes=[0, 1, 2])
n_classes = y_test_bin.shape[1]
colors_roc = ['#2ca02c', '#ff7f0e', '#d62728']

fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0))
axes = axes.flatten()

for ax_idx, (name, model) in enumerate(cls_models.items()):
    ys = model.predict_proba(X_test_sc)
    ax = axes[ax_idx]

    fpr, tpr, rau = {}, {}, {}

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], ys[:, i])
        rau[i] = auc(fpr[i], tpr[i])
        ax.plot(
            fpr[i], tpr[i],
            color=colors_roc[i],
            lw=1.8,
            label=f"{le.classes_[i]} (AUC={rau[i]:.3f})"
        )

    all_fpr = np.unique(
        np.concatenate([fpr[i] for i in range(n_classes)])
    )
    mean_tpr = np.zeros_like(all_fpr)

    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

    mean_tpr /= n_classes
    macro_auc_curve = auc(all_fpr, mean_tpr)

    ax.plot(
        all_fpr, mean_tpr,
        'k--', lw=2,
        label=f"Macro (AUC={macro_auc_curve:.3f})"
    )
    ax.plot(
        [0, 1], [0, 1],
        color='gray',
        linestyle=':',
        lw=1
    )

    ax.set_title(name, fontsize=10)
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.legend(fontsize=7, frameon=False)
    ax.grid(True, alpha=0.25)

fig.suptitle(
    'ROC Curves for Derived Surrogate IAQ States',
    fontsize=13
)
fig.tight_layout(rect=[0, 0, 1, 0.96])

fig.savefig('fig_roc_curves.png', dpi=600, bbox_inches='tight')
fig.savefig('fig_roc_curves.pdf', bbox_inches='tight')
plt.show()

print('Saved: fig_roc_curves.png and fig_roc_curves.pdf')

# Precision-recall curves

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for ax_idx, (name, model) in enumerate(cls_models.items()):
    ys = model.predict_proba(X_test_sc)
    ax = axes[ax_idx]
    for i in range(n_classes):
        pr, rc, _ = precision_recall_curve(y_test_bin[:, i], ys[:, i])
        ap = average_precision_score(y_test_bin[:, i], ys[:, i])
        ax.plot(rc, pr, color=colors_roc[i], lw=1.8,
                label=f"{le.classes_[i]} (AP={ap:.3f})")
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
plt.suptitle("Precision-Recall Curves -- All 3 IAQ Classes", fontsize=13)
plt.tight_layout()
plt.savefig("fig_pr_curves.png", dpi=150)
plt.show()


# Classification temporal cross-validation

print("\n=== Classification CV (TimeSeriesSplit n=3) ===")
tscv_cls = TimeSeriesSplit(n_splits=3)

cv_cls_models = {
    'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(eval_metric='mlogloss', random_state=42, n_jobs=-1),
    'LightGBM': LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
    'MLP': MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42),
}

cv_cls_results = []
for name, model in cv_cls_models.items():
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('model', model)
    ])
    acc_sc = cross_val_score(pipeline, X_train.values, y_cls_train,
                             cv=tscv_cls, scoring='accuracy', n_jobs=-1)
    f1_sc = cross_val_score(pipeline, X_train.values, y_cls_train,
                            cv=tscv_cls, scoring='f1_weighted', n_jobs=-1)
    f1m_sc = cross_val_score(pipeline, X_train.values, y_cls_train,
                             cv=tscv_cls, scoring='f1_macro', n_jobs=-1)
    cv_cls_results.append({
        'Model': name,
        'Accuracy': f"{acc_sc.mean():.4f} +- {acc_sc.std():.4f}",
        'F1-Weighted': f"{f1_sc.mean():.4f} +- {f1_sc.std():.4f}",
        'F1-Macro': f"{f1m_sc.mean():.4f} +- {f1m_sc.std():.4f}",
    })
    print(f"  {name:<18} "
          f"Acc={acc_sc.mean():.4f}+-{acc_sc.std():.4f}  "
          f"F1w={f1_sc.mean():.4f}+-{f1_sc.std():.4f}  "
          f"F1m={f1m_sc.mean():.4f}+-{f1m_sc.std():.4f}")

cv_cls_df = pd.DataFrame(cv_cls_results)


# PCA and KMeans — revised publication figure (Fig. 8)

print("\n=== PCA + KMeans Clustering ===")

try:
    import threadpoolctl as _tpc
    _original_make = _tpc._ThreadpoolInfo._make_module_from_path

    def _safe_make(self, filepath):
        try:
            _original_make(self, filepath)
        except Exception:
            pass

    _tpc._ThreadpoolInfo._make_module_from_path = _safe_make
except Exception:
    pass

# KMeans is fitted in the complete standardized 7-D
# feature + regression-target space. PCA is used only for visualization.
combined = df[FEATURES + REGRESSION_TARGETS].copy()

scaler_pca = StandardScaler()
combined_sc = scaler_pca.fit_transform(combined)

pca = PCA(n_components=2)
pca_result = pca.fit_transform(combined_sc)

pc1_pct = 100 * pca.explained_variance_ratio_[0]
pc2_pct = 100 * pca.explained_variance_ratio_[1]
pc_total_pct = pc1_pct + pc2_pct

print(
    f"PCA variance: PC1={pca.explained_variance_ratio_[0]:.3f} "
    f"PC2={pca.explained_variance_ratio_[1]:.3f} "
    f"Total={sum(pca.explained_variance_ratio_):.3f}"
)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(combined_sc)

ari = adjusted_rand_score(df['IAQ Encoded'], clusters)
nmi = normalized_mutual_info_score(df['IAQ Encoded'], clusters)

print(
    f"KMeans vs Derived Surrogate Labels: "
    f"ARI={ari:.4f}  NMI={nmi:.4f}"
)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3))

axes[0].scatter(
    pca_result[:, 0], pca_result[:, 1],
    c=clusters,
    cmap='Set2',
    s=3,
    alpha=0.35,
    rasterized=True
)
axes[0].set_title(
    f'KMeans Clusters (k=3)\n'
    f'ARI={ari:.3f}, NMI={nmi:.3f}'
)
axes[0].set_xlabel(f'PC1 ({pc1_pct:.1f}% variance)')
axes[0].set_ylabel(f'PC2 ({pc2_pct:.1f}% variance)')

label_colors = {
    'Good': '#2ecc71',
    'Moderate': '#f39c12',
    'Unhealthy': '#e74c3c'
}

for lbl in ['Good', 'Moderate', 'Unhealthy']:
    mask = df['IAQ Label'] == lbl
    axes[1].scatter(
        pca_result[mask, 0], pca_result[mask, 1],
        c=label_colors[lbl],
        s=3,
        alpha=0.35,
        label=lbl,
        rasterized=True
    )

axes[1].set_title('Derived Surrogate IAQ Labels')
axes[1].set_xlabel(f'PC1 ({pc1_pct:.1f}% variance)')
axes[1].set_ylabel(f'PC2 ({pc2_pct:.1f}% variance)')
axes[1].legend(markerscale=4, frameon=False)

fig.suptitle(
    'Exploratory PCA Visualization of KMeans Clusters '
    'and Derived Surrogate IAQ Labels',
    fontsize=12
)

fig.text(
    0.5, 0.01,
    f'KMeans fitted in the full standardized 7-D space; '
    f'PCA used only for visualization '
    f'({pc_total_pct:.1f}% cumulative variance shown).',
    ha='center',
    fontsize=9
)

fig.tight_layout(rect=[0, 0.04, 1, 0.94])

fig.savefig('fig_pca_clustering.png', dpi=600, bbox_inches='tight')
fig.savefig('fig_pca_clustering.pdf', bbox_inches='tight')
plt.show()

print('Saved: fig_pca_clustering.png and fig_pca_clustering.pdf')

# Gas resistance ablation

print("\n=== Gas Resistance Ablation ===")
FEATURES_NO_GAS = [f for f in FEATURES if f != 'Gas Resistance (kOhm)']
ablation_results = []
for target in REGRESSION_TARGETS:
    y_tr = df[target].iloc[:split_idx]
    y_te = df[target].iloc[split_idx:]
    for fset, label in [(FEATURES, 'With Gas Resistance'),
                        (FEATURES_NO_GAS, 'Without Gas Resistance')]:
        Xtr = scaler.fit_transform(df[fset].iloc[:split_idx])
        Xte = scaler.transform(df[fset].iloc[split_idx:])
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(Xtr, y_tr)
        yp = rf.predict(Xte)
        ablation_results.append({
            'Target': target,
            'Feature Set': label,
            'R2': round(r2_score(y_te, yp), 4),
            'RMSE': round(np.sqrt(mean_squared_error(y_te, yp)), 3),
        })
ablation_df = pd.DataFrame(ablation_results)
print(ablation_df.to_string(index=False))
eco2_with = float(ablation_df[(ablation_df["Target"] == "eCO2 (ppm)") &
                              (ablation_df["Feature Set"] == "With Gas Resistance")]["R2"].values[0])
eco2_without = float(ablation_df[(ablation_df["Target"] == "eCO2 (ppm)") &
                                 (ablation_df["Feature Set"] == "Without Gas Resistance")]["R2"].values[0])
delta_r2 = eco2_with - eco2_without
print(f"eCO2 R2: {eco2_with:.3f} -> {eco2_without:.3f}; delta={delta_r2:+.3f}")


# Supplementary analyses

# Supplementary Table S1: SMOTE sensitivity

print("\n=== Supplementary Table S1: SMOTE Sensitivity ===")
unhealthy_idx = list(le.classes_).index('Unhealthy')
smote_results = []

for name, model_smote, model_nosmote in [
    ('MLP',
     MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42),
     MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)),
    ('XGBoost',
     XGBClassifier(eval_metric='mlogloss', random_state=42, n_jobs=-1),
     XGBClassifier(eval_metric='mlogloss', random_state=42, n_jobs=-1)),
]:
    model_smote.fit(X_train_sm, y_train_sm)
    yp_sm = model_smote.predict(X_test_sc)
    f1_sm = f1_score(y_cls_test, yp_sm, average='weighted')
    acc_sm = (yp_sm == y_cls_test.values).mean()
    unh_sm = recall_score(
        y_cls_test, yp_sm, labels=[unhealthy_idx],
        average='micro', zero_division=0
    )

    model_nosmote.fit(X_train_sc, y_cls_train)
    yp_no = model_nosmote.predict(X_test_sc)
    f1_no = f1_score(y_cls_test, yp_no, average='weighted')
    acc_no = (yp_no == y_cls_test.values).mean()
    unh_no = recall_score(
        y_cls_test, yp_no, labels=[unhealthy_idx],
        average='micro', zero_division=0
    )

    smote_results.append({
        'Model': name,
        'F1 (with SMOTE)': round(f1_sm, 4),
        'F1 (no SMOTE)': round(f1_no, 4),
        'F1 delta': round(f1_no - f1_sm, 4),
        'Unh-R (SMOTE)': round(unh_sm, 3),
        'Unh-R (no SMOTE)': round(unh_no, 3),
    })
    print(f"  {name}: with SMOTE F1={f1_sm:.4f}, Acc={acc_sm:.4f}, Unh-R={unh_sm:.3f}; "
          f"without SMOTE F1={f1_no:.4f}, Acc={acc_no:.4f}, Unh-R={unh_no:.3f}")

smote_df = pd.DataFrame(smote_results)
print(smote_df.to_string(index=False))


# Supplementary Table S2: TVOC cap sensitivity

print("\n=== Supplementary Table S2: TVOC Capped vs Uncapped Regression ===")
tvoc_best_name = reg_df[reg_df['Target'] == 'TVOC (ppb)'].sort_values(
    'R2', ascending=False
).iloc[0]['Model']
tvoc_model = trained_reg[f"TVOC (ppb)_{tvoc_best_name}"]

y_tvoc_capped = df['TVOC (ppb)'].iloc[split_idx:].values
y_tvoc_raw = df_raw['TVOC (ppb)'].iloc[split_idx:].values
yp_tvoc = tvoc_model.predict(X_test_sc)

r2_capped = r2_score(y_tvoc_capped, yp_tvoc)
rmse_capped = np.sqrt(mean_squared_error(y_tvoc_capped, yp_tvoc))
mae_capped = mean_absolute_error(y_tvoc_capped, yp_tvoc)
r2_raw = r2_score(y_tvoc_raw, yp_tvoc)
rmse_raw = np.sqrt(mean_squared_error(y_tvoc_raw, yp_tvoc))
mae_raw = mean_absolute_error(y_tvoc_raw, yp_tvoc)

primary_tvoc_r2 = float(
    reg_df[(reg_df['Target'] == 'TVOC (ppb)') &
           (reg_df['Model'] == tvoc_best_name)]['R2'].iloc[0]
)
if not np.isclose(r2_capped, primary_tvoc_r2, atol=5e-4):
    raise RuntimeError(
        f"TVOC sensitivity sanity check failed: {r2_capped:.4f} vs primary {primary_tvoc_r2:.4f}."
    )

cap_threshold = cap_bounds['TVOC (ppb)'][1]
exceed_mask = y_tvoc_raw > cap_threshold
n_exceed = int(exceed_mask.sum())
pct_exceed = 100.0 * n_exceed / len(y_tvoc_raw)

if n_exceed > 0:
    r2_exc = r2_score(y_tvoc_raw[exceed_mask], yp_tvoc[exceed_mask])
    rmse_exc = np.sqrt(mean_squared_error(
        y_tvoc_raw[exceed_mask], yp_tvoc[exceed_mask]
    ))
    mae_exc = mean_absolute_error(y_tvoc_raw[exceed_mask], yp_tvoc[exceed_mask])
    max_pred_exc = float(np.max(yp_tvoc[exceed_mask]))
else:
    r2_exc = rmse_exc = mae_exc = max_pred_exc = np.nan

s2_rows = [
    {
        'Evaluation': 'Capped evaluation targets',
        'N': len(y_tvoc_capped),
        'R2': r2_capped,
        'RMSE': rmse_capped,
        'MAE': mae_capped,
    },
    {
        'Evaluation': 'Raw uncapped evaluation targets',
        'N': len(y_tvoc_raw),
        'R2': r2_raw,
        'RMSE': rmse_raw,
        'MAE': mae_raw,
    },
]

if n_exceed > 0:
    s2_rows.append({
        'Evaluation': f'Raw observations > {cap_threshold:.0f} ppb',
        'N': n_exceed,
        'R2': r2_exc,
        'RMSE': rmse_exc,
        'MAE': mae_exc,
    })

s2_df = pd.DataFrame(s2_rows)
print(s2_df.round({'R2': 4, 'RMSE': 1, 'MAE': 1}).to_string(index=False))
print(
    f"Note: {n_exceed:,}/{len(y_tvoc_raw):,} evaluation observations "
    f"({pct_exceed:.1f}%) exceeded the training-derived {cap_threshold:.0f}-ppb TVOC cap. "
    f"The same {tvoc_best_name} predictions were used for capped and uncapped comparisons; "
    "only the evaluation target differed."
)
if n_exceed > 0:
    print(f"Diagnostic only: maximum prediction within the >{cap_threshold:.0f}-ppb subset "
          f"was {max_pred_exc:.1f} ppb.")


# Supplementary Table S3: MLP pooled temporal OOF threshold sensitivity

from sklearn.metrics import fbeta_score

print("\n=== Supplementary Table S3: MLP OOF Probability-Threshold Sensitivity ===")
n_train = len(X_train)
n_classes = len(le.classes_)
oof_proba = np.zeros((n_train, n_classes), dtype=float)
oof_labels = np.full(n_train, -1, dtype=int)
oof_received = np.zeros(n_train, dtype=bool)

tscv_thresh = TimeSeriesSplit(n_splits=5)
for fold_idx, (tr_idx, val_idx) in enumerate(tscv_thresh.split(X_train)):
    scaler_f = StandardScaler()
    Xtr_f = scaler_f.fit_transform(X_train.iloc[tr_idx])
    Xval_f = scaler_f.transform(X_train.iloc[val_idx])
    ytr_f = y_cls_train.iloc[tr_idx].values
    yval_f = y_cls_train.iloc[val_idx].values

    smote_f = SMOTE(random_state=42)
    Xtr_sm_f, ytr_sm_f = smote_f.fit_resample(Xtr_f, ytr_f)

    mlp_fold = MLPClassifier(
        hidden_layer_sizes=(100,), max_iter=500, random_state=42
    )
    mlp_fold.fit(Xtr_sm_f, ytr_sm_f)
    fold_proba = mlp_fold.predict_proba(Xval_f)

    for col_idx, cls in enumerate(mlp_fold.classes_):
        oof_proba[val_idx, cls] = fold_proba[:, col_idx]
    oof_labels[val_idx] = yval_f
    oof_received[val_idx] = True
    print(f"  Fold {fold_idx + 1}: val_idx={val_idx[0]}-{val_idx[-1]} "
          f"({len(val_idx):,} rows)")

oof_proba_used = oof_proba[oof_received]
oof_labels_used = oof_labels[oof_received]
n_oof = int(oof_received.sum())
unhealthy_idx = list(le.classes_).index('Unhealthy')
unh_in_oof = int((oof_labels_used == unhealthy_idx).sum())

print(f"True pooled OOF observations: {n_oof:,}")
print(f"Training rows never used as validation: {n_train - n_oof:,}")
print(f"Unhealthy in pooled OOF: {unh_in_oof:,} ({100 * unh_in_oof / n_oof:.1f}%)")


def predict_with_unhealthy_threshold(proba, unhealthy_idx, threshold):
    non_unh = [i for i in range(proba.shape[1]) if i != unhealthy_idx]
    pred = np.empty(len(proba), dtype=int)
    unh_mask = proba[:, unhealthy_idx] >= threshold
    pred[unh_mask] = unhealthy_idx
    remaining = ~unh_mask
    if remaining.any():
        pred[remaining] = np.array(non_unh)[
            np.argmax(proba[remaining][:, non_unh], axis=1)
        ]
    return pred


thresholds_range = np.arange(0.01, 0.71, 0.01)
tuning_results = []
for thresh in thresholds_range:
    yp_t = predict_with_unhealthy_threshold(
        oof_proba_used, unhealthy_idx, thresh
    )
    p = precision_score(
        oof_labels_used, yp_t, labels=[unhealthy_idx],
        average='micro', zero_division=0
    )
    r = recall_score(
        oof_labels_used, yp_t, labels=[unhealthy_idx],
        average='micro', zero_division=0
    )
    f1 = f1_score(
        oof_labels_used, yp_t, labels=[unhealthy_idx],
        average='micro', zero_division=0
    )
    f2 = fbeta_score(
        oof_labels_used, yp_t, labels=[unhealthy_idx],
        average='micro', beta=2, zero_division=0
    )
    acc = (yp_t == oof_labels_used).mean()
    tuning_results.append({
        'Threshold': round(thresh, 2),
        'Unh Precision': round(p, 3),
        'Unh Recall': round(r, 3),
        'Unh F1': round(f1, 3),
        'Unh F2': round(f2, 3),
        'OOF Accuracy': round(acc, 3),
    })

tuning_df = pd.DataFrame(tuning_results)
best_thresh_row = tuning_df.loc[tuning_df['Unh F2'].idxmax()]
OPT_THRESHOLD = float(best_thresh_row['Threshold'])
print(tuning_df.to_string(index=False))
print(f"Best tested OOF threshold: {OPT_THRESHOLD:.2f}")
print(f"OOF F2 range: {tuning_df['Unh F2'].min():.3f} to "
      f"{tuning_df['Unh F2'].max():.3f}")
if np.isclose(OPT_THRESHOLD, thresholds_range.min()) or np.isclose(
    OPT_THRESHOLD, thresholds_range.max()
):
    print("Best tested threshold lies at a sweep boundary; it is treated as sensitivity only.")

mlp_cls = cls_models['MLP']
y_proba_mlp = mlp_cls.predict_proba(X_test_sc)
y_pred_default = mlp_cls.predict(X_test_sc)

p_default = precision_score(
    y_cls_test, y_pred_default, labels=[unhealthy_idx],
    average='micro', zero_division=0
)
r_default = recall_score(
    y_cls_test, y_pred_default, labels=[unhealthy_idx],
    average='micro', zero_division=0
)
f2_default = fbeta_score(
    y_cls_test, y_pred_default, labels=[unhealthy_idx],
    average='micro', beta=2, zero_division=0
)

y_pred_opt = predict_with_unhealthy_threshold(
    y_proba_mlp, unhealthy_idx, OPT_THRESHOLD
)
p_opt = precision_score(
    y_cls_test, y_pred_opt, labels=[unhealthy_idx],
    average='micro', zero_division=0
)
r_opt = recall_score(
    y_cls_test, y_pred_opt, labels=[unhealthy_idx],
    average='micro', zero_division=0
)
f1_opt = f1_score(
    y_cls_test, y_pred_opt, labels=[unhealthy_idx],
    average='micro', zero_division=0
)
f2_opt = fbeta_score(
    y_cls_test, y_pred_opt, labels=[unhealthy_idx],
    average='micro', beta=2, zero_division=0
)
acc_opt = (y_pred_opt == y_cls_test.values).mean()

print(
    f"Standard argmax: "
    f"Unh P={p_default:.3f}, R={r_default:.3f}, F2={f2_default:.3f}"
)
print(
    f"Best-tested-threshold sensitivity ({OPT_THRESHOLD:.2f}): "
    f"Unh P={p_opt:.3f}, R={r_opt:.3f}, "
    f"F1={f1_opt:.3f}, F2={f2_opt:.3f}, Acc={acc_opt:.3f}"
)
print(
    f"Evaluation-set change relative to standard argmax: "
    f"ΔRecall={r_opt-r_default:+.3f}, "
    f"ΔF2={f2_opt-f2_default:+.3f}"
)

# Revised publication figure (Fig. 7)
plot_df = tuning_df

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

axes[0].plot(
    plot_df['Threshold'],
    plot_df['Unh Precision'],
    label='Precision',
    lw=1.5
)
axes[0].plot(
    plot_df['Threshold'],
    plot_df['Unh Recall'],
    label='Recall',
    lw=1.5
)
axes[0].plot(
    plot_df['Threshold'],
    plot_df['Unh F1'],
    '--',
    label='F1',
    lw=1.5
)
axes[0].plot(
    plot_df['Threshold'],
    plot_df['Unh F2'],
    label='F2 (β=2)',
    lw=2.0
)
axes[0].axvline(
    OPT_THRESHOLD,
    linestyle='--',
    alpha=0.8,
    label=f'Best tested threshold = {OPT_THRESHOLD:.2f}'
)
axes[0].set_xlabel('Unhealthy-class probability threshold')
axes[0].set_ylabel('OOF score')
axes[0].set_title(
    f'MLP Pooled Temporal OOF Threshold Sensitivity\n'
    f'({n_oof:,} OOF observations)'
)
axes[0].legend(fontsize=8, frameon=False)
axes[0].grid(True, alpha=0.25)

bar_labels = [
    'Standard\nargmax',
    f't = {OPT_THRESHOLD:.2f}\nsensitivity'
]
bar_values = [r_default, r_opt]

axes[1].bar(
    bar_labels,
    bar_values,
    color=['#4c78a8', '#f58518']
)
axes[1].set_ylabel('Unhealthy-class recall')
axes[1].set_ylim(0, 1)
axes[1].set_title(
    'Final Chronological Evaluation-Set\n'
    'Unhealthy-Class Recall'
)
axes[1].grid(True, alpha=0.25, axis='y')

for bar, val in zip(axes[1].patches, bar_values):
    axes[1].text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.02,
        f'{val:.3f}',
        ha='center'
    )

fig.tight_layout()
fig.savefig('fig_threshold_tuning.png', dpi=600, bbox_inches='tight')
fig.savefig('fig_threshold_tuning.pdf', bbox_inches='tight')
plt.show()

print('Saved: fig_threshold_tuning.png and fig_threshold_tuning.pdf')


# Supplementary Table S4: PPM-label sensitivity

print("\n=== Supplementary Table S4: PPM Label Sensitivity ===")


def classify_hybrid_no_ppm(row):
    s = 0
    s += 2 if row['PM2.5'] > 35 else 1 if row['PM2.5'] > 12 else 0
    s += 2 if row['TVOC (ppb)'] > 660 else 1 if row['TVOC (ppb)'] > 220 else 0
    s += 2 if row['eCO2 (ppm)'] > 1000 else 1 if row['eCO2 (ppm)'] > 600 else 0
    s += 2 if row['VOC Index'] > 200 else 1 if row['VOC Index'] > 100 else 0
    if s >= 4:
        return 'Unhealthy'
    if s >= 2:
        return 'Moderate'
    return 'Good'


df['IAQ_NoPPM'] = df_raw.apply(classify_hybrid_no_ppm, axis=1)

dist_with = df['IAQ Label'].value_counts(normalize=True).sort_index() * 100
dist_without = df['IAQ_NoPPM'].value_counts(normalize=True).sort_index() * 100
print(f"{'Class':<12} {'With PPM':>10} {'Without PPM':>12} {'Diff (pp)':>10}")
for cls_name in ['Good', 'Moderate', 'Unhealthy']:
    w = dist_with.get(cls_name, 0.0)
    wo = dist_without.get(cls_name, 0.0)
    print(f"{cls_name:<12} {w:>9.1f}% {wo:>11.1f}% {wo - w:>+9.1f}")

agreement = (df['IAQ Label'] == df['IAQ_NoPPM']).mean() * 100
df['label_disagree'] = df['IAQ Label'] != df['IAQ_NoPPM']
daily_disagree = df.groupby('date')['label_disagree'].mean() * 100
print(f"Label agreement: {agreement:.1f}% | Disagreement: {100 - agreement:.1f}%")
print("Daily disagreement rate (%):")
print(daily_disagree.round(1).to_string())

le_nopp = LabelEncoder()
y_nopp = le_nopp.fit_transform(df['IAQ_NoPPM'])
y_nopp_train = pd.Series(y_nopp[:split_idx])
y_nopp_test = pd.Series(y_nopp[split_idx:])

smote_nopp = SMOTE(random_state=42)
X_tr_nopp, y_tr_nopp = smote_nopp.fit_resample(X_train_sc, y_nopp_train)
unh_idx_nopp = list(le_nopp.classes_).index('Unhealthy')

sens_results = []
for name, ModelClass, kwargs in [
    ('MLP', MLPClassifier,
     dict(hidden_layer_sizes=(100,), max_iter=500, random_state=42)),
    ('XGBoost', XGBClassifier,
     dict(eval_metric='mlogloss', random_state=42, n_jobs=-1)),
]:
    m_with = ModelClass(**kwargs)
    m_with.fit(X_train_sm, y_train_sm)
    yp_with = m_with.predict(X_test_sc)
    f1_with = f1_score(y_cls_test, yp_with, average='weighted')
    acc_with = (yp_with == y_cls_test.values).mean()
    unh_r_with = recall_score(
        y_cls_test, yp_with, labels=[unhealthy_idx],
        average='micro', zero_division=0
    )

    m_nopp = ModelClass(**kwargs)
    m_nopp.fit(X_tr_nopp, y_tr_nopp)
    yp_nopp = m_nopp.predict(X_test_sc)
    f1_nopp = f1_score(y_nopp_test, yp_nopp, average='weighted')
    acc_nopp = (yp_nopp == y_nopp_test.values).mean()
    unh_r_nopp = recall_score(
        y_nopp_test, yp_nopp, labels=[unh_idx_nopp],
        average='micro', zero_division=0
    )

    sens_results.append({
        'Model': name,
        'F1 (with PPM)': round(f1_with, 4),
        'F1 (no PPM)': round(f1_nopp, 4),
        'F1 delta': round(f1_nopp - f1_with, 4),
        'Unh-R (with)': round(unh_r_with, 3),
        'Unh-R (no PPM)': round(unh_r_nopp, 3),
    })
    print(f"  {name}: with-PPM F1={f1_with:.4f}, Acc={acc_with:.4f}, "
          f"Unh-R={unh_r_with:.3f}; no-PPM F1={f1_nopp:.4f}, "
          f"Acc={acc_nopp:.4f}, Unh-R={unh_r_nopp:.3f}")

sens_df = pd.DataFrame(sens_results)
print(sens_df.to_string(index=False))


# Export supplementary tables for manuscript / repository reproducibility
print("\n=== Exporting Supplementary Tables ===")
smote_df.to_csv("Table_S1_SMOTE_Sensitivity.csv", index=False)
s2_df.to_csv("Table_S2_TVOC_Cap_Sensitivity.csv", index=False)
tuning_df.to_csv("Table_S3_OOF_Threshold_Sensitivity.csv", index=False)
sens_df.to_csv("Table_S4_PPM_Label_Sensitivity.csv", index=False)

daily_disagree_df = daily_disagree.rename("Disagreement (%)").reset_index()
daily_disagree_df.to_csv("Table_S4b_Daily_PPM_Label_Disagreement.csv", index=False)

print("Saved: Table_S1_SMOTE_Sensitivity.csv")
print("Saved: Table_S2_TVOC_Cap_Sensitivity.csv")
print("Saved: Table_S3_OOF_Threshold_Sensitivity.csv")
print("Saved: Table_S4_PPM_Label_Sensitivity.csv")
print("Saved: Table_S4b_Daily_PPM_Label_Disagreement.csv")


# Best model summary

print("\n=== Best Model Selection ===")
for target in REGRESSION_TARGETS:
    best = reg_df[reg_df['Target'] == target].sort_values('R2', ascending=False).iloc[0]
    print(f"  {target:<15} -> {best['Model']:<22} "
          f"R2={best['R2']}  RMSE={best['RMSE']}")

print("\nClassification (ranked by F1):")
print(cls_df.sort_values('F1-Score', ascending=False)
      [['Model', 'Accuracy', 'F1-Score', 'ROC-AUC']].to_string(index=False))

best_cls = cls_df.sort_values('F1-Score', ascending=False).iloc[0]
best_auc = cls_df.sort_values('ROC-AUC', ascending=False).iloc[0]
print(f"\nBest by F1: {best_cls['Model']} "
      f"(Acc={best_cls['Accuracy']:.4f}, F1={best_cls['F1-Score']:.4f}, "
      f"AUC={best_cls['ROC-AUC']:.4f})")
print(f"Highest AUC: {best_auc['Model']} (AUC={best_auc['ROC-AUC']:.4f}, "
      f"F1={best_auc['F1-Score']:.4f})")
print("\nROC-AUC ranking:")
for _, row in cls_df.sort_values('ROC-AUC', ascending=False).iterrows():
    print(f"  {row['Model']:<22} AUC={row['ROC-AUC']:.4f}  F1={row['F1-Score']:.4f}")


# Inference latency

print("\n=== Inference Latency Measurement ===")
sample = X_test_sc[0:1]
n_repeats = 1000

for name in ['XGBoost', 'MLP', 'LightGBM', 'Random Forest']:
    model = cls_models.get(name)
    if model is None:
        continue
    times = []
    for _ in range(n_repeats):
        t0 = time_module.perf_counter()
        model.predict(sample)
        times.append((time_module.perf_counter() - t0) * 1000)
    print(f"  {name:<20} Mean={np.mean(times):.3f}ms  "
          f"Std={np.std(times):.3f}ms  P99={np.percentile(times, 99):.3f}ms")


# Model export

print("\n=== Exporting Models ===")
scaler_final = StandardScaler()
scaler_final.fit(X_train)

with open("xgb_classifier.pkl", "wb") as f:
    pickle.dump(cls_models['XGBoost'], f)
with open("mlp_classifier.pkl", "wb") as f:
    pickle.dump(cls_models['MLP'], f)

tvoc_best_name = reg_df[reg_df['Target'] == 'TVOC (ppb)'].sort_values(
    'R2', ascending=False).iloc[0]['Model']
eco2_best_name = reg_df[reg_df['Target'] == 'eCO2 (ppm)'].sort_values(
    'R2', ascending=False).iloc[0]['Model']

with open("best_tvoc_regressor.pkl", "wb") as f:
    pickle.dump(trained_reg[f"TVOC (ppb)_{tvoc_best_name}"], f)
with open("best_eco2_regressor.pkl", "wb") as f:
    pickle.dump(trained_reg[f"eCO2 (ppm)_{eco2_best_name}"], f)

model_cap_bounds = {
    'Gas Resistance (kOhm)': (
        cap_bounds['Gas Resistance (Ohms)'][0] / 1000,
        cap_bounds['Gas Resistance (Ohms)'][1] / 1000
    ),
    'VOC Index': cap_bounds['VOC Index'],
    'PPM': cap_bounds['PPM'],
}
with open("feature_cap_bounds.pkl", "wb") as f:
    pickle.dump(model_cap_bounds, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler_final, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

regressor_metadata = {
    "tvoc_best_algorithm": tvoc_best_name,
    "eco2_best_algorithm": eco2_best_name,
    "tvoc_R2_holdout": float(reg_df[(reg_df["Target"] == "TVOC (ppb)") &
                                     (reg_df["Model"] == tvoc_best_name)]["R2"].values[0]),
    "eco2_R2_holdout": float(reg_df[(reg_df["Target"] == "eCO2 (ppm)") &
                                     (reg_df["Model"] == eco2_best_name)]["R2"].values[0]),
}
with open("regressor_metadata.pkl", "wb") as f:
    pickle.dump(regressor_metadata, f)

with open("hybrid_thresholds.pkl", "wb") as f:
    pickle.dump({
        'PM2.5': {
            'moderate': 12, 'unhealthy': 35,
            'source': 'Historical EPA-derived operational breakpoints'
        },
        'TVOC (ppb)': {
            'moderate': 220, 'unhealthy': 660,
            'source': 'UBA-derived operational tiers with study-specific conversion'
        },
        'eCO2 (ppm)': {
            'moderate': 600, 'unhealthy': 1000,
            'source': 'Study-defined operational tiers'
        },
        'VOC Index': {
            'moderate': 100, 'unhealthy': 200,
            'source': 'Sensirion relative scale; upper tier study-defined'
        },
        'PPM': {
            'moderate': 300, 'unhealthy': 450,
            'source': 'Deployment-calibrated relative thresholds'
        },
        'score_moderate': 2,
        'score_unhealthy': 5,
        'mlp_threshold_sensitivity_oof': OPT_THRESHOLD,
        'deployment_decision_rule': 'standard_multiclass_argmax',
    }, f)

xgb_row = cls_df[cls_df['Model'] == 'XGBoost'].iloc[0]
mlp_row = cls_df[cls_df['Model'] == 'MLP'].iloc[0]
print(f"xgb_classifier.pkl: F1={xgb_row['F1-Score']:.4f}, Acc={xgb_row['Accuracy']:.4f}")
print(f"mlp_classifier.pkl: F1={mlp_row['F1-Score']:.4f}, Acc={mlp_row['Accuracy']:.4f}")
print(f"best_tvoc_regressor.pkl: {tvoc_best_name}")
print(f"best_eco2_regressor.pkl: {eco2_best_name}")
print(f"MLP OOF sensitivity threshold (not deployed): {OPT_THRESHOLD}")


# Output tables

print("\n=== Main Analysis Summaries ===")
print("\nRegression performance")
print(reg_df[reg_df['Model'] != 'Mean Baseline']
      .pivot_table(index='Model', columns='Target', values=['MAE', 'RMSE', 'R2'])
      .round(4).to_string())

print("\nPM2.5 regression")
print(pm25_df.sort_values('R2', ascending=False).to_string(index=False))

print("\nClassification performance")
print(cls_df.sort_values('F1-Score', ascending=False).to_string(index=False))

print("\nRegression temporal CV")
print(cv_reg_df.to_string(index=False))

print("\nClassification temporal CV")
print(cv_cls_df.to_string(index=False))

print("\nGas-resistance ablation")
print(ablation_df.to_string(index=False))

print("\nFeature-importance rank comparison")
print(comp_imp.to_string())

print("\n=== Supplementary Tables ===")
print("\nTable S1: SMOTE Sensitivity Analysis")
print(smote_df.to_string(index=False))

print("\nTable S2: TVOC Capped vs Uncapped Regression")
print(s2_df.round({'R2': 4, 'RMSE': 1, 'MAE': 1}).to_string(index=False))
print(f"Note: {n_exceed:,}/{len(y_tvoc_raw):,} evaluation observations "
      f"({pct_exceed:.1f}%) exceeded the {cap_threshold:.0f}-ppb training-derived cap.")

print("\nTable S3: MLP OOF Probability-Threshold Sensitivity")
print(tuning_df.to_string(index=False))

print("\nTable S4: PPM Label Sensitivity Analysis")
print(sens_df.to_string(index=False))
print("\nDaily PPM-label disagreement rate (%)")
print(daily_disagree.round(1).to_string())

print("\nComplete.")