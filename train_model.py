"""
PFMS Shield — Step 1: Model Training Script
Run this ONCE to train and save the XGBoost model.
Usage: python train_model.py
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 65)
print("  PFMS SHIELD — Model Training")
print("=" * 65)

# ─────────────────────────────────────────────
# STEP 1: Load Data
# ─────────────────────────────────────────────
df = pd.read_csv('test_pfms_dataml.csv')

df['gross_amount']            = pd.to_numeric(df['gross_amount'], errors='coerce')
df['tds_deduction']           = pd.to_numeric(df['tds_deduction'], errors='coerce')
df['actual_transaction_date'] = pd.to_datetime(df['actual_transaction_date'], errors='coerce')
df['hour']                    = df['actual_transaction_date'].dt.hour
df['day_of_week']             = df['actual_transaction_date'].dt.dayofweek  # 0=Mon, 4=Fri
df['date']                    = df['actual_transaction_date'].dt.date

print(f"\n✅ Loaded {len(df)} transactions\n")

# ─────────────────────────────────────────────
# STEP 2: Rule-Based Labeling (ground truth)
# ─────────────────────────────────────────────
df['is_anomaly'] = 0
df['reasons']    = ''

def add_reason(idx, text):
    cur = df.at[idx, 'reasons']
    df.at[idx, 'reasons'] = text if (pd.isna(cur) or cur == '') else cur + " | " + text

# Rule 1 — Ghost / Suspicious PAN
import re
def is_suspicious_pan(pan):
    if pd.isna(pan): return True
    pan = str(pan).strip().upper()
    if not re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan): return True          # invalid format
    dummy_patterns = ['00000', '11111', '22222', '99999', 'AAAAA', 'XXXXX']
    return any(p in pan for p in dummy_patterns)

mask = df['vendor_pan'].apply(is_suspicious_pan)
df.loc[mask, 'is_anomaly'] = 1
for idx in df[mask].index:
    add_reason(idx, f"🚩 GHOST VENDOR — Invalid/dummy PAN: {df.at[idx,'vendor_pan']}")

# Rule 2 — Extremely High Amount
mask = df['gross_amount'] > 1_000_000
df.loc[mask, 'is_anomaly'] = 1
for idx in df[mask].index:
    add_reason(idx, f"🚩 HIGH AMOUNT — ₹{df.at[idx,'gross_amount']:,.0f} exceeds ₹10L threshold")

# Rule 3 — Duplicate Invoice
dup_inv = df['invoice_no'].value_counts()
for inv in dup_inv[dup_inv > 1].index:
    related = df[df['invoice_no'] == inv]['transaction_id'].tolist()
    for idx in df[df['invoice_no'] == inv].index:
        df.loc[idx, 'is_anomaly'] = 1
        add_reason(idx, f"🚩 DUPLICATE INVOICE {inv} — also in: {', '.join([x for x in related if x != df.at[idx,'transaction_id']])}")

# Rule 4 — Very Low TDS on large payment
mask = (df['gross_amount'] > 500_000) & (df['tds_deduction'] < df['gross_amount'] * 0.01)
df.loc[mask, 'is_anomaly'] = 1
for idx in df[mask].index:
    add_reason(idx, f"🚩 LOW TDS — ₹{df.at[idx,'tds_deduction']:,.0f} on ₹{df.at[idx,'gross_amount']:,.0f} (below 1%)")

# Rule 5 — Off-hour payment
mask = (df['hour'] >= 22) | (df['hour'] <= 6)
df.loc[mask, 'is_anomaly'] = 1
for idx in df[mask].index:
    add_reason(idx, f"🚩 OFF-HOUR PAYMENT — Processed at {df.at[idx,'hour']:02d}:00 hrs")

# Rule 6 — Multiple payments to same vendor same day
same_day = df.groupby(['vendor_id', 'date']).size().reset_index(name='same_day_count')
df = df.merge(same_day, on=['vendor_id', 'date'], how='left')
mask = df['same_day_count'] > 2
df.loc[mask, 'is_anomaly'] = 1
for idx in df[mask].index:
    add_reason(idx, f"🚩 MULTIPLE PAYMENTS — {int(df.at[idx,'same_day_count'])} payments to same vendor on same day")

# Rule 7 — Suspicious round figure
mask = (df['gross_amount'] % 100_000 == 0) & (df['gross_amount'] > 100_000)
df.loc[mask, 'is_anomaly'] = 1
for idx in df[mask].index:
    add_reason(idx, f"🚩 ROUND FIGURE — ₹{df.at[idx,'gross_amount']:,.0f} (fraud indicator)")

# Rule 8 — Duplicate UTR
if 'utr_number' in df.columns:
    dup_utr = df['utr_number'].value_counts()
    for utr in dup_utr[dup_utr > 1].index:
        if pd.notna(utr):
            related = df[df['utr_number'] == utr]['transaction_id'].tolist()
            for idx in df[df['utr_number'] == utr].index:
                df.loc[idx, 'is_anomaly'] = 1
                add_reason(idx, f"🚩 DUPLICATE UTR {utr} — shared with: {', '.join([x for x in related if x != df.at[idx,'transaction_id']])}")

# Rule 9 — TDS exceeds gross (data anomaly / tampering)
mask = df['tds_deduction'] > df['gross_amount']
df.loc[mask, 'is_anomaly'] = 1
for idx in df[mask].index:
    add_reason(idx, f"🚩 TDS EXCEEDS GROSS — TDS ₹{df.at[idx,'tds_deduction']:,.0f} > Amount ₹{df.at[idx,'gross_amount']:,.0f} (tampering?)")

# Rule 10 — Threshold dodging (just under 5L)
mask = (df['gross_amount'] >= 480_000) & (df['gross_amount'] < 500_000) & \
       (df['tds_deduction'] < df['gross_amount'] * 0.02)
df.loc[mask, 'is_anomaly'] = 1
for idx in df[mask].index:
    add_reason(idx, f"🚩 THRESHOLD DODGING — Amount ₹{df.at[idx,'gross_amount']:,.0f} just under ₹5L TDS limit")

print(f"📋 Rule-labeling complete: {df['is_anomaly'].sum()} anomalies out of {len(df)} transactions")
print(f"   Class balance — Normal: {(df['is_anomaly']==0).sum()} | Anomaly: {(df['is_anomaly']==1).sum()}\n")

# ─────────────────────────────────────────────
# STEP 3: Feature Engineering
# ─────────────────────────────────────────────
df['tds_ratio']            = df['tds_deduction'] / (df['gross_amount'] + 1)
df['amount_to_tds_ratio']  = df['gross_amount']  / (df['tds_deduction'] + 1)
df['is_round_amount']      = ((df['gross_amount'] % 100_000 == 0) & (df['gross_amount'] > 100_000)).astype(int)
df['is_friday']            = (df['day_of_week'] == 4).astype(int)
df['is_weekend']           = (df['day_of_week'] >= 5).astype(int)
df['is_offhour']           = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
df['is_near_threshold']    = ((df['gross_amount'] >= 480_000) & (df['gross_amount'] < 500_000)).astype(int)

# Amount vs scheme average (key ML signal — is this unusual for its scheme?)
scheme_avg = df.groupby('scheme_name')['gross_amount'].transform('mean')
df['amount_vs_scheme_avg'] = df['gross_amount'] / (scheme_avg + 1)

# Vendor frequency (new vendor = higher risk)
vendor_freq = df.groupby('vendor_id')['transaction_id'].transform('count')
df['vendor_txn_history'] = vendor_freq

le_scheme = LabelEncoder()
le_vendor = LabelEncoder()
df['scheme_encoded'] = le_scheme.fit_transform(df['scheme_name'].astype(str))
df['vendor_encoded']  = le_vendor.fit_transform(df['vendor_name'].astype(str))

# Save encoder mappings for detector
scheme_map = dict(zip(le_scheme.classes_, le_scheme.transform(le_scheme.classes_)))
vendor_map  = dict(zip(le_vendor.classes_,  le_vendor.transform(le_vendor.classes_)))
with open('encoder_maps.json', 'w') as f:
    json.dump({'scheme': {k: int(v) for k, v in scheme_map.items()},
               'vendor': {k: int(v) for k, v in vendor_map.items()}}, f)

FEATURE_COLS = [
    'gross_amount', 'tds_deduction', 'hour', 'day_of_week',
    'tds_ratio', 'amount_to_tds_ratio', 'is_round_amount',
    'is_friday', 'is_weekend', 'is_offhour', 'is_near_threshold',
    'amount_vs_scheme_avg', 'vendor_txn_history', 'same_day_count',
    'scheme_encoded', 'vendor_encoded'
]

X = df[FEATURE_COLS]
y = df['is_anomaly']

# ─────────────────────────────────────────────
# STEP 4: Train / Test Split + XGBoost
# ─────────────────────────────────────────────
# Note: With small dataset (50 rows) we use a small test split
# In production, use historical labeled data from CAG audit reports
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=scale_pos,   # handles class imbalance
    random_state=42,
    eval_metric='logloss',
    verbosity=0
)
model.fit(X_train, y_train)

# ─────────────────────────────────────────────
# STEP 5: Evaluate
# ─────────────────────────────────────────────
y_pred      = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]

print("=" * 65)
print("  MODEL EVALUATION REPORT")
print("=" * 65)
print(classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly']))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(f"  True Normal  flagged correctly : {cm[0][0]}")
print(f"  False Alarms (false positives) : {cm[0][1]}")
print(f"  Missed Frauds (false negatives): {cm[1][0]}")
print(f"  Fraud caught correctly         : {cm[1][1]}")

# Feature importance
fi = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
print("\nTop 5 Most Important Features for ML:")
for feat, score in fi.head(5).items():
    bar = "█" * int(score * 50)
    print(f"  {feat:<28} {bar} {score:.3f}")

# ─────────────────────────────────────────────
# STEP 6: Save Model
# ─────────────────────────────────────────────
model.save_model('pfms_model.json')
with open('feature_cols.json', 'w') as f:
    json.dump(FEATURE_COLS, f)

print("\n✅ Model saved → pfms_model.json")
print("✅ Encoders saved → encoder_maps.json")
print("✅ Feature list saved → feature_cols.json")
print("\n▶  Now run: python detector.py")