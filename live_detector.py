"""
PFMS Shield — Live Detector
Watches live_transactions.csv continuously.
Prints ONLY flagged/suspicious transactions in real time.
Run AFTER: python train_model.py  (needs pfms_model.json)
Usage:     python live_detector.py
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import json
import re
import time
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

WATCH_FILE    = 'live_transactions.csv'
POLL_INTERVAL = 1.0      # check file every 1 second
RISK_THRESHOLD = 55      # final_risk_score above this → alert

# ── ANSI Colors ───────────────────────────────────────────────────────────────
RED     = '\033[91m'
YELLOW  = '\033[93m'
ORANGE  = '\033[33m'
GREEN   = '\033[92m'
CYAN    = '\033[96m'
BOLD    = '\033[1m'
RESET   = '\033[0m'

def color_risk(score):
    if score >= 75: return f'{RED}{BOLD}'
    if score >= 55: return f'{ORANGE}{BOLD}'
    if score >= 30: return f'{YELLOW}'
    return GREEN

# ── Load Model ────────────────────────────────────────────────────────────────
print(f"\n{BOLD}{'='*65}{RESET}")
print(f"{BOLD}  PFMS SHIELD — Live Anomaly Detector{RESET}")
print(f"{BOLD}  Watching: {WATCH_FILE}{RESET}")
print(f"{BOLD}{'='*65}{RESET}\n")

try:
    model = xgb.XGBClassifier()
    model.load_model('pfms_model.json')
    with open('feature_cols.json') as f: FEATURE_COLS = json.load(f)
    with open('encoder_maps.json') as f: enc = json.load(f)
    scheme_map = enc['scheme']
    vendor_map = enc['vendor']
    print(f"{GREEN}✅ Model loaded — detector is LIVE{RESET}\n")
except FileNotFoundError:
    print(f"{RED}❌ pfms_model.json not found. Run train_model.py first!{RESET}\n")
    exit(1)

# ── Rule Engine ───────────────────────────────────────────────────────────────

def is_suspicious_pan(pan):
    if pd.isna(pan): return True
    pan = str(pan).strip().upper()
    if not re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan): return True
    return any(p in pan for p in ['00000','11111','22222','99999','AAAAA','XXXXX'])

def run_rules(df_batch, seen_invoices, seen_utrs, vendor_day_counts):
    """
    Run all 10 rules on a batch of new rows.
    seen_invoices / seen_utrs / vendor_day_counts carry state across batches.
    Returns df_batch with rule_flags and reasons columns populated.
    """
    df = df_batch.copy()
    df['rule_flags'] = 0
    df['reasons']    = ''

    def flag(idx, reason):
        df.at[idx, 'rule_flags'] += 1
        cur = df.at[idx, 'reasons']
        df.at[idx, 'reasons'] = reason if cur == '' else cur + ' | ' + reason

    for idx, row in df.iterrows():
        amt = float(row['gross_amount'])
        tds = float(row['tds_deduction'])
        hr  = int(row['hour'])
        inv = str(row['invoice_no'])
        utr = str(row.get('utr_number',''))
        vid = str(row['vendor_id'])
        dt  = str(row['date'])
        key = f"{vid}_{dt}"

        # R1 Ghost PAN
        if is_suspicious_pan(row['vendor_pan']):
            flag(idx, f"🚩 R1: GHOST VENDOR — Invalid PAN [{row['vendor_pan']}]")

        # R2 High Amount
        if amt > 1_000_000:
            flag(idx, f"🚩 R2: HIGH AMOUNT — ₹{amt:,.0f}")

        # R3 Duplicate Invoice
        if inv in seen_invoices:
            flag(idx, f"🚩 R3: DUPLICATE INVOICE [{inv}] — seen before")
        seen_invoices.add(inv)

        # R4 Low TDS
        if amt > 500_000 and tds < amt * 0.01:
            pct = (tds/amt)*100
            flag(idx, f"🚩 R4: LOW TDS — {pct:.2f}% on ₹{amt:,.0f}")

        # R5 Off-hour
        if hr >= 22 or hr <= 6:
            flag(idx, f"🚩 R5: OFF-HOUR PAYMENT — at {hr:02d}:00 hrs")

        # R6 Multiple payments same vendor same day
        vendor_day_counts[key] = vendor_day_counts.get(key, 0) + 1
        if vendor_day_counts[key] > 2:
            flag(idx, f"🚩 R6: MULTIPLE PAYMENTS — {vendor_day_counts[key]}x to same vendor today")

        # R7 Round figure
        if amt % 100_000 == 0 and amt > 100_000:
            flag(idx, f"🚩 R7: ROUND FIGURE — ₹{amt:,.0f}")

        # R8 Duplicate UTR
        if utr and utr != 'nan':
            if utr in seen_utrs:
                flag(idx, f"🚩 R8: DUPLICATE UTR [{utr}]")
            seen_utrs.add(utr)

        # R9 TDS exceeds gross
        if tds > amt:
            flag(idx, f"🚩 R9: TDS EXCEEDS GROSS — TDS ₹{tds:,.0f} > Amount ₹{amt:,.0f}")

        # R10 Threshold dodging
        if 480_000 <= amt < 500_000 and tds < amt * 0.02:
            flag(idx, f"🚩 R10: THRESHOLD DODGING — ₹{amt:,.0f} just below ₹5L limit")

    df['rule_score'] = (df['rule_flags'] / 10) * 100
    return df

# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df):
    df = df.copy()
    df['tds_ratio']           = df['tds_deduction'] / (df['gross_amount'] + 1)
    df['amount_to_tds_ratio'] = df['gross_amount']  / (df['tds_deduction'] + 1)
    df['is_round_amount']     = ((df['gross_amount'] % 100_000 == 0) & (df['gross_amount'] > 100_000)).astype(int)
    df['is_friday']           = (df['day_of_week'] == 4).astype(int)
    df['is_weekend']          = (df['day_of_week'] >= 5).astype(int)
    df['is_offhour']          = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
    df['is_near_threshold']   = ((df['gross_amount'] >= 480_000) & (df['gross_amount'] < 500_000)).astype(int)

    # scheme avg — compute from current batch (in production: rolling avg from DB)
    scheme_avg = df.groupby('scheme_name')['gross_amount'].transform('mean')
    df['amount_vs_scheme_avg'] = df['gross_amount'] / (scheme_avg + 1)

    vendor_freq = df.groupby('vendor_id')['transaction_id'].transform('count')
    df['vendor_txn_history'] = vendor_freq

    df['scheme_encoded'] = df['scheme_name'].map(scheme_map).fillna(-1).astype(int)
    df['vendor_encoded']  = df['vendor_name'].map(vendor_map).fillna(-1).astype(int)

    # fill any missing feature cols with 0
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    return df

# ── Alert Printer ─────────────────────────────────────────────────────────────

def print_alert(row):
    score  = int(row['final_risk_score'])
    col    = color_risk(score)
    level  = '🔴 CRITICAL' if score >= 75 else '🟠 HIGH'
    ts     = datetime.now().strftime('%H:%M:%S')

    print(f"\n{col}{'─'*65}{RESET}")
    print(f"{col}{BOLD}  {level}  [{ts}]  {row['transaction_id']}{RESET}")
    print(f"{col}{'─'*65}{RESET}")
    print(f"  {BOLD}Vendor   :{RESET} {row['vendor_name']}")
    print(f"  {BOLD}Scheme   :{RESET} {row['scheme_name']}  |  {row['location_state']}")
    print(f"  {BOLD}Amount   :{RESET} ₹{float(row['gross_amount']):,.0f}   "
          f"TDS: ₹{float(row['tds_deduction']):,.0f}")
    print(f"  {BOLD}ML Score :{RESET} {row['ml_risk_score']:.1f}/100   "
          f"{BOLD}Rule Score:{RESET} {row['rule_score']:.0f}/100   "
          f"{col}{BOLD}FINAL: {score}/100{RESET}")
    print(f"  {BOLD}Flags:{RESET}")
    for r in str(row['reasons']).split(' | '):
        if r.strip():
            print(f"    {col}{r}{RESET}")

# ── Main Tail Loop ────────────────────────────────────────────────────────────

def wait_for_file():
    print(f"{YELLOW}⏳ Waiting for {WATCH_FILE} ...{RESET}", end='', flush=True)
    while not os.path.exists(WATCH_FILE):
        time.sleep(0.5)
        print('.', end='', flush=True)
    time.sleep(0.5)  # let header write finish
    print(f"\n{GREEN}✅ File found — detector active{RESET}\n")

def main():
    wait_for_file()

    seen_invoices    = set()
    seen_utrs        = set()
    vendor_day_counts = {}
    last_row_count   = 1           # skip header
    total_scanned    = 0
    total_flagged    = 0

    print(f"{CYAN}{'='*65}{RESET}")
    print(f"{CYAN}{BOLD}  ⚡ LIVE FEED STARTED — Only showing flagged transactions{RESET}")
    print(f"{CYAN}{'='*65}{RESET}")

    try:
        while True:
            # ── read only NEW rows since last check ──
            try:
                df_all = pd.read_csv(WATCH_FILE)
            except (pd.errors.EmptyDataError, FileNotFoundError):
                time.sleep(POLL_INTERVAL)
                continue

            if len(df_all) <= last_row_count:
                time.sleep(POLL_INTERVAL)
                continue

            new_rows = df_all.iloc[last_row_count:].copy()
            last_row_count = len(df_all)

            if new_rows.empty:
                time.sleep(POLL_INTERVAL)
                continue

            # ── parse types ──
            new_rows['gross_amount']            = pd.to_numeric(new_rows['gross_amount'], errors='coerce').fillna(0)
            new_rows['tds_deduction']           = pd.to_numeric(new_rows['tds_deduction'], errors='coerce').fillna(0)
            new_rows['actual_transaction_date'] = pd.to_datetime(new_rows['actual_transaction_date'], errors='coerce')
            new_rows['hour']                    = new_rows['actual_transaction_date'].dt.hour.fillna(12).astype(int)
            new_rows['day_of_week']             = new_rows['actual_transaction_date'].dt.dayofweek.fillna(0).astype(int)
            new_rows['date']                    = new_rows['actual_transaction_date'].dt.date
            new_rows                            = new_rows.reset_index(drop=True)

            # ── rules ──
            new_rows = run_rules(new_rows, seen_invoices, seen_utrs, vendor_day_counts)

            # ── ML ──
            new_rows = engineer_features(new_rows)
            X = new_rows[FEATURE_COLS]
            new_rows['ml_risk_score'] = model.predict_proba(X)[:, 1] * 100

            # ── hybrid score ──
            new_rows['final_risk_score'] = (
                new_rows['ml_risk_score'] * 0.55 +
                new_rows['rule_score']    * 0.45
            ).astype(int)

            total_scanned += len(new_rows)

            # ── print only flagged ──
            flagged = new_rows[new_rows['final_risk_score'] > RISK_THRESHOLD]
            for _, row in flagged.iterrows():
                print_alert(row)
                total_flagged += 1

            # ── quiet heartbeat for non-flagged ──
            clean = len(new_rows) - len(flagged)
            if clean > 0:
                ts = datetime.now().strftime('%H:%M:%S')
                print(f"{GREEN}  ✅ [{ts}] {clean} clean transaction(s) passed  "
                      f"[Total scanned: {total_scanned} | Flagged: {total_flagged}]{RESET}",
                      flush=True)

            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:
        print(f"\n\n{BOLD}{'='*65}{RESET}")
        print(f"{BOLD}  ⛔ Detector stopped{RESET}")
        print(f"{BOLD}  Total scanned : {total_scanned}{RESET}")
        print(f"{BOLD}  Total flagged : {total_flagged}{RESET}")
        if total_scanned > 0:
            print(f"{BOLD}  Flag rate     : {(total_flagged/total_scanned)*100:.1f}%{RESET}")
        print(f"{BOLD}{'='*65}{RESET}\n")

if __name__ == '__main__':
    main()