"""
PFMS Shield — Dashboard API Server
Wraps the live detector as a REST API for the frontend dashboard.

Install:  pip install flask flask-cors xgboost pandas scikit-learn
Run:      python api_server.py
Dashboard: http://localhost:5000
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import xgboost as xgb
import json, re, os, threading, time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

WATCH_FILE     = 'live_transactions.csv'
POLL_INTERVAL  = 1.0
RISK_THRESHOLD = 55
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))

# ── Load Model ─────────────────────────────────────────────────────
try:
    model = xgb.XGBClassifier()
    model.load_model(os.path.join(BASE_DIR, 'pfms_model.json'))
    with open(os.path.join(BASE_DIR, 'feature_cols.json')) as f:
        FEATURE_COLS = json.load(f)
    with open(os.path.join(BASE_DIR, 'encoder_maps.json')) as f:
        enc = json.load(f)
    scheme_map = enc['scheme']
    vendor_map = enc['vendor']
    print("✅ XGBoost model loaded successfully")
except FileNotFoundError as e:
    print(f"❌ Missing file: {e}")
    print("   Run: python train_model.py  first!")
    exit(1)

# ── Shared State ───────────────────────────────────────────────────
# seen_invoices / seen_utrs / vendor_day_counts → only written by process_loop thread
# all_transactions / risky_transactions / stats / complaints → protected by lock
state = {
    'last_row_count':     1,
    'seen_invoices':      set(),
    'seen_utrs':          set(),
    'vendor_day_counts':  {},
    'all_transactions':   [],
    'risky_transactions': [],
    'stats': {'scanned': 0, 'flagged': 0, 'high_risk': 0, 'clean': 0},
    'complaints':         [],
}
lock = threading.Lock()


# ── Rule Engine ────────────────────────────────────────────────────
def is_suspicious_pan(pan):
    if pd.isna(pan): return True
    pan = str(pan).strip().upper()
    if not re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', pan): return True
    return any(p in pan for p in ['00000', '11111', '22222', '99999', 'AAAAA', 'XXXXX'])


def run_rules(df, seen_invoices, seen_utrs, vdc):
    df = df.copy()
    df['rule_flags'] = 0
    df['reasons']    = ''

    def flag(idx, reason):
        df.at[idx, 'rule_flags'] += 1
        cur = df.at[idx, 'reasons']
        df.at[idx, 'reasons'] = reason if cur == '' else cur + '||' + reason

    for idx, row in df.iterrows():
        amt = float(row['gross_amount'])
        tds = float(row['tds_deduction'])
        hr  = int(row['hour'])
        inv = str(row['invoice_no'])
        utr = str(row.get('utr_number', ''))
        vid = str(row['vendor_id'])
        dt  = str(row['date'])
        key = f"{vid}_{dt}"

        # R1 Ghost PAN
        if is_suspicious_pan(row['vendor_pan']):
            flag(idx, f"Ghost Vendor — Invalid PAN [{row['vendor_pan']}]")
        # R2 High Amount
        if amt > 1_000_000:
            flag(idx, f"High Amount — ₹{amt:,.0f}")
        # R3 Duplicate Invoice
        if inv in seen_invoices:
            flag(idx, f"Duplicate Invoice [{inv}]")
        seen_invoices.add(inv)
        # R4 Low TDS
        if amt > 500_000 and tds < amt * 0.01:
            flag(idx, f"Low TDS — {(tds/amt*100):.2f}% on ₹{amt:,.0f}")
        # R5 Off-hour
        if hr >= 22 or hr <= 6:
            flag(idx, f"Off-Hour Payment — at {hr:02d}:00 hrs")
        # R6 Multiple payments same vendor same day
        vdc[key] = vdc.get(key, 0) + 1
        if vdc[key] > 2:
            flag(idx, f"Multiple Payments — {vdc[key]}x same vendor today")
        # R7 Round figure
        if amt % 100_000 == 0 and amt > 100_000:
            flag(idx, f"Round Figure — ₹{amt:,.0f}")
        # R8 Duplicate UTR
        if utr and utr != 'nan':
            if utr in seen_utrs:
                flag(idx, f"Duplicate UTR [{utr}]")
            seen_utrs.add(utr)
        # R9 TDS exceeds gross
        if tds > amt:
            flag(idx, f"TDS Exceeds Gross — TDS ₹{tds:,.0f} > ₹{amt:,.0f}")
        # R10 Threshold dodging
        if 480_000 <= amt < 500_000 and tds < amt * 0.02:
            flag(idx, f"Threshold Dodging — ₹{amt:,.0f} just below ₹5L limit")

    df['rule_score'] = (df['rule_flags'] / 10) * 100
    return df


def engineer_features(df, vdc):
    df = df.copy()
    df['tds_ratio']           = df['tds_deduction'] / (df['gross_amount'] + 1)
    df['amount_to_tds_ratio'] = df['gross_amount']  / (df['tds_deduction'] + 1)
    df['is_round_amount']     = ((df['gross_amount'] % 100_000 == 0) & (df['gross_amount'] > 100_000)).astype(int)
    df['is_friday']           = (df['day_of_week'] == 4).astype(int)
    df['is_weekend']          = (df['day_of_week'] >= 5).astype(int)
    df['is_offhour']          = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
    df['is_near_threshold']   = ((df['gross_amount'] >= 480_000) & (df['gross_amount'] < 500_000)).astype(int)
    scheme_avg = df.groupby('scheme_name')['gross_amount'].transform('mean')
    df['amount_vs_scheme_avg'] = df['gross_amount'] / (scheme_avg + 1)
    vendor_freq = df.groupby('vendor_id')['transaction_id'].transform('count')
    df['vendor_txn_history']  = vendor_freq
    df['scheme_encoded']      = df['scheme_name'].map(scheme_map).fillna(-1).astype(int)
    df['vendor_encoded']       = df['vendor_name'].map(vendor_map).fillna(-1).astype(int)
    df['same_day_count']      = df.apply(
        lambda r: vdc.get(f"{r['vendor_id']}_{r['date']}", 1), axis=1
    )
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    return df


# ── Background Processor ───────────────────────────────────────────
def process_loop():
    print("🔄 Background processor started — watching CSV...")
    while True:
        try:
            csv_path = os.path.join(BASE_DIR, WATCH_FILE)
            if not os.path.exists(csv_path):
                time.sleep(POLL_INTERVAL)
                continue

            try:
                df_all = pd.read_csv(csv_path)
            except Exception:
                time.sleep(POLL_INTERVAL)
                continue

            with lock:
                lrc = state['last_row_count']

            if len(df_all) <= lrc:
                time.sleep(POLL_INTERVAL)
                continue

            new_rows = df_all.iloc[lrc:].copy()
            with lock:
                state['last_row_count'] = len(df_all)

            if new_rows.empty:
                time.sleep(POLL_INTERVAL)
                continue

            # Parse types
            new_rows['gross_amount']            = pd.to_numeric(new_rows['gross_amount'], errors='coerce').fillna(0)
            new_rows['tds_deduction']           = pd.to_numeric(new_rows['tds_deduction'], errors='coerce').fillna(0)
            new_rows['actual_transaction_date'] = pd.to_datetime(new_rows['actual_transaction_date'], errors='coerce')
            new_rows['hour']                    = new_rows['actual_transaction_date'].dt.hour.fillna(12).astype(int)
            new_rows['day_of_week']             = new_rows['actual_transaction_date'].dt.dayofweek.fillna(0).astype(int)
            new_rows['date']                    = new_rows['actual_transaction_date'].dt.date
            new_rows                            = new_rows.reset_index(drop=True)

            # Rules + ML (state sets only written by this thread → no lock needed)
            new_rows = run_rules(new_rows, state['seen_invoices'], state['seen_utrs'], state['vendor_day_counts'])
            new_rows = engineer_features(new_rows, state['vendor_day_counts'])

            X = new_rows[FEATURE_COLS]
            new_rows['ml_risk_score']    = model.predict_proba(X)[:, 1] * 100
            new_rows['final_risk_score'] = (
                new_rows['ml_risk_score'] * 0.55 + new_rows['rule_score'] * 0.45
            ).astype(int)

            # Build records
            ts_now = datetime.now().strftime('%H:%M:%S')
            dt_now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            records = []
            for _, row in new_rows.iterrows():
                raw = str(row['reasons'])
                reasons = [r.strip() for r in raw.split('||') if r.strip()] if raw not in ('', 'nan') else []
                rec = {
                    'transaction_id':          str(row['transaction_id']),
                    'vendor_name':             str(row['vendor_name']),
                    'vendor_pan':              str(row['vendor_pan']),
                    'vendor_id':               str(row['vendor_id']),
                    'scheme_name':             str(row['scheme_name']),
                    'scheme_component':        str(row.get('scheme_component', '')),
                    'gross_amount':            float(row['gross_amount']),
                    'tds_deduction':           float(row['tds_deduction']),
                    'net_amount':              float(row['gross_amount'] - row['tds_deduction']),
                    'invoice_no':              str(row['invoice_no']),
                    'location_state':          str(row.get('location_state', '')),
                    'actual_transaction_date': str(row.get('actual_transaction_date', '')),
                    'purpose':                 str(row.get('purpose', '')),
                    'ddo_id':                  str(row.get('ddo_id', '')),
                    'utr_number':              str(row.get('utr_number', '')),
                    'hour':                    int(row['hour']),
                    'ml_risk_score':           round(float(row['ml_risk_score']), 1),
                    'rule_score':              int(row['rule_score']),
                    'final_risk_score':        int(row['final_risk_score']),
                    'rule_flags':              int(row['rule_flags']),
                    'reasons':                 reasons,
                    'is_risky':                bool(int(row['final_risk_score']) > RISK_THRESHOLD),
                    'is_critical':             bool(int(row['final_risk_score']) >= 75),
                    'timestamp':               ts_now,
                    'date_time':               dt_now,
                }
                records.append(rec)

            risky    = [r for r in records if r['is_risky']]
            critical = [r for r in records if r['is_critical']]
            clean    = [r for r in records if not r['is_risky']]

            with lock:
                state['all_transactions']   = (records + state['all_transactions'])[:400]
                state['risky_transactions'] = (risky   + state['risky_transactions'])[:200]
                state['stats']['scanned']  += len(records)
                state['stats']['flagged']  += len(risky)
                state['stats']['high_risk'] += len(critical)
                state['stats']['clean']    += len(clean)

        except Exception as e:
            import traceback
            print(f"[Processor Error] {e}")
            traceback.print_exc()

        time.sleep(POLL_INTERVAL)


# ── API Routes ─────────────────────────────────────────────────────
@app.route('/')
def serve_dashboard():
    return send_from_directory(BASE_DIR, 'dashboard.html')

@app.route('/api/stats')
def get_stats():
    with lock:
        s = dict(state['stats'])
    total           = s['scanned']
    s['flag_rate']  = round(s['flagged']   / total * 100, 1) if total else 0.0
    s['clear_rate'] = round(s['clean']     / total * 100, 1) if total else 0.0
    return jsonify(s)

@app.route('/api/transactions')
def get_transactions():
    page  = int(request.args.get('page', 1))
    limit = int(request.args.get('limit', 100))
    with lock:
        data = list(state['all_transactions'])
    total = len(data)
    start = (page - 1) * limit
    return jsonify({'data': data[start:start+limit], 'total': total, 'page': page})

@app.route('/api/risky')
def get_risky():
    limit = int(request.args.get('limit', 60))
    with lock:
        data = list(state['risky_transactions'][:limit])
    return jsonify(data)

@app.route('/api/complaints', methods=['GET'])
def get_complaints():
    with lock:
        return jsonify(list(state['complaints']))

@app.route('/api/complaints', methods=['POST'])
def raise_complaint():
    data = request.json or {}
    with lock:
        cid = f"CMP-{len(state['complaints'])+1:04d}"
        complaint = {
            'id':               cid,
            'transaction_id':   data.get('transaction_id', ''),
            'vendor_name':      data.get('vendor_name', ''),
            'amount':           data.get('amount', 0),
            'final_risk_score': data.get('final_risk_score', 0),
            'notes':            data.get('notes', ''),
            'flags':            data.get('flags', []),
            'raised_at':        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'status':           'Pending Review',
        }
        state['complaints'].append(complaint)
    return jsonify({'success': True, 'complaint_id': cid})


# ── Entry Point ────────────────────────────────────────────────────
if __name__ == '__main__':
    threading.Thread(target=process_loop, daemon=True).start()
    print("\n" + "=" * 55)
    print("  PFMS Shield — Dashboard API Server")
    print("  Open dashboard: http://localhost:5000")
    print("=" * 55 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True, use_reloader=False)
