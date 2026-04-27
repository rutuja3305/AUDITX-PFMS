"""
PFMS Shield — Live Transaction Generator
Generates 2 realistic government vendor transactions every 4 seconds.
Runs forever until Ctrl+C.
Usage: python generator.py
"""

import csv
import time
import random
import string
from datetime import datetime
import os

OUTPUT_FILE   = 'live_transactions.csv'
INTERVAL_SEC  = 4
TXN_PER_BATCH = 2

FIELDNAMES = [
    'transaction_id','sanction_number','sanction_date','actual_transaction_date',
    'scheme_name','scheme_component','vendor_id','vendor_name','vendor_pan',
    'invoice_no','gem_reference','gross_amount','tds_deduction','net_amount',
    'purpose','expense_type','utr_number','ddo_id','approver_id','status','location_state'
]

# ── Master Data ──────────────────────────────────────────────────────────────

SCHEMES = [
    ('PMAY',             'Housing',        'Supply of construction materials',    150000, 600000),
    ('PMGSY',            'Rural Roads',    'Road construction and repair work',   100000, 800000),
    ('MGNREGA',          'Asset Creation', 'Earthwork and canal construction',     80000, 400000),
    ('AMRUT',            'Water Supply',   'Pipeline and pump installation',      200000, 900000),
    ('AMRUT',            'Street Lighting','LED street light installation',       150000, 700000),
    ('Smart City Mission','Drainage',      'Storm water drainage work',           200000, 600000),
    ('Smart City Mission','Wi-Fi',         'Public Wi-Fi hotspot installation',   300000, 800000),
    ('Bridge Project',   'Main Bridge',    'RCC bridge construction',             500000,2500000),
    ('PMAY',             'Sanitation',     'Toilet construction under SBM',       100000, 400000),
    ('PMGSY',            'Approach Road',  'Approach road gravelling work',        80000, 500000),
]

CLEAN_VENDORS = [
    ('Horizon Builders Ltd',       'QRSTU2345N', 'VND_C001'),
    ('Sunrise Road Corp',          'VWXYZ6789O', 'VND_C002'),
    ('Bharat Contractors',         'ABCDE2345P', 'VND_C003'),
    ('TechCity Solutions',         'BCDEF3456Q', 'VND_C004'),
    ('Solid Ground Works',         'CDEFG4567R', 'VND_C005'),
    ('Clean City Corp',            'DEFGH5678S', 'VND_C006'),
    ('Modern Constructions',       'EFGHI6789T', 'VND_C007'),
    ('Road Masters India',         'FGHIJ7890U', 'VND_C008'),
    ('Green Earth Works',          'GHIJK8901V', 'VND_C009'),
    ('Aqua Works Ltd',             'JKLMN1234Y', 'VND_C010'),
    ('Pioneer Builders',           'KLMNO2345Z', 'VND_C011'),
    ('Fast Track Roads',           'LMNOP3456A', 'VND_C012'),
    ('National Water Works',       'MNOPQ4567B', 'VND_C013'),
    ('Steel Bridge Co',            'IJKLM0123X', 'VND_C014'),
    ('Metro Drain Works',          'LMNOP8888L', 'VND_C015'),
    ('Highway Builders Co',        'NOPQR0001N', 'VND_C016'),
    ('Build Right India',          'RSTUV4444R', 'VND_C017'),
    ('Village Works Co',           'MNOPQ4567B', 'VND_C018'),
    ('ConnectCity Ltd',            'QRSTU3333Q', 'VND_C019'),
    ('LightUp India Corp',         'HIJKL4444H', 'VND_C020'),
]

FRAUD_VENDORS = [
    # (name, pan, vendor_id, fraud_type)
    ('Ghost Engineering Pvt Ltd',  'ABCDE0000F', 'VND_F001', 'ghost_pan'),
    ('Fake Bridge Corp',           'AAAAA0000A', 'VND_F002', 'ghost_pan'),
    ('Shadow Roads Pvt Ltd',       'FGHIJ2222F', 'VND_F003', 'offhour'),
    ('Phantom Infra Services',     'XYZAB1111B', 'VND_F004', 'ghost_pan'),
    ('Quick Drain Works',          'PQRST9999C', 'VND_F005', 'high_amount'),
    ('Night Shift Builders',       'KLMNO3333D', 'VND_F006', 'offhour'),
    ('Zero TDS Contractors',       'BCDEF4444E', 'VND_F007', 'low_tds'),
    ('Round Figure Corp',          'CDEFG5555F', 'VND_F008', 'round_amount'),
    ('Threshold Dodger Ltd',       'STUVW6666G', 'VND_F009', 'threshold_dodge'),
    ('Multi Payment Services',     'TUVWX7777H', 'VND_F010', 'multi_pay'),
]

STATES = [
    'Maharashtra','Rajasthan','Bihar','Uttar Pradesh',
    'Tamil Nadu','Karnataka','Gujarat','Madhya Pradesh'
]

GEM_REFS    = [f'GEM/2026/{100000+i}' for i in range(500)]
DDO_LIST    = [f'DDO_{100+i}' for i in range(50)]
PAO_LIST    = [f'PAO_{10+i}'  for i in range(30)]

# ── Counters ─────────────────────────────────────────────────────────────────
txn_counter      = 1
invoice_pool     = [f'INV-{50000+i}' for i in range(10000)]
used_invoices    = []
utr_counter      = 9000000000
multi_pay_track  = {}   # vendor_id -> list of today's txn ids

def make_txn_id():
    global txn_counter
    tid = f'LIVE_TXN_{txn_counter:04d}'
    txn_counter += 1
    return tid

def make_utr():
    global utr_counter
    utr_counter += 1
    return f'UTR{utr_counter}'

def make_pan():
    letters = ''.join(random.choices(string.ascii_uppercase, k=5))
    digits  = ''.join(random.choices(string.digits, k=4))
    last    = random.choice(string.ascii_uppercase)
    return letters + digits + last

def fresh_invoice():
    inv = f'INV-{random.randint(10000,99999)}'
    used_invoices.append(inv)
    return inv

def duplicate_invoice():
    if used_invoices:
        return random.choice(used_invoices)
    return fresh_invoice()

# ── Transaction Builders ──────────────────────────────────────────────────────

def build_clean_txn(now):
    scheme, component, purpose, amt_min, amt_max = random.choice(SCHEMES)
    name, pan, vid = random.choice(CLEAN_VENDORS)
    amount   = random.randint(amt_min, amt_max)
    tds      = round(amount * random.uniform(0.05, 0.10))
    hour     = random.randint(9, 17)
    ts       = now.replace(hour=hour, minute=random.randint(0,59), second=0, microsecond=0)
    gem      = random.choice(GEM_REFS) if random.random() < 0.4 else ''
    return {
        'transaction_id':          make_txn_id(),
        'sanction_number':         f'SAN/{scheme.replace(" ","")[:6]}/{random.randint(1000,9999)}/2026',
        'sanction_date':           now.strftime('%Y-%m-%d'),
        'actual_transaction_date': ts.strftime('%Y-%m-%d %H:%M'),
        'scheme_name':             scheme,
        'scheme_component':        component,
        'vendor_id':               vid,
        'vendor_name':             name,
        'vendor_pan':              pan,
        'invoice_no':              fresh_invoice(),
        'gem_reference':           gem,
        'gross_amount':            amount,
        'tds_deduction':           tds,
        'net_amount':              amount - tds,
        'purpose':                 purpose,
        'expense_type':            'R',
        'utr_number':              make_utr(),
        'ddo_id':                  random.choice(DDO_LIST),
        'approver_id':             random.choice(PAO_LIST),
        'status':                  'Paid',
        'location_state':          random.choice(STATES),
    }

def build_fraud_txn(now, fraud_type=None):
    scheme, component, purpose, amt_min, amt_max = random.choice(SCHEMES)
    state = random.choice(STATES)

    if fraud_type is None:
        fraud_type = random.choice([
            'ghost_pan', 'high_amount', 'low_tds', 'offhour',
            'duplicate_invoice', 'round_amount', 'threshold_dodge',
            'multi_pay', 'tds_exceeds'
        ])

    # pick a matching fraud vendor when applicable
    matching = [v for v in FRAUD_VENDORS if v[3] == fraud_type]
    if matching:
        name, pan, vid, _ = random.choice(matching)
    else:
        name, pan, vid, _ = random.choice(FRAUD_VENDORS)

    hour   = random.randint(9, 17)
    ts     = now.replace(hour=hour, minute=random.randint(0,59), second=0, microsecond=0)
    amount = random.randint(amt_min, amt_max)
    tds    = round(amount * 0.05)

    if fraud_type == 'ghost_pan':
        pan    = random.choice(['AAAAA0000A','ABCDE0000F','XXXXX9999X','11111AAAA1'])
        amount = random.randint(500000, 1500000)
        tds    = 0

    elif fraud_type == 'high_amount':
        amount = random.randint(1200000, 3000000)
        tds    = round(amount * 0.05)

    elif fraud_type == 'low_tds':
        amount = random.randint(600000, 1500000)
        tds    = random.randint(0, int(amount * 0.005))   # almost zero

    elif fraud_type == 'offhour':
        hour = random.choice([0,1,2,3,23,22])
        ts   = now.replace(hour=hour, minute=random.randint(0,59), second=0, microsecond=0)

    elif fraud_type == 'duplicate_invoice':
        amount = random.randint(amt_min, amt_max)
        tds    = round(amount * 0.05)
        # invoice set at return time

    elif fraud_type == 'round_amount':
        amount = random.choice([200000,300000,500000,1000000,1500000,2000000])
        tds    = round(amount * 0.05)

    elif fraud_type == 'threshold_dodge':
        amount = random.randint(480000, 499999)
        tds    = random.randint(100, int(amount * 0.015))   # below 2%

    elif fraud_type == 'multi_pay':
        # same vendor, same day — will be generated in pairs by caller
        pass

    elif fraud_type == 'tds_exceeds':
        amount = random.randint(100000, 400000)
        tds    = amount + random.randint(1000, 50000)

    inv = duplicate_invoice() if fraud_type == 'duplicate_invoice' else fresh_invoice()

    return {
        'transaction_id':          make_txn_id(),
        'sanction_number':         f'SAN/{scheme.replace(" ","")[:6]}/{random.randint(1000,9999)}/2026',
        'sanction_date':           now.strftime('%Y-%m-%d'),
        'actual_transaction_date': ts.strftime('%Y-%m-%d %H:%M'),
        'scheme_name':             scheme,
        'scheme_component':        component,
        'vendor_id':               vid,
        'vendor_name':             name,
        'vendor_pan':              pan,
        'invoice_no':              inv,
        'gem_reference':           '',
        'gross_amount':            amount,
        'tds_deduction':           tds,
        'net_amount':              amount - tds,
        'purpose':                 purpose,
        'expense_type':            'R',
        'utr_number':              make_utr(),
        'ddo_id':                  random.choice(DDO_LIST),
        'approver_id':             random.choice(PAO_LIST),
        'status':                  'Paid',
        'location_state':          state,
    }

# ── Main Loop ─────────────────────────────────────────────────────────────────

def init_file():
    """Create fresh output file with header."""
    with open(OUTPUT_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
    print(f"📄 Created {OUTPUT_FILE}")

def append_txns(rows):
    with open(OUTPUT_FILE, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        for row in rows:
            writer.writerow(row)

def generate_batch():
    """
    Generate 2 transactions per batch.
    ~30% chance one of them is fraudulent.
    Occasionally injects special multi-payment burst.
    """
    now    = datetime.now()
    batch  = []

    for _ in range(TXN_PER_BATCH):
        roll = random.random()
        if roll < 0.65:
            batch.append(build_clean_txn(now))
        else:
            fraud_types = [
                'ghost_pan','high_amount','low_tds','offhour',
                'duplicate_invoice','round_amount','threshold_dodge','tds_exceeds'
            ]
            batch.append(build_fraud_txn(now, random.choice(fraud_types)))

    # every ~10 batches inject a multi-pay burst (3 txns to same vendor same day)
    if random.random() < 0.10:
        _, _, vid, _ = random.choice(FRAUD_VENDORS)
        burst_vendor = ('Multi Payment Services', 'TUVWX7777H', vid, 'multi_pay')
        for _ in range(3):
            row = build_fraud_txn(now, 'multi_pay')
            row['vendor_id']   = burst_vendor[2]
            row['vendor_name'] = burst_vendor[0]
            row['vendor_pan']  = burst_vendor[1]
            batch.append(row)

    return batch

if __name__ == '__main__':
    print("=" * 60)
    print("  PFMS SHIELD — Live Transaction Generator")
    print(f"  Generating {TXN_PER_BATCH} transactions every {INTERVAL_SEC}s")
    print("  Press Ctrl+C to stop")
    print("=" * 60)

    init_file()
    batch_num = 0

    try:
        while True:
            batch_num += 1
            batch = generate_batch()
            append_txns(batch)

            ids = [r['transaction_id'] for r in batch]
            print(f"[Batch {batch_num:04d}] {datetime.now().strftime('%H:%M:%S')} "
                  f"→ Generated: {', '.join(ids)}")

            time.sleep(INTERVAL_SEC)

    except KeyboardInterrupt:
        print(f"\n\n⛔ Generator stopped after {batch_num} batches "
              f"({batch_num * TXN_PER_BATCH} transactions)")