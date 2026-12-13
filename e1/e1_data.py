"""E1 step 1: build the event-level analysis table from the openFDA Drug Enforcement bulk file.

Usage: python e1_data.py <raw_json_path> <out_dir>

Unit of analysis: recall event (event_id). Outcome: most severe FDA class recorded for the event,
mapped Class III=1, Class II=2, Class I=3. Only fields plausibly known at recall_initiation_date are
used as predictors. Firm history uses strictly earlier events only.
"""
import json, re, sys, os
import numpy as np
import pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
log = []
def note(msg):
    log.append(msg); print(msg)

blob = json.load(open(RAW))
meta = blob['meta']
df = pd.DataFrame(blob['results'])
note(f"openFDA last_updated: {meta.get('last_updated')}; records in file: {len(df)}")

# ---- record-level cleaning -------------------------------------------------
SEV = {'Class III': 1, 'Class II': 2, 'Class I': 3}
df['sev'] = df['classification'].map(SEV)
n_unclass = df['sev'].isna().sum()
note(f"records without a standard class (dropped): {n_unclass} "
     f"({df.loc[df.sev.isna(),'classification'].value_counts().to_dict()})")
df = df[df['sev'].notna()].copy()
note(f"records after dropping unclassified: {len(df)}")

for c in ['recall_initiation_date', 'center_classification_date', 'report_date']:
    df[c + '_dt'] = pd.to_datetime(df[c], format='%Y%m%d', errors='coerce')
note(f"records with unparseable initiation date: {df.recall_initiation_date_dt.isna().sum()}")

def norm_firm(s):
    s = (s or '').lower()
    s = re.sub(r'[^a-z0-9 ]', ' ', s)
    s = re.sub(r'\b(inc|llc|ltd|limited|corp|corporation|co|company|lp|plc|pvt|private|gmbh|sa|ag|usa|us)\b', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()
df['firm_key'] = df['recalling_firm'].map(norm_firm)

CLASS_TOKEN = re.compile(r'\bclass\s+(?:i{1,3}|[123])\b', re.I)
def clean_text(s):
    return CLASS_TOKEN.sub(' ', s or '').strip()

def route_of(o):
    r = set(o.get('route', [])) if isinstance(o, dict) else set()
    if not r: return 'unknown'
    if r & {'INTRAVENOUS', 'INTRAMUSCULAR', 'SUBCUTANEOUS', 'INTRADERMAL', 'INTRATHECAL', 'EPIDURAL', 'INTRAVITREAL', 'INTRA-ARTICULAR'}: return 'injectable'
    if 'ORAL' in r: return 'oral'
    if 'OPHTHALMIC' in r: return 'ophthalmic'
    if r & {'TOPICAL', 'TRANSDERMAL', 'CUTANEOUS'}: return 'topical'
    return 'other'
def rx_of(o):
    p = set(o.get('product_type', [])) if isinstance(o, dict) else set()
    if 'HUMAN PRESCRIPTION DRUG' in p: return 'rx'
    if 'HUMAN OTC DRUG' in p: return 'otc'
    return 'unknown'
df['route_grp'] = df['openfda'].map(route_of)
df['rx_otc'] = df['openfda'].map(rx_of)

# ---- event-level aggregation ----------------------------------------------
def first_nonunknown(s):
    v = [x for x in s if x != 'unknown']
    return v[0] if v else 'unknown'

ev = df.groupby('event_id').agg(
    sev=('sev', 'max'),
    n_classes=('sev', 'nunique'),
    init=('recall_initiation_date_dt', 'first'),
    classified=('center_classification_date_dt', 'min'),
    firm_key=('firm_key', 'first'),
    firm_name=('recalling_firm', 'first'),
    country=('country', 'first'),
    voluntary_mandated=('voluntary_mandated', 'first'),
    notification=('initial_firm_notification', 'first'),
    reason=('reason_for_recall', lambda s: ' . '.join(sorted(set(map(clean_text, s))))),
    product=('product_description', lambda s: ' . '.join(sorted(set(s)))[:5000]),
    distribution=('distribution_pattern', lambda s: ' . '.join(sorted(set(s)))),
    route_grp=('route_grp', first_nonunknown),
    rx_otc=('rx_otc', first_nonunknown),
    n_records=('recall_number', 'size'),
).reset_index()
note(f"events: {len(ev)}; mixed-class events (outcome = most severe class): {(ev.n_classes > 1).sum()}")
ev = ev[ev.init.notna()].copy()

# Reason category = FDA's standard lead phrase before the first colon
ev['reason_cat'] = (ev['reason'].str.split(' . ').str[0].str.split(':').str[0]
                    .str.strip().str.lower().str.replace(r'\s+', ' ', regex=True))

# Distribution scope flags (text known when the recall is initiated)
US_STATES = ['alabama','alaska','arizona','arkansas','california','colorado','connecticut','delaware','florida','georgia',
 'hawaii','idaho','illinois','indiana','iowa','kansas','kentucky','louisiana','maine','maryland','massachusetts','michigan',
 'minnesota','mississippi','missouri','montana','nebraska','nevada','new hampshire','new jersey','new mexico','new york',
 'north carolina','north dakota','ohio','oklahoma','oregon','pennsylvania','rhode island','south carolina','south dakota',
 'tennessee','texas','utah','vermont','virginia','washington','west virginia','wisconsin','wyoming']
ABBR = ['AL','AK','AZ','AR','CA','CO','CT','DE','FL','GA','HI','ID','IL','IN','IA','KS','KY','LA','ME','MD','MA','MI','MN','MS',
 'MO','MT','NE','NV','NH','NJ','NM','NY','NC','ND','OH','OK','OR','PA','RI','SC','SD','TN','TX','UT','VT','VA','WA','WV','WI','WY']
def n_states(t):
    tl = t.lower()
    names = {s for s in US_STATES if re.search(r'\b' + s + r'\b', tl)}
    if 'west virginia' in names: names.discard('virginia') if not re.search(r'(?<!west )virginia', tl) else None
    abbr = {a for a in ABBR if re.search(r'\b' + a + r'\b', t)}
    return max(len(names), len(abbr))
d = ev['distribution'].fillna('')
ev['dist_nationwide'] = d.str.contains(r'nation\s*wide|throughout the (?:u\.?s|united states)|all 50|across the (?:u\.?s|united states)', case=False, regex=True).astype(int)
ev['dist_international'] = d.str.contains(r'world\s*wide|international|foreign|canada|mexico|europe|asia|africa|australia|japan|china|india', case=False, regex=True).astype(int)
ev['dist_n_states'] = d.map(n_states)
ev['dist_patients'] = d.str.contains(r'patient|consumer|dispensed', case=False, regex=True).astype(int)
ev['dist_hospital'] = d.str.contains(r'hospital|clinic|physician|medical cent', case=False, regex=True).astype(int)
ev['dist_wholesale'] = d.str.contains(r'wholesal|distributor', case=False, regex=True).astype(int)
ev['dist_govt'] = d.str.contains(r'military|government|veteran|\bva\b|federal', case=False, regex=True).astype(int)

ev['country_grp'] = ev['country'].where(ev['country'].isin(['United States', 'Canada', 'India', 'China']), 'Other')
ev['voluntary_mandated'] = ev['voluntary_mandated'].replace({'': 'missing'})
ev['notification'] = ev['notification'].replace({'': 'missing'})

# ---- firm history: strictly earlier events only ----------------------------
ev = ev.sort_values(['init', 'event_id']).reset_index(drop=True)
prior_n, prior_c1, days_last = [], [], []
for _, g in ev.groupby('firm_key', sort=False):
    pass
hist = {}
for i, r in ev.iterrows():
    h = hist.get(r.firm_key, [])
    earlier = [x for x in h if x[0] < r.init]                     # strictly earlier initiation
    prior_n.append(len(earlier))
    prior_c1.append(sum(1 for x in earlier if x[2] == 3 and pd.notna(x[1]) and x[1] < r.init))  # class known before focal init
    days_last.append((r.init - max(x[0] for x in earlier)).days if earlier else np.nan)
    hist.setdefault(r.firm_key, []).append((r.init, r.classified, r.sev))
ev['firm_prior_events'] = prior_n
ev['firm_prior_classI_known'] = prior_c1
ev['firm_first_recall'] = ev['firm_prior_events'].eq(0).astype(int)
ev['firm_days_since_last'] = pd.Series(days_last).fillna(3650).clip(upper=3650)

note(f"event outcome distribution: {ev.sev.value_counts().sort_index().to_dict()} (1=Class III, 2=Class II, 3=Class I)")
note(f"initiation date range: {ev.init.min().date()} to {ev.init.max().date()}")
ev.to_pickle(os.path.join(OUT, 'events.pkl'))
ev.drop(columns=['product']).to_csv(os.path.join(OUT, 'events.csv'), index=False)

# ---- data dictionary and missingness ---------------------------------------
dd = pd.DataFrame({'column': ev.columns, 'dtype': [str(t) for t in ev.dtypes],
                   'missing_or_unknown_share': [float(((ev[c].isna()) | (ev[c].astype(str).isin(['', 'unknown', 'missing', 'N/A']))).mean()) for c in ev.columns]})
dd.to_csv(os.path.join(OUT, 'data_dictionary_events.csv'), index=False)
rec_miss = pd.DataFrame({'field': df.columns,
                         'empty_share': [float((df[c].isna() | df[c].astype(str).isin(['', '[]', '{}'])).mean()) for c in df.columns]})
rec_miss.to_csv(os.path.join(OUT, 'missingness_records.csv'), index=False)
open(os.path.join(OUT, 'cleaning_log.txt'), 'w').write('\n'.join(log) + '\n')
