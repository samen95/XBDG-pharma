"""Real-data disruption analysis, part A: do drug recalls precede new drug shortages?

Data: openFDA Drug Enforcement events (prepared in E1, events.pkl), openFDA Drug Shortages snapshot (last updated
2026-11-13), openFDA NDC Directory (substance dictionary). Unit: recall event. Outcome: a NEW shortage posting for a
substance named in the recall within 365 days after the recall was initiated (no posting for that substance before the
recall in the snapshot). Window: recalls initiated 2020-01-01 to 2025-10-31 (full 365-day follow-up before the snapshot).
Caveat: the shortage file is a current snapshot; resolved shortages drop out, so older outcomes are under-counted.
Usage: python d1_recall_shortage.py <e1_out_dir> <fda_dir> <out_dir>
"""
import json, os, re, sys
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

E1, FDA, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
R = {}
SALTS = set('hydrochloride hcl sulfate sodium potassium calcium magnesium acetate citrate phosphate maleate tartrate fumarate '
            'succinate besylate mesylate bromide chloride hydrobromide monohydrate dihydrate trihydrate anhydrous disodium '
            'tromethamine lactate gluconate bitartrate propionate dipropionate valerate hyclate injection tablet tablets capsule '
            'capsules solution suspension oral usp extended release er dr and in for'.split())
def core(name):
    w = [t for t in re.split(r'[^a-z0-9]+', str(name).lower()) if t and t not in SALTS and not t.isdigit()]
    return ' '.join(w[:2]) if len(w) and len(w[0]) >= 4 else None

# substance dictionary from the NDC Directory (human prescription drugs)
ndc = json.load(open(os.path.join(FDA, 'drug-ndc-0001-of-0001.json')))['results']
names = set()
for p in ndc:
    if p.get('product_type') != 'HUMAN PRESCRIPTION DRUG': continue
    for ai in p.get('active_ingredients', []) or []:
        c = core(ai.get('name'))
        if c: names.add(c)
# keep single-word cores and the first word of two-word cores where the first word is distinctive
dic = {}
for c in names:
    first = c.split()[0]
    if len(first) >= 5: dic.setdefault(first, c)
R['dictionary_size'] = len(dic)

sh = pd.json_normalize(json.load(open(os.path.join(FDA, 'drug-shortages-0001-of-0001.json')))['results'])
sh['post'] = pd.to_datetime(sh.initial_posting_date, format='%m/%d/%Y', errors='coerce')
sh['core'] = sh.generic_name.map(lambda g: (core(g) or '').split(' ')[0] or None)
first_post = sh.dropna(subset=['core']).groupby('core').post.min()
R['shortage_records'] = len(sh); R['shortage_substances'] = int(first_post.size)

ev = pd.read_pickle(os.path.join(E1, 'events.pkl'))
tok = ev['product'].fillna('').str.lower().map(lambda s: set(re.split(r'[^a-z0-9]+', s)))
ev['subs'] = tok.map(lambda t: sorted(k for k in t if k in dic))
ev = ev[(ev.init >= '2020-01-01') & (ev.init <= '2025-10-31')].copy()
R['events_in_window'] = len(ev); ev = ev[ev.subs.map(len) > 0].copy(); R['events_with_substance'] = len(ev)

def outcome(r):
    hit, prior = 0, 0
    for s in r.subs:
        p = first_post.get(s)
        if p is None or pd.isna(p): continue
        if p <= r.init: prior = 1
        elif p <= r.init + pd.Timedelta(days=365): hit = 1
    return pd.Series({'new_shortage': hit, 'prior_shortage': prior})
ev[['new_shortage', 'prior_shortage']] = ev.apply(outcome, axis=1)
ev = ev[ev.prior_shortage == 0].copy(); R['events_analysed'] = len(ev)
ev['cls'] = ev.sev.map({1: 'III', 2: 'II', 3: 'I'})
txt = (ev['product'].fillna('') + ' ' + ev['reason'].fillna('')).str.lower()
ev['injectable'] = txt.str.contains(r'inject|vial|intraven|syringe|infusion|ampul').astype(int)
ev['sterility'] = ev.reason_cat.str.contains('steril|microb|contamin|particulate', regex=True).astype(int)
ev['cgmp'] = ev.reason_cat.str.contains('cgmp', regex=True).astype(int)
ev['nationwide'] = ev.dist_nationwide
ev['firm_repeat'] = (ev.firm_prior_events > 0).astype(int)
ev['year'] = ev.init.dt.year

tab = ev.groupby('cls').new_shortage.agg(['size', 'sum', 'mean']).rename(columns={'size': 'events', 'sum': 'followed_by_new_shortage', 'mean': 'rate'})
tab.to_csv(os.path.join(OUT, 'd1_rate_by_class.csv'))
R['rate_overall'] = float(ev.new_shortage.mean()); R['n_outcomes'] = int(ev.new_shortage.sum())
R['rate_by_class'] = tab.to_dict('index')
for v in ['injectable', 'sterility', 'cgmp', 'nationwide', 'firm_repeat']:
    R[f'rate_by_{v}'] = ev.groupby(v).new_shortage.mean().round(4).to_dict()
m = smf.logit('new_shortage ~ C(cls, Treatment("III")) + injectable + sterility + nationwide + firm_repeat + C(year)', data=ev).fit(disp=False)
ci = np.exp(m.conf_int()); ors = pd.DataFrame({'OR': np.exp(m.params), 'lo': ci[0], 'hi': ci[1], 'p': m.pvalues})
ors.to_csv(os.path.join(OUT, 'd1_logit_or.csv'))
R['logit'] = ors.drop(index=[i for i in ors.index if 'year' in i]).round(3).to_dict('index')
# time from recall to the new shortage posting
lag = []
for r in ev[ev.new_shortage == 1].itertuples():
    ps = [first_post[s] for s in r.subs if s in first_post and first_post[s] > r.init]
    if ps: lag.append((min(ps) - r.init).days)
R['lag_days_median_iqr'] = [float(np.median(lag)), float(np.percentile(lag, 25)), float(np.percentile(lag, 75))] if lag else None
ex = ev[ev.new_shortage == 1].sort_values('init')[['event_id', 'init', 'cls', 'reason_cat', 'subs']].head(12)
ex.assign(init=ex.init.dt.date.astype(str), subs=ex.subs.map(', '.join)).to_csv(os.path.join(OUT, 'd1_examples.csv'), index=False)
json.dump(R, open(os.path.join(OUT, 'd1_results.json'), 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float)[:3000])
