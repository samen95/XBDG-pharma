"""Real-data disruption analysis, part B: can late deliveries be flagged when the purchase order is placed?

Data: USAID Supply Chain Shipment Pricing Data (SCMS delivery history, 10,324 shipment lines, 2006-2015).
Outcome: delivered to client after the scheduled delivery date. Predictors: information known when the order is placed
(country, vendor, shipment mode, INCO term, fulfilment route, managing office, product group and sub-class, dosage form,
first-line designation, log line value, log quantity). Chronological split by scheduled delivery date:
train <= 2012, validation 2013, test 2014-2015. Models: base rate, logistic regression, XGBoost.
Usage: python d2_usaid_delay.py <csv> <out_dir>
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import xgboost as xgb

CSV, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
SEED = 20261205; rng = np.random.default_rng(SEED); R = {}
d = pd.read_csv(CSV)
d['sched'] = pd.to_datetime(d['Scheduled Delivery Date'], format='%d-%b-%y', errors='coerce')
d['deliv'] = pd.to_datetime(d['Delivered to Client Date'], format='%d-%b-%y', errors='coerce')
d = d.dropna(subset=['sched', 'deliv']).copy()
d['late_days'] = (d.deliv - d.sched).dt.days
d['late'] = (d.late_days > 0).astype(int)
d['log_value'] = np.log1p(pd.to_numeric(d['Line Item Value'], errors='coerce').fillna(0))
d['log_qty'] = np.log1p(pd.to_numeric(d['Line Item Quantity'], errors='coerce').fillna(0))
d['Shipment Mode'] = d['Shipment Mode'].fillna('Unknown')
R['n'] = len(d); R['late_share'] = float(d.late.mean()); R['late_days_median_if_late'] = float(d.loc[d.late == 1, 'late_days'].median())
R['late_days_p90_if_late'] = float(d.loc[d.late == 1, 'late_days'].quantile(.9))
R['late_by_mode'] = d.groupby('Shipment Mode').late.mean().round(3).to_dict()
R['late_by_year'] = d.groupby(d.sched.dt.year).late.mean().round(3).to_dict()
R['late_by_fulfill'] = d.groupby('Fulfill Via').late.mean().round(3).to_dict()
CAT = ['Country', 'Vendor', 'Shipment Mode', 'Vendor INCO Term', 'Fulfill Via', 'Managed By', 'Product Group',
       'Sub Classification', 'Dosage Form', 'First Line Designation']
NUM = ['log_value', 'log_qty']
y = d.late.values; yr = d.sched.dt.year
tr, va, te = (yr <= 2012).values, (yr == 2013).values, (yr >= 2014).values
R['split'] = {k: dict(n=int(m.sum()), late=float(y[m].mean())) for k, m in [('train', tr), ('val', va), ('test', te)]}
def pre(): return ColumnTransformer([('c', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=10), CAT), ('n', StandardScaler(), NUM)])
best = {}
for C in [0.03, 0.1, 0.3, 1.0]:
    m = Pipeline([('p', pre()), ('m', LogisticRegression(C=C, max_iter=3000, class_weight='balanced'))]).fit(d[tr], y[tr])
    best.setdefault('lr', []).append((average_precision_score(y[va], m.predict_proba(d[va])[:, 1]), C))
for md in [3, 5]:
    for n in [200, 500]:
        m = Pipeline([('p', pre()), ('m', xgb.XGBClassifier(max_depth=md, n_estimators=n, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                             random_state=SEED, n_jobs=2, eval_metric='logloss'))]).fit(d[tr], y[tr])
        best.setdefault('xgb', []).append((average_precision_score(y[va], m.predict_proba(d[va])[:, 1]), (md, n)))
blr = max(best['lr'])[1]; bx = max(best['xgb'])[1]; R['tuned'] = {'lr_C': blr, 'xgb_depth_trees': bx}
trva = tr | va
lr = Pipeline([('p', pre()), ('m', LogisticRegression(C=blr, max_iter=3000, class_weight='balanced'))]).fit(d[trva], y[trva])
xm = Pipeline([('p', pre()), ('m', xgb.XGBClassifier(max_depth=bx[0], n_estimators=bx[1], learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                                      random_state=SEED, n_jobs=2, eval_metric='logloss'))]).fit(d[trva], y[trva])
P = {'Base rate': np.full(te.sum(), y[trva].mean()), 'Logistic regression': lr.predict_proba(d[te])[:, 1], 'XGBoost': xm.predict_proba(d[te])[:, 1]}
yt = y[te]; lt = d.loc[te, 'late_days'].values
def capture(p, k):  # share of late shipments in the top-k% risk scores
    cut = np.quantile(p, 1 - k); return float(yt[p >= cut].sum() / yt.sum())
rows = []
B = [rng.integers(0, len(yt), len(yt)) for _ in range(1000)]
for name, p in P.items():
    pr = average_precision_score(yt, p); roc = roc_auc_score(yt, p) if name != 'Base rate' else 0.5
    bs = [average_precision_score(yt[b], p[b]) for b in B]
    rows.append(dict(model=name, pr_auc=pr, pr_lo=np.percentile(bs, 2.5), pr_hi=np.percentile(bs, 97.5), roc_auc=roc,
                     late_caught_top10=capture(p, .10) if name != 'Base rate' else 0.10, late_caught_top20=capture(p, .20) if name != 'Base rate' else 0.20,
                     long_delays_caught_top20=float(((lt > 30) & (p >= np.quantile(p, .8))).sum() / max((lt > 30).sum(), 1)) if name != 'Base rate' else 0.20))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, 'd2_test_performance.csv'), index=False)
R['test'] = T.round(3).to_dict('records'); R['test_n'] = int(te.sum()); R['test_late'] = int(yt.sum()); R['test_long_delays_gt30'] = int((lt > 30).sum())
json.dump(R, open(os.path.join(OUT, 'd2_results.json'), 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
