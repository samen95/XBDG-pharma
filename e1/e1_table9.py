"""Full Table 9 rows (all metrics, bootstrap intervals) for the two new baselines. Usage: python e1_table9.py <e1_out_dir>"""
import sys, os, json
import numpy as np
OUTDIR = sys.argv[1]
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e1_fix.py')).read()
head = s.split('# ---------------- 1 baselines with intervals')[0]
base = s.split('# ---------------- 1 baselines with intervals')[1].split("NM = {")[0]
exec(head, globals()); exec("#" + base, globals())
rows = []
B = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
for k, name in (('tfidf_lr', 'TF-IDF logistic regression (recall text)'), ('keyword3', 'Three-class keyword rule'), ('xgb', 'XGBoost')):
    pt = metrics(yte, P[k]); bs = pd.DataFrame([metrics(yte[b], P[k][b]) for b in B])
    d = pd.DataFrame([{m: metrics(yte[b], P['xgb'][b])[m] - metrics(yte[b], P[k][b])[m] for m in ('macro_f1', 'classI_pr_auc')} for b in B[:1000]]) if k != 'xgb' else None
    r = dict(model=name)
    for m in ('macro_f1', 'balanced_acc', 'classI_recall', 'classI_precision', 'classI_pr_auc', 'brier'):
        r[m] = pt[m]; r[m + '_lo'] = bs[m].quantile(.025); r[m + '_hi'] = bs[m].quantile(.975)
    if d is not None:
        for m in ('macro_f1', 'classI_pr_auc'):
            r['xgb_minus_' + m] = metrics(yte, P['xgb'])[m] - pt[m]; r['diff_lo_' + m] = d[m].quantile(.025); r['diff_hi_' + m] = d[m].quantile(.975)
    rows.append(r)
T = pd.DataFrame(rows); os.makedirs(os.path.join(OUTDIR, 'fix'), exist_ok=True)
T.to_csv(os.path.join(OUTDIR, 'fix', 'table9_new_rows.csv'), index=False); print(T.round(3).T.to_string())
