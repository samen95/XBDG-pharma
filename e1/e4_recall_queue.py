"""E4 integration test, part B: real FDA recalls through the governance queue.
Test-period recall events (n = 711) arrive on their initiation date. A review team can review k events per week.
Policies: first-in-first-out, priority by XGBoost P(Class I), priority by the ordinal model's P(Class I),
random order, and an oracle that knows the true class (upper bound).
Outcomes for true Class I events: days from initiation to review, and the share reviewed before FDA classified them.
Usage: python e4_recall_queue.py <e1_out_dir> <out_dir>
"""
import sys, os, json
import numpy as np
OUTDIR, DEST = sys.argv[1], sys.argv[2]
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e1_fix.py')).read()
head = s.split('# ---------------- 1 baselines with intervals')[0]
head = head.replace("final = {k: fit_model(k, best[k], Xtv, ytv) for k in ['ordinal', 'rf', 'xgb']}",
                    "final = {k: fit_model(k, best[k], Xtv, ytv) for k in ['ordinal', 'xgb']}")
exec(head, globals())
os.makedirs(DEST, exist_ok=True)
T = pd.DataFrame({'event_id': Xte.event_id.astype(str).values, 'init': Xte.init.values, 'classified': Xte.classified.values,
                  'y': yte, 'p_xgb': P['xgb'][:, 2], 'p_ord': P['ordinal'][:, 2]})
T.to_csv(os.path.join(DEST, 'e4_test_events.csv'), index=False)
rng = np.random.default_rng(SEED)
T['day'] = (T.init - T.init.min()).dt.days; T['cls_day'] = (T.classified - T.init.min()).dt.days
T['rand'] = rng.random(len(T))
pol = {'FIFO': None, 'XGBoost priority': 'p_xgb', 'Ordinal priority': 'p_ord', 'Random': 'rand', 'Oracle (true class)': 'y'}
rows = []
for k in (4, 6, 8):
    for name, col in pol.items():
        rev = {}; queue = []; end = int(T.day.max()) + 400
        order = T.sort_values('day')
        it = iter(order.itertuples(index=False)); nxt = next(it, None)
        for d in range(0, end):
            while nxt is not None and nxt.day <= d: queue.append(nxt); nxt = next(it, None)
            if d % 7 == 6 and queue:                                  # weekly review meeting
                if col: queue.sort(key=lambda r: (-getattr(r, col), r.day))
                else: queue.sort(key=lambda r: r.day)
                for r in queue[:k]: rev[r.event_id] = d
                queue = queue[k:]
        T['rev_day'] = T.event_id.map(rev)
        T['unrev'] = T.rev_day.isna(); T['rev_day'] = T.rev_day.fillna(end)   # never reviewed: waits to the end (lower bound)
        c1 = T[T.y == 2]
        wait = c1.rev_day - c1.day
        rows.append(dict(capacity_per_week=k, policy=name, classI_n=len(c1), classI_wait_median=float(wait.median()),
                         classI_wait_p90=float(wait.quantile(.9)), classI_reviewed_before_fda=float((c1.rev_day <= c1.cls_day).mean()),
                         all_wait_median=float((T.rev_day - T.day).median()),
                         classII_III_wait_median=float((T[T.y < 2].rev_day - T[T.y < 2].day).median()),
                         share_never_reviewed=float(T.unrev.mean()), classI_never_reviewed=float(c1.unrev.mean())))
R = pd.DataFrame(rows); R.to_csv(os.path.join(DEST, 'e4_recall_queue.csv'), index=False)
print('arrivals per week:', round(len(T) / ((T.day.max() + 1) / 7), 2))
print(R.round(2).to_string())
