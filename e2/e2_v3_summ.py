"""Summaries of E2 version 3. Usage: python e2_v3_summ.py <out_dir> <part>"""
import json, os, sys
import numpy as np, pandas as pd
OUT, PART = sys.argv[1:3]; S = {}
inc = pd.read_csv(os.path.join(OUT, f'inc_{PART}.csv')); run = pd.read_csv(os.path.join(OUT, f'run_{PART}.csv'))
inc['placebo'] = inc.get('placebo', pd.Series(False, index=inc.index)).fillna(False).astype(bool)
real = inc[~inc.placebo]
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)
rows = []
for (c, s, lv), g in real.groupby(['cond', 'scen', 'level']):
    k, n = int(g.detected.sum()), len(g); lo, hi = wilson(k, n)
    rows.append(dict(cond=c, scen=s, level=lv, n=n, detected=k / n, lo=lo, hi=hi, median_delay_d=g.delay_h.median() / 24))
for (c, s), g in real.groupby(['cond', 'scen']):
    k, n = int(g.detected.sum()), len(g); lo, hi = wilson(k, n)
    rows.append(dict(cond=c, scen=s, level='both', n=n, detected=k / n, lo=lo, hi=hi, median_delay_d=g.delay_h.median() / 24))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, f'sum_detect_{PART}.csv'), index=False)
both = T[T.level == 'both']
S['detection_both'] = both.pivot(index='cond', columns='scen', values='detected').round(3).to_dict('index')
S['delay_days_both'] = both.pivot(index='cond', columns='scen', values='median_delay_d').round(2).to_dict('index')
if inc.placebo.any():
    pl = inc[inc.placebo].groupby(['cond', 'scen']).detected.mean().unstack().round(3)
    pl.to_csv(os.path.join(OUT, f'sum_placebo_{PART}.csv')); S['placebo_detection'] = pl.to_dict('index')
run['false_per_10k'] = run.n_false / run.n_events * 1e4; run['alerts_per_day'] = run.n_alerts / 180; run['false_per_day'] = run.n_false / 180
W = run.groupby(['cond', 'level'])[['false_per_10k', 'alerts_per_day', 'false_per_day']].mean().round(2)
W.to_csv(os.path.join(OUT, f'sum_workload_{PART}.csv')); S['workload'] = W.reset_index().to_dict('records')
if 'variant' in run and run.variant.nunique() > 1:
    V = run.groupby(['variant', 'cond'])[['false_per_10k']].mean().round(2).unstack(0); V.to_csv(os.path.join(OUT, f'sum_variant_false_{PART}.csv'))
    D = real.groupby(['variant', 'cond', 'scen']).detected.mean().unstack(1).round(3); D.to_csv(os.path.join(OUT, f'sum_variant_detect_{PART}.csv'))
rp = os.path.join(OUT, f'recall_{PART}.csv')
if os.path.exists(rp):
    rc = pd.read_csv(rp)
    rc['in_channel'] = rc.at_dispensers - rc.dispensed_before
    Rq = rc.groupby('scenario').agg(recalls=('rec', 'size'), lot_units=('lot_units', 'mean'), in_channel=('in_channel', 'mean'),
                                    exposed_tiered=('exposed_tiered', 'mean'), exposed_shared=('exposed_shared', 'mean'),
                                    days_all_tiered_median=('days_all_notified_tiered', 'median'),
                                    days_all_shared=('days_all_notified_shared', 'median')).round(2)
    Rq['exposure_reduction_pct'] = (100 * (1 - Rq.exposed_shared / Rq.exposed_tiered)).round(1)
    Rq.to_csv(os.path.join(OUT, f'sum_recall_{PART}.csv')); S['recall'] = Rq.reset_index().to_dict('records')
json.dump(S, open(os.path.join(OUT, f'sum_{PART}.json'), 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in S.items() if k != 'workload'}, indent=0, default=float)[:6000])
print(W.xs('high', level='level').to_string())
