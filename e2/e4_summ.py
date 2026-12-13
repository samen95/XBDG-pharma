"""Summaries of E4 part A. Usage: python e4_summ.py <dir>"""
import os, sys, json
import numpy as np, pandas as pd
D = sys.argv[1]
I = pd.read_csv(os.path.join(D, 'e4_incidents.csv')); R = pd.read_csv(os.path.join(D, 'e4_runs.csv'))
ORDER = ['P', 'P+A', 'P+A+G-', 'P+A+G', 'S+A+G']
rng = np.random.default_rng(20261212)
out = []
for (cap, sens), g in I.groupby(['cap', 'sens']):
    for d in ORDER:
        x = g[g.design == d]; rr = R[(R.cap == cap) & (R.sens == sens) & (R.design == d)]
        harm = x.groupby(['seed', 'level']).dispensed_before_decision.sum()
        bs = [harm.sample(len(harm), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(1000)]
        row = dict(cap=cap, sens=sens, design=d, incidents=len(x), share_decided=x.decided.mean(),
                   median_delay_d=x.delay_d.median(), units_dispensed_per_run=harm.mean(), units_lo=np.percentile(bs, 2.5), units_hi=np.percentile(bs, 97.5),
                   false_reviewed_per_run=rr.false_reviewed.mean(), wrongful_holds_per_run=rr.wrongful_holds.mean(),
                   mean_backlog=rr.mean_backlog.mean(), unreviewed_at_end=rr.unreviewed_at_end.mean(),
                   false_first_half=rr.false_reviewed_first_half.mean(), false_second_half=rr.false_reviewed_second_half.mean())
        for sc in ['S1', 'S1c', 'S2', 'S2b', 'S3', 'S4', 'S5', 'S7', 'S7b']:
            y = x[x.scen == sc]; row[f'{sc}_decided'] = y.decided.mean(); row[f'{sc}_delay'] = y.delay_d.median()
        out.append(row)
T = pd.DataFrame(out); T.to_csv(os.path.join(D, 'e4_summary.csv'), index=False)
pd.set_option('display.width', 250)
print(T[['cap', 'sens', 'design', 'share_decided', 'median_delay_d', 'units_dispensed_per_run', 'units_lo', 'units_hi', 'false_reviewed_per_run', 'wrongful_holds_per_run', 'mean_backlog', 'false_first_half', 'false_second_half']].round(2).to_string())
print(T[['cap', 'sens', 'design'] + [c for c in T.columns if c.endswith('_decided') and c != 'share_decided']].round(2).to_string())
print(T[['cap', 'sens', 'design'] + [c for c in T.columns if c.endswith('_delay')]].round(1).to_string())
