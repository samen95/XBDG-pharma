"""Semi-synthetic price test on real price dynamics (NADAC, CMS, weekly files 2024 and 2025).
Real weekly per-unit prices per NDC are kept as they are; inflated prices are injected at random NDC-weeks
(+10%, +25%, +50%, held for 4 weeks). Detectors:
  OWN   price > 1.2 x median of the NDC's own previous 8 weeks (the siloed buyer's rule, B4 in E2)
  ROBZ  log price change from the previous week beyond 4 robust SDs of the NDC's own past changes
  PEER  price > 1.3 x the median price of the same generic group that week (needs a shared view of other sellers' prices)
False alerts are counted on weeks without an injection. Usage: python d3_nadac_price.py <csv_dir> <out_dir>
"""
import glob, json, os, sys
import numpy as np, pandas as pd
D, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(20261205); R = {}
fs = sorted(glob.glob(os.path.join(D, '*.csv')))
cols = ['NDC Description', 'NDC', 'NADAC Per Unit', 'As of Date', 'Classification for Rate Setting']
x = pd.concat([pd.read_csv(f, usecols=cols, dtype={'NDC': str}) for f in fs])
x['wk'] = pd.to_datetime(x['As of Date'], format='%m/%d/%Y', errors='coerce'); x = x.dropna(subset=['wk'])
x = x.rename(columns={'NADAC Per Unit': 'p'}).drop_duplicates(['NDC', 'wk'])
x['grp'] = x['NDC Description'].str.upper().str.replace(r'\s+', ' ', regex=True)
R['rows'] = len(x); R['ndc'] = int(x.NDC.nunique()); R['weeks'] = int(x.wk.nunique()); R['from'] = str(x.wk.min().date()); R['to'] = str(x.wk.max().date())
cnt = x.groupby('NDC').wk.size(); keep = cnt[cnt >= 60].index
gsz = x.groupby('grp').NDC.nunique(); x = x[x.NDC.isin(keep) & x.grp.map(gsz).ge(3)]
samp = rng.choice(x.NDC.unique(), min(4000, x.NDC.nunique()), replace=False); x = x[x.NDC.isin(samp)].sort_values(['NDC', 'wk'])
R['ndc_used'] = int(x.NDC.nunique()); R['ndc_weeks_used'] = len(x)
lc = np.log(x.p).groupby(x.NDC).diff()
R['real_weekly_change'] = dict(share_up_gt10=float((lc > np.log(1.10)).mean()), share_up_gt25=float((lc > np.log(1.25)).mean()),
                                share_up_gt50=float((lc > np.log(1.50)).mean()))
def detect(df):
    df = df.sort_values(['NDC', 'wk']).copy(); g = df.groupby('NDC').p
    med8 = g.transform(lambda s: s.shift(1).rolling(8, min_periods=4).median())
    lchg = np.log(df.p).groupby(df.NDC).diff()
    mad = lchg.groupby(df.NDC).transform(lambda s: (s - s.rolling(26, min_periods=8).median()).abs().shift(1).rolling(26, min_periods=8).median())
    peer = df.groupby(['grp', 'wk']).p.transform('median')
    df['OWN'] = df.p > 1.2 * med8
    df['ROBZ'] = lchg > np.maximum(4 * 1.4826 * mad, np.log(1.05))
    df['PEER'] = df.p > 1.3 * peer
    return df
rows = []
for mag in (0.10, 0.25, 0.50):
    for rep in range(3):
        y = x.copy(); y['inj'] = 0
        ndcs = rng.choice(y.NDC.unique(), 400, replace=False)
        for n in ndcs:
            idx = y.index[(y.NDC == n).values] if False else np.flatnonzero((y.NDC == n).values)
            st = int(rng.integers(12, len(idx) - 4)); sel = idx[st:st + 4]
            y.iloc[sel, y.columns.get_loc('p')] *= (1 + mag); y.iloc[sel, y.columns.get_loc('inj')] = 1
        y = detect(y)
        for d in ('OWN', 'ROBZ', 'PEER'):
            first = y[y.inj == 1].groupby('NDC')[d].any()
            clean = y[(y.inj == 0) & ~y.NDC.isin(ndcs)]
            rows.append(dict(magnitude=f'+{int(mag*100)}%', rep=rep, detector=d, detection=float(first.mean()),
                             false_per_1000_ndc_weeks=float(clean[d].mean() * 1000)))
T = pd.DataFrame(rows).groupby(['magnitude', 'detector'])[['detection', 'false_per_1000_ndc_weeks']].mean().round(3)
T.to_csv(os.path.join(OUT, 'd3_nadac_detection.csv')); R['table'] = T.reset_index().to_dict('records')
json.dump(R, open(os.path.join(OUT, 'd3_results.json'), 'w'), indent=1, default=float); print(json.dumps(R, indent=1, default=float))
