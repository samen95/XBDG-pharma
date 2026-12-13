"""E2 extension: stronger baselines, shared-record alteration (S7), 50 seeds per level, sensitivity analyses,
generalisation of the learned price detector and attribution checks.

Usage: python e2_extra.py <out_dir> <part>
  part = main    : 50 test seeds x 2 levels, all conditions, plus re-scoring variants (reconciliation interval, R4 window)
  part = sens    : late-scan rate and network-size sensitivity (10 seeds, high level)
  part = unseen  : learned price detector on unseen price patterns (10 seeds)

Conditions
  C0        siloed records (as in the paper)
  C0-DSCSA  bilateral electronic exchange of transaction information, as DSCSA requires: the buyer matches every receipt to
            the seller's transaction information (D1), flags shipments announced but not received within 5 days (D2), checks
            licences (D3), and the partners compare their copies of transaction records every 30 days (D4)
  C0-CDB    a central, shared database of signed custody events and document hashes run by one operator: the same rules as the
            ledger (R1-R5), but no independent copy, so an alteration made inside the store (S7) leaves no trace
  C1        ledger rules R1-R5 plus R6, daily verification of the replicated hash chains
  C2, C2-IF C1 plus the learned layer
"""
import json, os, sys, time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.utils.class_weight import compute_sample_weight
sys.path.insert(0, os.path.dirname(__file__))
import e2_sim
import e2_detect
from e2_sim import simulate, LEVELS
from e2_detect import (ledger_rules, invoice_features, price_alerts, volume_alerts, spike_alerts, baseline_alerts, PRICE_FEATS, _alert)

OUT = sys.argv[1] if len(sys.argv) > 2 else '.'; PART = sys.argv[2] if len(sys.argv) > 2 else ''
SEED = 20261204
H = 180 * 24.0


def fit_price_models():
    tr = []
    for s in range(1001, 1006):
        for lvl in ('low', 'high'):
            tr.append(invoice_features(simulate(s, lvl)['sh']))
    tr = pd.concat(tr); X, y = tr[PRICE_FEATS].values, tr.y.values
    xm = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.8, random_state=SEED, n_jobs=1,
                           eval_metric='logloss').fit(X, y, sample_weight=compute_sample_weight('balanced', y))
    im = IsolationForest(n_estimators=300, contamination=0.01, random_state=SEED).fit(X)
    return xm, im


def r4_alerts(E, window_h, tag='R4 no receipt in window'):
    rows = []
    rec = E[E.etype == 'receive'].groupby(['unit', 'actor'])['t'].apply(list).to_dict()
    for e in E[E.etype == 'ship'].itertuples(index=False):
        if e.t + window_h >= H: continue
        if not any(e.t < x <= e.t + window_h for x in rec.get((e.unit, e.cpty), [])):
            _alert(rows, tag, e.t + window_h, e.ship, e.unit, e.actor, e.sku)
    a = pd.DataFrame(rows)
    return a.sort_values('t').drop_duplicates(['rule', 'ship', 'actor']).reset_index(drop=True) if len(a) else a


def r6_alerts(sh):
    """daily verification of replicated hash chains: an alteration inside the shared store breaks the chain."""
    rows = []
    for s in sh[sh.altered_shared_at.notna()].itertuples(index=False):
        t_a = np.ceil(s.altered_shared_at / 24) * 24
        if t_a < H: _alert(rows, 'R6 chain verification', t_a, s.ship, '', s.sender, s.sku)
    return pd.DataFrame(rows)


def dscsa_alerts(r, inv, recon_h=30 * 24.0, window_h=120.0):
    E = r['E']; sh = r['sh']; lic = r['licensed']; rows = []
    ships = E[E.etype == 'ship']
    sent = ships.groupby(['unit', 'actor', 'cpty'])['t'].apply(list).to_dict()
    for e in E[(E.etype == 'receive')].itertuples(index=False):
        if e.cpty not in lic:
            _alert(rows, 'D3 unlicensed counterparty', e.t, e.ship, e.unit, e.actor, e.sku)
        elif not any(x <= e.t for x in sent.get((e.unit, e.cpty, e.actor), [])):
            _alert(rows, 'D1 receipt without transaction information', e.t, e.ship, e.unit, e.actor, e.sku)
    a = pd.DataFrame(rows)
    a = a.sort_values('t').drop_duplicates(['rule', 'ship', 'actor']) if len(a) else a
    d2 = r4_alerts(E, window_h, 'D2 announced shipment not received')
    recons = np.arange(recon_h, H, recon_h); rows = []
    for col in ('tampered_at', 'altered_shared_at'):
        for s in sh[sh[col].notna()].itertuples(index=False):
            k = np.searchsorted(recons, getattr(s, col))
            if k < len(recons): _alert(rows, 'D4 transaction-record comparison', recons[k], s.ship, '', s.sender, s.sku)
    d4 = pd.DataFrame(rows)
    base = baseline_alerts(r, inv)
    keep = base[base.rule.str[:2].isin(['B4', 'B5'])]
    return pd.concat([a, d2, d4, keep], ignore_index=True)


FAMILY = {'R1': ('S3',), 'R2': ('S1', 'S2'), 'R3': ('S1', 'S2'), 'R4': ('S1', 'S2'), 'R5': ('S1', 'S2'), 'R6': ('S7',),
          'B1': ('S1', 'S2'), 'B2': ('S1', 'S2'), 'B3': ('S1', 'S2'), 'B4': ('S4', 'S4b'), 'B5': ('S5',),
          'D1': ('S1', 'S2'), 'D2': ('S1', 'S2'), 'D3': ('S1', 'S2'), 'D4': ('S3', 'S7'),
          'L1': ('S4', 'S4b'), 'L2': ('S5',), 'L3': ('S2b',)}


def evaluate2(r, alerts, inv):
    E, inc = r['E'], r['inc']
    ship_label = E[(E.label != '') & (E.ship != '')].groupby('ship').label.first().to_dict()
    price_label = inv[inv.label != ''].set_index('ship').label.to_dict()
    doc_ship = {}
    for x in inc[inc.scen.isin(['S3', 'S7'])].itertuples(index=False):
        doc_ship[(x.ship, x.scen)] = x.inc
    unit_inc = {}
    for x in inc[inc.scen.isin(['S1', 'S2'])].itertuples(index=False):
        for u in x.units: unit_inc[u] = x.inc
    s5 = inc[inc.scen == 'S5']; s2b = inc[inc.scen == 'S2b']
    inc_start = dict(zip(inc.inc, inc.start))
    match = []
    for a in alerts.itertuples(index=False):
        m = ''; fam = FAMILY[a.rule[:2]]
        if 'S2b' in fam:
            hit = s2b[(s2b.actor == a.actor) & (a.t >= s2b.start) & (a.t <= s2b.start + 14 * 24)]
            if len(hit): m = hit.inc.iloc[0]
        elif 'S3' in fam or 'S7' in fam:
            for sc in fam:
                m = m or doc_ship.get((a.ship, sc), '')
        elif 'S4' in fam:
            m = price_label.get(a.ship, '')
            if m and m.split('-')[0] not in fam: m = ''
        elif 'S5' in fam:
            hit = s5[(s5.actor == a.actor) & (a.t >= s5.start) & (a.t <= s5.end + 7 * 24)]
            if len(hit): m = hit.inc.iloc[0]
        else:
            m = ship_label.get(a.ship, '') if a.ship else ''
            if not m and a.unit: m = unit_inc.get(a.unit, '')
            if m and m.split('-')[0] not in fam: m = ''
        if m and a.t < inc_start[m]: m = ''
        match.append(m)
    alerts = alerts.assign(match=match)
    first = alerts[alerts.match != ''].sort_values('t').drop_duplicates('match').set_index('match')
    out = inc[['inc', 'scen', 'start', 'actor']].copy()
    out['detected'] = out.inc.isin(first.index)
    out['delay_h'] = out.inc.map(first.t) - out.start
    out['first_rule'] = out.inc.map(first.rule)
    out['named_party'] = out.inc.map(first.actor)
    return out, alerts


def run_conditions(r, models, extra=True):
    inv = invoice_features(r['sh'])
    rules = ledger_rules(r)
    r6 = r6_alerts(r['sh'])
    vol = pd.concat([volume_alerts(r['E'], 'M', ('ship', 'actor')), spike_alerts(r['E'])], ignore_index=True)
    xm, im = models
    conds = {
        'C0 Siloed records': baseline_alerts(r, inv),
        'C0-DSCSA Bilateral exchange': dscsa_alerts(r, inv),
        'C0-CDB Central signed database': rules,
        'C1 Ledger, rules': pd.concat([rules, r6], ignore_index=True),
        'C2 Ledger, rules + XGBoost': pd.concat([rules, r6, price_alerts(inv, xm, 'xgb'), vol], ignore_index=True),
        'C2-IF Ledger, rules + Isolation Forest': pd.concat([rules, r6, price_alerts(inv, im, 'if'), vol], ignore_index=True),
    }
    if extra:
        for d in (7, 14):
            e2_detect.RECON_EVERY_H = d * 24.0
            conds[f'C0 Siloed, reconciliation every {d} d'] = baseline_alerts(r, inv)
            conds[f'C0-DSCSA, comparison every {d} d'] = dscsa_alerts(r, inv, recon_h=d * 24.0)
        e2_detect.RECON_EVERY_H = 30 * 24.0
        no_r4 = rules[rules.rule.str[:2] != 'R4']
        for w in (3, 7):
            conds[f'C1 Ledger, rules, R4 window {w} d'] = pd.concat([no_r4, r4_alerts(r['E'], w * 24.0), r6], ignore_index=True)
    return conds, inv


def score(r, conds, inv, tag):
    inc_rows, run_rows = [], []
    for c, a in conds.items():
        out, am = evaluate2(r, a, inv)
        inc_rows.append(out.assign(cond=c, **tag))
        fa = am[am.match == '']
        run_rows.append(dict(cond=c, n_events=len(r['E']), n_alerts=len(am), n_false=len(fa),
                             false_by_rule=json.dumps(fa.rule.str[:2].value_counts().to_dict()),
                             alerts_by_rule=json.dumps(am.rule.str[:2].value_counts().to_dict()), **tag))
    return inc_rows, run_rows


if __name__ == '__main__':
    t00 = time.time()
    models = fit_price_models(); print('price models fitted', round(time.time() - t00), 's', flush=True)
    INC, RUN = [], []
    if PART.startswith('main'):
        for lvl in ([PART.split('_')[1]] if '_' in PART else ['low', 'high']):
            for s in range(1, 51):
                t0 = time.time(); r = simulate(s, lvl)
                conds, inv = run_conditions(r, models)
                i, ru = score(r, conds, inv, dict(level=lvl, seed=s))
                INC += i; RUN += ru
                # spike-monitor base rate for chance matching of S2b (alerts per dispenser-day outside incidents)
                print(PART, lvl, s, round(time.time() - t0, 1), 's', flush=True)
    elif PART == 'sens':
        base_noise = dict(e2_sim.NOISE)
        for ls in (0.01, 0.05, 0.10):
            e2_sim.NOISE.update(base_noise); e2_sim.NOISE['late_scan'] = ls
            for s in range(1, 11):
                r = simulate(s, 'high'); conds, inv = run_conditions(r, models, extra=False)
                i, ru = score(r, conds, inv, dict(level='high', seed=s, variant=f'late-scan {int(ls * 100)}%'))
                INC += i; RUN += ru; print(PART, ls, s, flush=True)
        e2_sim.NOISE.update(base_noise)
        e2_sim.N_D, e2_sim.N_P, e2_sim.N_SKU = 12, 60, 24
        for s in range(1, 11):
            r = simulate(s, 'high'); conds, inv = run_conditions(r, models, extra=False)
            i, ru = score(r, conds, inv, dict(level='high', seed=s, variant='large network (12 D, 60 P, 24 SKU)'))
            INC += i; RUN += ru; print(PART, 'large', s, flush=True)
    elif PART == 'unseen':
        LEVELS['u10'] = dict(LEVELS['high'], s4_mag=0.10)
        LEVELS['u15'] = dict(LEVELS['high'], s4_mag=0.15)
        LEVELS['creep'] = dict(LEVELS['high'], s4_creep=True)
        xm, im = models
        for lv, name in (('u10', '+10% (unseen size)'), ('u15', '+15% (unseen size)'), ('creep', 'gradual creep to +30% (unseen pattern)'), ('high', '+50% (training pattern)')):
            for s in range(1, 11):
                r = simulate(s, lv); inv = invoice_features(r['sh'])
                base = baseline_alerts(r, inv); base = base[base.rule.str[:2] == 'B4']
                conds = {'C0 Siloed records': base, 'C2 XGBoost price detector': price_alerts(inv, xm, 'xgb'),
                         'C2-IF Isolation Forest price detector': price_alerts(inv, im, 'if')}
                i, ru = score(r, conds, inv, dict(level=lv, seed=s, variant=name))
                INC += i; RUN += ru
            print(PART, lv, flush=True)
    pd.concat(INC).to_csv(os.path.join(OUT, f'inc_{PART}.csv'), index=False)
    pd.DataFrame(RUN).to_csv(os.path.join(OUT, f'run_{PART}.csv'), index=False)
    print('done', round(time.time() - t00), 's')
