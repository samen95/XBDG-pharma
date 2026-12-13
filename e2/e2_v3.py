"""E2 version 3: the simulation rebuilt around the proposal and the reviewers' 'circular test' criticism.

What changes from version 2
 1. The strongest non-blockchain designs are included, each with the same learned layer (L1 price, L2 volume, L3 spike,
    L4 custody anomaly) so only the record design differs:
      C0      siloed records, 30-day reconciliation
      DSCSA-30  bilateral transaction-information exchange, copies compared every 30 days
      DSCSA-1   bilateral exchange with a daily comparison of record hashes (matched to the ledger's daily check)
      CDB     central signed database run by one operator
      CDB-H   hardened central database: append-only audit log, its head hash published externally every `a` hours
      LEDGER  permissioned ledger: records replicated to the parties' nodes on write, chains verified daily
 2. New scenarios that separate what sharing gives from what distributed replication gives:
      S1c  cloned serials sold with valid transaction data by a complicit distributor (each bilateral record is consistent)
      S2ba adaptive collusive diversion (fake dispensing spread like normal dwell)
      S7b  alteration of a shared record before the next external anchor
      S8   recall of a manufacturer lot: exposure (units dispensed after the recall) under tier-by-tier notification vs a
           query of current holders (timings calibrated to the FDA DSCSA pilot reports)
 3. Exception noise from the DSCSA pilots (missing transaction data at receipt, shipments lost in transit), a placebo
    test (time-window incidents moved to random times and parties), reviewer workload per day, results per level.
Usage: python e2_v3.py <out_dir> <part> [n_seeds]
"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2_sim, e2_detect
from e2_sim import simulate
from e2_detect import ledger_rules, invoice_features, price_alerts, volume_alerts, spike_alerts, baseline_alerts, _alert
import e2_extra as X   # reuses fit_price_models, r4_alerts, dscsa_alerts

H = 180 * 24.0; SEED = 20261205
FAMILY = dict(X.FAMILY)
FAMILY.update({'R2': ('S1', 'S2', 'S1c'), 'R3': ('S1', 'S2', 'S1c'), 'R4': ('S1', 'S2'), 'R6': ('S7', 'S7b'),
               'D4': ('S3', 'S7', 'S7b'), 'H1': ('S3', 'S7', 'S7b'), 'L3': ('S2b', 'S2ba'), 'L4': ('S1', 'S2', 'S1c', 'S2ba')})


# ------------------------------------------------------------------ L4 custody anomaly (receiver-visible features)
def custody_features(E):
    rc = E[E.etype == 'receive'][['unit', 'actor', 'cpty', 't', 'ship']]
    ds = E[E.etype == 'dispense'][['unit', 'actor', 't']].rename(columns={'t': 'td'})
    m = rc.merge(ds, on=['unit', 'actor'], how='left'); m['dwell'] = m.td - m.t
    g = m.groupby('ship').agg(actor=('actor', 'first'), cpty=('cpty', 'first'), t=('t', 'min'), n=('unit', 'size'),
                              dwell_med=('dwell', 'median'), dwell_iqr=('dwell', lambda x: x.quantile(.75) - x.quantile(.25)),
                              disp_share=('td', lambda x: x.notna().mean())).reset_index()
    g = g.sort_values('t'); g['pair_prior'] = g.groupby(['actor', 'cpty']).cumcount()
    g['act_n_med'] = g.groupby('actor').n.transform(lambda x: x.expanding().median().shift().fillna(x.iloc[0]))
    g['n_ratio'] = g.n / g.act_n_med
    g = g[g.actor.str.startswith('P')].fillna({'dwell_med': H, 'dwell_iqr': 0})
    return g
CF = ['n', 'n_ratio', 'dwell_med', 'dwell_iqr', 'disp_share', 'pair_prior']


def fit_custody():
    tr = []
    for s in range(1001, 1006):
        r = simulate(s, 'low'); f = custody_features(r['E']); lab = r['E'][r['E'].label != ''].ship.unique()
        tr.append(f[~f.ship.isin(lab)])
    tr = pd.concat(tr)
    im = IsolationForest(n_estimators=300, contamination=0.0005, random_state=SEED).fit(tr[CF].values)
    return im


def custody_alerts(E, im):
    f = custody_features(E); rows = []
    for e in f[im.predict(f[CF].values) == -1].itertuples(index=False):
        _alert(rows, 'L4 custody anomaly', e.t + max(min(e.dwell_med, 14 * 24), 0), e.ship, '', e.actor, -1)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ record-design rules
def anchor_alerts(sh, a_h, tag):
    """alteration detected at the next verification (daily) if a verifiable copy of the record existed before it was
    altered: for CDB-H that copy is the first external anchor after the write; for the ledger, replication on write (a_h=0)."""
    rows = []
    for col in ('tampered_at', 'altered_shared_at', 'altered_preanchor_at'):
        for s in sh[sh[col].notna()].itertuples(index=False):
            t_alt = getattr(s, col)
            if col == 'tampered_at': covered = True          # off-store document; its hash was stored at write
            else: covered = a_h == 0 or np.ceil(s.t / a_h) * a_h < t_alt
            if covered:
                t_v = np.ceil(t_alt / 24) * 24
                if t_v < H: _alert(rows, 'R1 document hash mismatch' if col == 'tampered_at' else tag, t_v, s.ship, '', s.sender, s.sku)
    return pd.DataFrame(rows)


def conditions(r, models, extra_anchor=True):
    xm, _ = models['price']; inv = invoice_features(r['sh'])
    rules = ledger_rules(r); rules = rules[rules.rule.str[:2] != 'R1']   # R1 re-added by each design's integrity check
    L = pd.concat([price_alerts(inv, xm, 'xgb'), volume_alerts(r['E'], 'M', ('ship', 'actor')), spike_alerts(r['E']),
                   custody_alerts(r['E'], models['custody'])], ignore_index=True)
    base = baseline_alerts(r, inv)
    d30 = X.dscsa_alerts(r, inv, recon_h=30 * 24.0); d1 = X.dscsa_alerts(r, inv, recon_h=24.0)
    # the bilateral D4 comparison also sees pre-anchor alterations (the buyer's copy predates them)
    def d4_pre(recon_h):
        rows = []; recons = np.arange(recon_h, H, recon_h)
        for s in r['sh'][r['sh'].altered_preanchor_at.notna()].itertuples(index=False):
            k = np.searchsorted(recons, s.altered_preanchor_at)
            if k < len(recons): _alert(rows, 'D4 transaction-record comparison', recons[k], s.ship, '', s.sender, s.sku)
        return pd.DataFrame(rows)
    C = {'C0 Siloed': base,
         'DSCSA-30 Bilateral, 30-day comparison': pd.concat([d30, d4_pre(30 * 24.0)], ignore_index=True),
         'DSCSA-1 Bilateral, daily hash comparison': pd.concat([d1, d4_pre(24.0)], ignore_index=True),
         'CDB Central signed database': pd.concat([rules, anchor_alerts(r['sh'].assign(altered_shared_at=np.nan, altered_preanchor_at=np.nan), 0, 'H1 audit check')], ignore_index=True),
         'CDB-H Hardened central DB, anchor every 24 h': pd.concat([rules, anchor_alerts(r['sh'], 24, 'H1 audit check')], ignore_index=True),
         'LEDGER Permissioned ledger': pd.concat([rules, anchor_alerts(r['sh'], 0, 'R6 chain verification')], ignore_index=True)}
    if extra_anchor:
        for a in (6, 1):
            C[f'CDB-H Hardened central DB, anchor every {a} h'] = pd.concat([rules, anchor_alerts(r['sh'], a, 'H1 audit check')], ignore_index=True)
    out = {}
    for k, a in C.items():
        out[k + ' + L'] = pd.concat([a, L], ignore_index=True)
        if k.startswith(('C0', 'DSCSA-1', 'LEDGER')): out[k] = a        # layer ablation for three designs
    return out, inv


def evaluate(r, alerts, inv, inc=None):
    E = r['E']; inc = r['inc'] if inc is None else inc
    ship_label = E[(E.label != '') & (E.ship != '')].groupby('ship').label.first().to_dict()
    price_label = inv[inv.label != ''].set_index('ship').label.to_dict()
    doc_ship = {(x.ship, x.scen): x.inc for x in r['inc'][r['inc'].scen.isin(['S3', 'S7', 'S7b'])].itertuples(index=False)}
    unit_inc = {u: x.inc for x in r['inc'][r['inc'].scen.isin(['S1', 'S2', 'S1c'])].itertuples(index=False) for u in x.units}
    tw = {sc: inc[inc.scen == sc] for sc in ('S2b', 'S2ba', 'S5')}
    inc_start = dict(zip(inc.inc, inc.start)); match = []
    for a in alerts.itertuples(index=False):
        m = ''; fam = FAMILY[a.rule[:2]]
        if a.rule[:2] == 'L3':
            for sc in ('S2b', 'S2ba'):
                hit = tw[sc][(tw[sc].actor == a.actor) & (a.t >= tw[sc].start) & (a.t <= tw[sc].start + 14 * 24)]
                if len(hit) and not m: m = hit.inc.iloc[0]
        elif any(s in fam for s in ('S3', 'S7', 'S7b')):
            for sc in fam: m = m or doc_ship.get((a.ship, sc), '')
        elif 'S4' in fam:
            m = price_label.get(a.ship, '');  m = m if m and m.split('-')[0] in fam else ''
        elif 'S5' in fam:
            s5 = tw['S5']; hit = s5[(s5.actor == a.actor) & (a.t >= s5.start) & (a.t <= s5.end + 7 * 24)]
            if len(hit): m = hit.inc.iloc[0]
        else:
            m = ship_label.get(a.ship, '') if a.ship else ''
            if not m and a.unit: m = unit_inc.get(a.unit, '')
            if m and m.split('-')[0] not in fam: m = ''
        if m and (m not in inc_start or a.t < inc_start[m]): m = ''
        match.append(m)
    alerts = alerts.assign(match=match)
    first = alerts[alerts.match != ''].sort_values('t').drop_duplicates('match').set_index('match')
    out = inc[['inc', 'scen', 'start']].copy()
    out['detected'] = out.inc.isin(first.index); out['delay_h'] = out.inc.map(first.t) - out.start
    out['first_rule'] = out.inc.map(first.rule)
    return out, alerts


def placebo_inc(r, rng):
    """time-window incidents (S2b, S2ba, S5) moved to a random start and a random party of the same type."""
    inc = r['inc'].copy(); P, D = r['P'], r['D']
    for i in inc.index[inc.scen.isin(['S2b', 'S2ba', 'S5'])]:
        dur = (inc.at[i, 'end'] - inc.at[i, 'start']) if 'end' in inc and pd.notna(inc.at[i, 'end']) else 0
        inc.at[i, 'start'] = float(rng.uniform(20, 135)) * 24
        if 'end' in inc: inc.at[i, 'end'] = inc.at[i, 'start'] + dur
        pool = P if str(inc.at[i, 'actor']).startswith('P') else (D if str(inc.at[i, 'actor']).startswith('D') else r['M'])
        inc.at[i, 'actor'] = pool[int(rng.integers(len(pool)))]
    return inc


# ------------------------------------------------------------------ S8 recall propagation
def recall_exposure(r, rng, md_med_h=24.0, dp_med_h=72.0, lost=0.05, shared_h=1.0):
    """units of a recalled lot dispensed after the recall, by notification design. Tier-by-tier (C0 and DSCSA): manufacturer
    -> each distributor (lognormal, median md_med_h), distributor -> each of its dispensers (median dp_med_h); a share
    `lost` of distributor -> dispenser notifications is lost and reaches the dispenser only at a 30-day check.
    Shared record (CDB, CDB-H, ledger): current holders are found by one query and notified after shared_h hours."""
    E = r['E']; rows = []
    for rc in r['recalls']:
        t0 = rc['t_recall']; ev = E[E.unit.isin(rc['units'])]
        rx = ev[(ev.etype == 'receive') & ev.actor.str.startswith('P')][['unit', 'actor', 'cpty']]
        dsp = ev[ev.etype == 'dispense'].groupby('unit').t.min()
        rx = rx.assign(td=rx.unit.map(dsp))
        n_lot = len(rc['units']); before = int((rx.td < t0).sum())
        dists = rx.cpty.unique(); t_d = {d: t0 + rng.lognormal(np.log(md_med_h), 0.5) for d in dists}
        t_p = {}
        for (p, d) in rx[['actor', 'cpty']].drop_duplicates().itertuples(index=False):
            t_p[(p, d)] = (t_d[d] + rng.lognormal(np.log(dp_med_h), 0.7)) if rng.random() >= lost else t0 + 30 * 24
        after = rx[rx.td >= t0]
        tier_exp = int(sum(row.td < t_p[(row.actor, row.cpty)] for row in after.itertuples(index=False)))
        shared_exp = int((after.td < t0 + shared_h).sum())
        tiers = [v - t0 for v in t_p.values()]
        rows.append(dict(rec=rc['rec'], lot_units=n_lot, at_dispensers=len(rx), dispensed_before=before,
                         exposed_tiered=tier_exp, exposed_shared=shared_exp,
                         days_all_notified_tiered=max(tiers) / 24 if tiers else 0, days_all_notified_shared=shared_h / 24,
                         holders=len(t_p)))
    return rows


def score(r, C, inv, tag, rng):
    I, R = [], []
    pl = placebo_inc(r, rng)
    for c, a in C.items():
        out, am = evaluate(r, a, inv); fa = am[am.match == '']
        I.append(out.assign(cond=c, **tag))
        if c.endswith('+ L'):
            po, _ = evaluate(r, a, inv, pl)
            I.append(po[po.scen.isin(['S2b', 'S2ba', 'S5'])].assign(cond=c, placebo=True, **tag))
        R.append(dict(cond=c, n_events=len(r['E']), n_alerts=len(am), n_false=len(fa),
                      false_by_rule=json.dumps(fa.rule.str[:2].value_counts().to_dict()),
                      alerts_by_rule=json.dumps(am.rule.str[:2].value_counts().to_dict()), **tag))
    return I, R


def fit_all():
    return {'price': X.fit_price_models(), 'custody': fit_custody()}


def run_seed(args):
    lvl, s, variant, noise = args
    import warnings; warnings.filterwarnings('ignore')
    e2_sim.NOISE.update(noise)
    r = simulate(s, lvl); rng = np.random.default_rng(SEED + s)
    C, inv = conditions(r, MODELS, extra_anchor=(variant == 'main'))
    tag = dict(level=lvl, seed=s, variant=variant)
    I, R = score(r, C, inv, tag, rng)
    REC = []
    if variant == 'main':
        for name, kw in (('base', {}), ('fast tiers (1 d)', dict(dp_med_h=24.0)), ('slow tiers (7 d)', dict(dp_med_h=168.0)),
                         ('no lost notices', dict(lost=0.0))):
            REC += [dict(x, scenario=name, **tag) for x in recall_exposure(r, np.random.default_rng(SEED + 77 + s), **kw)]
    return I, R, REC


MODELS = None
if __name__ == '__main__':
    OUT, PART = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    os.makedirs(OUT, exist_ok=True)
    import pickle
    mp = os.path.join(OUT, 'models.pkl')
    if os.path.exists(mp): MODELS = pickle.load(open(mp, 'rb'))
    else: MODELS = fit_all(); pickle.dump(MODELS, open(mp, 'wb'))
    base_noise = dict(e2_sim.NOISE)
    if PART == 'main':
        jobs = [(lvl, s, 'main', base_noise) for lvl in ('low', 'high') for s in range(1, N + 1)]
    elif PART == 'sens':
        jobs = [('high', s, f'late-scan {int(ls*100)}%, missing TI {mt*100:.1f}%', dict(base_noise, late_scan=ls, missing_ti=mt))
                for ls in (0.01, 0.05, 0.10) for mt in (0.005, 0.02) for s in range(1, N + 1)]
    from multiprocessing import Pool
    t0 = time.time(); I, R, REC = [], [], []
    with Pool(2) as pool:
        for k, (i, ru, rec) in enumerate(pool.imap_unordered(run_seed, jobs)):
            I += i; R += ru; REC += rec
            if k % 5 == 0: print(PART, k + 1, '/', len(jobs), round(time.time() - t0), 's', flush=True)
    pd.concat(I).to_csv(os.path.join(OUT, f'inc_{PART}.csv'), index=False)
    pd.DataFrame(R).to_csv(os.path.join(OUT, f'run_{PART}.csv'), index=False)
    if REC: pd.DataFrame(REC).to_csv(os.path.join(OUT, f'recall_{PART}.csv'), index=False)
    print('done', round(time.time() - t0), 's')
