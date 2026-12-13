"""E2 detectors for three conditions and the matching of alerts to injected incidents.

C0  No ledger (siloed records): each party sees only its own records. Detection by single-party licence checks,
    30-day bilateral reconciliation of shipments and receipts, a dispenser's own price history, and a
    distributor's own inbound volume.
C1  Ledger, rules only: per-unit custody state machine (never-commissioned serial, unexpected holder / duplicate
    serial, unlicensed counterparty), shipments without receipt within 5 days, daily audit of off-chain document hashes.
C2  Ledger, rules + learned layer: C1 plus a gradient-boosted invoice classifier on cross-party price features
    (or an Isolation Forest, as the unsupervised alternative) and a manufacturer outbound-volume monitor.
"""
import numpy as np
import pandas as pd

WINDOW_H = 120.0          # receipt expected within 5 days of shipment
RECON_EVERY_H = 30 * 24.0  # bilateral reconciliation interval in the no-ledger baseline


def _alert(rows, rule, t, ship='', unit='', actor='', sku=-1):
    rows.append(dict(rule=rule, t=float(t), ship=ship, unit=unit, actor=actor, sku=sku))


# ---------------------------------------------------------------- ledger rules (C1)
def ledger_rules(r):
    E, sh, H = r['E'], r['sh'], 180 * 24.0
    lic = r['licensed']; rows = []
    # unit state machine over the shared ledger
    for unit, g in E.sort_values(['unit', 't', 'eid']).groupby('unit', sort=False):
        holder, to, commissioned, late_rx = None, None, False, None
        for e in g.itertuples(index=False):
            if e.etype == 'commission':
                commissioned, holder = True, e.actor
            elif e.etype == 'ship':
                if holder != e.actor:
                    if to == e.actor:            # receipt scan not yet recorded: tolerate out-of-order scans
                        late_rx = e.actor
                    else:
                        _alert(rows, 'R3 unexpected holder', e.t, e.ship, unit, e.actor, e.sku)
                holder, to = None, e.cpty
            elif e.etype == 'receive':
                if e.cpty not in lic:
                    _alert(rows, 'R5 unlicensed counterparty', e.t, e.ship, unit, e.actor, e.sku)
                if not commissioned:
                    _alert(rows, 'R2 never commissioned', e.t, e.ship, unit, e.actor, e.sku)
                elif late_rx == e.actor:          # the late receipt arrives: consistent, no alert
                    late_rx = None
                    continue
                elif to != e.actor:
                    _alert(rows, 'R3 unexpected holder', e.t, e.ship, unit, e.actor, e.sku)
                holder, to = e.actor, None
            elif e.etype == 'dispense':
                if holder != e.actor:
                    _alert(rows, 'R3 unexpected holder', e.t, f'disp|{e.actor}|{e.sku}|{int(e.t // 24)}', unit, e.actor, e.sku)
                holder = None
    # shipment without matching receipt within the window
    rec = E[E.etype == 'receive'].groupby(['unit', 'actor'])['t'].apply(list).to_dict()
    for e in E[E.etype == 'ship'].itertuples(index=False):
        if e.t + WINDOW_H >= H: continue
        ts = rec.get((e.unit, e.cpty), [])
        if not any(e.t < x <= e.t + WINDOW_H for x in ts):
            _alert(rows, 'R4 no receipt in 5 days', e.t + WINDOW_H, e.ship, e.unit, e.actor, e.sku)
    # daily audit of off-chain document hashes
    for s in sh[sh.tampered_at.notna()].itertuples(index=False):
        t_a = np.ceil(s.tampered_at / 24) * 24
        if t_a < H: _alert(rows, 'R1 document hash mismatch', t_a, s.ship, '', s.sender, s.sku)
    a = pd.DataFrame(rows)
    # one alert per rule and shipment (unit-level duplicates collapse)
    return a.sort_values('t').drop_duplicates(['rule', 'ship', 'actor']).reset_index(drop=True) if len(a) else a


# ---------------------------------------------------------------- price features
def invoice_features(sh):
    inv = sh[sh.sender.str.startswith('D') & sh.receiver.str.startswith('P')].copy()
    inv['week'] = (inv.t // (7 * 24)).astype(int)
    inv['peer_ratio'] = inv.price / inv.groupby(['sku', 'week']).price.transform('median')     # needs cross-party view
    inv = inv.sort_values('t')
    own = []
    for (snd, s), g in inv.groupby(['sender', 'sku']):
        t = g.t.values; pr = g.price.values
        for i in range(len(g)):
            prior = pr[(t < t[i]) & (t >= t[i] - 60 * 24)]
            own.append((g.index[i], pr[i] / np.median(prior) if len(prior) >= 2 else 1.0))
    inv['sender_hist_ratio'] = pd.Series(dict(own))
    rec = []
    for (rcv, s), g in inv.groupby(['receiver', 'sku']):    # a dispenser's own view: its prior invoices, any distributor
        t = g.t.values; pr = g.price.values
        for i in range(len(g)):
            prior = pr[(t < t[i]) & (t >= t[i] - 60 * 24)]
            rec.append((g.index[i], pr[i] / np.median(prior) if len(prior) >= 2 else 1.0))
    inv['buyer_hist_ratio'] = pd.Series(dict(rec))
    inv['y'] = inv.scen.isin(['S4', 'S4b']).astype(int)
    return inv

PRICE_FEATS = ['peer_ratio', 'sender_hist_ratio', 'qty']


def price_alerts(inv, model, kind):
    X = inv[PRICE_FEATS].values
    if kind == 'xgb':
        flag = model.predict_proba(X)[:, 1] > 0.5
    else:   # isolation forest: anomalous and above the peer median
        flag = (model.predict(X) == -1) & (inv.peer_ratio.values > 1)
    rows = []
    for e in inv[flag].itertuples(index=False):
        _alert(rows, 'L1 price anomaly', e.t, e.ship, '', e.sender, e.sku)
    a = pd.DataFrame(rows)
    if not len(a): return a
    a['wk'] = (a.t // (7 * 24)).astype(int)
    return a.sort_values('t').drop_duplicates(['actor', 'sku', 'wk']).drop(columns='wk')


def volume_alerts(E, who, by, H=180 * 24.0, window_d=7, base_d=28, thr=0.3, tag='L2 volume drop'):
    """flag when the last `window_d` days of shipments fall below thr x the prior `base_d`-day weekly mean."""
    rows = []
    s = E[(E.etype == by[0])]
    for a, g in s.groupby(by[1]):
        if not str(a).startswith(who): continue
        daily = np.bincount((g.t // 24).astype(int), minlength=int(H // 24) + 1)
        last = -999
        for day in range(base_d + window_d, int(H // 24)):
            recent = daily[day - window_d:day].sum(); base = daily[day - window_d - base_d:day - window_d].sum() / base_d * window_d
            if base > 0 and recent < thr * base and day - last >= 7:
                _alert(rows, tag, day * 24, '', '', a if by[1] == 'actor' else a, -1); last = day
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- no-ledger baseline (C0)
def baseline_alerts(r, inv):
    E, H = r['E'], 180 * 24.0; lic = r['licensed']; rows = []
    # single-party licence check on receipt
    for e in E[(E.etype == 'receive') & (~E.cpty.isin(lic))].itertuples(index=False):
        _alert(rows, 'B1 unlicensed counterparty', e.t, e.ship, e.unit, e.actor, e.sku)
    # 30-day bilateral reconciliation: shipments vs receipts as each side recorded them
    ships = E[E.etype == 'ship'][['unit', 'actor', 'cpty', 't', 'ship', 'sku']]
    recs = E[E.etype == 'receive'][['unit', 'actor', 'cpty', 't', 'ship', 'sku']]
    recons = np.arange(RECON_EVERY_H, H, RECON_EVERY_H)
    def due(t):  # first reconciliation at least 5 days after the record
        k = np.searchsorted(recons, t + WINDOW_H)
        return recons[k] if k < len(recons) else np.nan
    rmap = recs.groupby(['unit', 'actor', 'cpty'])['t'].apply(list).to_dict()
    for e in ships.itertuples(index=False):
        T = due(e.t)
        if np.isnan(T): continue
        if not any(e.t < x <= T for x in rmap.get((e.unit, e.cpty, e.actor), [])):
            _alert(rows, 'B2 reconciliation: shipment not received', T, e.ship, e.unit, e.actor, e.sku)
    smap = ships.groupby(['unit', 'actor', 'cpty'])['t'].apply(list).to_dict()
    for e in recs[recs.cpty.isin(lic)].itertuples(index=False):
        T = due(e.t)
        if np.isnan(T): continue
        if not any(x <= e.t for x in smap.get((e.unit, e.cpty, e.actor), [])):
            _alert(rows, 'B3 reconciliation: receipt without shipment', T, e.ship, e.unit, e.actor, e.sku)
    # dispenser's own price history
    for e in inv[inv.buyer_hist_ratio > 1.2].itertuples(index=False):
        _alert(rows, 'B4 price above own history', e.t, e.ship, '', e.sender, e.sku)
    a = pd.DataFrame(rows)
    a = a.sort_values('t').drop_duplicates(['rule', 'ship', 'actor']).reset_index(drop=True)
    # distributor's own inbound volume from each manufacturer
    inb = E[(E.etype == 'receive') & E.actor.str.startswith('D') & E.cpty.isin(r['M'])].copy()
    vrows = []
    for (dd, mm), g in inb.groupby(['actor', 'cpty']):
        v = volume_alerts(g.assign(etype='receive'), 'D', ('receive', 'actor'), tag='B5 inbound volume drop')
        if len(v): v['actor'] = mm; vrows.append(v)
    if vrows:
        v = pd.concat(vrows); v['wk'] = (v.t // (7 * 24)).astype(int)
        a = pd.concat([a, v.drop_duplicates(['actor', 'wk']).drop(columns='wk')], ignore_index=True)
    return a


# ---------------------------------------------------------------- match alerts to incidents
def evaluate(r, alerts, inv):
    E, inc = r['E'], r['inc']
    ship_label = E[(E.label != '') & (E.ship != '')].groupby('ship').label.first().to_dict()
    price_label = inv[inv.label != ''].set_index('ship').label.to_dict()
    FAMILY = {'R1': ('S3',), 'R2': ('S1', 'S2'), 'R3': ('S1', 'S2'), 'R4': ('S1', 'S2'), 'R5': ('S1', 'S2'),
              'B1': ('S1', 'S2'), 'B2': ('S1', 'S2'), 'B3': ('S1', 'S2'), 'L1': ('S4', 'S4b'), 'B4': ('S4', 'S4b'), 'L2': ('S5',), 'B5': ('S5',),
              'L3': ('S2b',)}
    tamper = r['sh'][r['sh'].tampered_at.notna()]
    tam_ship = {s: i for s, i in zip(inc[inc.scen == 'S3'].ship, inc[inc.scen == 'S3'].inc)}
    unit_inc = {}
    for x in inc[inc.scen.isin(['S1', 'S2'])].itertuples(index=False):
        for u in x.units: unit_inc[u] = x.inc
    # collusive-diversion units carry consistent records; rule alerts on them are not credited (none are expected)
    s5 = inc[inc.scen == 'S5']; s2b = inc[inc.scen == 'S2b']
    inc_start = dict(zip(inc.inc, inc.start))
    match = []
    for a in alerts.itertuples(index=False):
        m = ''; fam = FAMILY[a.rule[:2]]
        if 'S2b' in fam:
            hit = s2b[(s2b.actor == a.actor) & (a.t >= s2b.start) & (a.t <= s2b.start + 14 * 24)]
            if len(hit): m = hit.inc.iloc[0]
        elif 'S3' in fam:
            m = tam_ship.get(a.ship, '')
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
        if m and a.t < inc_start[m]: m = ''      # an alert before the incident began cannot have detected it
        match.append(m)
    alerts = alerts.assign(match=match)
    det = alerts[alerts.match != ''].groupby('match').t.min()
    out = inc[['inc', 'scen', 'start']].copy()
    out['detected'] = out.inc.isin(det.index)
    out['delay_h'] = out.inc.map(det) - out.start
    # attribution effort proxy for S1/S2: parties that hold records of the affected units
    parties = []
    for x in inc.itertuples(index=False):
        if x.scen in ('S1', 'S2'):
            parties.append(E[E.unit.isin(x.units)].actor.nunique())
        else:
            parties.append(np.nan)
    out['parties_holding_records'] = parties
    return out, alerts


def spike_alerts(E, H=180 * 24.0, window_d=7, base_d=28, thr=2.0):
    """dispenser-level monitor on the shared ledger: weekly dispensing above thr x its prior 4-week weekly mean."""
    rows = []
    s = E[E.etype == 'dispense']
    for a, g in s.groupby('actor'):
        daily = np.bincount((g.t // 24).astype(int), minlength=int(H // 24) + 1)
        last = -999
        for day in range(base_d + window_d, int(H // 24)):
            recent = daily[day - window_d:day].sum(); base = daily[day - window_d - base_d:day - window_d].sum() / base_d * window_d
            if base > 0 and recent > thr * base and day - last >= 7:
                _alert(rows, 'L3 dispensing spike', day * 24, '', '', a, -1); last = day
    return pd.DataFrame(rows)
