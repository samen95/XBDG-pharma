"""E2 simulation testbed for the XB-DG paper (Section 8.3).

A discrete-event simulation of a three-echelon pharmaceutical network (manufacturers -> distributors -> dispensers)
moving serialised units. Six scenarios with known ground truth are injected (S1 counterfeit insertion, S2 diversion,
S3 record tampering, S4 price deviation, S5 supply disruption, S6 benign noise). The ledger is emulated as a
per-unit SHA-256 hash chain plus hashes of off-chain documents; it is NOT a deployed blockchain network, so
throughput and latency are not measured.

All parameters are modelling assumptions chosen for plausibility, not estimates of real-world prevalence.
"""
import hashlib
import numpy as np
import pandas as pd

H_DAYS = 180
H = H_DAYS * 24.0                       # horizon in hours
N_M, N_D, N_P, N_SKU, BATCH = 3, 6, 30, 12, 100
LEVELS = {  # injection intensity per run: experimental factor, not prevalence
    'low':  dict(s1=3, s2=3, s2b=2, s3=5, s4=2, s4_mag=0.25, s4b=1, s5=1, s7=3, s1c=2, s2ba=2, s7b=3, s8=2),
    'high': dict(s1=10, s2=10, s2b=5, s3=20, s4=5, s4_mag=0.50, s4b=2, s5=2, s7=10, s1c=5, s2ba=5, s7b=10, s8=4),
}
NOISE = dict(late_scan=0.02, entry_error=0.002, returns=0.01, missing_ti=0.005, lost_ship=0.005)


def ln(rng, mean_h, sigma, n):
    """lognormal draws with the given mean (hours)."""
    mu = np.log(mean_h) - sigma ** 2 / 2
    return rng.lognormal(mu, sigma, n)


def simulate(seed, level):
    rng = np.random.default_rng(seed)
    L = LEVELS[level]
    M = [f'M{i}' for i in range(N_M)]; D = [f'D{i}' for i in range(N_D)]; P = [f'P{i}' for i in range(N_P)]
    licensed = set(M) | set(D) | set(P)
    sku_m = np.array([s % N_M for s in range(N_SKU)])
    base_price = np.round(rng.uniform(5, 200, N_SKU), 2)
    p_ds = {i: rng.choice(N_D, 2, replace=False) for i in range(N_P)}
    d_ps = {d: np.array([i for i in range(N_P) if d in p_ds[i]]) for d in range(N_D)}
    for d in range(N_D):            # guarantee every distributor serves someone
        if len(d_ps[d]) == 0:
            d_ps[d] = np.array([rng.integers(N_P)])

    # ---------------- legitimate flows ----------------
    sku, tc = [], []
    for s in range(N_SKU):
        for w in range(0, H_DAYS - 14, 7):
            day = w + (s % 7)
            sku += [s] * BATCH
            tc += list(day * 24 + rng.uniform(0, 8, BATCH))
    sku = np.array(sku); tc = np.array(tc); n = len(sku)
    m = sku_m[sku]
    d = rng.integers(0, N_D, n)
    ts1 = tc + 24 + ln(rng, 24, 0.5, n)

    # S5 disruption: a manufacturer stops shipping for 20 days
    incidents = []
    for k in range(L['s5']):
        mk = int(rng.integers(N_M)); t0 = float(rng.uniform(40, H_DAYS - 40)) * 24
        hit = (m == mk) & (ts1 >= t0) & (ts1 < t0 + 20 * 24)
        ts1[hit] = t0 + 20 * 24 + rng.uniform(0, 48, hit.sum())
        incidents.append(dict(inc=f'S5-{k}', scen='S5', start=t0, actor=M[mk], end=t0 + 20 * 24))

    tr1 = ts1 + ln(rng, 36, 0.4, n)
    ts2 = tr1 + ln(rng, 7 * 24, 0.5, n)
    p = np.array([d_ps[di][rng.integers(len(d_ps[di]))] for di in d])
    tr2 = ts2 + ln(rng, 20, 0.4, n)
    tdisp = tr2 + ln(rng, 10 * 24, 0.6, n)
    ret = rng.random(n) < NOISE['returns']
    tret_s = tr2 + rng.uniform(24, 120, n); tret_r = tret_s + ln(rng, 24, 0.4, n)

    ev = []
    def add(unit, s, et, actor, cpty, t, ship=None, label='', scen=''):
        ev.append((unit, s, et, actor, cpty, t, ship, label, scen))
    for i in range(n):
        u = f'U{i}'; s = int(sku[i]); mi, di, pi = M[m[i]], D[d[i]], P[p[i]]
        add(u, s, 'commission', mi, None, tc[i])
        if ts1[i] < H: add(u, s, 'ship', mi, di, ts1[i], ('S1', mi, di, s, int(ts1[i] // 24)))
        if tr1[i] < H: add(u, s, 'receive', di, mi, tr1[i], ('S1', mi, di, s, int(ts1[i] // 24)))
        if ts2[i] < H: add(u, s, 'ship', di, pi, ts2[i], ('S2', di, pi, s, int(ts2[i] // 24)))
        if tr2[i] < H: add(u, s, 'receive', pi, di, tr2[i], ('S2', di, pi, s, int(ts2[i] // 24)))
        if ret[i]:
            if tret_s[i] < H: add(u, s, 'ship', pi, di, tret_s[i], ('R', pi, di, s, int(tret_s[i] // 24)))
            if tret_r[i] < H: add(u, s, 'receive', di, pi, tret_r[i], ('R', pi, di, s, int(tret_s[i] // 24)))
        elif tdisp[i] < H:
            add(u, s, 'dispense', pi, None, tdisp[i])
    nxt = n

    def fresh_legit_unit(s, di, t_at_d):
        """create a legitimate unit that has arrived at distributor di by time t_at_d."""
        nonlocal nxt
        u = f'U{nxt}'; nxt += 1; mi = M[sku_m[s]]
        t_r = t_at_d - rng.uniform(24, 96); t_s = t_r - ln(rng, 36, 0.4, 1)[0]; t_c = t_s - 24 - ln(rng, 24, 0.5, 1)[0]
        add(u, s, 'commission', mi, None, t_c)
        add(u, s, 'ship', mi, di, t_s, ('S1', mi, di, s, int(t_s // 24)))
        add(u, s, 'receive', di, mi, t_r, ('S1', mi, di, s, int(t_s // 24)))
        return u

    # ---------------- S1 counterfeit insertion ----------------
    df0 = pd.DataFrame(ev, columns=['unit', 'sku', 'etype', 'actor', 'cpty', 't', 'ship', 'label', 'scen'])
    for k in range(L['s1']):
        inc = f'S1-{k}'; t = float(rng.uniform(20, H_DAYS - 45)) * 24; s = int(rng.integers(N_SKU))
        at_d = rng.random() < 0.5
        di = int(rng.integers(N_D)); victim = D[di] if at_d else P[int(rng.choice(d_ps[di]))]
        claimed = M[sku_m[s]] if at_d else D[di]
        k_units = int(rng.integers(10, 41)); units = []
        cloned = rng.random() < 0.5
        if cloned:   # copy serials of genuine units of the same SKU circulating at time t
            pool = df0[(df0.sku == s) & (df0.etype == 'commission') & (df0.t < t)].unit.values
            units = list(rng.choice(pool, min(k_units, len(pool)), replace=False))
        else:
            units = [f'F{seed}_{k}_{j}' for j in range(k_units)]
        ship = ('CF', claimed, victim, s, k)
        for u in units:
            add(u, s, 'receive', victim, claimed, t + rng.uniform(0, 2), ship, inc, 'S1')
            if at_d:
                pi = P[int(rng.choice(d_ps[di]))]; t2 = t + ln(rng, 5 * 24, 0.5, 1)[0]; sh2 = ('CF2', victim, pi, s, k)
                if t2 < H: add(u, s, 'ship', victim, pi, t2, sh2, inc, 'S1')
                if t2 + 20 < H: add(u, s, 'receive', pi, victim, t2 + 20, sh2, inc, 'S1')
                if t2 + 240 < H: add(u, s, 'dispense', pi, None, t2 + 240, None, inc, 'S1')
            elif t + 240 < H:
                add(u, s, 'dispense', victim, None, t + 240, None, inc, 'S1')
        incidents.append(dict(inc=inc, scen='S1', start=t, actor=victim, cpty=claimed, units=set(units),
                              variant='cloned' if cloned else 'fabricated'))

    # ---------------- S2 diversion ----------------
    for k in range(L['s2']):
        inc = f'S2-{k}'; t = float(rng.uniform(20, H_DAYS - 45)) * 24; s = int(rng.integers(N_SKU))
        di = int(rng.integers(N_D)); pi = P[int(rng.choice(d_ps[di]))]
        units = [fresh_legit_unit(s, D[di], t) for _ in range(int(rng.integers(10, 41)))]
        ship = ('DV', D[di], pi, s, k)
        for u in units:
            add(u, s, 'ship', D[di], pi, t, ship, inc, 'S2')                 # recorded to a licensed customer, never received
        reentry = rng.random() < 0.5
        if reentry:
            t2 = t + rng.uniform(5, 20) * 24; dj = int((di + 1 + rng.integers(N_D - 1)) % N_D)
            sh2 = ('RE', 'X_unlicensed', D[dj], s, k)
            for u in units:
                if t2 < H: add(u, s, 'receive', D[dj], 'X_unlicensed', t2, sh2, inc, 'S2')
        incidents.append(dict(inc=inc, scen='S2', start=t, actor=D[di], cpty=pi, units=set(units), reentry=reentry))

    # ---------------- S2b collusive diversion: the licensed customer records receipt and fake dispensing ----------------
    for k in range(L['s2b']):
        inc = f'S2b-{k}'; t = float(rng.uniform(20, H_DAYS - 45)) * 24; s = int(rng.integers(N_SKU))
        di = int(rng.integers(N_D)); pi = P[int(rng.choice(d_ps[di]))]
        units = [fresh_legit_unit(s, D[di], t) for _ in range(int(rng.integers(10, 41)))]
        ship = ('CD', D[di], pi, s, k)
        for u in units:
            add(u, s, 'ship', D[di], pi, t, ship, inc, 'S2b')
            add(u, s, 'receive', pi, D[di], t + 20, ship, inc, 'S2b')
            add(u, s, 'dispense', pi, None, t + 20 + rng.uniform(2, 48), None, inc, 'S2b')
        incidents.append(dict(inc=inc, scen='S2b', start=t, actor=pi, cpty=D[di], units=set(units)))

    rx = np.random.default_rng(seed + 9_000_000)
    # ---------------- S1c cloned serials sold with valid transaction data by a complicit distributor ----------------
    for k in range(L.get('s1c', 0)):
        inc = f'S1c-{k}'; t = float(rx.uniform(20, H_DAYS - 45)) * 24; s = int(rx.integers(N_SKU))
        dc = int(rx.integers(N_D)); pool = df0[(df0.sku == s) & (df0.etype == 'commission') & (df0.t < t - 10 * 24)].unit.values
        units = list(rx.choice(pool, min(int(rx.integers(10, 41)), len(pool)), replace=False))
        pi = P[int(rx.choice(d_ps[dc]))]; ship = ('C1C', D[dc], pi, s, k)
        for u in units:
            add(u, s, 'ship', D[dc], pi, t, ship, inc, 'S1c')
            add(u, s, 'receive', pi, D[dc], t + 20, ship, inc, 'S1c')
            if t + 20 + 240 < H: add(u, s, 'dispense', pi, None, t + 20 + float(rx.uniform(48, 400)), None, inc, 'S1c')
        incidents.append(dict(inc=inc, scen='S1c', start=t, actor=D[dc], cpty=pi, units=set(units)))
    # ---------------- S2b-adaptive: collusive diversion with fake dispensing spread like normal dwell ----------------
    for k in range(L.get('s2ba', 0)):
        inc = f'S2ba-{k}'; t = float(rx.uniform(20, H_DAYS - 45)) * 24; s = int(rx.integers(N_SKU))
        di = int(rx.integers(N_D)); pi = P[int(rx.choice(d_ps[di]))]
        units = [fresh_legit_unit(s, D[di], t) for _ in range(int(rx.integers(10, 41)))]
        ship = ('CDA', D[di], pi, s, k)
        for u in units:
            add(u, s, 'ship', D[di], pi, t, ship, inc, 'S2ba')
            add(u, s, 'receive', pi, D[di], t + 20, ship, inc, 'S2ba')
            add(u, s, 'dispense', pi, None, t + 20 + ln(rx, 10 * 24, 0.6, 1)[0], None, inc, 'S2ba')
        incidents.append(dict(inc=inc, scen='S2ba', start=t, actor=pi, cpty=D[di], units=set(units)))

    E = pd.DataFrame(ev, columns=['unit', 'sku', 'etype', 'actor', 'cpty', 't_true', 'ship', 'label', 'scen'])
    E['ship'] = E['ship'].map(lambda x: '|'.join(map(str, x)) if x is not None else '')
    # ---------------- S6 benign noise ----------------
    late = (E.etype == 'receive') & (E.label == '') & (rng.random(len(E)) < NOISE['late_scan'])
    E['t'] = E['t_true'] + np.where(late, rng.uniform(24, 72, len(E)), 0.0)
    E['late_scan'] = late
    err = rng.random(len(E)) < NOISE['entry_error']
    E['location'] = E['actor']
    E.loc[err, 'location'] = [str(rng.choice([x for x in (D if a.startswith('D') else P if a.startswith('P') else M) if x != a]))
                              for a in E.loc[err, 'actor']]
    legit_ship = E[(E.etype == 'ship') & (E.label == '') & (E.ship != '')].ship.unique()
    rn = np.random.default_rng(seed + 11_000_000)
    miss = set(legit_ship[rn.random(len(legit_ship)) < NOISE.get('missing_ti', 0)])
    lost = set(legit_ship[rn.random(len(legit_ship)) < NOISE.get('lost_ship', 0)]) - miss
    E = E[~((E.etype == 'ship') & E.ship.isin(miss))]                     # product arrives, its transaction data does not
    lost_units = set(E[(E.etype == 'ship') & E.ship.isin(lost)].unit)
    lost_t = E[(E.etype == 'ship') & E.ship.isin(lost)].groupby('unit').t.min().to_dict()
    E = E[~(E.unit.isin(lost_units) & (E.t > E.unit.map(lost_t).fillna(1e12)))]   # lost in transit: nothing after the shipment
    E = E[E.t < H].sort_values(['t', 'unit']).reset_index(drop=True)
    E['eid'] = np.arange(len(E))

    # ---------------- invoices (off-chain, hashed on ledger) ----------------
    sh = E[(E.etype == 'ship') & (E.ship != '')].groupby('ship').agg(sender=('actor', 'first'), receiver=('cpty', 'first'),
                                                                        sku=('sku', 'first'), t=('t', 'min'), qty=('unit', 'size'),
                                                                        label=('label', 'first'), scen=('scen', 'first')).reset_index()
    tier = np.where(sh.sender.str.startswith('M'), 0.8, 1.0)
    sh['price'] = np.round(base_price[sh.sku.values] * tier * (1 + rng.normal(0, 0.03, len(sh))), 2)
    # S4 price deviation: a distributor inflates one SKU's price to dispensers for 30 days
    for k in range(L['s4']):
        inc = f'S4-{k}'; di = D[int(rng.integers(N_D))]; s = int(rng.integers(N_SKU)); t0 = float(rng.uniform(40, H_DAYS - 40)) * 24
        hit = (sh.sender == di) & (sh.sku == s) & (sh.t >= t0) & (sh.t < t0 + 30 * 24) & sh.receiver.str.startswith('P')
        if L.get('s4_creep'):   # unseen pattern: price creeps up by 0.5% a day over 60 days (reaches +30%)
            hit = (sh.sender == di) & (sh.sku == s) & (sh.t >= t0) & (sh.t < t0 + 60 * 24) & sh.receiver.str.startswith('P')
            sh.loc[hit, 'price'] = np.round(sh.loc[hit, 'price'] * (1 + 0.005 * (sh.loc[hit, 't'] - t0) / 24), 2)
        else:
            sh.loc[hit, 'price'] = np.round(sh.loc[hit, 'price'] * (1 + L['s4_mag']), 2)
        sh.loc[hit, 'label'] = inc; sh.loc[hit, 'scen'] = 'S4'
        incidents.append(dict(inc=inc, scen='S4', start=t0, actor=di, sku=s, n_invoices=int(hit.sum())))
    # S4b persistent overpricing: one distributor charges +30% on one SKU from its first invoice onward
    for k in range(L['s4b']):
        inc = f'S4b-{k}'; di = D[int(rng.integers(N_D))]; s = int(rng.integers(N_SKU))
        hit = (sh.sender == di) & (sh.sku == s) & sh.receiver.str.startswith('P') & (sh.label == '')
        sh.loc[hit, 'price'] = np.round(sh.loc[hit, 'price'] * 1.30, 2)
        sh.loc[hit, 'label'] = inc; sh.loc[hit, 'scen'] = 'S4b'
        incidents.append(dict(inc=inc, scen='S4b', start=float(sh.loc[hit, 't'].min()) if hit.any() else 0.0, actor=di, sku=s,
                              n_invoices=int(hit.sum())))
    sh['doc'] = sh.apply(lambda r: f"{r.ship};{r.qty};{r.price};{r.sender};{r.receiver}", axis=1)
    sh['doc_hash'] = sh['doc'].map(lambda x: hashlib.sha256(x.encode()).hexdigest())
    sh['tampered_at'] = np.nan

    # ---------------- S3 record tampering (internal record, not shared with counterparty) ----------------
    cand = sh[(sh.label == '') & (sh.t < H - 15 * 24)].index.values
    for k, j in enumerate(rng.choice(cand, L['s3'], replace=False)):
        inc = f'S3-{k}'; t_t = float(sh.at[j, 't'] + rng.uniform(1, 10) * 24)
        sh.at[j, 'doc'] = sh.at[j, 'doc'] + ';altered'; sh.at[j, 'tampered_at'] = t_t
        incidents.append(dict(inc=inc, scen='S3', start=t_t, actor=sh.at[j, 'sender'], ship=sh.at[j, 'ship']))

    # ---------------- S7 alteration of a record after it was shared (separate RNG keeps S1-S6 draws unchanged) ----------
    sh['altered_shared_at'] = np.nan
    if L.get('s7'):
        r7 = np.random.default_rng(seed + 7_000_000)
        cand7 = sh[(sh.label == '') & sh.tampered_at.isna() & (sh.t < H - 15 * 24) & sh.sender.str.startswith('D')].index.values
        for k, j in enumerate(r7.choice(cand7, L['s7'], replace=False)):
            t_a = float(sh.at[j, 't'] + r7.uniform(1, 10) * 24)
            sh.at[j, 'altered_shared_at'] = t_a
            incidents.append(dict(inc=f'S7-{k}', scen='S7', start=t_a, actor=sh.at[j, 'sender'], ship=sh.at[j, 'ship']))

    sh['altered_preanchor_at'] = np.nan
    if L.get('s7b'):
        r7b = np.random.default_rng(seed + 8_000_000)
        cand = sh[(sh.label == '') & sh.tampered_at.isna() & sh.altered_shared_at.isna() & (sh.t < H - 15 * 24) & sh.sender.str.startswith('D')].index.values
        for k, j in enumerate(r7b.choice(cand, L['s7b'], replace=False)):
            t0 = float(sh.at[j, 't']); anchor = np.ceil(t0 / 24) * 24
            t_a = t0 + float(r7b.uniform(0.05, 0.95)) * (anchor - t0)
            sh.at[j, 'altered_preanchor_at'] = t_a
            incidents.append(dict(inc=f'S7b-{k}', scen='S7b', start=t_a, actor=sh.at[j, 'sender'], ship=sh.at[j, 'ship']))
    # ---------------- S8 recalls of a manufacturer lot (timeline only; no events change) ----------------
    recalls = []
    if L.get('s8'):
        r8 = np.random.default_rng(seed + 12_000_000)
        lots = E[E.etype == 'commission'].assign(week=lambda x: (x.t // (7 * 24)).astype(int)).groupby(['sku', 'week']).unit.apply(list)
        lots = lots[[w * 7 < H_DAYS - 60 for (_, w) in lots.index]]
        for k, idx in enumerate(r8.choice(len(lots), L['s8'], replace=False)):
            (s, w), units = lots.index[idx], lots.iloc[idx]
            recalls.append(dict(rec=f'S8-{k}', sku=int(s), t_recall=float(w * 7 * 24 + r8.uniform(5, 25) * 24), units=units))

    # ---------------- per-unit hash chain (ledger emulation) ----------------
    prev = {}; hashes = []
    for r in E[['unit', 'etype', 'actor', 'cpty', 't', 'ship']].itertuples(index=False):
        h = hashlib.sha256(f"{r.unit}|{r.etype}|{r.actor}|{r.cpty}|{r.t:.3f}|{r.ship}|{prev.get(r.unit, '')}".encode()).hexdigest()
        prev[r.unit] = h; hashes.append(h)
    E['hash'] = hashes

    inc = pd.DataFrame(incidents)
    return dict(E=E, sh=sh, inc=inc, licensed=licensed, M=M, D=D, P=P, recalls=recalls, d_ps=d_ps)
