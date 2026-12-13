"""E4 integration test, part A: the three layers together in the simulation.

Alerts from the provenance and analytics layers enter a governance queue with limited reviewer capacity.
Ablations (same simulated runs, same incidents):
  P        provenance only: ledger rules, first-in-first-out review, no feedback
  P+A      provenance + analytics: ledger rules + learned layer, first-in-first-out, no feedback
  P+A+G-   + governance without feedback: risk-priority triage, holds with appeal
  P+A+G    full: + feedback (a dismissed false alert lowers the priority of later alerts of the same rule on the same
           party for 30 days; a confirmed violation raises the priority of later alerts on that party for 60 days)
  S+A+G    reference: siloed records + learned layer + full governance (no shared record)
Reviewer: reviews `cap` alerts per day, one day each; confirms a true alert with probability `sens` and wrongly
confirms a false one with probability 1-`spec` (a wrongful hold, lifted on appeal after 5 days).
Outcomes per incident: days from start to the first confirmed decision; units of the incident dispensed before
that decision (unit scenarios). Per run: false alerts reviewed, wrongful holds, queue backlog.
Usage: python e4_integration.py <out_dir> <n_seeds> <e2_v3_out_dir>  (models.pkl written by e2_v3.py)
"""
import os, sys, json, time, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2_v3 as V
from e2_sim import simulate
from e2_detect import ledger_rules, invoice_features, price_alerts, volume_alerts, spike_alerts, baseline_alerts

H_D = 180
CERTAIN = {'R1', 'R2', 'R5', 'R6', 'H1', 'D3', 'D4'}
UNIT_SCEN = {'S1', 'S1c', 'S2', 'S2b', 'S2ba'}


def alert_sets(r, models):
    xm, _ = models['price']; inv = invoice_features(r['sh'])
    rules = ledger_rules(r); rules = rules[rules.rule.str[:2] != 'R1']
    rules = pd.concat([rules, V.anchor_alerts(r['sh'], 0, 'R6 chain verification')], ignore_index=True)
    L = pd.concat([price_alerts(inv, xm, 'xgb'), volume_alerts(r['E'], 'M', ('ship', 'actor')), spike_alerts(r['E']),
                   V.custody_alerts(r['E'], models['custody'])], ignore_index=True)
    silo = pd.concat([baseline_alerts(r, inv), L], ignore_index=True)
    return {'ledger': rules, 'ledger+L': pd.concat([rules, L], ignore_index=True), 'silo+L': silo}, inv


def priority(rule):
    # set before testing, from the governance design (Section 7): record-level certainties first, then holder and
    # price checks, then receipt and volume checks; behavioural monitors (spike, custody anomaly) are advisory and last
    p = rule[:2]
    return 3 if p in CERTAIN else 2 if p in ('R3', 'L1') else 0 if p in ('L3', 'L4') else 1


def run_queue(al, inc, E, rng, cap, sens, spec, triage, feedback):
    """al: alerts with columns rule,t,actor,match. Returns per-incident decision times and run-level counts.
    triage 'fifo': oldest first. 'priority': rule certainty (certain 3, R3/L1 2, others 1) plus one point per week of
    waiting (so that no alert waits for ever). feedback: +1 for a party with a confirmed violation in the last 60 days,
    -1 for a rule-party pair whose alert was dismissed as false in the last 30 days."""
    al = al.sort_values('t').reset_index(drop=True)
    al['day'] = (al.t // 24).astype(int); al['pr'] = al.rule.map(priority); al['code'] = al.rule.str[:2]
    al['u'] = rng.random(len(al))                      # reviewer draw, fixed per alert so designs are comparable
    queue, decided, wrongful, backlog = [], {}, [], []
    false_rev = {0: 0, 1: 0}; demote, watch = {}, {}
    nxt = 0
    for day in range(H_D + 60):
        while nxt < len(al) and al.at[nxt, 'day'] <= day:
            queue.append(al.loc[nxt]); nxt += 1
        if not queue: backlog.append(0); continue
        if triage == 'priority':
            def score(a):
                sc = a.pr + (day - a.day) // 7
                if feedback:
                    sc += (1 if watch.get(a.actor, -1) >= day else 0) - (1 if demote.get((a.code, a.actor), -1) >= day else 0)
                return (-sc, a.t)
            queue.sort(key=score)
        todo, queue = queue[:cap], queue[cap:]
        for a in todo:
            t_dec = (day + 1) * 24.0
            if a.match:
                if a.u < sens:
                    decided[a.match] = min(decided.get(a.match, 1e12), t_dec)
                    watch[a.actor] = day + 60
            else:
                false_rev[int(day >= H_D // 2)] += 1
                if a.u > spec: wrongful.append(a.actor)
                else: demote[(a.code, a.actor)] = day + 30
        backlog.append(len(queue))
    disp = E[E.etype == 'dispense'].groupby('unit').t.min()
    rows = []
    for x in inc.itertuples(index=False):
        td = decided.get(x.inc, np.nan)
        row = dict(inc=x.inc, scen=x.scen, start=x.start, decided=not np.isnan(td), delay_d=(td - x.start) / 24 if not np.isnan(td) else np.nan)
        if x.scen in UNIT_SCEN and isinstance(x.units, (set, list)):
            ts = disp.reindex(list(x.units)).dropna()
            end = td if not np.isnan(td) else H_D * 24.0
            row['units'] = len(x.units); row['dispensed_before_decision'] = int(((ts > x.start) & (ts <= end)).sum())
        rows.append(row)
    return rows, dict(alerts=len(al), false_reviewed=false_rev[0] + false_rev[1], false_reviewed_first_half=false_rev[0],
                      false_reviewed_second_half=false_rev[1], wrongful_holds=len(wrongful), unreviewed_at_end=len(queue),
                      max_backlog=int(max(backlog) if backlog else 0), mean_backlog=float(np.mean(backlog) if backlog else 0))


DESIGNS = [('P', 'ledger', 'fifo', False), ('P+A', 'ledger+L', 'fifo', False), ('P+A+G-', 'ledger+L', 'priority', False),
           ('P+A+G', 'ledger+L', 'priority', True), ('S+A+G', 'silo+L', 'priority', True)]


def one_seed(args):
    s, lvl, settings = args
    import warnings; warnings.filterwarnings('ignore')
    r = simulate(s, lvl); sets, inv = alert_sets(r, MODELS)
    matched = {k: V.evaluate(r, a, inv)[1] for k, a in sets.items()}
    inc = r['inc'][~r['inc'].scen.isin(['S8'])]
    I, R = [], []
    for (cap, sens, spec) in settings:
        for name, key, triage, fb in DESIGNS:
            rng = np.random.default_rng(1000 * s + 7)
            rows, run = run_queue(matched[key], inc, r['E'], rng, cap, sens, spec, triage, fb)
            tag = dict(seed=s, level=lvl, design=name, cap=cap, sens=sens, spec=spec)
            I += [dict(x, **tag) for x in rows]; R.append(dict(run, **tag))
    return I, R


MODELS = None
if __name__ == '__main__':
    OUT = sys.argv[1]; N = int(sys.argv[2]); os.makedirs(OUT, exist_ok=True)
    MODELS = pickle.load(open(os.path.join(sys.argv[3] if len(sys.argv) > 3 else 'out/e2', 'models.pkl'), 'rb'))
    settings = [(3, 0.9, 0.9), (6, 0.9, 0.9), (3, 0.8, 0.8)]
    jobs = [(s, lvl, settings) for lvl in ('low', 'high') for s in range(1, N + 1)]
    from multiprocessing import Pool
    I, R = [], []; t0 = time.time()
    with Pool(2) as p:
        for k, (i, r_) in enumerate(p.imap_unordered(one_seed, jobs)):
            I += i; R += r_
            if k % 5 == 0: print(k + 1, '/', len(jobs), round(time.time() - t0), 's', flush=True)
    pd.DataFrame(I).to_csv(os.path.join(OUT, 'e4_incidents.csv'), index=False)
    pd.DataFrame(R).to_csv(os.path.join(OUT, 'e4_runs.csv'), index=False)
    print('done', round(time.time() - t0), 's')
