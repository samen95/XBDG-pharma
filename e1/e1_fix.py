"""E1 fixes for the second review round. Usage: python e1_fix.py <e1_out_dir>
Reuses the data preparation and tuned settings of e1_model.py / e1_extra.py (no re-tuning). Writes <out>/fix/*.
 1 stronger baselines: TF-IDF logistic regression on the recall text; three-class keyword rule; intervals and paired
   differences against XGBoost for every baseline (event-level bootstrap, 1,000 resamples)
 2 lead time for correctly flagged Class I events, and for initiation cohorts with full follow-up
 3 firms not seen in training
 4 variability over five random seeds for the tree models
 5 random explanation audit: 50 test events (seeded, stratified by true class), SHAP for Class I; deletion test of the
   top-3 attributed features against 3 random non-zero features; share of top attributions that come from reason fields
"""
import sys, os, json
import numpy as np
OUTDIR = sys.argv[1]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e1_model.py')).read()
head = src.split('# ---------------- tuning on the validation period')[0]
met = 'def metrics' + src.split('def metrics')[1].split('B = 2000')[0]
xsrc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e1_extra.py')).read()
mkpre = 'def make_pre' + xsrc.split('def make_pre')[1].split('trva_i = ')[0]
sys.argv = ['e1_model.py', OUTDIR]
exec(head, globals()); exec(met, globals()); exec(mkpre, globals())
F_OUT = os.path.join(OUTDIR, 'fix'); os.makedirs(F_OUT, exist_ok=True)
best = json.load(open(os.path.join(OUTDIR, 'results.json')))['best_params']
Z = {}; rng = np.random.default_rng(SEED)
trva_i = np.concatenate([tr_i, va_i])
Xtv, ytv = ev.iloc[trva_i], ev.y.iloc[trva_i].values
Xte, yte = ev.iloc[te_i], ev.y.iloc[te_i].values
final = {k: fit_model(k, best[k], Xtv, ytv) for k in ['ordinal', 'rf', 'xgb']}
P = {k: proba(m, Xte) for k, m in final.items()}
Z['check_macro_f1'] = {k: metrics(yte, P[k])['macro_f1'] for k in P}; print(Z['check_macro_f1'], flush=True)

# ---------------- 1 baselines with intervals ----------------
tf_lr = Pipeline([('pre', make_pre(cat=[], num=[], reason=True, product=True)),
                  ('clf', LogisticRegression(C=1.0, max_iter=4000, class_weight='balanced'))]).fit(Xtv, ytv)
P['tfidf_lr'] = tf_lr.predict_proba(Xte)
lr_cat = Pipeline([('pre', make_pre(cat=['reason_cat'], num=[], reason=False, product=False)),
                   ('clf', LogisticRegression(max_iter=4000, class_weight='balanced'))]).fit(Xtv, ytv)
P['reason_cat_lr'] = lr_cat.predict_proba(Xte)
freq = Xtv.assign(y=ytv).groupby('reason_cat').y.value_counts().unstack(fill_value=0)
glob = np.bincount(ytv, minlength=3) / len(ytv)
def cat_prob(rc):
    if rc in freq.index and freq.loc[rc].sum() >= 5:
        v = freq.loc[rc].reindex([0, 1, 2], fill_value=0).values.astype(float); return (v + glob) / (v.sum() + 1)
    return glob
P['lookup'] = np.vstack([cat_prob(rc) for rc in Xte.reason_cat])
HAZ = r'steril|microb|contamin|particulate|fung|mold|bacteri|endotoxin|undeclared|without an approved|nda|unapproved|superpoten|super-poten|mix-?up|wrong (?:drug|product|strength)|counterfeit|toxic'
LOW = r'label|carton|insert|missing (?:lot|expir)|expiration date|stability|dissolution|impurit|discolor|odor|out of specification|failed specification|cgmp'
txt = Xte.reason.fillna('')
haz = txt.str.contains(HAZ, case=False, regex=True).values; low = txt.str.contains(LOW, case=False, regex=True).values & ~haz
pk = np.zeros((len(yte), 3)); pk[:, 1] = 1; pk[low] = [0.8, 0.2, 0]; pk[haz] = [0, 0.1, 0.9]
P['keyword3'] = pk
NM = {'xgb': 'XGBoost (main)', 'ordinal': 'Ordinal logistic (main)', 'rf': 'Random forest (main)', 'tfidf_lr': 'TF-IDF logistic regression (recall text only)',
      'reason_cat_lr': 'Logistic regression on reason category', 'lookup': 'Reason-category lookup', 'keyword3': 'Three-class keyword rule'}
MS = ['macro_f1', 'balanced_acc', 'classI_recall', 'classI_pr_auc']
B = [rng.integers(0, len(yte), len(yte)) for _ in range(1000)]
bs = {k: pd.DataFrame([{m: metrics(yte[b], P[k][b])[m] for m in MS} for b in B]) for k in P}
rows = []
for k in P:
    pt = metrics(yte, P[k])
    for m in MS:
        d = bs['xgb'][m] - bs[k][m]
        rows.append(dict(model=NM[k], metric=m, estimate=pt[m], lo=bs[k][m].quantile(.025), hi=bs[k][m].quantile(.975),
                         xgb_minus=pt['macro_f1'] * 0 + metrics(yte, P['xgb'])[m] - pt[m], diff_lo=d.quantile(.025), diff_hi=d.quantile(.975)))
pd.DataFrame(rows).to_csv(os.path.join(F_OUT, 'baselines_ci.csv'), index=False); print('baselines done', flush=True)

# ---------------- 2 lead time for correctly flagged Class I events ----------------
pred = P['xgb'].argmax(1); lag = (Xte.classified - Xte.init).dt.days.values
tp = (yte == 2) & (pred == 2)
cut = ev.init.max() - pd.Timedelta(days=365); full = (Xte.init <= cut).values
Z['lead_time_tp_classI'] = dict(n=int(tp.sum()), median=float(np.median(lag[tp])), q25=float(np.percentile(lag[tp], 25)), q75=float(np.percentile(lag[tp], 75)))
Z['lead_time_tp_classI_full_followup'] = dict(n=int((tp & full).sum()), median=float(np.median(lag[tp & full])) if (tp & full).any() else None)
Z['lead_time_all_classI_full_followup'] = dict(n=int(((yte == 2) & full).sum()), median=float(np.median(lag[(yte == 2) & full])))
Z['classI_recall'] = float(tp.sum() / (yte == 2).sum())
Z['flagged_classI_within_7d_of_init_would_gain_days'] = float(np.mean(lag[tp] > 7))

# ---------------- 3 firms unseen in training ----------------
seen = set(Xtv.firm_key); un = ~Xte.firm_key.isin(seen).values
Z['unseen_firms'] = dict(n_events=int(un.sum()), share=float(un.mean()))
for k in ['xgb', 'ordinal', 'tfidf_lr', 'lookup']:
    m = metrics(yte[un], P[k][un]); bb = [metrics(yte[un][b], P[k][un][b])['macro_f1'] for b in [rng.integers(0, un.sum(), un.sum()) for _ in range(500)]]
    Z['unseen_firms'][NM[k]] = dict(macro_f1=m['macro_f1'], lo=float(np.percentile(bb, 2.5)), hi=float(np.percentile(bb, 97.5)), classI_recall=m['classI_recall'],
                                    seen_macro_f1=metrics(yte[~un], P[k][~un])['macro_f1'])
print('unseen done', flush=True)

# ---------------- 4 seed variability ----------------
sv = []
for s in range(5):
    globals()['SEED'] = 1000 + s
    for k in ['rf', 'xgb']:
        m = fit_model(k, best[k], Xtv, ytv); sv.append(dict(model=k, seed=1000 + s, **{q: metrics(yte, proba(m, Xte))[q] for q in MS}))
globals()['SEED'] = 20261204
sv = pd.DataFrame(sv); sv.to_csv(os.path.join(F_OUT, 'seed_variability.csv'), index=False)
Z['seed_variability'] = {f'{m}|{q}|{st}': float(v) for m, row in sv.groupby('model')[MS].agg(['mean', 'std']).round(4).iterrows() for (q, st), v in row.items()}
print('seeds done', flush=True)

# ---------------- 5 explanation audit ----------------
import xgboost as xgbm
pre = final['xgb'].named_steps['pre']; clf = final['xgb'].named_steps['clf']
fn = np.array(pre.get_feature_names_out()); Xt = pre.transform(Xte).tocsr()
r5 = np.random.default_rng(5)
pick = np.concatenate([r5.choice(np.where(yte == c)[0], n, replace=False) for c, n in ((2, 17), (1, 17), (0, 16))])
contrib = clf.get_booster().predict(xgbm.DMatrix(Xt[pick], feature_names=list(fn)), pred_contribs=True)[:, 2, :-1]
p_full = clf.predict_proba(Xt[pick])[:, 2]
isreason = np.array([f.startswith(('reason__', 'cat__reason_cat')) for f in fn])
aud = []
for j, i in enumerate(pick):
    c = contrib[j]; nz = np.flatnonzero(Xt[i].toarray().ravel())
    top = np.argsort(-np.abs(c))[:3]
    x_top = Xt[i].toarray(); x_top[0, top] = 0
    rnd = r5.choice(nz, min(3, len(nz)), replace=False); x_rnd = Xt[i].toarray(); x_rnd[0, rnd] = 0
    d_top = abs(p_full[j] - clf.predict_proba(x_top)[0, 2]); d_rnd = abs(p_full[j] - clf.predict_proba(x_rnd)[0, 2])
    aud.append(dict(event_id=str(Xte.iloc[i].event_id), true=LABELS[yte[i]], pred=LABELS[pred[i]], p_classI=float(p_full[j]),
                    top1=fn[top[0]], top3='; '.join(fn[top]), top1_reason=bool(isreason[top[0]]), top3_all_reason=bool(isreason[top].all()),
                    top3_any_nonreason=bool((~isreason[top]).any()), drop_top3=d_top, drop_random3=d_rnd))
aud = pd.DataFrame(aud); aud.to_csv(os.path.join(F_OUT, 'explanation_audit.csv'), index=False)
Z['audit'] = dict(n=len(aud), top1_from_reason=float(aud.top1_reason.mean()), top3_all_reason=float(aud.top3_all_reason.mean()),
                  top3_any_nonreason=float(aud.top3_any_nonreason.mean()), drop_top3_median=float(aud.drop_top3.median()),
                  drop_random3_median=float(aud.drop_random3.median()), share_top3_drop_gt_random=float((aud.drop_top3 > aud.drop_random3).mean()))
json.dump(Z, open(os.path.join(F_OUT, 'fix.json'), 'w'), indent=1, default=float)
print(json.dumps(Z, indent=1, default=float)[:4000]); print('ALL DONE')
