"""E1 extension analyses requested in review. Usage: python e1_extra.py <e1_out_dir>
Reuses the data preparation, pipelines and tuned hyperparameters of e1_model.py (no re-tuning).
Writes <out>/extra/*.csv and <out>/extra/extra.json.
"""
import sys, os, json, re
import numpy as np
OUTDIR = sys.argv[1]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e1_model.py')).read()
head = src.split('# ---------------- tuning on the validation period')[0]
met = 'def metrics' + src.split('def metrics')[1].split('B = 2000')[0]
sys.argv = ['e1_model.py', OUTDIR]
exec(head, globals()); exec(met, globals())
from scipy.stats import spearmanr, chi2
from sklearn.metrics import average_precision_score
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

X_OUT = os.path.join(OUTDIR, 'extra'); os.makedirs(X_OUT, exist_ok=True)
best = json.load(open(os.path.join(OUTDIR, 'results.json')))['best_params']
X = {}
rng = np.random.default_rng(SEED)


def make_pre(num=NUM, cat=CAT, firm_id=False, scale=False, reason=True, product=True):      # noqa: F811 (extends original)
    tr = []
    if cat: tr.append(('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=15, sparse_output=True), cat))
    if reason: tr.append(('reason', TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=300, sublinear_tf=True, stop_words='english'), 'text_reason'))
    if product: tr.append(('product', TfidfVectorizer(ngram_range=(1, 1), min_df=10, max_features=200, sublinear_tf=True, stop_words='english',
                                                      token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b'), 'text_product'))
    if num: tr.append(('num', Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one'))] + ([('sc', StandardScaler())] if scale else [])), num))
    if firm_id: tr.append(('firm', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=3), ['firm_key']))
    return ColumnTransformer(tr, sparse_threshold=1.0)


trva_i = np.concatenate([tr_i, va_i])
Xtv, ytv = ev.iloc[trva_i], ev.y.iloc[trva_i].values
Xte, yte = ev.iloc[te_i], ev.y.iloc[te_i].values
final = {k: fit_model(k, best[k], Xtv, ytv) for k in ['majority', 'ordinal', 'rf', 'xgb']}
P = {k: proba(m, Xte) for k, m in final.items()}
X['check_main_macro_f1'] = {k: metrics(yte, P[k])['macro_f1'] for k in P}
print('main reproduced', X['check_main_macro_f1'], flush=True)

# ---------------- Q27/Q28 classification lag ----------------
ev['lag_d'] = (ev.classified - ev.init).dt.days
ev['part'] = 'train'; ev.loc[va_i, 'part'] = 'validation'; ev.loc[te_i, 'part'] = 'test'
lag = []
for (part, c), g in ev.groupby(['part', 'y']):
    lag.append(dict(part=part, cls=LABELS[c], n=len(g), median=g.lag_d.median(), q25=g.lag_d.quantile(.25), q75=g.lag_d.quantile(.75)))
for part, g in ev.groupby('part'):
    lag.append(dict(part=part, cls='All', n=len(g), median=g.lag_d.median(), q25=g.lag_d.quantile(.25), q75=g.lag_d.quantile(.75)))
pd.DataFrame(lag).to_csv(os.path.join(X_OUT, 'lag_by_period_class.csv'), index=False)
X['lag_all'] = dict(median=ev.lag_d.median(), q25=ev.lag_d.quantile(.25), q75=ev.lag_d.quantile(.75), p90=ev.lag_d.quantile(.9),
                    share_le_30=(ev.lag_d <= 30).mean(), negative=int((ev.lag_d < 0).sum()))
X['lag_by_class'] = {LABELS[c]: dict(median=g.lag_d.median(), q25=g.lag_d.quantile(.25), q75=g.lag_d.quantile(.75)) for c, g in ev.groupby('y')}
X['lag_test'] = dict(median=ev.loc[te_i, 'lag_d'].median(), q25=ev.loc[te_i, 'lag_d'].quantile(.25), q75=ev.loc[te_i, 'lag_d'].quantile(.75))
ev['year'] = ev.init.dt.year
X['class_share_by_year'] = {int(y): {LABELS[c]: round(float((g.y == c).mean()), 3) for c in range(3)} | {'n': len(g)}
                            for y, g in ev.groupby('year') if y >= 2016}

# ---------------- Q26 right-censoring ----------------
END = pd.Timestamp('2026-11-10')
ref = ev[(ev.init >= '2016-01-01') & (ev.init <= END - pd.Timedelta(days=3 * 365))]
cdf = {c: np.sort(g.lag_d.values) for c, g in ref.groupby('y')}
def F(c, d): a = cdf[c]; return max(np.searchsorted(a, d, side='right') / len(a), 1e-3)
te = ev.iloc[te_i].copy(); te['avail_d'] = (END - te.init).dt.days
te['w'] = [1 / F(c, d) for c, d in zip(te.y, te.avail_d)]
cens = {LABELS[c]: dict(observed=int(len(g)), est_total=float(g.w.sum()), est_missing_share=float(1 - len(g) / g.w.sum())) for c, g in te.groupby('y')}
X['censoring_test'] = cens
cut = END - pd.Timedelta(days=int(np.percentile(np.concatenate(list(cdf.values())), 95)))
keep = (Xte.init <= cut).values
X['censoring_cut_date'] = str(cut.date())
X['test_excl_recent'] = {k: dict(n=int(keep.sum()), **{m: metrics(yte[keep], P[k][keep])[m] for m in ['macro_f1', 'classI_recall', 'classI_pr_auc']})
                         for k in ['ordinal', 'rf', 'xgb']}
print('lag/censoring done', flush=True)

# ---------------- Q25 feature-group ablation ----------------
DIST = [c for c in NUM if c.startswith('dist_')]
abl_cfg = {
    'All features (main)': {},
    'Without reason category and reason text': dict(cat=[c for c in CAT if c != 'reason_cat'], reason=False),
    'Without product text': dict(product=False),
    'Without distribution scope': dict(num=[c for c in NUM if c not in DIST]),
    'Without firm history': dict(num=[c for c in NUM if c not in FIRM_HIST]),
    'Without notification channel and recall mode': dict(cat=[c for c in CAT if c not in ('notification', 'voluntary_mandated')]),
    'Without country, route and prescription status': dict(cat=[c for c in CAT if c not in ('country_grp', 'route_grp', 'rx_otc')]),
    'Reason only (category and text)': dict(cat=['reason_cat'], num=[], product=False),
}
abl = []
for lab, kw in abl_cfg.items():
    for kind in ['ordinal', 'xgb']:
        p = proba(fit_model(kind, best[kind], Xtv, ytv, kw), Xte); mt = metrics(yte, p)
        abl.append(dict(config=lab, model=NAMES[kind], macro_f1=mt['macro_f1'], classI_recall=mt['classI_recall'], classI_pr_auc=mt['classI_pr_auc']))
pd.DataFrame(abl).to_csv(os.path.join(X_OUT, 'ablation.csv'), index=False)
print('ablation done', flush=True)

# ---------------- Q38 rule and keyword baselines ----------------
rb = []
tv = ev.iloc[trva_i]
freq = tv.groupby('reason_cat').y.value_counts().unstack(fill_value=0)
glob = np.bincount(ytv, minlength=3) / len(ytv)
def cat_prob(rc):
    if rc in freq.index and freq.loc[rc].sum() >= 5:
        v = freq.loc[rc].reindex([0, 1, 2], fill_value=0).values.astype(float); return (v + glob) / (v.sum() + 1)
    return glob
pc = np.vstack([cat_prob(rc) for rc in Xte.reason_cat])
rb.append(dict(baseline='Reason-category lookup (most frequent class in training)', **{m: metrics(yte, pc)[m] for m in ['macro_f1', 'balanced_acc', 'classI_recall', 'classI_precision', 'classI_pr_auc']}))
HAZ = r'steril|microb|contamin|particulate|fung|mold|bacteri|endotoxin|undeclared|without an approved|nda|unapproved|superpoten|super-poten|mix-?up|wrong (?:drug|product|strength)|counterfeit|toxic'
haz = Xte.reason.str.contains(HAZ, case=False, regex=True).values
pk = np.zeros((len(yte), 3)); pk[:, 1] = 1; pk[haz] = [0, 0.1, 0.9]
rb.append(dict(baseline='Keyword rule: hazard terms -> Class I, otherwise Class II', **{m: metrics(yte, pk)[m] for m in ['macro_f1', 'balanced_acc', 'classI_recall', 'classI_precision', 'classI_pr_auc']}))
lr_cat = Pipeline([('pre', make_pre(cat=['reason_cat'], num=[], reason=False, product=False)),
                   ('clf', LogisticRegression(max_iter=4000, class_weight='balanced'))]).fit(Xtv, ytv)
pl = lr_cat.predict_proba(Xte)
rb.append(dict(baseline='Logistic regression on reason category only', **{m: metrics(yte, pl)[m] for m in ['macro_f1', 'balanced_acc', 'classI_recall', 'classI_precision', 'classI_pr_auc']}))
for k in ['ordinal', 'xgb']:
    rb.append(dict(baseline=NAMES[k] + ' (main)', **{m: metrics(yte, P[k])[m] for m in ['macro_f1', 'balanced_acc', 'classI_recall', 'classI_precision', 'classI_pr_auc']}))
pd.DataFrame(rb).to_csv(os.path.join(X_OUT, 'rule_baselines.csv'), index=False)
X['hazard_regex'] = HAZ
print('rule baselines done', flush=True)

# ---------------- Q31 class weighting ----------------
wt = []
m = fit_model('ordinal', best['ordinal'], Xtv, ytv)
m_w = Pipeline(m.steps).set_params(clf=mord.LogisticAT(alpha=best['ordinal']['alpha'], max_iter=2000))
m_w.fit(Xtv, ytv, clf__sample_weight=compute_sample_weight('balanced', ytv))
for lab, p in [('Ordinal, unweighted (main)', P['ordinal']), ('Ordinal, balanced weights', proba(m_w, Xte))]:
    mt = metrics(yte, p); wt.append(dict(model=lab, **{k: mt[k] for k in ['macro_f1', 'classI_recall', 'classI_precision', 'classI_pr_auc', 'brier']}))
rf_u = Pipeline([('pre', make_pre()), ('clf', RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=2, **best['rf']))]).fit(Xtv, ytv)
xg_u = Pipeline([('pre', make_pre()), ('clf', xgb.XGBClassifier(tree_method='hist', subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=2,
                 eval_metric='mlogloss', objective='multi:softprob', num_class=3, **best['xgb']))]).fit(Xtv, ytv)
for lab, p in [('Random forest, balanced (main)', P['rf']), ('Random forest, unweighted', proba(rf_u, Xte)),
               ('XGBoost, balanced (main)', P['xgb']), ('XGBoost, unweighted', proba(xg_u, Xte))]:
    mt = metrics(yte, p); wt.append(dict(model=lab, **{k: mt[k] for k in ['macro_f1', 'classI_recall', 'classI_precision', 'classI_pr_auc', 'brier']}))
pd.DataFrame(wt).to_csv(os.path.join(X_OUT, 'weighting.csv'), index=False)
print('weighting done', flush=True)

# ---------------- Q33 rolling-origin evaluation ----------------
ro = []
for yr in range(2021, 2027):
    a = np.where(ev.init < f'{yr}-01-01')[0]; b = np.where((ev.init >= f'{yr}-01-01') & (ev.init < f'{yr + 1}-01-01'))[0]
    if len(b) < 50: continue
    for kind in ['majority', 'ordinal', 'rf', 'xgb']:
        p = proba(fit_model(kind, best[kind], ev.iloc[a], ev.y.iloc[a].values), ev.iloc[b]); mt = metrics(ev.y.iloc[b].values, p)
        ro.append(dict(test_year=yr, n_train=len(a), n_test=len(b), n_classI=int((ev.y.iloc[b] == 2).sum()), model=NAMES[kind],
                       macro_f1=mt['macro_f1'], classI_recall=mt['classI_recall'], classI_pr_auc=mt['classI_pr_auc']))
pd.DataFrame(ro).to_csv(os.path.join(X_OUT, 'rolling_origin.csv'), index=False)
print('rolling origin done', flush=True)

# ---------------- Q34/Q35 firm-cluster bootstrap and Holm correction ----------------
Bn = 2000
firms = Xte.firm_key.values; uf = np.unique(firms); idx_by = {f: np.where(firms == f)[0] for f in uf}
ev_b = [rng.integers(0, len(yte), len(yte)) for _ in range(Bn)]
cl_b = [np.concatenate([idx_by[f] for f in rng.choice(uf, len(uf))]) for _ in range(Bn)]
MET = ['macro_f1', 'classI_recall', 'classI_pr_auc']
def bstats(bidx):
    return {k: pd.DataFrame([{m: metrics(yte[b], P[k][b])[m] for m in MET} for b in bidx]) for k in ['ordinal', 'rf', 'xgb']}
BE, BC = bstats(ev_b), bstats(cl_b)
ci = []
for k in ['ordinal', 'rf', 'xgb']:
    for m in MET:
        ci.append(dict(model=NAMES[k], metric=m, estimate=metrics(yte, P[k])[m],
                       event_lo=BE[k][m].quantile(.025), event_hi=BE[k][m].quantile(.975),
                       firm_lo=BC[k][m].quantile(.025), firm_hi=BC[k][m].quantile(.975)))
pd.DataFrame(ci).to_csv(os.path.join(X_OUT, 'cluster_bootstrap_ci.csv'), index=False)
X['n_test_firms'] = int(len(uf))
tests = []
for a_, b_ in [('xgb', 'ordinal'), ('rf', 'ordinal'), ('xgb', 'rf')]:
    for m in MET:
        for lab, BB in [('event', BE), ('firm', BC)]:
            d = BB[a_][m] - BB[b_][m]
            p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / Bn)
            tests.append(dict(comparison=f'{NAMES[a_]} minus {NAMES[b_]}', metric=m, bootstrap=lab,
                              diff=metrics(yte, P[a_])[m] - metrics(yte, P[b_])[m], lo=d.quantile(.025), hi=d.quantile(.975), p=p))
T = pd.DataFrame(tests)
for lab, g in T.groupby('bootstrap'):                       # Holm across the 9 comparisons of each bootstrap type
    order = g.p.sort_values().index; mtests = len(g); adj = []; run = 0
    for r_, i in enumerate(order):
        run = max(run, min(1, (mtests - r_) * g.at[i, 'p'])); adj.append((i, run))
    for i, v in adj: T.at[i, 'p_holm'] = v
T.to_csv(os.path.join(X_OUT, 'paired_tests_holm.csv'), index=False)
print('bootstrap/Holm done', flush=True)

# ---------------- Q37 proportional-odds likelihood-ratio test (reduced design, training period) ----------------
pre_r = make_pre(reason=False, product=False, scale=True)
Xr = pre_r.fit_transform(ev.iloc[tr_i]); Xr = Xr.toarray() if hasattr(Xr, 'toarray') else Xr
names = pre_r.get_feature_names_out()
# drop one level per categorical to avoid perfect collinearity with the thresholds / intercepts
dropcols = []
for c in CAT:
    cols = [i for i, n in enumerate(names) if n.startswith(f'cat__{c}_')]
    if cols: dropcols.append(cols[0])
keepc = [i for i in range(Xr.shape[1]) if i not in dropcols and Xr[:, i].std() > 0]
Xr = Xr[:, keepc]; yr = ev.y.iloc[tr_i].values
om = OrderedModel(yr, Xr, distr='logit').fit(method='bfgs', maxiter=5000, disp=False)
mn = sm.MNLogit(yr, sm.add_constant(Xr)).fit(method='bfgs', maxiter=5000, disp=False)
LR = 2 * (mn.llf - om.llf); dfree = (mn.params.size) - (om.params.size)
X['po_test'] = dict(n_train=len(yr), n_predictors=Xr.shape[1], llf_ordinal=float(om.llf), llf_multinomial=float(mn.llf),
                    LR=float(LR), df=int(dfree), p=float(chi2.sf(LR, dfree)))
print('PO test', X['po_test'], flush=True)

# ---------------- Q41/Q42 explanation stability: tokens vs grouped reason concepts ----------------
CONCEPTS = [(r'steril', 'sterility'), (r'specif', 'failed specifications'), (r'dissol', 'dissolution'), (r'impurit|degrad', 'impurities/degradation'),
            (r'particul|foreign|glass', 'particulate/foreign matter'), (r'contamin|microb|bacteri|fung|mold|yeast|endotox', 'microbial contamination'),
            (r'label|insert|carton', 'labelling'), (r'poten|assay|strength', 'potency'), (r'cgmp|gmp|manufactur|deviat', 'manufacturing practice'),
            (r'nda|anda|approv|marketed', 'unapproved product'), (r'tablet', 'tablets'), (r'capsul', 'capsules'),
            (r'inject|vial|intraven|syringe|ampul|infusion', 'injectables'), (r'ophthalm|eye', 'ophthalmic'), (r'cream|ointment|gel|topical|lotion', 'topical'),
            (r'oral|solution|suspension|syrup', 'oral liquids'), (r'complaint', 'complaints'), (r'stabil|expir', 'stability/expiry')]
def concept(fname):
    if fname.startswith('reason: ') or fname.startswith('product: '):
        pref, tok = fname.split(': ', 1)
        for rx, c in CONCEPTS:
            if re.search(rx, tok): return f'{pref}: {c}'
        t = re.sub(r'(ies)$', 'y', tok); t = re.sub(r'(es|s)$', '', t)
        return f'{pref}: {t}'
    return fname
def fnames(pre):
    return np.array([n.replace('cat__', '').replace('reason__', 'reason: ').replace('product__', 'product: ').replace('num__', '') for n in pre.get_feature_names_out()])
def shap_cls1(model, Xd):
    pre = model.named_steps['pre']; sv = np.asarray(shap.TreeExplainer(model.named_steps['clf']).shap_values(pre.transform(Xd)))
    sv1 = sv[:, :, 2] if (sv.ndim == 3 and sv.shape[0] == len(Xd)) else sv[2]
    return sv1, fnames(pre)
def grouped(sv1, fn):
    cmap = pd.Series([concept(f) for f in fn])
    G = pd.DataFrame(sv1, columns=range(len(fn))).T.groupby(cmap.values).sum().T     # additive grouping of SHAP values
    return G
sv_main, fn_main = shap_cls1(final['xgb'], Xte)
imp_tok = pd.Series(np.abs(sv_main).mean(0), index=fn_main).sort_values(ascending=False)
Gm = grouped(sv_main, fn_main); imp_con = Gm.abs().mean().sort_values(ascending=False)
X['n_tokens'] = int(len(fn_main)); X['n_concepts'] = int(Gm.shape[1]); X['top10_concepts'] = imp_con.head(10).round(4).to_dict()
half = len(yte) // 2
def halves(sv, cols_index, top):
    a = pd.Series(np.abs(sv[:half]).mean(0), index=cols_index); b = pd.Series(np.abs(sv[half:]).mean(0), index=cols_index)
    return spearmanr(a[top], b[top]).statistic, len(set(a.nlargest(10).index) & set(b.nlargest(10).index))
X['stab_halves'] = {'tokens': halves(sv_main, fn_main, imp_tok.head(30).index), 'concepts': halves(Gm.values, Gm.columns, imp_con.head(30).index)}
rt, ot, rc, oc = [], [], [], []
for s in range(20):
    bi = rng.integers(0, len(ytv), len(ytv)); mb = fit_model('xgb', best['xgb'], Xtv.iloc[bi], ytv[bi])
    svb, fnb = shap_cls1(mb, Xte)
    ib = pd.Series(np.abs(svb).mean(0), index=fnb); common = [f for f in imp_tok.head(30).index if f in ib.index]
    rt.append(spearmanr(imp_tok[common], ib[common]).statistic); ot.append(len(set(imp_tok.head(10).index) & set(ib.nlargest(10).index)))
    Gb = grouped(svb, fnb); icb = Gb.abs().mean(); cc = [f for f in imp_con.head(30).index if f in icb.index]
    rc.append(spearmanr(imp_con[cc], icb[cc]).statistic); oc.append(len(set(imp_con.head(10).index) & set(icb.nlargest(10).index)))
X['stab_bootstrap'] = {'tokens': dict(rho_median=float(np.median(rt)), rho_min=float(np.min(rt)), top10_median=float(np.median(ot)), top10_min=int(np.min(ot))),
                       'concepts': dict(rho_median=float(np.median(rc)), rho_min=float(np.min(rc)), top10_median=float(np.median(oc)), top10_min=int(np.min(oc)))}
print('concept stability', X['stab_halves'], X['stab_bootstrap'], flush=True)

# ---------------- Q43/Q44 representative local explanations ----------------
pred = P['xgb'].argmax(1); p1 = P['xgb'][:, 2]; r2 = np.random.default_rng(7)
cases = {'Class I, detected (random)': np.where((yte == 2) & (pred == 2))[0], 'Class I, missed (random)': np.where((yte == 2) & (pred != 2))[0],
         'False Class I alert (random)': np.where((yte != 2) & (pred == 2))[0], 'Class II, correct (random)': np.where((yte == 1) & (pred == 1))[0]}
loc = []
for lab, pool in cases.items():
    k = int(r2.choice(pool)); s_ = pd.Series(Gm.values[k], index=Gm.columns).sort_values(key=np.abs, ascending=False).head(4)
    loc.append(dict(case=lab, event_id=str(Xte.iloc[k].event_id), true=LABELS[yte[k]], predicted=LABELS[pred[k]], p_classI=round(float(p1[k]), 2),
                    reason=Xte.iloc[k].reason[:160], top_contributions='; '.join(f'{i} ({v:+.2f})' for i, v in s_.items())))
pd.DataFrame(loc).to_csv(os.path.join(X_OUT, 'local_cases.csv'), index=False)
X['case_counts'] = {k: int(len(v)) for k, v in cases.items()}
missed = Xte.iloc[np.where((yte == 2) & (pred != 2))[0]]
X['missed_reason_cats'] = missed.reason_cat.value_counts().head(6).to_dict()

json.dump(X, open(os.path.join(X_OUT, 'extra.json'), 'w'), indent=1, default=float)
print('ALL DONE')
