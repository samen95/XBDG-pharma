"""E1 step 2: models, time-ordered tuning, single test evaluation, bootstrap CIs, SHAP, robustness.

Usage: python e1_model.py <out_dir>
Reads <out_dir>/events.pkl written by e1_data.py. Writes results JSON/CSVs to <out_dir>.
"""
import json, os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, balanced_accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, average_precision_score, roc_auc_score)
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import mord
import shap
import statsmodels, sklearn

warnings.filterwarnings('ignore')
SEED = 20261204
rng = np.random.default_rng(SEED)
OUT = sys.argv[1]
ev = pd.read_pickle(os.path.join(OUT, 'events.pkl')).sort_values(['init', 'event_id']).reset_index(drop=True)
ev['y'] = ev['sev'].astype(int) - 1          # 0=Class III, 1=Class II, 2=Class I
ev['text_reason'] = ev['reason'].fillna('')
ev['text_product'] = ev['product'].fillna('')
LABELS = ['Class III', 'Class II', 'Class I']
R = {'meta': {'seed': SEED, 'packages': {'pandas': pd.__version__, 'numpy': np.__version__, 'sklearn': sklearn.__version__,
              'xgboost': xgb.__version__, 'shap': shap.__version__, 'statsmodels': statsmodels.__version__, 'mord': '0.7'}}}

CAT = ['reason_cat', 'voluntary_mandated', 'notification', 'country_grp', 'route_grp', 'rx_otc']
NUM = ['dist_nationwide', 'dist_international', 'dist_n_states', 'dist_patients', 'dist_hospital', 'dist_wholesale',
       'dist_govt', 'firm_prior_events', 'firm_prior_classI_known', 'firm_first_recall', 'firm_days_since_last']
FIRM_HIST = ['firm_prior_events', 'firm_prior_classI_known', 'firm_first_recall', 'firm_days_since_last']

def make_pre(num=NUM, cat=CAT, firm_id=False, scale=False):
    tr = [('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=15, sparse_output=True), cat),
          ('reason', TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=300, sublinear_tf=True,
                                     stop_words='english'), 'text_reason'),
          ('product', TfidfVectorizer(ngram_range=(1, 1), min_df=10, max_features=200, sublinear_tf=True,
                                      stop_words='english', token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b'), 'text_product'),
          ('num', Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one'))] +
                           ([('sc', StandardScaler())] if scale else [])), num)]
    if firm_id:
        tr.append(('firm', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=3), ['firm_key']))
    return ColumnTransformer(tr, sparse_threshold=1.0)

def split_idx(frame, p_train=0.70, p_val=0.15):
    n = len(frame); a = int(round(n * p_train)); b = int(round(n * (p_train + p_val)))
    # move cut-points so that no initiation date straddles two partitions
    d = frame['init'].values
    while a < n and d[a] == d[a - 1]: a += 1
    while b < n and d[b] == d[b - 1]: b += 1
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)

tr_i, va_i, te_i = split_idx(ev)
R['split'] = {k: {'n': int(len(i)), 'from': str(ev.init.iloc[i[0]].date()), 'to': str(ev.init.iloc[i[-1]].date()),
                  'class_counts': {LABELS[c]: int(v) for c, v in ev.y.iloc[i].value_counts().sort_index().items()}}
              for k, i in [('train', tr_i), ('validation', va_i), ('test', te_i)]}
print(json.dumps(R['split'], indent=1))

# ---------------- model factories ----------------
def fit_model(kind, params, Xdf, y, pre_kw=None):
    pre_kw = pre_kw or {}
    if kind == 'majority':
        m = Pipeline([('pre', make_pre(**pre_kw)), ('clf', DummyClassifier(strategy='most_frequent'))])
        return m.fit(Xdf, y)
    if kind == 'stratified':
        m = Pipeline([('pre', make_pre(**pre_kw)), ('clf', DummyClassifier(strategy='stratified', random_state=SEED))])
        return m.fit(Xdf, y)
    if kind == 'ordinal':
        m = Pipeline([('pre', make_pre(scale=True, **pre_kw)), ('dense', FunctionTransformer(lambda X: X.toarray() if hasattr(X, 'toarray') else X, accept_sparse=True)),
                      ('clf', mord.LogisticAT(alpha=params['alpha'], max_iter=2000))])
        return m.fit(Xdf, y)
    if kind == 'logit':   # binary / multinomial helper for robustness
        m = Pipeline([('pre', make_pre(scale=True, **pre_kw)), ('clf', LogisticRegression(C=params.get('C', 1.0), max_iter=4000, class_weight='balanced'))])
        return m.fit(Xdf, y)
    if kind == 'rf':
        m = Pipeline([('pre', make_pre(**pre_kw)), ('clf', RandomForestClassifier(n_estimators=500, class_weight='balanced_subsample',
                       random_state=SEED, n_jobs=-1, **params))])
        return m.fit(Xdf, y)
    if kind == 'xgb':
        nclass = len(np.unique(y))
        obj = dict(objective='multi:softprob', num_class=nclass) if nclass > 2 else dict(objective='binary:logistic')
        m = Pipeline([('pre', make_pre(**pre_kw)), ('clf', xgb.XGBClassifier(tree_method='hist', subsample=0.8, colsample_bytree=0.8,
                       random_state=SEED, n_jobs=8, eval_metric='mlogloss' if nclass > 2 else 'logloss', **obj, **params))])
        return m.fit(Xdf, y, clf__sample_weight=compute_sample_weight('balanced', y))
    raise ValueError(kind)

def proba(m, Xdf):
    p = m.predict_proba(Xdf)
    return np.asarray(p)

GRIDS = {
    'majority': [{}], 'stratified': [{}],
    'ordinal': [{'alpha': a} for a in [0.1, 1.0, 10.0, 100.0]],
    'rf': [{'max_depth': d, 'min_samples_leaf': l, 'max_features': f} for d in [None, 20] for l in [1, 5] for f in ['sqrt', 0.2]],
    'xgb': [{'max_depth': d, 'learning_rate': lr, 'n_estimators': n} for d in [3, 6] for lr in [0.05, 0.1] for n in [200, 500]],
}
NAMES = {'majority': 'Majority class', 'stratified': 'Stratified random', 'ordinal': 'Ordinal logistic (L2)',
         'rf': 'Random forest', 'xgb': 'XGBoost'}

# ---------------- tuning on the validation period ----------------
Xtr, ytr = ev.iloc[tr_i], ev.y.iloc[tr_i].values
Xva, yva = ev.iloc[va_i], ev.y.iloc[va_i].values
tuning, best = [], {}
for kind, grid in GRIDS.items():
    scores = []
    for p in grid:
        t0 = time.time(); m = fit_model(kind, p, Xtr, ytr)
        pred = proba(m, Xva).argmax(1)
        s = f1_score(yva, pred, average='macro')
        scores.append(s); tuning.append({'model': kind, 'params': json.dumps(p), 'val_macro_f1': s, 'sec': round(time.time() - t0, 1)})
    best[kind] = grid[int(np.argmax(scores))]
    print(kind, 'best', best[kind], round(max(scores), 3))
pd.DataFrame(tuning).to_csv(os.path.join(OUT, 'tuning_validation.csv'), index=False)
R['best_params'] = best

# ---------------- refit on train+validation, test once ----------------
trva_i = np.concatenate([tr_i, va_i])
Xtv, ytv = ev.iloc[trva_i], ev.y.iloc[trva_i].values
Xte, yte = ev.iloc[te_i], ev.y.iloc[te_i].values
final, P = {}, {}
for kind in GRIDS:
    final[kind] = fit_model(kind, best[kind], Xtv, ytv)
    P[kind] = proba(final[kind], Xte)
    if P[kind].shape[1] < 3:                     # guard for dummy models that saw all classes anyway
        raise RuntimeError('missing class columns')

def metrics(y, p):
    pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    yb = (y == 2).astype(int)
    out = {'macro_f1': f1_score(y, pred, average='macro'), 'balanced_acc': balanced_accuracy_score(y, pred),
           'classI_recall': rc[2], 'classI_precision': pr[2],
           'classI_pr_auc': average_precision_score(yb, p[:, 2]) if yb.sum() else np.nan,
           'classI_roc_auc': roc_auc_score(yb, p[:, 2]) if 0 < yb.sum() < len(yb) else np.nan,
           'brier': float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1)))}
    for k, lab in enumerate(LABELS):
        out[f'precision_{lab}'] = pr[k]; out[f'recall_{lab}'] = rc[k]; out[f'f1_{lab}'] = f1[k]
    return out

B = 2000
boot_idx = [rng.integers(0, len(yte), len(yte)) for _ in range(B)]
rows, boots = [], {}
for kind in GRIDS:
    pt = metrics(yte, P[kind])
    bs = pd.DataFrame([metrics(yte[b], P[kind][b]) for b in boot_idx])
    boots[kind] = bs
    for k, v in pt.items():
        rows.append({'model': NAMES[kind], 'metric': k, 'estimate': v,
                     'ci_low': bs[k].quantile(0.025), 'ci_high': bs[k].quantile(0.975)})
test_tab = pd.DataFrame(rows)
test_tab.to_csv(os.path.join(OUT, 'test_metrics.csv'), index=False)

# paired bootstrap differences in macro-F1 and Class I recall
diffs = []
for a, bname in [('xgb', 'majority'), ('rf', 'majority'), ('ordinal', 'majority'), ('xgb', 'ordinal'), ('rf', 'ordinal'), ('xgb', 'rf')]:
    for k in ['macro_f1', 'classI_recall', 'classI_pr_auc']:
        d = boots[a][k] - boots[bname][k]
        diffs.append({'comparison': f'{NAMES[a]} minus {NAMES[bname]}', 'metric': k,
                      'diff': metrics(yte, P[a])[k] - metrics(yte, P[bname])[k],
                      'ci_low': d.quantile(0.025), 'ci_high': d.quantile(0.975)})
pd.DataFrame(diffs).to_csv(os.path.join(OUT, 'test_paired_differences.csv'), index=False)
R['confusion'] = {NAMES[k]: confusion_matrix(yte, P[k].argmax(1), labels=[0, 1, 2]).tolist() for k in GRIDS}

# calibration (Class I one-vs-rest) for the tree models
cal = []
for kind in ['ordinal', 'rf', 'xgb']:
    p1 = P[kind][:, 2]; bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p1, bins) - 1, 0, 9)
    ece = 0
    for b_ in range(10):
        m_ = idx == b_
        if m_.sum():
            cal.append({'model': NAMES[kind], 'bin': b_, 'mean_pred': p1[m_].mean(), 'obs_rate': (yte[m_] == 2).mean(), 'n': int(m_.sum())})
            ece += m_.mean() * abs(p1[m_].mean() - (yte[m_] == 2).mean())
    R.setdefault('classI_ece', {})[NAMES[kind]] = ece
pd.DataFrame(cal).to_csv(os.path.join(OUT, 'calibration_classI.csv'), index=False)

# proportional-odds check: ordinal (all-threshold) vs multinomial logistic on validation log-loss
from sklearn.metrics import log_loss
mn = fit_model('logit', {'C': 1.0}, Xtr, ytr)
R['po_check_val_logloss'] = {'ordinal': log_loss(yva, np.clip(proba(fit_model('ordinal', best['ordinal'], Xtr, ytr), Xva), 1e-9, 1)),
                             'multinomial': log_loss(yva, proba(mn, Xva))}

# ---------------- SHAP (XGBoost, Class I) ----------------
pre = final['xgb'].named_steps['pre']; booster = final['xgb'].named_steps['clf']
fn = np.array([n.replace('cat__', '').replace('reason__', 'reason: ').replace('product__', 'product: ').replace('num__', '') for n in pre.get_feature_names_out()])
Xte_m = pre.transform(Xte)
expl = shap.TreeExplainer(booster)
sv = expl.shap_values(Xte_m)
sv = np.asarray(sv)
if sv.ndim == 3 and sv.shape[0] == len(yte):  # (n, features, classes)
    sv1 = sv[:, :, 2]
else:                                          # list per class
    sv1 = sv[2]
imp = pd.Series(np.abs(sv1).mean(0), index=fn).sort_values(ascending=False)
imp.to_csv(os.path.join(OUT, 'shap_classI_global.csv'), header=['mean_abs_shap'])
R['shap_top15'] = imp.head(15).round(4).to_dict()
# direction: mean SHAP when feature present (binary/one-hot) vs absent
dense = Xte_m.toarray() if hasattr(Xte_m, 'toarray') else Xte_m
dirs = {}
for f in imp.head(15).index:
    j = int(np.where(fn == f)[0][0]); x = dense[:, j]
    hi = x > np.median(x) if len(np.unique(x)) > 2 else x > 0
    dirs[f] = float(sv1[hi, j].mean()) if hi.any() else 0.0
R['shap_top15_direction_when_high'] = dirs

# stability (a): across test sub-periods (two halves of the test period)
half = len(yte) // 2
imp_a = pd.Series(np.abs(sv1[:half]).mean(0), index=fn); imp_b = pd.Series(np.abs(sv1[half:]).mean(0), index=fn)
top = imp.head(30).index
R['shap_stability_test_halves'] = {'spearman_top30': spearmanr(imp_a[top], imp_b[top]).statistic,
                                   'top10_overlap': len(set(imp_a.nlargest(10).index) & set(imp_b.nlargest(10).index))}
# stability (b): refit on bootstrap resamples of train+validation, SHAP on the test set
rhos, overlaps = [], []
for s in range(20):
    bi = rng.integers(0, len(ytv), len(ytv))
    mb = fit_model('xgb', best['xgb'], Xtv.iloc[bi], ytv[bi])
    preb = mb.named_steps['pre']; fnb = np.array([n.replace('cat__', '').replace('reason__', 'reason: ').replace('product__', 'product: ').replace('num__', '') for n in preb.get_feature_names_out()])
    svb = np.asarray(shap.TreeExplainer(mb.named_steps['clf']).shap_values(preb.transform(Xte)))
    svb1 = svb[:, :, 2] if (svb.ndim == 3 and svb.shape[0] == len(yte)) else svb[2]
    ib = pd.Series(np.abs(svb1).mean(0), index=fnb)
    common = [f for f in top if f in ib.index]
    rhos.append(spearmanr(imp[common], ib[common]).statistic)
    overlaps.append(len(set(imp.head(10).index) & set(ib.nlargest(10).index)))
R['shap_stability_bootstrap'] = {'n_refits': 20, 'spearman_top30_median': float(np.median(rhos)),
                                 'spearman_top30_min': float(np.min(rhos)), 'top10_overlap_median': float(np.median(overlaps)),
                                 'top10_overlap_min': int(np.min(overlaps))}
# one local explanation example: highest-probability true Class I test event
k = int(np.argmax(np.where(yte == 2, P['xgb'][:, 2], -1)))
loc = pd.Series(sv1[k], index=fn).sort_values(key=np.abs, ascending=False).head(6)
R['local_example'] = {'event_id': str(Xte.iloc[k].event_id), 'p_classI': float(P['xgb'][k, 2]),
                      'reason': Xte.iloc[k].reason[:200], 'top_contributions': loc.round(3).to_dict()}

# ---------------- robustness ----------------
rob = []
def eval_cfg(label, frame, tr, va, te, kinds=('ordinal', 'rf', 'xgb'), pre_kw=None, binary=False):
    tv = np.concatenate([tr, va]); X1, y1 = frame.iloc[tv], frame.y.iloc[tv].values; X2, y2 = frame.iloc[te], frame.y.iloc[te].values
    for kind in kinds:
        if binary:
            yb1, yb2 = (y1 == 2).astype(int), (y2 == 2).astype(int)
            m = fit_model('logit' if kind == 'ordinal' else kind, {} if kind == 'ordinal' else best[kind], X1, yb1, pre_kw)
            p = proba(m, X2)[:, 1]
            rob.append({'check': label, 'model': 'Logistic (binary)' if kind == 'ordinal' else NAMES[kind],
                        'macro_f1': f1_score(yb2, (p > 0.5).astype(int), average='macro'),
                        'classI_recall': ((p > 0.5) & (yb2 == 1)).sum() / max(yb2.sum(), 1),
                        'classI_pr_auc': average_precision_score(yb2, p), 'n_test': len(y2)})
        else:
            m = fit_model(kind, best[kind], X1, y1, pre_kw); p = proba(m, X2); mt = metrics(y2, p)
            rob.append({'check': label, 'model': NAMES[kind], 'macro_f1': mt['macro_f1'], 'classI_recall': mt['classI_recall'],
                        'classI_pr_auc': mt['classI_pr_auc'], 'n_test': len(y2)})
for (a, b) in [(0.60, 0.20), (0.80, 0.10)]:
    t1, t2, t3 = split_idx(ev, a, b); eval_cfg(f'Cut-off {int(a*100)}/{int(b*100)}/{int(round((1-a-b)*100))} (test from {ev.init.iloc[t3[0]].date()})', ev, t1, t2, t3)
eval_cfg('Binary: Class I vs other', ev, tr_i, va_i, te_i, binary=True)
eval_cfg('Plus firm identity (one-hot)', ev, tr_i, va_i, te_i, pre_kw={'firm_id': True})
eval_cfg('Without firm-history features', ev, tr_i, va_i, te_i, pre_kw={'num': [c for c in NUM if c not in FIRM_HIST]})
eval_cfg('Without notification method', ev, tr_i, va_i, te_i, pre_kw={'cat': [c for c in CAT if c != 'notification']})
keep = ev.n_classes == 1
ev2 = ev[keep].reset_index(drop=True); t1, t2, t3 = split_idx(ev2); eval_cfg('Excluding mixed-class events', ev2, t1, t2, t3)
pd.DataFrame(rob).to_csv(os.path.join(OUT, 'robustness.csv'), index=False)

# subgroup performance of XGBoost on the test period
sub = []
te_df = Xte.assign(y=yte, pred=P['xgb'].argmax(1), p1=P['xgb'][:, 2])
te_df['year'] = te_df.init.dt.year
for col in ['year', 'route_grp']:
    for g, gg in te_df.groupby(col):
        if len(gg) >= 40:
            sub.append({'group': f'{col}={g}', 'n': len(gg), 'n_classI': int((gg.y == 2).sum()),
                        'macro_f1': f1_score(gg.y, gg.pred, average='macro', labels=[0, 1, 2]),
                        'classI_recall': ((gg.pred == 2) & (gg.y == 2)).sum() / max((gg.y == 2).sum(), 1)})
pd.DataFrame(sub).to_csv(os.path.join(OUT, 'subgroups_xgb.csv'), index=False)

json.dump(R, open(os.path.join(OUT, 'results.json'), 'w'), indent=1, default=float)
print('done')
