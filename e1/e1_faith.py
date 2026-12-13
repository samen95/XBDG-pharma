"""Explanation faithfulness, corrected test (round 2, step 1). Usage: python e1_faith.py <e1_out_dir>

Why a new test: the first audit 'deleted' features by setting them to 0. For counts and firm history that creates
records that never occur, and correlated text tokens stay behind, so the test was biased against any explanation.
Here a removed feature takes values from real training records (background replacement, the same reference SHAP
uses), and features are also removed in meaningful groups.

 A  grouped SHAP (Class I output of the main XGBoost model) for five groups: recall reason, product and route,
    distribution, firm history, notification and process; global importance and stability over the test period
 B  group removal on all 711 test events: each group replaced by 100 training records; agreement between the size of
    a group's SHAP value and the change in P(Class I) when it is removed (rank correlation, top-group agreement,
    direction agreement); top SHAP group vs the other groups (Wilcoxon)
 C  feature-level deletion curve (AOPC) on the 50 audit events: top-k SHAP features vs random k features, k = 1..5,
    replaced by 50 training records, 20 random orders per event
"""
import sys, os, json
import numpy as np
OUTDIR = sys.argv[1]
MODE0 = sys.argv[2] if len(sys.argv) > 2 else 'interventional'
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e1_fix.py')).read()
head = s.split('# ---------------- 1 baselines with intervals')[0]
head = head.replace("final = {k: fit_model(k, best[k], Xtv, ytv) for k in ['ordinal', 'rf', 'xgb']}",
                    "final = {k: fit_model(k, best[k], Xtv, ytv) for k in ['xgb']}")
exec(head, globals())
import xgboost as xgbm
from scipy.stats import spearmanr, wilcoxon
pre = final['xgb'].named_steps['pre']; clf = final['xgb'].named_steps['clf']
fn = np.array(pre.get_feature_names_out())
Xte_t = pre.transform(Xte).toarray().astype(np.float32); Xtr_t = pre.transform(Xtv).toarray().astype(np.float32)
# the model was trained on a sparse matrix, where absent entries are 'missing'; mark them so in the dense copies
Xte_t[Xte_t == 0] = np.nan; Xtr_t[Xtr_t == 0] = np.nan
_ref = final['xgb'].predict_proba(Xte)[:, 2]; _chk = clf.predict_proba(Xte_t)[:, 2]
assert np.allclose(_ref, _chk, atol=1e-5), float(np.abs(_ref - _chk).max())
pred = clf.predict(Xte_t)
def grp(f):
    if f.startswith(('reason__', 'cat__reason_cat')): return 'Recall reason'
    if f.startswith(('product__', 'cat__route_grp', 'cat__rx_otc')): return 'Product and route'
    if f.startswith(('num__dist_', 'cat__country_grp')): return 'Distribution'
    if f.startswith('num__firm_'): return 'Firm history'
    if f.startswith(('cat__notification', 'cat__voluntary_mandated')): return 'Notification and process'
    return 'Other'
G_of = np.array([grp(f) for f in fn]); GROUPS = ['Recall reason', 'Product and route', 'Distribution', 'Firm history', 'Notification and process']
Z = {'mode': MODE0, 'scale': 'Class I log-odds (margin)', 'n_features': int(len(fn)), 'features_per_group': {g: int((G_of == g).sum()) for g in GROUPS + ['Other']}}
rng = np.random.default_rng(SEED)
import shap
MODE = MODE0
K = 100; bg = Xtr_t[rng.choice(len(Xtr_t), K, replace=False)]
if MODE == 'path':
    contrib = clf.get_booster().predict(xgbm.DMatrix(Xte_t, feature_names=list(fn)), pred_contribs=True)[:, 2, :-1]
else:
    ex = shap.TreeExplainer(clf, data=bg, feature_perturbation='interventional', model_output='raw')
    sv = ex.shap_values(Xte_t, check_additivity=False)
    contrib = np.asarray(sv[2] if isinstance(sv, list) else sv[:, :, 2])
F_OUT = os.path.join(OUTDIR, 'faith_' + MODE); os.makedirs(F_OUT, exist_ok=True)
booster = clf.get_booster()
def margin(X): return booster.predict(xgbm.DMatrix(X, feature_names=list(fn)), output_margin=True)[:, 2]
Gs = np.column_stack([contrib[:, G_of == g].sum(1) for g in GROUPS])

# ---------------- A grouped SHAP: global importance and stability
imp = np.abs(Gs).mean(0); imp_I = np.abs(Gs[yte == 2]).mean(0)
half = np.arange(len(yte)) < len(yte) // 2
rho_half = spearmanr(np.abs(Gs[half]).mean(0), np.abs(Gs[~half]).mean(0))[0]
tab = pd.DataFrame({'group': GROUPS, 'mean_abs_shap_all': imp, 'mean_abs_shap_true_classI': imp_I,
                    'share_of_total': imp / imp.sum(), 'first_half': np.abs(Gs[half]).mean(0), 'second_half': np.abs(Gs[~half]).mean(0)})
tab.to_csv(os.path.join(F_OUT, 'grouped_shap_global.csv'), index=False)
top_grp = np.array(GROUPS)[np.abs(Gs).argmax(1)]
Z['grouped_global'] = tab.round(4).to_dict('records'); Z['grouped_rank_stability_halves_spearman'] = float(rho_half)
Z['top_group_share'] = pd.Series(top_grp).value_counts(normalize=True).round(3).to_dict()
print('A done', flush=True)

# ---------------- B group removal with background replacement (all test events)
p_full = margin(Xte_t)
D = np.zeros((len(yte), len(GROUPS)))
for gi, g in enumerate(GROUPS):
    cols = np.flatnonzero(G_of == g)
    for a in range(0, len(yte), 50):
        blk = Xte_t[a:a + 50]; n = len(blk)
        rep = np.repeat(blk, K, axis=0); rep[:, cols] = np.tile(bg[:, cols], (n, 1))
        D[a:a + n, gi] = p_full[a:a + n] - margin(rep).reshape(n, K).mean(1)
rho = np.array([spearmanr(np.abs(Gs[i]), np.abs(D[i]))[0] for i in range(len(yte))])
top_s, top_d = np.abs(Gs).argmax(1), np.abs(D).argmax(1)
d_top = np.abs(D[np.arange(len(yte)), top_s]); d_other = (np.abs(D).sum(1) - d_top) / (len(GROUPS) - 1)
big = np.abs(D) > 0.01
Z['group_removal'] = dict(n_events=int(len(yte)), background_rows=K,
    spearman_mean=float(np.nanmean(rho)), spearman_median=float(np.nanmedian(rho)), share_spearman_positive=float(np.nanmean(rho > 0)),
    top_group_agreement=float((top_s == top_d).mean()), chance_top_agreement=0.2,
    direction_agreement_when_change_gt_0_01=float((np.sign(Gs[big]) == np.sign(D[big])).mean()),
    delta_top_group_median=float(np.median(d_top)), delta_other_groups_median=float(np.median(d_other)),
    share_top_gt_other=float((d_top > d_other).mean()), wilcoxon_p=float(wilcoxon(d_top, d_other, alternative='greater').pvalue))
for c, lab in ((2, 'true_classI'),):
    m = yte == c
    Z['group_removal'][f'top_group_agreement_{lab}'] = float((top_s[m] == top_d[m]).mean())
    Z['group_removal'][f'spearman_mean_{lab}'] = float(np.nanmean(rho[m]))
pd.DataFrame(np.column_stack([Gs, D]), columns=[f'shap_{g}' for g in GROUPS] + [f'delta_{g}' for g in GROUPS]).assign(
    event_id=Xte.event_id.astype(str).values, true=np.array(LABELS)[yte], pred=np.array(LABELS)[pred], margin_classI=p_full,
    spearman=rho).to_csv(os.path.join(F_OUT, 'group_removal_by_event.csv'), index=False)
print('B done', flush=True)

# ---------------- C feature-level AOPC with background replacement (50 audit events, same draw as before)
r5 = np.random.default_rng(5)
pick = np.concatenate([r5.choice(np.where(yte == c)[0], n, replace=False) for c, n in ((2, 17), (1, 17), (0, 16))])
KB = K; bgc = bg; KMAX = 5; NR = 20
def removed_p(x, cols):
    rep = np.repeat(x[None, :], KB, axis=0); rep[:, cols] = bgc[:, cols]; return margin(rep).mean()
rows = []
for i in pick:
    c = contrib[i]; cand = np.flatnonzero(np.abs(c) > 0); order = cand[np.argsort(-np.abs(c[cand]))]
    top = [abs(p_full[i] - removed_p(Xte_t[i], order[:k])) for k in range(1, KMAX + 1)]
    rnd = np.mean([[abs(p_full[i] - removed_p(Xte_t[i], perm[:k])) for k in range(1, KMAX + 1)]
                   for perm in (rng.permutation(cand) for _ in range(NR))], axis=0)
    rows.append(dict(event_id=str(Xte.iloc[i].event_id), true=LABELS[yte[i]], aopc_top=float(np.mean(top)), aopc_random=float(np.mean(rnd)),
                     **{f'top_k{k+1}': top[k] for k in range(KMAX)}, **{f'rand_k{k+1}': rnd[k] for k in range(KMAX)}))
A = pd.DataFrame(rows); A.to_csv(os.path.join(F_OUT, 'aopc_by_event.csv'), index=False)
Z['aopc'] = dict(n_events=len(A), background_rows=KB, random_orders=NR, aopc_top_mean=float(A.aopc_top.mean()), aopc_random_mean=float(A.aopc_random.mean()),
                 aopc_top_median=float(A.aopc_top.median()), aopc_random_median=float(A.aopc_random.median()),
                 share_top_gt_random=float((A.aopc_top > A.aopc_random).mean()),
                 wilcoxon_p=float(wilcoxon(A.aopc_top, A.aopc_random, alternative='greater').pvalue),
                 curve_top=[float(A[f'top_k{k}'].mean()) for k in range(1, KMAX + 1)], curve_random=[float(A[f'rand_k{k}'].mean()) for k in range(1, KMAX + 1)])
json.dump(Z, open(os.path.join(F_OUT, 'faith.json'), 'w'), indent=1, default=float)
print(json.dumps(Z, indent=1, default=float)); print('ALL DONE')
