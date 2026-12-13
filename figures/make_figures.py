"""Draws Figs 6-9 of the paper from the saved outputs of the E1, E2 and E3 scripts.

Usage: python figures/make_figures.py <out_root> <fig_dir>
  <out_root> is the folder that run_all.sh writes to (default: out), holding
    e1/fix/baselines_ci.csv, e1/faith_interventional/{grouped_shap_global,aopc_by_event}.csv,
    e2/sum_detect_main.csv, e3/e4_summary.csv and e3/e4_recall_queue.csv.
Writes PNG (400 dpi) and journal TIFF (600 dpi, LZW) files to <fig_dir>.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "out"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures/out"
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "xtick.direction": "out", "ytick.direction": "out",
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
FOCAL, GREY, ORANGE, META = "#1F4E9A", "#8C8C8C", "#C76B00", "#6B6B6B"


def letter(ax, s, dx, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def cue(ax, text, loc):
    arrow = {"higher": "→", "lower": "←"}[text.split()[0]]
    x, ha = (0.98, "right") if "right" in loc else (0.02, "left")
    y, va = (0.02, "bottom") if "lower" in loc else (0.98, "top")
    ax.text(x, y, f"{arrow} {text}", transform=ax.transAxes, ha=ha, va=va, fontsize=7, color=META)


def save(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=400)
    fig.savefig(os.path.join(FIG, f"{name}.tif"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", name)


# ---------------- Fig. 6: E1 classification performance
b = pd.read_csv(os.path.join(ROOT, "e1", "fix", "baselines_ci.csv"))
order = ["Three-class keyword rule", "Reason-category lookup", "Logistic regression on reason category",
         "TF-IDF logistic regression (recall text only)", "Ordinal logistic (main)", "Random forest (main)", "XGBoost (main)"]
names = ["Keyword rule (3 classes)", "Reason-category lookup", "Logistic reg., reason category",
         "TF-IDF logistic reg., recall text", "Ordinal logistic", "Random forest", "XGBoost"]
learned = [False] * 4 + [True] * 3
fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.7), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, met, xl, ttl in zip(axs, ["macro_f1", "classI_pr_auc"], ["Macro-F1", "Class I PR-AUC"],
                            ["Severity across three classes", "Ranking of Class I recalls"]):
    for i, (m, L) in enumerate(zip(order, learned)):
        r = b[(b.model == m) & (b.metric == met)].iloc[0]
        c = FOCAL if L else GREY
        ax.errorbar(r.estimate, i, xerr=[[r.estimate - r.lo], [r.hi - r.estimate]], fmt="o", color=c,
                    mfc=c if L else "white", ms=5, lw=1.2, capsize=0)
    ax.axhline(3.5, color="#BBBBBB", lw=0.6, ls=":")
    ax.set_xlabel(xl); ax.set_title(ttl, pad=8); ax.set_xlim(0, 1); ax.margins(y=0.06)
axs[1].axvline(68 / 711, color=META, lw=0.8, ls="--")   # Class I share of the 711 test events
axs[1].text(68 / 711 + 0.02, 5.0, "random\nranking", color=META, fontsize=7, va="center")
axs[0].set_yticks(range(7)); axs[0].set_yticklabels(names)
axs[0].plot([], [], "o", color=GREY, mfc="white", label="Baseline")
axs[0].plot([], [], "o", color=FOCAL, label="Learned model")
axs[0].legend(loc="upper left", handletextpad=0.2)
cue(axs[1], "higher = better", "lower right")
letter(axs[0], "a", -0.75); letter(axs[1], "b", -0.08)
save(fig, "fig6_e1_performance")

# ---------------- Fig. 7: E1 explanations and faithfulness
g = pd.read_csv(os.path.join(ROOT, "e1", "faith_interventional", "grouped_shap_global.csv")).sort_values("share_of_total")
a = pd.read_csv(os.path.join(ROOT, "e1", "faith_interventional", "aopc_by_event.csv"))
rng = np.random.default_rng(20261204)
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.6), gridspec_kw={"wspace": 0.45})
ax = axs[0]
ax.barh(range(len(g)), g.share_of_total * 100, color=FOCAL, height=0.6)
for i, v in enumerate(g.share_of_total * 100):
    ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=8)
ax.set_yticks(range(len(g))); ax.set_yticklabels(g.group); ax.set_xlim(0, 62)
ax.set_xlabel("Share of mean |SHAP| (%)"); ax.set_title("Recall reason carries half", pad=8)
ax = axs[1]; ks = np.arange(1, 6)
for pre, lab, c, mk in [("top_k", "Top SHAP\ninputs", FOCAL, "o"), ("rand_k", "Random\ninputs", GREY, "s")]:
    M = a[[f"{pre}{k}" for k in ks]].to_numpy(); mean = M.mean(0)
    boots = np.array([M[rng.integers(0, len(M), len(M))].mean(0) for _ in range(2000)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    ax.fill_between(ks, lo, hi, color=c, alpha=0.2, lw=0)
    ax.plot(ks, mean, marker=mk, color=c, ms=4, lw=1.3)
    ax.text(5.2, mean[-1], lab, color=c if c == FOCAL else META, va="center", fontsize=8)
ax.set_xticks(ks); ax.set_xlim(0.8, 5.2); ax.set_xlabel("Inputs removed"); ax.set_ylabel("Drop in Class I log-odds")
ax.set_title("Top-ranked inputs matter most", pad=8); ax.margins(y=0.06)
letter(axs[0], "a", -0.95); letter(axs[1], "b", -0.3)
save(fig, "fig7_e1_explanations")

# ---------------- Fig. 8: E2 detection by record design and scenario
d = pd.read_csv(os.path.join(ROOT, "e2", "sum_detect_main.csv")); d["det_n"] = d.detected * d.n
P = (d.groupby(["cond", "scen"]).det_n.sum() / d.groupby(["cond", "scen"]).n.sum()).unstack()
rows = ["C0 Siloed + L", "DSCSA-30 Bilateral, 30-day comparison + L", "DSCSA-1 Bilateral, daily hash comparison + L",
        "CDB Central signed database + L", "CDB-H Hardened central DB, anchor every 24 h + L",
        "CDB-H Hardened central DB, anchor every 6 h + L", "CDB-H Hardened central DB, anchor every 1 h + L",
        "LEDGER Permissioned ledger + L"]
rlab = ["Siloed records", "Bilateral, 30-day comparison", "Bilateral, daily hash comparison", "Central signed database",
        "Hardened central DB, 24 h anchor", "Hardened central DB, 6 h anchor", "Hardened central DB, 1 h anchor",
        "Permissioned ledger"]
cols = ["S1", "S1c", "S2", "S2b", "S2ba", "S3", "S7", "S7b", "S4", "S4b", "S5"]
M = P.loc[rows, cols].to_numpy() * 100
fig, ax = plt.subplots(figsize=(5.4, 3.1))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else "black")
r = rows.index("LEDGER Permissioned ledger + L")
ax.add_patch(plt.Rectangle((-0.5, r - 0.5), len(cols), 1, fill=False, ec="black", lw=1.2))
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7); ax.xaxis.tick_top()
ax.tick_params(axis="x", length=0, pad=2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels(rlab); ax.tick_params(axis="y", length=0)
for x in (1.5, 4.5, 7.5):
    ax.axvline(x, color="white", lw=2.5)
for s in ax.spines.values():
    s.set_visible(False)
for (x0, x1), lab in zip([(0, 1), (2, 4), (5, 7), (8, 10)], ["Counterfeit", "Diversion", "Record integrity", "Price, supply"]):
    ax.annotate(lab, xy=((x0 + x1) / 2, -0.95), xycoords="data", ha="center", va="bottom", fontsize=8, annotation_clip=False)
    ax.plot([x0 - 0.4, x1 + 0.4], [-0.92, -0.92], color=META, lw=0.8, clip_on=False)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Incidents detected (%)"); cb.outline.set_visible(False)
save(fig, "fig8_e2_detection")

# ---------------- Fig. 9: E3 integration test
s = pd.read_csv(os.path.join(ROOT, "e3", "e4_summary.csv")); s = s[s.sens == 0.9]
q = pd.read_csv(os.path.join(ROOT, "e3", "e4_recall_queue.csv"))
dorder = ["S+A+G", "P", "P+A", "P+A+G-", "P+A+G"]
dlab = ["Siloed + A + G", "P only", "P + A", "P + A + G, no feedback", "P + A + G (full)"]
pol = [("FIFO", "#8C8C8C", "s", "--"), ("Random", "#B0B0B0", "^", ":"),
       ("Ordinal priority", "#6FA8DC", "D", "-"), ("XGBoost priority", FOCAL, "o", "-")]
caps = [4, 6, 8]
fig, axs = plt.subplots(1, 2, figsize=(6.1, 2.8), gridspec_kw={"wspace": 0.6, "width_ratios": [1.1, 1]})
ax = axs[0]
for cap, c, mk, off in [(6, FOCAL, "o", -0.17), (3, ORANGE, "s", 0.17)]:
    for i, dsg in enumerate(dorder):
        r = s[(s.cap == cap) & (s.design == dsg)].iloc[0]
        ax.errorbar(r.units_dispensed_per_run, i + off,
                    xerr=[[r.units_dispensed_per_run - r.units_lo], [r.units_hi - r.units_dispensed_per_run]],
                    fmt=mk, color=c, ms=4.5, lw=1.1, capsize=0)
r6 = s[(s.cap == 6) & (s.design == "P+A+G")].iloc[0]; r3 = s[(s.cap == 3) & (s.design == "P+A+G")].iloc[0]
ax.text(r6.units_hi + 6, 4 - 0.22, "6 alerts a day", color=FOCAL, va="center", fontsize=8)
ax.text(r3.units_hi + 6, 4 + 0.22, "3 a day", color=ORANGE, va="center", fontsize=8)
ax.set_yticks(range(len(dorder))); ax.set_yticklabels(dlab); ax.set_ylim(4.7, -0.6); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Units dispensed before decision, per run"); ax.set_xlim(120, 400); ax.set_title("Harm before a decision", pad=8)
cue(ax, "lower = better", "upper left")
ax = axs[1]
for key, c, mk, ls in pol:
    y = [q[(q.policy == key) & (q.capacity_per_week == k)].classI_reviewed_before_fda.iloc[0] * 100 for k in caps]
    ax.plot(caps, y, marker=mk, color=c, ls=ls, ms=4.5, lw=1.3, label=key)
ax.set_xticks(caps); ax.set_xlim(3.7, 8.3); ax.set_ylim(0, 105)
ax.set_xlabel("Review slots per week"); ax.set_ylabel("Class I reviewed before\nFDA classification (%)")
ax.set_title("Real recalls, by review order", pad=8); ax.legend(loc="lower right", fontsize=7, handletextpad=0.3, handlelength=2.0)
letter(axs[0], "a", -0.72); letter(axs[1], "b", -0.42)
save(fig, "fig9_e3_integration")
