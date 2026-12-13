# XB-DG: explainable, blockchain-enabled data governance for pharmaceutical supply chains

Replication code for the paper *An explainable, blockchain-enabled data governance framework for pharmaceutical
supply chains: evaluation with FDA recall data and simulation* (submitted to Health Care Management Science).

The code reproduces the three evaluations:

- **E1** – recall-severity classification on openFDA Drug Enforcement Reports (4,738 recall events), with rule and
  text baselines, ordinal logistic regression, random forest and XGBoost, bootstrap intervals, SHAP explanations and a
  faithfulness test (Section 8, Tables 9–10, Fig. 6–7).
- **Section 8.7** – disruption and price signals: recalls and later shortages, late deliveries (USAID) and price
  anomalies (NADAC).
- **E2** – a simulated four-tier supply network with known ground truth, comparing a permissioned ledger with siloed
  records, bilateral DSCSA-style exchange and central databases (Section 9, Tables 11–13, Fig. 8).
- **E3** – all three layers together: alerts pass through a review queue, and real FDA recalls are replayed through a
  weekly review meeting (Section 10, Tables 14–15, Fig. 9).

## Repository layout

```
e1/            E1 scripts, and e4_recall_queue.py (E3 recall replay, which reuses the E1 models)
e2/            E2 simulation and detectors, and e4_integration.py / e4_summ.py (E3 review-queue simulation)
disruption/    Section 8.7: d1 recalls and shortages, d2 late deliveries, d3 price anomalies
figures/       make_figures.py draws Figs 6–9; diagrams/ holds the source of Figs 1–5
data/          README.md: where to download each public data file
run_all.sh     runs everything in order
```

The E3 scripts are named `e4_*` (the integration test's working name) and sit next to the code they reuse,
because they import or load it from their own folder.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the data files in data/raw/ as described in data/README.md
bash run_all.sh
```

Each script can also be run alone; the usage line is at the top of each file. Outputs go to `out/`, figures to
`figures/out/`. On 2 CPU cores, `e1_model.py` takes about 8 minutes and the E2 simulation is the longest step.

Figs 1–5 are conceptual diagrams: `cd figures/diagrams && node build.js` writes them as SVG (needs Node.js and esbuild).

## Reproducibility

- Python 3.13; package versions in `requirements.txt`.
- Seeds are fixed in the code (E1: 20261204; Section 8.7: 20261205; E2 and E3: seeds 1–30 per injection level,
  training runs 1001–1005).
- E1 uses a chronological 70/15/15 split by recall event; tuning uses only the validation period and the test period
  is scored once.
- The E2 network, timings and attack patterns are modelling assumptions; only notification times and exception types
  follow the FDA DSCSA pilot reports. The ledger is emulated (hash chains), not deployed.

## Licence

MIT (see `LICENSE`). The data belong to their providers (FDA, USAID, CMS) and are not redistributed here.
