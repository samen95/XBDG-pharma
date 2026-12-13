#!/usr/bin/env bash
# Runs every analysis in the paper, in order. Data must be in data/raw (see data/README.md).
# Total time on 2 CPU cores: roughly 2-3 hours (E2 simulation is the longest step).
set -euo pipefail
RAW=data/raw
OUT=out

# ---------------- E1: recall-severity classification (Section 8.1-8.6)
python e1/e1_data.py  $RAW/drug-enforcement-0001-of-0001.json $OUT/e1   # events, cleaning log, data dictionary
python e1/e1_model.py $OUT/e1                                           # main models, Tables 9-10, SHAP (about 8 min)
python e1/e1_extra.py $OUT/e1                                           # rolling origin, Holm tests, weighting, ablation, stability
python e1/e1_fix.py   $OUT/e1                                           # rule/text baselines, lead time, unseen firms
python e1/e1_faith.py $OUT/e1 interventional                            # grouped SHAP, faithfulness (Table S6, Fig. 7)
python e1/e1_faith.py $OUT/e1 path                                      # same with path-dependent TreeSHAP
python e1/e1_table9.py $OUT/e1                                          # Table 9 rows for the text and keyword baselines

# ---------------- Section 8.7: disruption and price signals (Tables S9-S11)
python disruption/d1_recall_shortage.py $OUT/e1 $RAW $OUT/disruption/d1
python disruption/d2_usaid_delay.py $RAW/SCMS_Delivery_History_Dataset.csv $OUT/disruption/d2
python disruption/d3_nadac_price.py $RAW/nadac $OUT/disruption/d3

# ---------------- E2: simulation testbed (Section 9, Tables 11-13, Fig. 8)
python e2/e2_v3.py      $OUT/e2 main 30    # 30 seeds x 2 injection levels; also trains the learned detectors (models.pkl)
python e2/e2_v3_summ.py $OUT/e2 main
python e2/e2_v3.py      $OUT/e2 sens 5     # noise sensitivity (Table S14)
python e2/e2_v3_summ.py $OUT/e2 sens

# ---------------- E3: the three layers together (Section 10, Tables 14-15, Fig. 9)
python e1/e4_recall_queue.py $OUT/e1 $OUT/e3          # FDA recall replay through a review queue
python e2/e4_integration.py  $OUT/e3 20 $OUT/e2       # review-queue simulation (uses $OUT/e2/models.pkl)
python e2/e4_summ.py         $OUT/e3

# ---------------- Figures 6-9
python figures/make_figures.py $OUT figures/out
echo "All done. Results in $OUT/, figures in figures/out/."
