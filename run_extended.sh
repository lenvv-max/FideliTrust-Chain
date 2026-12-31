#!/usr/bin/env bash
# Journal-version experiments (CPU only, about 4 minutes). Run ./run_all.sh first (it downloads TEP/SKAB).
set -euo pipefail
cd "$(dirname "$0")"
python3 experiments/e4_adaptive.py      # adaptive white-box attacker: evasion budget + service impact
python3 experiments/e5_sensitivity.py   # one-factor-at-a-time sensitivity (lambda, w_S, alpha_g, collusion, insiders)
python3 experiments/e6_stats.py         # 10 seeds, 95% cluster-bootstrap CIs, Wilcoxon + Holm vs each baseline
python3 experiments/e7_scale.py         # scalability K = 12..480 services (CPU time, on-chain tx and gas, security metrics)
echo "Done: results/e4_adaptive.json, results/e5_sensitivity.json, results/e6_stats.json, results/e6_table.tex, results/e7_scale.json"
