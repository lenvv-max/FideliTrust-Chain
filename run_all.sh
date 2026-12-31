#!/usr/bin/env bash
# Reproduce every number and figure of the paper (CPU only, ~2 minutes) except the SLM rows of Table 5.
set -euo pipefail
cd "$(dirname "$0")"
[ -d data/skab ] || git clone --depth 1 https://github.com/waico/SKAB data/skab
[ -d data/tep ]  || git clone --depth 1 https://github.com/camaramm/tennessee-eastman-profBraatz data/tep
mkdir -p results figures
python3 experiments/e1_detection.py        # Table 1, calibration numbers
python3 experiments/e2_trust.py            # Tables 2-3, operating curves data
python3 experiments/export_records.py      # real evidence window for Merkle tests
(cd chain && npm install --silent && node gas.mjs ../contracts/FideliTrustChain.sol ../results/sample_records.json ../results/e3_gas.json)
python3 experiments/e3_cost.py             # Table 4
python3 slm/generate_reports.py            # report benchmark + rule-verifier row of Table 5
python3 experiments/make_figures.py        # Figures 2-3
echo "Done. SLM rows: python3 slm/verify_slm.py --model <hf-model-id> on a GPU."
