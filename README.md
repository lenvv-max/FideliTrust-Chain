# FideliTrust-Chain — code and experiments

Fidelity-gated, calibrated trust management for digital-twin services with selective blockchain anchoring
(paper submitted to SCI-2027, track *Blockchain: Digital Twins, Services & Trust Management*).

## Layout
| Path | Content |
|---|---|
| `fidelitrust/core.py` | data loaders (TEP, SKAB), ridge digital twin, cross-sensor model, conformal p-values, replay fingerprints, attack injection |
| `fidelitrust/services.py` | DT-service simulation, output verifier S, credibility-weighted ratings H, FideliTrust-Chain trust model, baselines B0–B3, metrics |
| `fidelitrust/world.py` | shared experimental world (runs, attacks, evidence, outputs, ratings) |
| `contracts/FideliTrustChain.sol` | registry, trust/gate transitions, Merkle anchoring + `verifyRecord`, `canExecute`; `FullEvidenceLog` baseline |
| `experiments/e1_detection.py` | E1: faults, data attacks, calibration (Table 1) |
| `experiments/e2_trust.py` | E2: scenarios S0–S5, baselines, ablations, operating curves (Tables 2–3, Fig. 2) |
| `chain/gas.mjs` | E3: compile with solc-js, deploy on in-process Ganache (Shanghai), measure gas, verify Merkle proofs |
| `experiments/e3_cost.py` | E3: full logging vs selective anchoring (Table 4) |
| `slm/generate_reports.py` | 2,000 free-text service reports + rule-verifier baseline |
| `slm/verify_slm.py` | **run on your GPU** to fill the SLM rows of Table 5 |
| `slm/finetune_lora.py`, `slm/run_lora.sh` | QLoRA fine-tuning of the SLM verifier (train/val: other seeds, templates 0–2, even TEP runs) |
| `fabric/` | Node.js chaincode equivalent of the Solidity contract, Fabric Gateway benchmark (`run_fabric.sh`), `summarize.py` |
| `results/`, `figures/` | outputs of the runs used in the paper |

## Reproduce (CPU)
```bash
pip install -r requirements.txt     # Node.js >= 18 also needed for chain/
./run_all.sh
```
Datasets are fetched from GitHub: SKAB (GPL-3.0, cite Katser & Kozitsin 2020) and the Braatz TEP data (Chiang, Russell & Braatz).

## SLM verifier (RTX 4060 8 GB, WSL2)
```bash
pip install "transformers>=4.45" accelerate bitsandbytes torch
python slm/generate_reports.py      # if slm/data/reports.jsonl is missing
python slm/verify_slm.py --model Qwen/Qwen2.5-1.5B-Instruct
python slm/verify_slm.py --model meta-llama/Llama-3.2-3B-Instruct   # gated on HuggingFace: accept the licence first
python slm/verify_slm.py --model google/gemma-2-2b-it               # gated as well
```
Each run writes `results/slm_<model>.json` (precision, recall, F1, recall per error kind, ms/report, peak VRAM);
the values reported in the paper are in `results/`.

## QLoRA verifier (RTX 4060 8 GB)
```bash
pip install -r requirements-gpu.txt
./slm/run_lora.sh Qwen/Qwen2.5-1.5B-Instruct     # out of memory? edit run_lora.sh: add --bs 4 --grad_accum 4
```
The test set keeps unseen report templates (3, 4) and unseen TEP runs (odd indices); `verify_slm.py` reports metrics on
these subsets separately.

## Hyperledger Fabric benchmark (Docker in WSL2)
```bash
./fabric/run_fabric.sh            # full run; ./fabric/run_fabric.sh --quick for a 1-minute smoke test
```
Installs fabric-samples (if missing), starts the 2-org test-network, deploys the `fidelitrust` chaincode and measures
latency, throughput and ledger growth per transaction type; writes `results/fabric_bench.json` and `results/fabric_summary.json`.

## Journal-version experiments (E4-E6)
```bash
./run_extended.sh                 # add --quick to any script for a fast smoke test
```
| Script | Content |
|---|---|
| `experiments/e4_adaptive.py` | white-box adaptive attacker: largest undetected deviation for single-sensor ramps and for a ramp along the direction that least perturbs both evidence models; impact on service outputs |
| `experiments/e5_sensitivity.py` | one-factor-at-a-time sensitivity: lambda_down, lambda_up, w_S, alpha_g, share of colluding raters, number of insiders (theta recalibrated each time) |
| `experiments/e6_stats.py` | Table 2 with 10 seeds: pooled rates with 95% cluster-bootstrap CIs, paired Wilcoxon signed-rank tests vs each baseline, Holm correction; writes `results/e6_table.tex` |
| `experiments/e7_scale.py` | scalability with K = 12 to 480 services (8:3:1 population): oracle CPU time, on-chain transactions and gas per 1,000 records, proof depth, ATK/UER/LHR |
| `experiments/e8_batadal.py` | second benchmark with real attacks: BATADAL (C-Town water network). Download the three CSV files from batadal.net into `data/batadal/`; attack windows from Taormina et al. (2018); reports TPR/FPR/F1, time to detection and the BATADAL score |
| `fidelitrust/baselines_ext.py` | B4: BC-Trust (Kouicem et al., IEEE TDSC 2022) re-implemented from the paper's Eqs. (1)-(5) and Alg. 3; evaluated in `e6_stats.py` (B2 admission-only corresponds to proof-of-authority trust as in Sasikumar et al., FGCS 2023) |
| `fidelitrust/extend.py` | shared helpers (cached worlds, per-run counts, bootstrap, stealth direction) |

## Licence
Code: MIT (see `LICENSE`). Datasets are not redistributed here: SKAB is GPL-3.0 (Katser & Kozitsin, 2020);
the Tennessee Eastman data are from Chiang, Russell & Braatz (2001).
