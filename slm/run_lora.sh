#!/usr/bin/env bash
# QLoRA fine-tuning of the SLM verifier and evaluation on the Table-5 test set (RTX 4060 8 GB).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
TAG="$(echo "$MODEL" | tr '/' '_')"
[ -f slm/data/train.jsonl ] || python3 slm/generate_reports.py
python3 slm/finetune_lora.py --model "$MODEL"
python3 slm/verify_slm.py --model "$MODEL" --adapter "slm/adapters/$TAG"
echo "Send me results/lora_${TAG}.json and results/slm_${TAG}+lora.json"
