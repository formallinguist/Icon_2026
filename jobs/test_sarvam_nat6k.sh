#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=dc-hwai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source jobs/env.sh
python lora/infer_llm.py --model sarvamai/sarvam-30b \
  --adapter out/llm_lora_nat_6000/final --script nat --no-4bit \
  --input data/test/test.jsonl --no-score \
  --out-dir submission/run1_lora_nat_6k --tag run1_lora_nat_6k
echo "TEST DONE"
