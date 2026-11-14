#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=dc-hwai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source jobs/env.sh
python lora/infer_llm.py --model google/gemma-3-12b-it \
  --adapter out/gemma-3-12b-it_lora_nat/final --script nat --no-4bit \
  --input data/test/test.jsonl --no-score \
  --out-dir submission/run2_gemma_lora_nat_28k --tag run2_gemma_lora_nat_28k
echo "TEST DONE"
