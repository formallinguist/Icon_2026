#!/bin/bash
#SBATCH --job-name=lora_nat_eval
#SBATCH --partition=standard
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
source jobs/env.sh
python lora/infer_llm.py --model "$MODEL" --adapter out/llm_lora_nat/final --script nat --no-4bit
echo "SMOKE INFER DONE"
