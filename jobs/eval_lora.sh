#!/bin/bash
#SBATCH --job-name=eval_lora
#SBATCH --partition=standard
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
source jobs/env.sh
SPLIT=${SPLIT:-dev_official}
python lora/infer_llm.py --model "$MODEL" --adapter "$ADAPTER" --script "$SCRIPT" --split "$SPLIT" --no-4bit
echo "EVAL DONE (exit $?)"
