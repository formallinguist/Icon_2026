#!/bin/bash
#SBATCH --job-name=prompt_all
#SBATCH --partition=standard
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# zero/1/3-shot x native/romanized on the official dev set (500 sentences per direction).
source jobs/env.sh
SCRIPTS=${SCRIPTS:-"nat rom_xlit"}
SPLIT=${SPLIT:-dev_official}
for sc in $SCRIPTS; do
  for k in 0 1 3; do
    echo "=== k=$k script=$sc ==="
    python fewshot/run_prompt.py --model "$MODEL" --k $k --script $sc --tp 2 --split $SPLIT
  done
done
echo "PROMPT_ALL DONE"
