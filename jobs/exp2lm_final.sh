#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=dc-hwai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
source jobs/env.sh
export PYTHONHASHSEED=0
python3 exp2_lmdecode.py --inputs oracle sarvam-30b gemma-3-12b-it Qwen3-14B Hunyuan-MT-7B Llama-3.1-8B-Instruct tiny-aya-fire \
  --configs lookup 0:0.0:1.0:0.2 1:0.5:1.0:0.05 3:0.5:1.0:0.2 --workers 60
echo "EXP2LM DONE"
