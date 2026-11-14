#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=dc-hwai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
source ${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh
cd ${ICON_ROOT:-$PWD}
conda activate xlit
python common/romanize.py --engine uroman --input data/jsonl_flip/dev_official.jsonl --out-dir data/jsonl_flip_uro
python common/romanize.py --engine xlit   --input data/jsonl_flip/dev_official.jsonl --out-dir data/jsonl_flip_xlit
echo "ROMANIZE DONE"
