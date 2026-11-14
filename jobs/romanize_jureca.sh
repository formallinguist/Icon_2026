#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=dc-hwai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=100G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

source ${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh
cd ${ICON_ROOT:-$PWD}
conda activate xlit

echo "=== uroman (fast) ==="
python common/romanize.py --engine uroman --input data/jsonl/train.jsonl data/jsonl/dev_official.jsonl --out-dir data/jsonl_rom_uro
python common/romanize.py --engine uroman --input data/test/test.jsonl --out-dir data/test_rom_uro

echo "=== IndicXlit (slow, ~1-2 h) ==="
python common/romanize.py --engine xlit --input data/jsonl/train.jsonl data/jsonl/dev_official.jsonl --out-dir data/jsonl_rom_xlit
python common/romanize.py --engine xlit --input data/test/test.jsonl --out-dir data/test_rom_xlit

echo "ROMANIZE DONE"
