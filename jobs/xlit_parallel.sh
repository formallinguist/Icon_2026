#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=dc-hwai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

source ${CONDA_ROOT:-$HOME/miniforge3}/etc/profile.d/conda.sh
cd ${ICON_ROOT:-$PWD}
conda activate xlit
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3

rm -rf data/xlit_shards && mkdir -p data/xlit_shards/in data/xlit_shards/out
split -n l/16 -d -a 2 --additional-suffix=.jsonl data/jsonl/train.jsonl data/xlit_shards/in/train_

for f in data/xlit_shards/in/train_*.jsonl; do
  python common/romanize.py --engine xlit --input $f --out-dir data/xlit_shards/out &
done
python common/romanize.py --engine xlit --input data/jsonl/dev_official.jsonl --out-dir data/jsonl_rom_xlit &
python common/romanize.py --engine xlit --input data/test/test.jsonl --out-dir data/test_rom_xlit &
wait

cat data/xlit_shards/out/train_{00..15}.jsonl > data/jsonl_rom_xlit/train.jsonl
wc -l data/jsonl_rom_xlit/*.jsonl data/test_rom_xlit/*.jsonl
echo "XLIT DONE"
