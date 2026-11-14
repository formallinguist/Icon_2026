#!/bin/bash
#SBATCH --job-name=llm_lora
#SBATCH --partition=standard
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=23:50:00
#SBATCH --output=logs/%x_%j.out
# usage:  SCRIPT=nat sbatch jobs/train_llm.sh      or      SCRIPT=rom_xlit sbatch jobs/train_llm.sh
source jobs/env.sh
SCRIPT=${SCRIPT:-nat}
TAG=$(basename "$MODEL"); [ "$TAG" = "sarvam-30b" ] && OUT=out/llm_lora_$SCRIPT || OUT=out/${TAG}_lora_$SCRIPT
EXTRA=${EXTRA:---no-4bit --max-per-direction 2500 --max-len 320 --lora-r 32 --lora-alpha 64 --batch 4 --grad-accum 8}
python lora/train_llm.py --model "$MODEL" --script $SCRIPT --out $OUT $EXTRA
python lora/infer_llm.py --model "$MODEL" --adapter $OUT/final --script $SCRIPT --no-4bit --split ${SPLIT:-dev_eval}
echo "TRAIN DONE"
