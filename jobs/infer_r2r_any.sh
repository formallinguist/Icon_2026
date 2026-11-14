#!/bin/bash
#SBATCH --output=logs/%x_%j.out
source jobs/env.sh
TAG=$(basename "$MODEL")
python lora/infer_llm.py --model "$MODEL" --adapter "$ADAPTER" --script $SCRIPT --no-4bit \
  --split dev_official --tag ${TAG}_${KIND}_${SCRIPT} --out-dir results/pred/${TAG}/${KIND}_${SCRIPT}
echo "INFER DONE"
