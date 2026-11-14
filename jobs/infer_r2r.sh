#!/bin/bash
#SBATCH --output=logs/%x_%j.out
source jobs/env.sh
TAG=$(basename "$MODEL")
python lora/infer_llm.py --model "$MODEL" --adapter "$ADAPTER" --script $SCRIPT --no-4bit \
  --split dev_official --tag ${TAG}_natadapter_${SCRIPT} --out-dir results/pred/${TAG}/natadapter_${SCRIPT}
echo "INFER DONE"
