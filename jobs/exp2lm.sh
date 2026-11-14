#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=dc-hwai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Exp. 2b: MMS zero-shot decoding (lexicon + n-gram LM + beam search) applied to the uroman text outputs. CPU only.
source jobs/env.sh
export PYTHONHASHSEED=0
MODELS="sarvam-30b gemma-3-12b-it Qwen3-14B Hunyuan-MT-7B Llama-3.1-8B-Instruct tiny-aya-fire"
W=60
# 1) tune word score, LM weight and spelling tolerance (eps) on 25 development sentences per direction of the six
#    models' uroman outputs, as the MMS zero-shot authors tune their decoder on development data
GRID=""
for ws in -2 -1 0 1; do for eps in 0.05 0.2; do GRID="$GRID 0:0:$ws:$eps"; done; done
for o in 1 3; do for lmw in 0.5 1 2 4; do for ws in -2 -1 0 1; do for eps in 0.05 0.2; do
  GRID="$GRID $o:$lmw:$ws:$eps"; done; done; done; done
python3 exp2_lmdecode.py --inputs $MODELS --configs $GRID --limit 25 --workers $W
best () { python3 - "$1" <<'PY'
import sys, json, glob, statistics, re, collections
o = sys.argv[1]; agg = collections.defaultdict(list)
for f in glob.glob(f"results/exp2lm/*/order{o}_*_limit25/scores.json"):
    agg[f.split("/")[-2]].append(statistics.mean(json.load(open(f)).values()))
tag = max(agg, key=lambda t: statistics.mean(agg[t]))
m = re.search(r"order(\d)_lmw([-\d.]+)_ws([-\d.]+)_eps([\d.]+)", tag)
print(f"{m.group(1)}:{m.group(2)}:{m.group(3)}:{m.group(4)}")
PY
}
B0=$(best 0); B1=$(best 1); B3=$(best 3)
echo "best configs (order:lm_weight:word_score:eps): lexicon only $B0, unigram $B1, trigram $B3"
# 2) full development set, oracle and all six models: current lookup, lexicon only, unigram LM, trigram LM
python3 exp2_lmdecode.py --inputs oracle $MODELS --configs lookup $B0 $B1 $B3 --workers $W
echo "EXP2LM DONE"
