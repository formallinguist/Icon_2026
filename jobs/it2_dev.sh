#!/bin/bash
#SBATCH --job-name=it2_dev
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
MODEL=ai4bharat/indictrans2-indic-indic-1B
source $HOME/miniforge3/bin/activate it2
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd ${ICON_ROOT:-$PWD}
SPLIT=${SPLIT:-dev_official}
D=data/it2_$SPLIT
python - << 'PY'
import json, os, collections
split=os.environ.get("SPLIT","dev_official"); D=f"data/it2_{split}"
code={"assamese":"asm_Beng","bodo":"brx_Deva","bengali":"ben_Beng","odia":"ory_Orya","gujarati":"guj_Gujr","marathi":"mar_Deva",
      "dogri":"doi_Deva","punjabi":"pan_Guru","kannada":"kan_Knda","malayalam":"mal_Mlym","urdu":"urd_Arab","sindhi":"snd_Deva"}
g=collections.defaultdict(list)
for l in open(f"data/jsonl/{split}.jsonl"):
    r=json.loads(l); g[(code[r["src_lang"]],code[r["tgt_lang"]])].append(r)
for (s,t),rows in g.items():
    d=f"{D}/{s}-{t}"; os.makedirs(d,exist_ok=True)
    open(f"{d}/src.txt","w").write("".join(r["src"].replace("\n"," ")+"\n" for r in rows))
    open(f"{d}/ref.txt","w").write("".join(r.get("tgt","").replace("\n"," ")+"\n" for r in rows))
print("prepared",len(g),"directions")
PY
mkdir -p results/pred/IndicTrans2-1B/0shot_nat
for dir in $(ls $D); do
  s=${dir%-*}; t=${dir#*-}
  python lora/infer_it2.py --model "$MODEL" --src $s --tgt $t --input $D/$dir/src.txt \
      --output results/pred/IndicTrans2-1B/0shot_nat/$dir.txt --batch 32 --beams 5 || exit 1
done
python - << 'PY'
import json, os
from sacrebleu.metrics import BLEU, CHRF
split=os.environ.get("SPLIT","dev_official"); D=f"data/it2_{split}"
with open("results/scores.jsonl","a",encoding="utf-8") as fh:
  for dir in sorted(os.listdir(D)):
    refs=[l.rstrip("\n") for l in open(f"{D}/{dir}/ref.txt")]
    if not any(refs): continue
    hyp=[l.rstrip("\n") for l in open(f"results/pred/IndicTrans2-1B/0shot_nat/{dir}.txt")]
    assert len(hyp)==len(refs),(dir,len(hyp),len(refs))
    rec={"split":split,"model":"IndicTrans2-1B","setting":"zero_shot","script":"nat","direction":dir,
         "chrF":round(CHRF(word_order=2).corpus_score(hyp,[refs]).score,2),
         "bleu":round(BLEU().corpus_score(hyp,[refs]).score,2),"n":len(hyp)}
    print(json.dumps(rec,ensure_ascii=False)); fh.write(json.dumps(rec,ensure_ascii=False)+"\n")
PY
echo "IT2 DONE"
