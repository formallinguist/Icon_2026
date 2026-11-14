import sys, json, glob, os, statistics, argparse
sys.path.insert(0, "common")
from uroman2native import build_lexicon, Converter
from sacrebleu.metrics import CHRF
ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+"); a = ap.parse_args()
chrf, conv = CHRF(word_order=2), Converter(build_lexicon())
native = {json.loads(l)["id"]: json.loads(l)["tgt_native"] for l in open("data/jsonl_r2r_uro/dev_official.jsonl", encoding="utf-8")}
HYP = ("hyp", "pred", "prediction", "output", "translation", "mt", "hypothesis")
for m in a.models:
    files = sorted(glob.glob(f"results/pred/{m}/lora_r2r_uro/*.jsonl"))
    if len(files) != 12: print(f"{m}: only {len(files)}/12 prediction files, skipped"); continue
    e1, e2 = {}, {}; os.makedirs(f"results/exp2/{m}", exist_ok=True)
    for p in files:
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        hk = next((k for k in HYP if k in rows[0]), None)
        if hk is None: sys.exit(f"no prediction field found; fields are: {list(rows[0])}")
        d, lang = os.path.basename(p)[:-6], rows[0]["tgt_lang"]
        hyp = [r[hk] for r in rows]; out = [conv.sentence(h, lang) for h in hyp]
        e1[d] = chrf.corpus_score(hyp, [[r["tgt"] for r in rows]]).score
        e2[d] = chrf.corpus_score(out, [[native[r["id"]] for r in rows]]).score
        open(f"results/exp2/{m}/{d}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"{m}: exp1 (uroman) {statistics.mean(e1.values()):.2f} | exp2 (converted to native) {statistics.mean(e2.values()):.2f}")
    for d in sorted(e1): print(f"   {d:20} exp1 {e1[d]:5.1f}   exp2 {e2[d]:5.1f}")
