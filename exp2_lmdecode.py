"""Exp. 2b: uroman -> native script with the decoding of MMS zero-shot (Zhao et al., 2024, Sec. 2.2), applied to text.
Lexicon of <native word, uroman> pairs from the training data, optional n-gram LM (unigram or trigram, trained on the
native-script training sentences of the target language), flashlight lexicon beam search; no audio involved.
Usage:
  python exp2_lmdecode.py --inputs gemma-3-12b-it ... --configs 3:1:0:0.05 3:2:-1:0.2 --limit 25   # tuning slice
  python exp2_lmdecode.py --inputs oracle gemma-3-12b-it ... --configs lookup 0:0:X:E 1:W:X:E 3:W:X:E
"""
import sys, os, json, glob, argparse, collections, statistics, multiprocessing as mp
from difflib import get_close_matches
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lexdec import Converter
from sacrebleu.metrics import CHRF

HYP = ("hyp", "pred", "prediction", "output", "translation", "mt", "hypothesis")
LEX, SENTS, MOSTFREQ, ARGS = {}, {}, {}, None

def build_resources(train_path):
    pairs = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    sents = collections.defaultdict(set)
    for l in open(train_path, encoding="utf-8"):
        r = json.loads(l)
        for u, n, lang in ((r["src"], r["src_native"], r["src_lang"]), (r["tgt"], r["tgt_native"], r["tgt_lang"])):
            sents[lang].add(n)
            us, ns = u.split(), n.split()
            if len(us) == len(ns):
                for a, b in zip(us, ns): pairs[lang][b][a.lower()] += 1
    lex = {lang: {w: set(c) for w, c in d.items()} for lang, d in pairs.items()}
    # most-frequent mapping uroman -> native (the experiment-2 lookup), used only as a fallback
    mf = {}
    for lang, d in pairs.items():
        best = {}
        for w, c in d.items():
            for u, k in c.items():
                if k > best.get(u, ("", 0))[1]: best[u] = (w, k)
        mf[lang] = {u: w for u, (w, k) in best.items()}
    return lex, {lang: [s.split() for s in v] for lang, v in sents.items()}, mf

def lookup(text, lang):                       # experiment-2 style fallback
    d = MOSTFREQ[lang]; out = []
    for w in text.split():
        k = w.lower()
        if k in d: out.append(d[k]); continue
        m = get_close_matches(k, [x for x in d if x[:1] == k[:1]], n=1, cutoff=0.6)
        out.append(d[m[0]] if m else w)
    return " ".join(out)

def work(bundle):
    """one bundle = one target language and LM order: the decoder is built once and reused for all its jobs"""
    lang, order, jobs = bundle
    conv = Converter(LEX[lang], SENTS[lang], lm_order=order, beam=ARGS.beam, eps=ARGS.eps) if order >= 0 else None
    results = []
    for cfg, name, d, items in jobs:
        out, fb = [], 0
        if conv: conv.opts.lm_weight, conv.opts.word_score, conv.eps = (cfg[1] if order else 1.0), cfg[2], cfg[3]
        for i, text in items:
            if conv is None: o = lookup(text, lang)            # order -1: the experiment-2 word lookup, for comparison
            else:
                o = conv.sentence(text)
                if not o.strip() and text.strip(): o, fb = lookup(text, lang), fb + 1
            out.append((i, o))
        results.append((cfg, name, d, out, fb))
    return results

def main():
    global LEX, SENTS, MOSTFREQ, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["oracle"])
    ap.add_argument("--configs", nargs="+", default=["3:1:0"],
                    help="order:lm_weight:word_score[:eps], e.g. 0:0:0 1:1:0 3:2:-1:0.2, or 'lookup' (experiment-2 word lookup)")
    ap.add_argument("--beam", type=int, default=500)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0, help="sentences per direction (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--data", default="data/jsonl_r2r_uro")
    ap.add_argument("--out", default="results/exp2lm")
    ARGS = a = ap.parse_args()
    LEX, SENTS, MOSTFREQ = build_resources(os.path.join(a.data, "train.jsonl"))
    print("lexicon sizes:", {k: len(v) for k, v in sorted(LEX.items())}, flush=True)
    dev = [json.loads(l) for l in open(os.path.join(a.data, "dev_official.jsonl"), encoding="utf-8")]
    ref = {r["id"]: r["tgt_native"] for r in dev}
    def parse(c):
        if c == "lookup": return (-1, 0.0, 0.0, 0.0)
        f = c.split(":"); return (int(f[0]), float(f[1]), float(f[2]), float(f[3]) if len(f) > 3 else a.eps)
    configs = [parse(c) for c in a.configs]
    tasks = []
    for name in a.inputs:
        groups = collections.defaultdict(list)
        if name == "oracle":
            for r in dev: groups[(r["src_lang"], r["tgt_lang"])].append((r["id"], r["tgt"]))
        else:
            for p in sorted(glob.glob(f"results/pred/{name}/lora_r2r_uro/*.jsonl")):
                rows = [json.loads(l) for l in open(p, encoding="utf-8")]
                hk = next(k for k in HYP if k in rows[0])
                for r in rows: groups[(r["src_lang"], r["tgt_lang"])].append((r["id"], r[hk]))
        for d, items in groups.items():
            for c in configs:
                tasks.append((c, name, d, items[:a.limit] if a.limit else items))
    chrf = CHRF(word_order=2)
    res = collections.defaultdict(dict); fallbacks = collections.Counter()
    bundles = collections.defaultdict(list)
    for c, name, d, items in tasks: bundles[(d[1], c[0])].append((c, name, d, items))
    bundles = sorted(((lang, order, jobs) for (lang, order), jobs in bundles.items()),
                     key=lambda b: -sum(len(j[3]) for j in b[2]))     # largest first
    with mp.Pool(min(a.workers, len(bundles))) as pool:
        for results in pool.imap_unordered(work, bundles):
            for cfg, name, d, out, fb in results:
                res[(cfg, name)][d] = out; fallbacks[(cfg, name)] += fb
    for cfg, name in sorted(res):
        tag = ("lookup" if cfg[0] < 0 else f"order{cfg[0]}_lmw{cfg[1]}_ws{cfg[2]}_eps{cfg[3]}_beam{a.beam}") + (f"_limit{a.limit}" if a.limit else "")
        sc = {}
        os.makedirs(f"{a.out}/{name}/{tag}", exist_ok=True)
        for d, out in sorted(res[(cfg, name)].items()):
            hyp = [o for _, o in out]; refs = [ref[i] for i, _ in out]
            sc[f"{d[0]}-{d[1]}"] = chrf.corpus_score(hyp, [refs]).score
            open(f"{a.out}/{name}/{tag}/{d[0]}-{d[1]}.txt", "w", encoding="utf-8").write("\n".join(hyp) + "\n")
        json.dump(sc, open(f"{a.out}/{name}/{tag}/scores.json", "w"), indent=1)
        print(f"{name:24} {tag}  avg chrF++ {statistics.mean(sc.values()):6.2f}  (fallbacks: {fallbacks[(cfg, name)]}) | "
              + " ".join(f"{k.split('-')[0][:3]}>{k.split('-')[1][:3]}:{v:.1f}" for k, v in sorted(sc.items())), flush=True)

if __name__ == "__main__":
    main()
