"""uroman -> native script via a word lexicon built from the training data (MMS zero-shot style)."""
import json, collections
from difflib import get_close_matches

def build_lexicon(path="data/jsonl_r2r_uro/train.jsonl"):
    counts, aligned, total = collections.defaultdict(collections.Counter), 0, 0
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        for lang, rom, nat in ((r["src_lang"], r["src"], r["src_native"]), (r["tgt_lang"], r["tgt"], r["tgt_native"])):
            a, b = rom.split(), nat.split(); total += 1
            if len(a) == len(b):
                aligned += 1
                for x, y in zip(a, b): counts[(lang, x.lower())][y] += 1
    lex = collections.defaultdict(dict)
    for (lang, x), c in counts.items(): lex[lang][x] = c.most_common(1)[0][0]
    print(f"lexicon: {aligned}/{total} sentences aligned word-by-word; " +
          ", ".join(f"{k} {len(v):,}" for k, v in sorted(lex.items())))
    return lex

class Converter:
    def __init__(self, lex):
        self.lex, self.cache = lex, {}
        self.buckets = {lang: collections.defaultdict(list) for lang in lex}
        for lang, d in lex.items():
            for w in d: self.buckets[lang][w[:1]].append(w)
    def word(self, w, lang):
        k = (lang, w.lower())
        if k[1] in self.lex[lang]: return self.lex[lang][k[1]]
        if k not in self.cache:
            m = get_close_matches(k[1], self.buckets[lang].get(k[1][:1], []), n=1, cutoff=0.6)
            self.cache[k] = self.lex[lang][m[0]] if m else w
        return self.cache[k]
    def sentence(self, text, lang):
        return " ".join(self.word(w, lang) for w in text.split())
