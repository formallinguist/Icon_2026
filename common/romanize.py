"""Romanize the *source side* of a JSONL file, or compute the transliteration-only baseline.

Run this in the `xlit` conda env (IndicXlit needs an older fairseq/torch stack); it is CPU-only.

  # romanize source with IndicXlit (default)  -> data/jsonl_rom_xlit/<name>.jsonl
  python common/romanize.py --engine xlit   --input data/jsonl/train.jsonl data/jsonl/dev.jsonl data/jsonl/dev_eval.jsonl
  # romanize with uroman                      -> data/jsonl_rom_uro/<name>.jsonl
  python common/romanize.py --engine uroman --input data/jsonl/dev_eval.jsonl
  # transliteration-only baseline (src -> roman -> target script), scored -> results/scores.jsonl
  python common/romanize.py --baseline --input data/jsonl/dev_eval.jsonl

Output rows keep every field and add  src_native  (original) while  src  becomes the romanized text.
Word-level romanization is cached so a word always romanizes the same way.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from langs import LANGS, detect_xlit_code, norm  # noqa: E402

try:  # \w in `re` does not include Indic vowel signs (category M), which splits words apart
    import regex
    WORD_RE = regex.compile(r"[\p{L}\p{M}\p{N}\u200c\u200d]+")
except ImportError:
    WORD_RE = re.compile(r"[\w\u0900-\u0963\u0966-\u0DFF\u0600-\u06FF\u200c\u200d]+", re.UNICODE)


class XlitRomanizer:
    """IndicXlit Indic -> Latin, word-level, cached."""

    def __init__(self):
        from ai4bharat.transliteration import XlitEngine
        self.engine = XlitEngine(beam_width=4, rescore=False, src_script_type="indic")
        self.cache = {}

    def word(self, w, lang):
        key = (lang, w)
        if key not in self.cache:
            try:
                out = self.engine.translit_word(w, lang_code=lang, topk=1)
                out = out[0] if isinstance(out, list) else next(iter(out.values()))[0]
            except Exception:
                out = w
            self.cache[key] = out
        return self.cache[key]

    def sentence(self, text, lang):
        lang = detect_xlit_code(text, lang)
        return WORD_RE.sub(lambda m: self.word(m.group(0), lang) if not m.group(0).isdigit() else m.group(0), text)


class XlitBack:
    """IndicXlit Latin -> Indic for the transliteration-only baseline."""

    def __init__(self, langs):
        from ai4bharat.transliteration import XlitEngine
        self.engines = {l: XlitEngine(l, beam_width=4, rescore=False) for l in langs}
        self.cache = {}

    def sentence(self, text, lang):
        def one(m):
            w = m.group(0)
            if w.isdigit():
                return w
            key = (lang, w)
            if key not in self.cache:
                try:
                    out = self.engines[lang].translit_word(w, topk=1)
                    self.cache[key] = next(iter(out.values()))[0] if isinstance(out, dict) else out[0]
                except Exception:
                    self.cache[key] = w
            return self.cache[key]
        return WORD_RE.sub(one, text)


class UromanRomanizer:
    def __init__(self):
        from uroman import Uroman
        self.ur = Uroman()

    def sentence(self, text, lang):
        return self.ur.romanize_string(text, lcode=LANGS[lang]["uroman"])


def read_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def write_jsonl(rows, p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--engine", choices=["xlit", "uroman"], default="xlit")
    ap.add_argument("--baseline", action="store_true", help="transliteration-only baseline instead of romanizing")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    if args.baseline:
        from sacrebleu.metrics import BLEU, CHRF
        rom = XlitRomanizer()
        rows = [r for p in args.input for r in read_jsonl(p)]
        tgt_langs = sorted({LANGS[norm(r["tgt_lang"])]["xlit"] for r in rows})
        back = XlitBack(tgt_langs)
        by_dir = {}
        for r in rows:
            by_dir.setdefault((r["src_lang"], r["tgt_lang"]), []).append(r)
        os.makedirs("results", exist_ok=True)
        for (s, t), rs in sorted(by_dir.items()):
            preds = [back.sentence(rom.sentence(r["src"], LANGS[norm(s)]["xlit"]), LANGS[norm(t)]["xlit"]) for r in rs]
            refs = [r["tgt"] for r in rs]
            rec = dict(model="IndicXlit", setting="translit_only", script="nat",
                       direction=f"{LANGS[norm(s)]['code']}-{LANGS[norm(t)]['code']}",
                       chrF=round(CHRF(word_order=2).corpus_score(preds, [refs]).score, 2),
                       bleu=round(BLEU().corpus_score(preds, [refs]).score, 2), n=len(rs))
            print(json.dumps(rec))
            with open("results/scores.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            write_jsonl([dict(r, pred=p) for r, p in zip(rs, preds)],
                        f"results/pred/translit_only/{rec['direction']}.jsonl")
        return

    rom = XlitRomanizer() if args.engine == "xlit" else UromanRomanizer()
    out_dir = args.out_dir or f"data/jsonl_rom_{'xlit' if args.engine == 'xlit' else 'uro'}"
    for p in args.input:
        rows = read_jsonl(p)
        for i, r in enumerate(rows):
            if "src_native" not in r:
                r["src_native"] = r["src"]
            r["src"] = rom.sentence(r["src_native"], LANGS[norm(r["src_lang"])]["xlit"] if args.engine == "xlit" else norm(r["src_lang"]))
            if i % 20000 == 0 and i:
                print(f"  {os.path.basename(p)}: {i}/{len(rows)}", flush=True)
        out = os.path.join(out_dir, os.path.basename(p))
        write_jsonl(rows, out)
        print(f"{len(rows)} rows -> {out}")
        print("  example:", rows[0]["src_native"][:60], "->", rows[0]["src"][:60])


if __name__ == "__main__":
    main()
