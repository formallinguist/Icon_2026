"""Test day: build data/test/test.jsonl from the organizers' source-only files.

Expects files like data/test/test-dogri.txt (one sentence per line), any spelling the
organizers use (maliyalam, gujarathi ...). Each file is translated into its partner language.

  python common/prepare_test.py                 # reads data/test/*.txt
  python common/prepare_test.py --xlsx          # if they ship xlsx instead (first column)

Then run the submission systems, e.g.
  python lora/infer_llm.py --model sarvamai/sarvam-30b --adapter out/llm_lora_nat/final --script nat \
      --input data/test/test.jsonl --no-score --out-dir submission/run1_lora_nat
  python fewshot/run_prompt.py --model sarvamai/sarvam-30b --k 3 --script nat \
      --input data/test/test.jsonl --no-score --out-dir submission/run2_3shot_nat
For the romanized system, first:  python common/romanize.py --input data/test/test.jsonl --out-dir data/test_rom_xlit
"""
import argparse
import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from langs import norm  # noqa: E402

PARTNER = {"assamese": "bodo", "bodo": "assamese", "bengali": "odia", "odia": "bengali",
           "gujarati": "marathi", "marathi": "gujarati", "dogri": "punjabi", "punjabi": "dogri",
           "kannada": "malayalam", "malayalam": "kannada", "urdu": "sindhi", "sindhi": "urdu"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default="data/test")
    ap.add_argument("--xlsx", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.test_dir, "*.xlsx" if args.xlsx else "*.txt")))
    if not files:
        raise SystemExit(f"no test files in {args.test_dir}/")
    rows = []
    for f in files:
        m = re.search(r"(assamese|bodo|bengali|odia|oriya|gujarati|gujarathi|marathi|dogri|punjabi|kannada|"
                      r"malayalam|maliyalam|urdu|sindhi)", os.path.basename(f).lower())
        if not m:
            print(f"skip {f}: no language in file name"); continue
        src = norm(m.group(1)); tgt = PARTNER[src]
        if args.xlsx:
            sents = [str(x) for x in pd.read_excel(f).iloc[:, 0].fillna("")]
        else:
            sents = [l.rstrip("\n") for l in open(f, encoding="utf-8")]
        for i, s in enumerate(sents):
            rows.append(dict(id=f"test-{src}-{tgt}-{i}", pair=f"{src}-{tgt}", src_lang=src, tgt_lang=tgt,
                             src=" ".join(s.split()) or ".", line=i, source_file=os.path.basename(f)))
        print(f"{os.path.basename(f):28s} {src}->{tgt}  {len(sents)} sentences")
    out = os.path.join(args.test_dir, "test.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows -> {out}")
    print("NOTE: every direction's output .txt keeps the input line order, one translation per line.")


if __name__ == "__main__":
    main()
