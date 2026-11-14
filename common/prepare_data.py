"""Convert the ICON 2026 xlsx files into JSONL for the LLM experiments.

Output (data/jsonl/):
  train.jsonl      all training pairs, both directions  (few-shot pool + LoRA data)
  dev.jsonl        500 held-out pairs per language pair, both directions = 12 x 500
  dev_eval.jsonl   200 per direction subset of dev.jsonl (what the tables are computed on)

Fields: src_lang, tgt_lang (lowercase names), src, tgt, pair, id

Usage (repo root):  python common/prepare_data.py
"""
import argparse
import glob
import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from langs import LANGS, norm  # noqa: E402


def clean(s):
    return " ".join(str(s).replace("\n", " ").split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="data/jsonl")
    ap.add_argument("--dev-per-pair", type=int, default=500)
    ap.add_argument("--eval-per-direction", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.data_dir, "*_train.xlsx")))
    if not files:
        raise SystemExit(f"no *_train.xlsx in {args.data_dir}/")

    train, dev, dev_eval = [], [], []
    for path in files:
        df = pd.read_excel(path)
        names = [norm(c) for c in df.columns]
        if len(names) != 2 or any(n not in LANGS for n in names):
            raise SystemExit(f"{path}: unexpected columns {list(df.columns)}")
        a, b = names
        pair = f"{a}-{b}"
        df.columns = ["a", "b"]
        rows = [(clean(x), clean(y)) for x, y in zip(df["a"], df["b"])]
        rows = [(x, y) for x, y in rows if x and y and x != "nan" and y != "nan"]
        rng.shuffle(rows)
        d_rows, t_rows = rows[: args.dev_per_pair], rows[args.dev_per_pair:]

        def expand(rs, prefix):
            out = []
            for i, (x, y) in enumerate(rs):
                out.append(dict(id=f"{prefix}-{a}-{b}-{i}", pair=pair, src_lang=a, tgt_lang=b, src=x, tgt=y))
                out.append(dict(id=f"{prefix}-{b}-{a}-{i}", pair=pair, src_lang=b, tgt_lang=a, src=y, tgt=x))
            return out

        train += expand(t_rows, "tr")
        d = expand(d_rows, "dv")
        dev += d
        for direction in [(a, b), (b, a)]:
            sub = [r for r in d if (r["src_lang"], r["tgt_lang"]) == direction][: args.eval_per_direction]
            dev_eval += sub
        print(f"{os.path.basename(path):32s} {pair:20s} train={len(t_rows)} dev={len(d_rows)}")

    rng.shuffle(train)
    for name, rows in [("train", train), ("dev", dev), ("dev_eval", dev_eval)]:
        p = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(p, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(rows):>7} -> {p}")


if __name__ == "__main__":
    main()
