"""Convert the ICON 2026 xlsx files into the IndicTrans2 fine-tuning layout.

    data/it2/
      train/<src>-<tgt>/train.<src>   train.<tgt>
      dev/<src>-<tgt>/dev.<src>       dev.<tgt>
      directions.txt                   one "<src>-<tgt>" per line (12 directions)

Language codes are FLORES-200 style, as IndicTrans2 expects.

Usage (from the repo root):
    python common/prepare_indictrans.py                   # 500 dev pairs held out per language pair
    python common/prepare_indictrans.py --max-train 3000  # subsample for smoke tests
"""
import argparse
import glob
import os
import random

import pandas as pd

LANG_CODES = {
    "assamese": "asm_Beng", "bodo": "brx_Deva",
    "bengali": "ben_Beng", "odia": "ory_Orya",
    "dogri": "doi_Deva", "punjabi": "pan_Guru",
    "gujarati": "guj_Gujr", "marathi": "mar_Deva",
    "kannada": "kan_Knda", "malayalam": "mal_Mlym",
    "urdu": "urd_Arab", "sindhi": "snd_Deva",
}


def clean(s):
    return " ".join(str(s).replace("\n", " ").split())


def write_pair(out_dir, split, src, tgt, src_lines, tgt_lines):
    d = os.path.join(out_dir, split, f"{src}-{tgt}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{split}.{src}"), "w", encoding="utf-8") as fs, \
         open(os.path.join(d, f"{split}.{tgt}"), "w", encoding="utf-8") as ft:
        fs.write("\n".join(src_lines) + "\n")
        ft.write("\n".join(tgt_lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="data/it2")
    ap.add_argument("--dev-per-pair", type=int, default=500)
    ap.add_argument("--max-train", type=int, default=None, help="cap train pairs per language pair")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    files = sorted(glob.glob(os.path.join(args.data_dir, "*_train.xlsx")))
    if not files:
        raise SystemExit(f"no *_train.xlsx in {args.data_dir}/")

    directions = []
    for path in files:
        df = pd.read_excel(path)
        names = [str(c).strip().lower() for c in df.columns]
        if len(names) != 2 or any(n not in LANG_CODES for n in names):
            raise SystemExit(f"{path}: unexpected columns {list(df.columns)}; known: {sorted(LANG_CODES)}")
        a, b = LANG_CODES[names[0]], LANG_CODES[names[1]]
        df.columns = ["a", "b"]
        df = df.dropna()
        pairs = [(clean(x), clean(y)) for x, y in zip(df["a"], df["b"])]
        pairs = [(x, y) for x, y in pairs if x and y]
        random.shuffle(pairs)
        dev, train = pairs[: args.dev_per_pair], pairs[args.dev_per_pair:]
        if args.max_train:
            train = train[: args.max_train]

        for src, tgt, flip in [(a, b, False), (b, a, True)]:
            for split, rows in [("train", train), ("dev", dev)]:
                s = [y if flip else x for x, y in rows]
                t = [x if flip else y for x, y in rows]
                write_pair(args.out_dir, split, src, tgt, s, t)
            directions.append(f"{src}-{tgt}")
        print(f"{os.path.basename(path):32s} {a}<->{b}  train={len(train)}  dev={len(dev)}")

    with open(os.path.join(args.out_dir, "directions.txt"), "w") as fh:
        fh.write("\n".join(directions) + "\n")
    print(f"\n{len(directions)} directions written to {args.out_dir}/")
    print("directions:", ",".join(directions))


if __name__ == "__main__":
    main()
