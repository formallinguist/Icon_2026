"""Translate with IndicTrans2 (+ optional LoRA adapter).

Usage (from the repo root, inside a GPU job):
    # score on our held-out dev split for one direction
    python lora/infer_it2.py --adapter out/it2/final --src doi_Deva --tgt pan_Guru \
        --input data/it2/dev/doi_Deva-pan_Guru/dev.doi_Deva \
        --ref   data/it2/dev/doi_Deva-pan_Guru/dev.pan_Guru \
        --output results/it2_dev_doi-pan.txt

    # translate an official test file (xlsx with one column, or txt one sentence per line)
    python lora/infer_it2.py --adapter out/it2/final --src doi_Deva --tgt pan_Guru \
        --input data/test/dogri_punjabi_test.xlsx --output results/test_doi-pan.txt

    # zero-shot baseline: omit --adapter
"""
import argparse
import json
import os

import pandas as pd
import torch
from IndicTransToolkit import IndicProcessor
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def read_input(path, column=None):
    if path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
        col = column if column in df.columns else df.columns[0]
        return [str(x) for x in df[col].fillna("")]
    with open(path, encoding="utf-8") as fh:
        return [l.rstrip("\n") for l in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ai4bharat/indictrans2-indic-indic-1B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--src", required=True, help="e.g. doi_Deva")
    ap.add_argument("--tgt", required=True, help="e.g. pan_Guru")
    ap.add_argument("--input", required=True)
    ap.add_argument("--column", default=None, help="xlsx column to read (default: first)")
    ap.add_argument("--ref", default=None, help="reference file for scoring (txt, one per line)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--max-len", type=int, default=256)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, trust_remote_code=True,
                                                  torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.to(device).eval()
    ip = IndicProcessor(inference=True)

    sents = read_input(args.input, args.column)
    out = []
    for i in range(0, len(sents), args.batch):
        batch = sents[i:i + args.batch]
        pre = ip.preprocess_batch(batch, src_lang=args.src, tgt_lang=args.tgt)
        enc = tok(pre, truncation=True, padding="longest", max_length=args.max_len,
                  return_tensors="pt", return_attention_mask=True).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, use_cache=True, min_length=0, max_length=args.max_len,
                                 num_beams=args.beams, num_return_sequences=1)
        with tok.as_target_tokenizer():
            dec = tok.batch_decode(gen.cpu(), skip_special_tokens=True, clean_up_tokenization_spaces=True)
        out += ip.postprocess_batch(dec, lang=args.tgt)
        print(f"{min(i + args.batch, len(sents))}/{len(sents)}", flush=True)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"wrote {len(out)} lines -> {args.output}")

    if args.ref:
        from sacrebleu.metrics import BLEU, CHRF
        refs = read_input(args.ref)
        assert len(refs) == len(out), "ref/output length mismatch"
        scores = {"direction": f"{args.src}-{args.tgt}", "adapter": args.adapter or "zero-shot",
                  "chrF++": round(CHRF(word_order=2).corpus_score(out, [refs]).score, 2),
                  "BLEU": round(BLEU().corpus_score(out, [refs]).score, 2), "n": len(out)}
        print(json.dumps(scores))
        with open("results/scores.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(scores) + "\n")


if __name__ == "__main__":
    main()
