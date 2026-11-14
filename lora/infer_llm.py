"""Translate with base LLM + LoRA adapter (zero-shot prompt format), scored per direction.

Usage (repo root, GPU job):
  python lora/infer_llm.py --model sarvamai/sarvam-30b --adapter out/llm_lora_nat/final --script nat
  python lora/infer_llm.py --model ... --adapter out/llm_lora_rom_xlit/final --script rom_xlit
  # test day: no references, write submission files
  python lora/infer_llm.py --model ... --adapter ... --script nat --input data/test/test.jsonl --no-score --out-dir submission/lora_nat
"""
import argparse
import json
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from langs import LANGS, build_messages, clean_output, norm, render_prompt  # noqa: E402


def read_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--script", default="nat", choices=["nat", "rom_xlit", "rom_uro", "r2r_uro", "r2r_xlit"])
    ap.add_argument("--split", default="dev_eval")
    ap.add_argument("--input", default=None)
    ap.add_argument("--directions", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    data_dir = {"nat": "data/jsonl", "rom_xlit": "data/jsonl_rom_xlit", "rom_uro": "data/jsonl_rom_uro", "r2r_uro": "data/jsonl_r2r_uro", "r2r_xlit": "data/jsonl_r2r_xlit"}[args.script]
    rows = read_jsonl(args.input or os.path.join(data_dir, f"{args.split}.jsonl"))
    if args.directions:
        keep = {tuple(d.split("-")) for d in args.directions.split(",")}
        rows = [r for r in rows if (r["src_lang"], r["tgt_lang"]) in keep]
    if args.limit:
        seen, lim = {}, []
        for r in rows:
            d = (r["src_lang"], r["tgt_lang"])
            if seen.get(d, 0) < args.limit:
                lim.append(r); seen[d] = seen.get(d, 0) + 1
        rows = lim
    # sort by length for efficient batching, remember order
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["src"]))

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant = None if args.no_4bit else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["router", "gate", "lm_head"])
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, quantization_config=quant,
                                                 torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    romanized = args.script != "nat"
    preds = [None] * len(rows)
    for b in range(0, len(order), args.batch):
        idx = order[b:b + args.batch]
        prompts = [render_prompt(tok, build_messages(rows[i]["src_lang"], rows[i]["tgt_lang"], rows[i]["src"], (), romanized, tgt_romanized=args.script.startswith("r2r")), args.model) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True, return_token_type_ids=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, t in zip(idx, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            preds[i] = clean_output(t)
        print(f"  {min(b + args.batch, len(order))}/{len(order)}", flush=True)

    tag = args.tag or args.model.split("/")[-1]
    out_dir = args.out_dir or f"results/pred/{tag}/lora_{args.script}"
    os.makedirs(out_dir, exist_ok=True)
    by_dir = {}
    for r, p in zip(rows, preds):
        by_dir.setdefault((r["src_lang"], r["tgt_lang"]), []).append(dict(r, pred=p))
    for (s, t), rs in sorted(by_dir.items()):
        d = f"{LANGS[norm(s)]['code']}-{LANGS[norm(t)]['code']}"
        with open(os.path.join(out_dir, f"{d}.jsonl"), "w", encoding="utf-8") as fh:
            for r in rs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(out_dir, f"{d}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(r["pred"] for r in rs) + "\n")
        if not args.no_score and all("tgt" in r for r in rs):
            from sacrebleu.metrics import BLEU, CHRF
            P, R = [r["pred"] for r in rs], [r["tgt"] for r in rs]
            split = os.path.basename(args.input).replace(".jsonl", "") if args.input else args.split
            rec = dict(split=split, model=tag, setting="lora", script=args.script, direction=d,
                       chrF=round(CHRF(word_order=2).corpus_score(P, [R]).score, 2),
                       bleu=round(BLEU().corpus_score(P, [R]).score, 2), n=len(rs))
            print(json.dumps(rec))
            os.makedirs("results", exist_ok=True)
            with open("results/scores.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
    print(f"predictions -> {out_dir}")


if __name__ == "__main__":
    main()
