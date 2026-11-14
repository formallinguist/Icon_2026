"""Zero-/few-shot translation with an instruction-tuned LLM, scored per direction.

Usage (repo root, GPU job):
  python fewshot/run_prompt.py --model sarvamai/sarvam-30b --k 0 --script nat
  python fewshot/run_prompt.py --model sarvamai/sarvam-30b --k 3 --script rom_xlit
  python fewshot/run_prompt.py --model ... --k 0 --script nat --limit 20 --directions dogri-punjabi,assamese-bodo   # sanity check
  python fewshot/run_prompt.py --model ... --k 3 --script nat --input data/test/test.jsonl --no-score --out-dir submission/3shot_nat

--script nat       : reads data/jsonl/<split>.jsonl
--script rom_xlit  : reads data/jsonl_rom_xlit/<split>.jsonl (source romanized; few-shot pool from the same dir)
--script rom_uro   : reads data/jsonl_rom_uro/<split>.jsonl
Few-shot examples are sampled (fixed seed) from train.jsonl of the same direction.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from langs import LANGS, build_messages, clean_output, norm, render_prompt  # noqa: E402


def read_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=0, choices=[0, 1, 3, 5])
    ap.add_argument("--script", default="nat", choices=["nat", "rom_xlit", "rom_uro"])
    ap.add_argument("--split", default="dev_eval")
    ap.add_argument("--input", default=None, help="explicit jsonl (overrides --script/--split for the eval file)")
    ap.add_argument("--directions", default=None, help="comma list like dogri-punjabi,punjabi-dogri (default: all)")
    ap.add_argument("--limit", type=int, default=None, help="sentences per direction (sanity checks)")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel GPUs (vllm)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16, help="hf backend only")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default=None, help="model label in scores.jsonl (default: model id)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_dir = {"nat": "data/jsonl", "rom_xlit": "data/jsonl_rom_xlit", "rom_uro": "data/jsonl_rom_uro"}[args.script]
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
    print(f"{len(rows)} sentences, k={args.k}, script={args.script}")

    # few-shot pool
    pool = {}
    if args.k:
        for r in read_jsonl(os.path.join(data_dir, "train.jsonl")):
            pool.setdefault((r["src_lang"], r["tgt_lang"]), []).append((r["src"], r["tgt"]))
        rng = random.Random(args.seed)
        for d in pool:
            rng.shuffle(pool[d])
            pool[d] = [ex for ex in pool[d] if len(ex[0]) < 300][:200]   # keep shots short

    romanized = args.script != "nat"
    msgs = []
    for i, r in enumerate(rows):
        shots = pool.get((r["src_lang"], r["tgt_lang"]), [])
        shots = [shots[(i * 7 + j) % len(shots)] for j in range(args.k)] if shots and args.k else []
        msgs.append(build_messages(r["src_lang"], r["tgt_lang"], r["src"], shots, romanized))

    t0 = time.time()
    if args.backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, trust_remote_code=True, tensor_parallel_size=args.tp,
                  max_model_len=args.max_model_len, gpu_memory_utilization=0.92, enable_prefix_caching=True)
        tok = llm.get_tokenizer()
        prompts = [render_prompt(tok, m, args.model) for m in msgs]
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_new))
        raw = [o.outputs[0].text for o in outs]
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                                     torch_dtype=torch.bfloat16, device_map="auto").eval()
        raw = []
        for i in range(0, len(msgs), args.batch):
            prompts = [render_prompt(tok, m, args.model)
                       for m in msgs[i:i + args.batch]]
            enc = tok(prompts, return_tensors="pt", padding=True, return_token_type_ids=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            raw += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"  {min(i + args.batch, len(msgs))}/{len(msgs)}", flush=True)
    print(f"generation: {time.time() - t0:.0f}s")

    preds = [clean_output(t) for t in raw]
    setting = "zero_shot" if args.k == 0 else f"{args.k}shot"
    tag = args.tag or args.model.split("/")[-1]
    out_dir = args.out_dir or f"results/pred/{tag}/{setting}_{args.script}"
    os.makedirs(out_dir, exist_ok=True)

    by_dir = {}
    for r, p, t in zip(rows, preds, raw):
        by_dir.setdefault((r["src_lang"], r["tgt_lang"]), []).append(dict(r, pred=p, raw=t))
    for (s, t), rs in sorted(by_dir.items()):
        d = f"{LANGS[norm(s)]['code']}-{LANGS[norm(t)]['code']}"
        with open(os.path.join(out_dir, f"{d}.jsonl"), "w", encoding="utf-8") as fh:
            for r in rs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(out_dir, f"{d}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(r["pred"] for r in rs) + "\n")
        for r in rs[:2]:
            print(f"[{d}] SRC: {r['src'][:80]}\n      PRED: {r['pred'][:80]}\n      REF : {r.get('tgt', '')[:80]}")
        if not args.no_score and all("tgt" in r for r in rs):
            from sacrebleu.metrics import BLEU, CHRF
            P, R = [r["pred"] for r in rs], [r["tgt"] for r in rs]
            split = os.path.basename(args.input).replace(".jsonl", "") if args.input else args.split
            rec = dict(split=split, model=tag, setting=setting, script=args.script, direction=d,
                       chrF=round(CHRF(word_order=2).corpus_score(P, [R]).score, 2),
                       bleu=round(BLEU().corpus_score(P, [R]).score, 2), n=len(rs))
            print(json.dumps(rec))
            os.makedirs("results", exist_ok=True)
            with open("results/scores.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
    print(f"predictions -> {out_dir}")


if __name__ == "__main__":
    main()
