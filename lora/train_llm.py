"""QLoRA fine-tuning of a chat LLM for direct Indic-Indic translation.

Same prompt format as fewshot/run_prompt.py (zero-shot form). Loss is computed on the target only.

Usage (repo root, GPU job):
  python lora/train_llm.py --model sarvamai/sarvam-30b --script nat      --out out/llm_lora_nat
  python lora/train_llm.py --model sarvamai/sarvam-30b --script rom_xlit --out out/llm_lora_rom_xlit
  python lora/train_llm.py --model sarvamai/sarvam-30b --list-modules      # inspect Linear layer names first
  python lora/train_llm.py --model ... --max-steps 20 --max-per-direction 50   # smoke test
"""
import argparse
import json
import os
import random
import sys

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainingArguments)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from langs import build_messages, render_prompt  # noqa: E402


def read_jsonl(p):
    with open(p, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh]
    pairs = [x for x in os.environ.get("PAIRS", "").split(",") if x]
    langs = [set(x.split("-")) for x in pairs]
    return [r for r in rows if not pairs or r.get("pair") in pairs
            or {r.get("src_lang"), r.get("tgt_lang")} in langs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--script", default="nat", choices=["nat", "rom_xlit", "rom_uro", "r2r_uro", "r2r_xlit"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-per-direction", type=int, default=5000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-targets", default="query_key_value,dense",
                    help="comma list of module-name suffixes; attention only by default (safe for MoE)")
    ap.add_argument("--no-4bit", action="store_true", help="load in bf16 instead of 4-bit (needs a lot of VRAM)")
    ap.add_argument("--list-modules", action="store_true")
    ap.add_argument("--eval-size", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing (MoE-safe)")
    args = ap.parse_args()
    out = args.out or f"out/llm_lora_{args.script}"
    data_dir = {"nat": "data/jsonl", "rom_xlit": "data/jsonl_rom_xlit", "rom_uro": "data/jsonl_rom_uro", "r2r_uro": "data/jsonl_r2r_uro", "r2r_xlit": "data/jsonl_r2r_xlit"}[args.script]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    quant = None if args.no_4bit else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["router", "gate", "lm_head"])
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, quantization_config=quant,
                                                 torch_dtype=torch.bfloat16, device_map="auto")
    if args.list_modules:
        names = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) or "Linear" in type(m).__name__})
        print("Linear module name suffixes:", names)
        print("\nfirst 40 full names:")
        for n, m in list(model.named_modules())[:400]:
            if "Linear" in type(m).__name__:
                print(" ", n)
        return

    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)
    else:
        if not args.no_grad_ckpt: model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=[t.strip() for t in args.lora_targets.split(",")]))
    model.print_trainable_parameters()

    # ---- data: subsample per direction, build chat-formatted examples ----
    rng = random.Random(args.seed)
    by_dir = {}
    for r in read_jsonl(os.path.join(data_dir, "train.jsonl")):
        by_dir.setdefault((r["src_lang"], r["tgt_lang"]), []).append(r)
    train_rows = []
    for d, rs in sorted(by_dir.items()):
        rng.shuffle(rs)
        train_rows += rs[: args.max_per_direction]
    rng.shuffle(train_rows)
    dev_rows = read_jsonl(os.path.join(data_dir, "dev_official.jsonl"))
    rng.shuffle(dev_rows)
    dev_rows = dev_rows[: args.eval_size]
    print(f"train={len(train_rows)} ({len(by_dir)} directions)  eval={len(dev_rows)}")

    romanized = args.script != "nat"

    def encode(r):
        prompt = render_prompt(tok, build_messages(r["src_lang"], r["tgt_lang"], r["src"], (), romanized, tgt_romanized=args.script.startswith("r2r")), args.model)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(r["tgt"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p_ids + t_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + t_ids)[: args.max_len]
        return {"input_ids": ids, "labels": labels}

    train_ds = Dataset.from_list(train_rows).map(encode, remove_columns=list(train_rows[0].keys()), num_proc=8)
    dev_ds = Dataset.from_list(dev_rows).map(encode, remove_columns=list(dev_rows[0].keys()), num_proc=4)

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        return {
            "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
        }

    targs = TrainingArguments(
        output_dir=out, per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_ratio=0.03, num_train_epochs=args.epochs, max_steps=args.max_steps, bf16=True,
        logging_steps=20, eval_strategy="steps", eval_steps=200, save_strategy="steps", save_steps=200,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        report_to="none", remove_unused_columns=False, dataloader_num_workers=4, seed=args.seed,
        gradient_checkpointing=not args.no_grad_ckpt, gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds, data_collator=collate)
    from transformers.trainer_utils import get_last_checkpoint
    last = get_last_checkpoint(out) if os.path.isdir(out) else None
    print("resuming from:", last)
    trainer.train(resume_from_checkpoint=last)
    final = os.path.join(out, "final")
    model.save_pretrained(final)
    tok.save_pretrained(final)
    with open(os.path.join(final, "train_args.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)
    print(f"adapter -> {final}")


if __name__ == "__main__":
    main()
