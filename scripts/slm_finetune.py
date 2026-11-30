"""LoRA fine-tuning of a small language model as the question -> query-program translator.

  python scripts/slm_finetune.py --model models/slm/LFM2.5-350M --out models/slm/ft/lfm25 --epochs 2

Training pairs come from data/qlang/train.jsonl (generated, correct by construction; validation on val.jsonl).
The prompt is the short instruction + question (no schema, no examples: the format is learned), the loss is on the
JSON answer only. LoRA on every linear layer of the model (peft 'all-linear'). Runs on Apple-silicon MPS.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from slm_run import DATA, load, messages_for, render  # noqa: E402


def encode(tok, rec, max_len):
    prompt = render(tok, messages_for(rec["question"], "finetuned", []))
    answer = json.dumps(rec["program"], separators=(",", ":"))
    eos = tok.eos_token or ""
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer + eos, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:max_len]
    labels = ([-100] * len(p_ids) + a_ids)[:max_len]
    return ids, labels


def batches(items, bs, pad_id, shuffle, rng):
    """Length-bucketed batches (little padding); bucket order shuffled for training."""
    idx = sorted(range(len(items)), key=lambda j: len(items[j][0]))
    groups = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        chunk = [items[j] for j in g]
        L = max(len(x[0]) for x in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        lab = torch.full((len(chunk), L), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for k, (a, b) in enumerate(chunk):   # right padding for training
            ids[k, :len(a)] = torch.tensor(a)
            lab[k, :len(b)] = torch.tensor(b)
            att[k, :len(a)] = 1
        yield ids, lab, att


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--bs", type=int, default=8, help="micro-batch")
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation (effective batch = bs * accum)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = epochs)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0, help="use only this many training pairs (0 = all)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default=DATA, help="folder with train.jsonl / val.jsonl")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    from peft import LoraConfig, get_peft_model

    tok, model = load(args.model, device="cpu")
    tok.padding_side = "right"
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.to(args.device)
    model.print_trainable_parameters()
    train = [json.loads(l) for l in open(os.path.join(args.data_dir, "train.jsonl"))]
    val = [json.loads(l) for l in open(os.path.join(args.data_dir, "val.jsonl"))][:200]
    if args.limit:
        train = train[:args.limit]
    tr = [encode(tok, r, args.max_len) for r in train]
    va = [encode(tok, r, args.max_len) for r in val]
    steps_per_epoch = math.ceil(len(tr) / (args.bs * args.accum))
    total = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / max(total, 1)))))
    log = []

    def evaluate():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ids, lab, att in batches(va, args.bs, tok.pad_token_id, False, rng):
                out = model(input_ids=ids.to(args.device), attention_mask=att.to(args.device), labels=lab.to(args.device))
                tot += float(out.loss) * ids.shape[0]
                n += ids.shape[0]
        model.train()
        return tot / max(n, 1)

    model.train()
    step, micro, t0 = 0, 0, time.time()
    os.makedirs(args.out, exist_ok=True)
    while step < total:
        for ids, lab, att in batches(tr, args.bs, tok.pad_token_id, True, rng):
            out = model(input_ids=ids.to(args.device), attention_mask=att.to(args.device), labels=lab.to(args.device))
            (out.loss / args.accum).backward()
            micro += 1
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if args.device == "mps" and step % 10 == 0:
                torch.mps.empty_cache()   # keeps unified memory from growing into swap
            if step % 20 == 0 or step == total:
                el = time.time() - t0
                print(f"step {step}/{total} loss {float(out.loss.detach()):.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{el / step:.2f} s/step", flush=True)
                log.append({"step": step, "loss": float(out.loss.detach()), "elapsed_s": el})
            if step % 50 == 0 or step == total:
                vl = evaluate()
                print(f"  val loss {vl:.4f}", flush=True)
                log.append({"step": step, "val_loss": vl})
                model.save_pretrained(args.out)   # checkpoint
            if step >= total:
                break
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    json.dump({"model": args.model, "args": vars(args), "train_pairs": len(tr), "steps": total,
               "train_seconds": time.time() - t0, "log": log}, open(os.path.join(args.out, "train_log.json"), "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
