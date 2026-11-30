"""Run a small language model as the question -> query-program translator and save its outputs.

  python scripts/slm_run.py --model models/slm/LFM2.5-350M --tag lfm25_fewshot              (few-shot prompt)
  python scripts/slm_run.py --model models/slm/LFM2.5-350M --adapter models/slm/ft/lfm25 --tag lfm25_ft
  python scripts/eval_query.py --predictions outputs/eval_query/pred_lfm25_fewshot.jsonl     (score them)

Decoding is greedy and, by default, constrained to the program's JSON schema (lm-format-enforcer), so every
output parses; what is measured is meaning. Generation is batched (left padding).
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.qlang import json_schema  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.path.join(ROOT, "data", "qlang")

GUIDE = """You translate questions about CCTV footage into a JSON query for a video memory. Never answer the question.
JSON fields:
- answer: when | who | count | where | yesno | show | list
- entities: list of {var: "A","B",...; kind: person|vehicle|animal|object|any; label: noun (bag, car, dog...);
  appearance: what it looks like (free text); colors: [colour words]; motion: {ran: true/false,
  heading: toward_camera|away_from_camera|left|right|stayed, min_speed_mps, stationary: true/false}}
- events: list of {var: "e1",...; type: ENTER|EXIT|APPEAR|DISAPPEAR|MOVE|ABANDON|LOITER|SEEN|ANY;
  subject: entity var (the object for object events); actor: person var who did it}
  APPEAR = object put down / left; DISAPPEAR = object taken / picked up / stolen; ABANDON = left unattended;
  ENTER / EXIT = person, vehicle or animal arrives / leaves; SEEN = was there
- relations: list of {type: met|walked_together|approached|separated; a; b}
- order: list of {event; when: after|before|during; anchor: event var}
- time: {kind: last (seconds) | clock (start, end as HH:MM:SS, 24 h; ampm_unknown if no am/pm) | day_part (part)}
- target: the var the answer is about; ordinal: {of: var, n: 1 first, 2 second, -1 last}
- unsupported: conditions video cannot show (emotions, speech, names, intentions)
'me' or 'the camera' = the camera. Output only the JSON."""

from cctv_memory.qlang.slm import SHORT  # noqa: E402  (the prompt the fine-tunes are trained and served with)


def few_shot_examples(k_per_family: int = 1, seed: int = 0):
    recs = [json.loads(l) for l in open(os.path.join(DATA, "train.jsonl"))]
    rng = random.Random(seed)
    by = {}
    for r in recs:
        by.setdefault(r["family"], []).append(r)
    out = []
    for fam in sorted(by):
        out += rng.sample(by[fam], k_per_family)
    return out


def stratified(path: str, per_family: int, seed: int = 0):
    recs = [json.loads(l) for l in open(path)]
    rng = random.Random(seed)
    by = {}
    for r in recs:
        by.setdefault(r["family"], []).append(r)
    out = []
    for fam in sorted(by):
        xs = by[fam][:]
        rng.shuffle(xs)
        out += xs[:per_family]
    return out


def messages_for(question: str, mode: str, shots):
    if mode == "finetuned":
        return [{"role": "system", "content": SHORT}, {"role": "user", "content": question}]
    msgs = [{"role": "system", "content": GUIDE}]
    for s in shots:
        msgs.append({"role": "user", "content": s["question"]})
        msgs.append({"role": "assistant", "content": json.dumps(s["program"], separators=(",", ":"))})
    msgs.append({"role": "user", "content": question})
    return msgs


def render(tok, msgs):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:   # no chat template: plain format
        s = ""
        for m in msgs:
            s += f"{m['role'].upper()}: {m['content']}\n"
        return s + "ASSISTANT:"


def load(model_path: str, adapter: str = None, device: str = "mps"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_path)
    except ValueError:   # tokenizer class from a newer transformers (e.g. 'TokenizersBackend'): load tokenizer.json
        from transformers import PreTrainedTokenizerFast
        cfg = json.load(open(os.path.join(model_path, "tokenizer_config.json")))
        special = {k: cfg[k] for k in ("bos_token", "eos_token", "pad_token", "unk_token") if isinstance(cfg.get(k), str)}
        tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(model_path, "tokenizer.json"), **special)
        tmpl = cfg.get("chat_template")
        jinja = os.path.join(model_path, "chat_template.jinja")
        if tmpl is None and os.path.exists(jinja):
            tmpl = open(jinja).read()
        tok.chat_template = tmpl
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.to(device).eval()
    return tok, model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder (from slm_finetune.py)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default=os.path.join(DATA, "test.jsonl"))
    ap.add_argument("--per-family", type=int, default=25, help="stratified sample size per question family (0 = all)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--no-constrain", action="store_true")
    ap.add_argument("--shots", type=int, default=1, help="few-shot examples per family (few-shot mode)")
    args = ap.parse_args()

    mode = "finetuned" if args.adapter else "fewshot"
    recs = stratified(args.data, args.per_family) if args.per_family else [json.loads(l) for l in open(args.data)]
    shots = few_shot_examples(args.shots) if mode == "fewshot" else []
    t_load = time.time()
    tok, model = load(args.model, args.adapter, args.device)
    t_load = time.time() - t_load
    prefix_fn = None
    if not args.no_constrain:
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        prefix_fn = build_transformers_prefix_allowed_tokens_fn(tok, JsonSchemaParser(json_schema()))
    out_path = os.path.join(ROOT, "outputs", "eval_query", f"pred_{args.tag}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n_tok = 0
    t0 = time.time()
    with open(out_path, "w") as f:
        for i in range(0, len(recs), args.batch):
            batch = recs[i:i + args.batch]
            prompts = [render(tok, messages_for(r["question"], mode, shots)) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(args.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            tb = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, num_beams=1,
                                     prefix_allowed_tokens_fn=prefix_fn, pad_token_id=tok.pad_token_id)
            dt = (time.time() - tb) / len(batch)
            outs = gen[:, enc["input_ids"].shape[1]:]
            for r, o in zip(batch, outs):
                text = tok.decode(o, skip_special_tokens=True)
                n_tok += int((o != tok.pad_token_id).sum())
                f.write(json.dumps({"question": r["question"], "output": text, "latency_s": dt}) + "\n")
            print(f"\r{args.tag}: {min(i + args.batch, len(recs))}/{len(recs)} "
                  f"({(time.time() - t0) / min(i + args.batch, len(recs)):.2f} s/question)", end="", flush=True)
    print()
    meta = {"tag": args.tag, "model": args.model, "adapter": args.adapter, "mode": mode, "n": len(recs),
            "constrained": prefix_fn is not None, "load_s": round(t_load, 1), "s_per_question": (time.time() - t0) / len(recs),
            "tokens_per_question": n_tok / len(recs), "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
            "device": args.device, "batch": args.batch}
    json.dump(meta, open(out_path.replace(".jsonl", ".meta.json"), "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
