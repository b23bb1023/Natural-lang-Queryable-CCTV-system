"""Merge a LoRA adapter into its base model and convert the result to quantised MLX (Apple silicon runtime).

  python scripts/slm_export_mlx.py --base models/slm/LFM2.5-350M --adapter models/slm/ft/lfm25_v3 \
         --name lfm25_v3 --bits 4 8

Writes models/slm/merged/<name>/ (fp16 safetensors) and models/slm/mlx/<name>_q<bits>/. Refuses to overwrite an
existing MLX folder unless --force (the deployed default is one of them).
"""
import argparse
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from slm_run import load  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SLM = os.path.join(ROOT, "models", "slm")
# tokenizer_config fields written by transformers 5 that older loaders (and mlx-lm) reject
NEW_FIELDS = ("extra_special_tokens", "model_specific_special_tokens", "backend", "is_local")


def size_mb(d: str) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) // 1_000_000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bits", type=int, nargs="+", default=[4])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dsts = {b: os.path.join(SLM, "mlx", f"{args.name}_q{b}") for b in args.bits}
    for d in dsts.values():
        if os.path.exists(d) and not args.force:
            sys.exit(f"{d} exists (use --force to replace it)")
    out = os.path.join(SLM, "merged", args.name)
    tok, model = load(args.base, args.adapter, device="cpu")       # merges the LoRA weights into the base
    model = model.to(torch.float16)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    for f in ("tokenizer.json", "chat_template.jinja", "generation_config.json"):
        if os.path.exists(os.path.join(args.base, f)):
            shutil.copy(os.path.join(args.base, f), out)
    cfg = json.load(open(os.path.join(args.base, "tokenizer_config.json")))
    cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    for k in NEW_FIELDS:
        cfg.pop(k, None)
    json.dump(cfg, open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)
    print("merged ->", out, size_mb(out), "MB", flush=True)

    from mlx_lm import convert
    for b, dst in dsts.items():
        if os.path.exists(dst):
            shutil.rmtree(dst)
        convert(out, mlx_path=dst, quantize=True, q_bits=b, q_group_size=64)
        print(f"q{b} ->", dst, size_mb(dst), "MB", flush=True)


if __name__ == "__main__":
    main()
