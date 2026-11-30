"""A small language model as the translator of ProgramEngine (question -> query program).

    from cctv_memory.qlang import ProgramEngine
    from cctv_memory.qlang.slm import HFTranslator
    tr = HFTranslator("models/slm/LFM2.5-350M", adapter="models/slm/ft/lfm25")
    engine = ProgramEngine(store, clip, translator="slm+rules", slm=tr)

Greedy decoding constrained to the program's JSON schema (lm-format-enforcer), so the output always parses; the
engine still validates references and falls back to the rule parser if anything is wrong.
"""
import json
import os
import time
from typing import Optional
from .. import paths as _paths

SHORT = "Translate the CCTV question into the JSON query for the video memory. Output only the JSON."


class HFTranslator:
    def __init__(self, model_path: str, adapter: Optional[str] = None, device: Optional[str] = None,
                 constrained: bool = True, max_new_tokens: int = 320):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        try:
            tok = AutoTokenizer.from_pretrained(model_path)
        except ValueError:   # tokenizer class from a newer transformers release: load tokenizer.json directly
            from transformers import PreTrainedTokenizerFast
            cfg = json.load(open(os.path.join(model_path, "tokenizer_config.json")))
            special = {k: cfg[k] for k in ("bos_token", "eos_token", "pad_token", "unk_token") if isinstance(cfg.get(k), str)}
            tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(model_path, "tokenizer.json"), **special)
            jinja = os.path.join(model_path, "chat_template.jinja")
            tok.chat_template = cfg.get("chat_template") or (open(jinja).read() if os.path.exists(jinja) else None)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.tok, self.model = tok, model.to(self.device).eval()
        self.max_new = max_new_tokens
        self.prefix_fn = None
        if constrained:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
            from .schema import json_schema
            self.prefix_fn = build_transformers_prefix_allowed_tokens_fn(tok, JsonSchemaParser(json_schema()))
        self.last_latency_s = None

    def prompt(self, question: str) -> str:
        msgs = [{"role": "system", "content": SHORT}, {"role": "user", "content": question}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def __call__(self, question: str) -> str:
        t0 = time.time()
        enc = self.tok(self.prompt(question), return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False, num_beams=1,
                                      prefix_allowed_tokens_fn=self.prefix_fn, pad_token_id=self.tok.pad_token_id)
        text = self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        self.last_latency_s = time.time() - t0
        return text


ROOT = _paths.ROOT
SLM_DIR = os.path.join(ROOT, "models", "slm")
# LFM2.5-350M + LoRA on the v6 data (v5 + GET_IN / GET_OUT, turns, REVERSE, person pauses, generic objects;
# QUERY_LAYER_DESIGN.md, "Round 3"). v4 / v5 (mlx/lfm25_v4_q8, lfm25_v5_q8) are kept for comparison.
DEFAULT_MLX = os.path.join(SLM_DIR, "mlx", "lfm25_v6_q8")         # 8-bit MLX: ~110-180 ms / question, 381 MB
DEFAULT_BASE = os.path.join(SLM_DIR, "LFM2.5-350M")
DEFAULT_ADAPTER = os.path.join(SLM_DIR, "ft", "lfm25_v6")          # transformers + LoRA (any platform)


def default_translator(device: Optional[str] = None):
    """The fine-tuned translator chosen in the bake-off, on the fastest runtime available here: MLX (Apple
    silicon) if its files exist, else transformers + LoRA; None if neither is on this machine (ProgramEngine then
    keeps using the rule parser)."""
    if os.path.exists(os.path.join(DEFAULT_MLX, "config.json")):
        try:
            return MLXTranslator(DEFAULT_MLX)
        except ImportError:
            pass
    if os.path.exists(os.path.join(DEFAULT_BASE, "config.json")) and \
            os.path.exists(os.path.join(DEFAULT_ADAPTER, "adapter_config.json")):
        return HFTranslator(DEFAULT_BASE, adapter=DEFAULT_ADAPTER, device=device)
    return None


class MLXTranslator:
    """The same fine-tuned translator on Apple's MLX runtime, quantised (8-bit: ~380 MB, 4-bit: ~200 MB).
    Unconstrained greedy decoding: ProgramEngine validates the output and falls back to the rules if needed."""

    def __init__(self, mlx_path: str, max_new_tokens: int = 320):
        from mlx_lm import load

        self.model, self.tok = load(mlx_path)
        self.max_new = max_new_tokens
        self.last_latency_s = None

    def __call__(self, question: str) -> str:
        from mlx_lm import generate

        t0 = time.time()
        msgs = [{"role": "system", "content": SHORT}, {"role": "user", "content": question}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        text = generate(self.model, self.tok, prompt=prompt, max_tokens=self.max_new, verbose=False)
        self.last_latency_s = time.time() - t0
        return text
