"""Ask the memory through a query program.

  python -m cctv_memory.qlang "who took the bag after the man in black left?"          (rules -> program)
  python -m cctv_memory.qlang --program '{"answer": "show", "entities": [...]}'         (a program, e.g. from an SLM)
  python -m cctv_memory.qlang --show-program "how many cars came in after 5?"          (print the program)
  python -m cctv_memory.qlang --schema                                                  (JSON schema / tool definition)
  python -m cctv_memory.qlang --slm-model models/slm/LFM2.5-350M --adapter models/slm/ft/lfm25 "question"
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.qlang import ProgramEngine, parse_program, rules_translate, tool_definition  # noqa: E402
from cctv_memory import paths as _paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*")
    ap.add_argument("--memory", default=_paths.MEMORY)
    ap.add_argument("--video", default=None)
    ap.add_argument("--program", default=None, help="run this program (JSON) instead of translating the question")
    ap.add_argument("--show-program", action="store_true")
    ap.add_argument("--schema", action="store_true", help="print the tool definition (JSON schema) and exit")
    ap.add_argument("--clip-model", action="store_true", help="load the memory's image-text model (appearance)")
    ap.add_argument("--slm-model", default=None, help="'default' (bake-off winner), an MLX folder, or a HF model folder")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder for --slm-model")
    args = ap.parse_args()
    if args.schema:
        print(json.dumps(tool_definition(), indent=1))
        return
    q = " ".join(args.question)
    source = "rules"
    if args.program:
        p, source = parse_program(args.program), "given"
    elif args.slm_model:
        from cctv_memory.qlang.slm import HFTranslator, MLXTranslator, default_translator
        tr = default_translator() if args.slm_model == "default" else \
            MLXTranslator(args.slm_model) if os.path.exists(os.path.join(args.slm_model, "model.safetensors.index.json"))\
            or "mlx" in args.slm_model else HFTranslator(args.slm_model, adapter=args.adapter)
        try:
            p, source = parse_program(tr(q)), f"slm ({tr.last_latency_s * 1000:.0f} ms)"
        except ValueError as e:
            print("model output invalid, using the rules:", str(e)[:200])
            p = rules_translate(q)
    else:
        p = rules_translate(q)
    print(f"[translator: {source}]")
    if args.show_program or not os.path.exists(os.path.join(args.memory, "memory.db")):
        print(json.dumps(p.model_dump(exclude_none=True, exclude_defaults=True), indent=1))
        if not os.path.exists(os.path.join(args.memory, "memory.db")):
            return
    store = MemoryStore(args.memory)
    clip = None
    if args.clip_model:
        from cctv_memory.appearance import embedder_for
        clip = embedder_for(store)
    eng = ProgramEngine(store, clip)
    t0 = time.time()
    a = eng.executor.answer(q or "(program)", p, video=args.video)
    print(a.text)
    print(f"[{len(a.hits)} hits, {1000 * (time.time() - t0):.0f} ms]")


if __name__ == "__main__":
    main()
