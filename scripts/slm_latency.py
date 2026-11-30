"""Single-question latency and memory of a translator, the way the app uses it (one question at a time).

  python scripts/slm_latency.py --model models/slm/LFM2.5-350M --adapter models/slm/ft/lfm25 --device mps
"""
import argparse
import json
import os
import resource
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.qlang import parse_program  # noqa: E402
from cctv_memory.qlang.slm import HFTranslator  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-constrain", action="store_true")
    args = ap.parse_args()
    qs = [json.loads(l)["question"] for l in open(os.path.join(ROOT, "data", "qlang", "handwritten.jsonl"))][:args.n]
    t0 = time.time()
    tr = HFTranslator(args.model, adapter=args.adapter, device=args.device, constrained=not args.no_constrain)
    load_s = time.time() - t0
    tr("warm up")
    lat, valid = [], 0
    for q in qs:
        out = tr(q)
        lat.append(tr.last_latency_s)
        try:
            parse_program(out)
            valid += 1
        except ValueError:
            pass
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # bytes on macOS
    res = {"tag": args.tag or os.path.basename(args.adapter or args.model), "device": tr.device,
           "constrained": not args.no_constrain, "load_s": round(load_s, 1),
           "latency_ms_p50": round(1000 * statistics.median(lat)), "latency_ms_p95": round(1000 * sorted(lat)[int(0.95 * (len(lat) - 1))]),
           "valid": valid / len(qs), "peak_rss_mb": round(rss_mb),
           "params_m": round(sum(p.numel() for p in tr.model.parameters()) / 1e6, 1)}
    os.makedirs(os.path.join(ROOT, "outputs", "eval_query"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "outputs", "eval_query", f"latency_{res['tag']}_{tr.device}.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
