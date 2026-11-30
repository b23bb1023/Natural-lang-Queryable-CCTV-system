"""Run an MLX (quantised) translator over a test set, one question at a time; outputs for eval_query.py.

  python scripts/slm_run_mlx.py --mlx models/slm/mlx/lfm25_v2_q8 --tag lfm25_v2_q8_hand2 --data data/qlang/handwritten2.jsonl --per-family 0
"""
import argparse
import json
import os
import resource
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from cctv_memory.qlang.slm import MLXTranslator  # noqa: E402
from slm_run import DATA, ROOT, stratified  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlx", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default=os.path.join(DATA, "test.jsonl"))
    ap.add_argument("--per-family", type=int, default=20)
    args = ap.parse_args()
    recs = stratified(args.data, args.per_family) if args.per_family else [json.loads(l) for l in open(args.data)]
    tr = MLXTranslator(args.mlx)
    tr("warm up")
    lat = []
    out = os.path.join(ROOT, "outputs", "eval_query", f"pred_{args.tag}.jsonl")
    with open(out, "w") as f:
        for r in recs:
            text = tr(r["question"])
            lat.append(tr.last_latency_s)
            f.write(json.dumps({"question": r["question"], "output": text, "latency_s": tr.last_latency_s}) + "\n")
    meta = {"tag": args.tag, "mlx": args.mlx, "n": len(recs), "s_per_question": statistics.mean(lat),
            "latency_ms_p50": round(1000 * statistics.median(lat)), "latency_ms_p95": round(1000 * sorted(lat)[int(0.95 * (len(lat) - 1))]),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)}
    json.dump(meta, open(out.replace(".jsonl", ".meta.json"), "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
