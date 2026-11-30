"""Query-translator bake-off report (markdown) from outputs/eval_query/*.json.

  python scripts/slm_report.py            -> prints and writes outputs/eval_query/REPORT.md
"""
import json
import os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
D = os.path.join(ROOT, "outputs", "eval_query")
HARD = ("motion", "relation", "unsupported", "relative")


def J(name):
    p = os.path.join(D, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def M(tag):
    p = os.path.join(D, f"pred_{tag}.meta.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def hard(d):
    v = [d["by_family"][f]["execution"] for f in HARD if f in d["by_family"]]
    return sum(v) / len(v) if v else None


def table_a():
    rows = [("Rule parser (today)", "rules_subset", "rules_hand"),
            ("LFM2.5-350M few-shot", "lfm25_fewshot", "lfm25_fewshot_hand"),
            ("Granite-4.0-350M few-shot", "granite_fewshot", "granite_fewshot_hand"),
            ("LFM2.5-350M fine-tuned", "lfm25_ft", "lfm25_ft_hand"),
            ("Granite-4.0-350M fine-tuned", "granite_ft", "granite_ft_hand"),
            ("Qwen2.5-0.5B fine-tuned", "qwen05_ft", "qwen05_ft_hand"),
            ("SmolLM2-360M fine-tuned", "smollm2_ft", "smollm2_ft_hand")]
    out = ["| Translator | Valid | Exact program | **Same answer** | Hard families | Held-out patterns | Hand-written 1 |",
           "|---|---|---|---|---|---|---|"]
    for name, t, h in rows:
        d, hh = J(t), J(h)
        if d is None:
            continue
        out.append(f"| {name} | {f2(d['valid'])} | {f2(d['exact'])} | **{f2(d['execution'])}** | {f2(hard(d))} | "
                   f"{f2(d['held_out_templates']['execution'])} | {f2(hh['execution'] if hh else None)} |")
    return "\n".join(out)


def table_b():
    rows = [("Rule parser", "rules_v2", "rules_hand2", "rules_hand"),
            ("LFM2.5-350M fine-tuned (v2 data)", "lfm25_v2ft_v2", "lfm25_v2ft_hand2", "lfm25_v2ft_hand"),
            ("Granite-4.0-350M fine-tuned (v2 data)", "granite_v2ft_v2", "granite_v2ft_hand2", "granite_v2ft_hand")]
    out = ["| Translator | Same answer (v2 test, 322) | Exact program | Held-out patterns | **Hand-written 2 (clean, 30)** | Hand-written 1 (30) |",
           "|---|---|---|---|---|---|"]
    for name, t, h2, h1 in rows:
        d, a, b = J(t), J(h2), J(h1)
        if d is None:
            continue
        out.append(f"| {name} | **{f2(d['execution'])}** | {f2(d['exact'])} | {f2(d['held_out_templates']['execution'])} | "
                   f"**{f2(a['execution'] if a else None)}** | {f2(b['execution'] if b else None)} |")
    return "\n".join(out)


def table_c():
    rows = [("transformers, fp32, GPU (MPS), JSON-constrained", "latency_lfm25_v2_mps", "lfm25_v2ft_v2", "lfm25_v2ft_hand2", "1,400 MB"),
            ("transformers, fp32, CPU, JSON-constrained", "latency_lfm25_v2_cpu", "lfm25_v2ft_v2", "lfm25_v2ft_hand2", "1,400 MB"),
            ("MLX 8-bit, GPU", "pred_lfm25_v2_q8_v2.meta", "lfm25_v2_q8_v2", "lfm25_v2_q8_hand2", "381 MB"),
            ("MLX 4-bit, GPU", "pred_lfm25_v2_q4_v2.meta", "lfm25_v2_q4_v2", "lfm25_v2_q4_hand2", "204 MB"),
            ("Granite-4.0-350M (v2), MLX 8-bit, GPU", "pred_granite_v2_q8_v2.meta", "granite_v2_q8_v2", "granite_v2_q8_hand2", "~380 MB")]
    out = ["| Runtime (LFM2.5-350M v2 unless named) | Latency p50 / p95 (one question) | Peak RAM | Weights | Valid | Same answer, strict / with rules fallback (v2 test) | Hand-written 2 (strict / fallback) |",
           "|---|---|---|---|---|---|---|"]
    for name, lat, t, h2, size in rows:
        L, d, a = J(lat), J(t), J(h2)
        if L is None or d is None:
            continue
        out.append(f"| {name} | {L['latency_ms_p50']} / {L['latency_ms_p95']} ms | {L.get('peak_rss_mb', '-')} MB | {size} | "
                   f"{f2(d['valid'])} | {f2(d['execution'])} / {f2(d['execution_with_fallback'])} | "
                   f"{f2(a['execution'])} / {f2(a['execution_with_fallback'])} |")
    return "\n".join(out)


def families():
    tags = ["rules_v2", "lfm25_v2ft_v2", "granite_v2ft_v2", "lfm25_v2_q8_v2"]
    ds = {t: J(t) for t in tags if J(t)}
    fams = sorted({f for d in ds.values() for f in d["by_family"]})
    out = ["| v2 test, same answer | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
    for t, d in ds.items():
        out.append(f"| {t} | " + " | ".join(f2(d['by_family'][f]['execution']) if f in d["by_family"] else "-" for f in fams) + " |")
    return "\n".join(out)


def main():
    md = ("## A. Bake-off: four models, same training data (v1) and budget (LoRA, 150 steps x 16 examples)\n\n"
          "238-question stratified test set (25 per family) + 30 hand-written questions. 'Same answer' = the program run on the "
          "memories gives the same answer as the gold program (strict: invalid output = wrong).\n\n" + table_a() +
          "\n\n## B. Better training data (generator v2), the two best models (LoRA, 250 steps)\n\n" + table_b() +
          "\n\n## C. Deployment of the winner\n\n" + table_c() + "\n\n## D. By question family\n\n" + families() + "\n")
    open(os.path.join(D, "REPORT.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
