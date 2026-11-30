"""Readable list of every question (and what was left out), for review.

    python benchmark/tools/make_review.py [--predictions baselines/<system>/predictions.jsonl]

Writes benchmark/data/QUESTIONS.md. With --predictions, each question also shows that system's answer and whether
it was right.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def show_answer(q):
    a, at = q["answer"], q["answer_type"]
    if at == "yesno":
        return "yes" if a else "no"
    if at == "count":
        return f"{a}" + (f" (±{q['tolerance']})" if q.get("tolerance") else "")
    if at == "timestamp":
        return " or ".join(f"{mmss(lo)}–{mmss(hi)}" for lo, hi in a["windows"][:3])
    return " / ".join(a[:4])


def show_pred(q, p):
    if not p:
        return "—"
    a, t = p.get("answer"), p.get("time")
    if q["answer_type"] == "yesno":
        s = "yes" if a is True else "no" if a is False else "—"
    elif q["answer_type"] == "timestamp":
        s = mmss(t) if t is not None else "none"
    else:
        s = str(a)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=None)
    args = ap.parse_args()
    import sys
    sys.path.insert(0, HERE)
    from evaluate import grade
    videos = {v["video_id"]: v for v in map(json.loads, open(os.path.join(DATA, "videos.jsonl")))}
    qs = [json.loads(l) for l in open(os.path.join(DATA, "questions.jsonl"))]
    excl = []
    tpath = os.path.join(DATA, "questions_timing.jsonl")
    qs = qs + ([json.loads(l) for l in open(tpath)] if os.path.exists(tpath) else [])
    preds = {}
    if args.predictions:
        preds = {p["qid"]: p for p in map(json.loads, open(args.predictions))}
    by_video = defaultdict(list)
    for q in qs:
        by_video[q["video_id"]].append(q)
    n_t = sum(q["answer_type"] == "timestamp" for q in qs)
    lines = [f"# Benchmark questions ({len(qs) - n_t} main + {n_t} timing)", ""]
    if preds:
        ok = [grade(q, preds.get(q["qid"], {}))[0] for q in qs]
        lines += [f"System answers from `{os.path.relpath(args.predictions, os.path.join(HERE, '..'))}`: "
                  f"{sum(ok)} of {len(qs)} right (all splits). ✔ right, ✘ wrong.", ""]
    lines += ["Times are minutes:seconds from the start of the video (or of its labelled segment).", ""]
    order = ["MEVA", "UrbanTracker", "CAVIAR", "PIROPO", "Mall", "GMDCSA-24", "Wikimedia Commons"]
    for src in order:
        vids = [v for v in by_video if videos[v]["source"] == src]
        if not vids:
            continue
        lines += [f"## {src} ({sum(len(by_video[v]) for v in vids)} questions, {len(vids)} videos)", ""]
        for vid in sorted(vids):
            v = videos[vid]
            c = v["conditions"]
            lines += [f"### {vid}  ·  {v['split']}  ·  {c['resolution']}, {c['setting']}, {c.get('viewpoint')}"
                      + (f", {c['lighting']}" if c.get("lighting") else "") + f", {v['duration_s']:.0f} s"
                      + (f", starts {v['start_time'][11:19]}" if not v.get("start_time_synthetic") else ""), ""]
            head = "| # | Question | Answer |" + (" System | |" if preds else "")
            lines += [head, "|---|---|---|" + ("---|---|" if preds else "")]
            for q in by_video[vid]:
                row = f"| {q['qid'].rsplit('-', 1)[-1]} | {q['question']} | {show_answer(q)} |"
                if preds:
                    p = preds.get(q["qid"], {})
                    row += f" {show_pred(q, p)} | {'✔' if grade(q, p)[0] else '✘'} |"
                lines.append(row)
            lines.append("")
    if excl:
        lines += ["## Left out", "", "| Reason | Questions | Example |", "|---|---|---|"]
        reasons = Counter(e["excluded_because"] for e in excl)
        for r, n in reasons.most_common():
            ex = next(e for e in excl if e["excluded_because"] == r)
            lines.append(f"| {r} | {n} | {ex['question']} |")
        labs = Counter(e["provenance"].get("label") for e in excl if "scope" in e["excluded_because"])
        lines += ["", "Out-of-scope activities removed: " + ", ".join(f"{k} ({n})" for k, n in labs.most_common()), ""]
    open(os.path.join(DATA, "QUESTIONS.md"), "w").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(DATA, "QUESTIONS.md"), len(lines), "lines")


if __name__ == "__main__":
    main()
