"""Score predictions against the benchmark (standard library only; works for any system).

    python benchmark/tools/evaluate.py --predictions preds.jsonl [--split test] [--out results.json]

Prediction file: one JSON object per line
    {"qid": "...", "answer": <true/false | integer | string | null>, "time": <seconds from the video start | null>}
- yes/no questions: "answer" is true or false. "time" (optional) is where the evidence is; it is used for the
  grounded score.
- count questions: "answer" is an integer.
- timestamp questions: "time" (or a numeric "answer") is the moment, in seconds from the start of the video (or of
  its segment, when the video entry has one).
- label questions: "answer" is a free-text name ("lynx"); any accepted name counts.
A missing prediction, a null answer or an abstention ({"abstain": true}) is wrong; abstentions are counted
separately, so a system that says "cannot tell" is distinguishable from one that guesses.

Scores
- accuracy per question (counts: within the question's tolerance; exact count accuracy is reported too);
- grounded accuracy for yes/no questions whose answer is yes: right answer AND "time" inside an evidence window;
- breakdowns by task, capability, source, answer type and recording condition;
- headline: accuracy, and the macro average over the four categories (objects, animals, vehicles, people), each
  category weighing the same whatever its question count. Timing questions (questions_timing.jsonl) are scored
  separately: --questions benchmark/data/questions_timing.jsonl.

Wording variants (--variant): 'original' (reference), 'natural' and 'vague' (checked rewrites in
data/paraphrases.jsonl; prediction qids are "<qid>::<variant>::<k>", see expand()).
"""
import argparse
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_Q = os.path.join(HERE, "..", "data", "questions.jsonl")
DEFAULT_P = os.path.join(HERE, "..", "data", "paraphrases.jsonl")
TIME_TOL_S = 2.0
CONDITION_KEYS = ("setting", "sensor", "viewpoint", "camera_motion")


def expand(questions, paraphrase_path=DEFAULT_P, variant="original"):
    """The question set for one wording variant. 'original' is the reference wording; 'natural' and 'vague' use the
    checked rewrites in paraphrases.jsonl, with qid "<qid>::<variant>::<k>" and the original's answer."""
    if variant == "original":
        return list(questions)
    by = {q["qid"]: q for q in questions}
    out, k = [], {}
    for line in open(paraphrase_path):
        p = json.loads(line)
        if p["style"] != variant or p["qid"] not in by:
            continue
        k[p["qid"]] = k.get(p["qid"], -1) + 1
        q = dict(by[p["qid"]])
        q.update(qid=f"{p['qid']}::{variant}::{k[p['qid']]}", question=p["paraphrase"], original_qid=p["qid"])
        out.append(q)
    return out


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z ]", " ", str(s).lower()).strip()
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in s.split())


def _in_windows(t, windows, tol=TIME_TOL_S) -> bool:
    return t is not None and any(lo - tol <= float(t) <= hi + tol for lo, hi in windows)


def grade(q: dict, p: dict):
    """(correct, exact_or_None, grounded_or_None) for one question and its prediction (p may be {})."""
    at, gt = q["answer_type"], q["answer"]
    ans, t = p.get("answer"), p.get("time")
    if p.get("abstain"):
        ans = t = None
    if at == "yesno":
        ok = isinstance(ans, bool) and ans == gt
        grounded = None
        if gt is True and q.get("evidence"):
            grounded = ok and _in_windows(t, q["evidence"])
        return ok, None, grounded
    if at == "count":
        try:
            n = int(round(float(ans)))
        except (TypeError, ValueError):
            return False, False, None
        return abs(n - gt) <= q.get("tolerance", 0), n == gt, None
    if at == "timestamp":
        if t is None and isinstance(ans, (int, float)) and not isinstance(ans, bool):
            t = ans
        return _in_windows(t, gt["windows"]), None, None
    if at == "label":
        if not ans:
            return False, None, None
        a = _norm(ans)
        acc = {_norm(x) for x in gt}
        return a in acc or any(x in a.split() or x == a for x in acc) or any(x in a for x in acc if " " in x), None, None
    raise ValueError(f"unknown answer type {at}")


def evaluate(questions, preds):
    groups = defaultdict(lambda: {"n": 0, "correct": 0})
    exact = {"n": 0, "correct": 0}
    grounded = {"n": 0, "correct": 0}
    per_q = []
    for q in questions:
        p = preds.get(q["qid"], {})
        ok, ex, gr = grade(q, p)
        per_q.append({"qid": q["qid"], "correct": ok})
        c = q["conditions"]
        keys = [("all", "all"), ("category", q.get("category", "n/a")), ("task", q["task"]),
                ("capability", q["capability"]), ("source", c["source"]),
                ("answer_type", q["answer_type"])] + [(k, c.get(k, "n/a")) for k in CONDITION_KEYS]
        for k in keys:
            groups[k]["n"] += 1
            groups[k]["correct"] += int(ok)
        if ex is not None:
            exact["n"] += 1
            exact["correct"] += int(ex)
        if gr is not None:
            grounded["n"] += 1
            grounded["correct"] += int(gr)
    acc = lambda g: round(g["correct"] / g["n"], 4) if g["n"] else None  # noqa: E731
    out = defaultdict(dict)
    for (k, v), g in sorted(groups.items()):
        out[k][v] = {"n": g["n"], "accuracy": acc(g)}
    caps = [x["accuracy"] for x in out["category"].values()]
    summary = {"questions": len(questions), "answered": sum(1 for q in questions if q["qid"] in preds),
               "abstained": sum(1 for q in questions if preds.get(q["qid"], {}).get("abstain")),
               "accuracy": out["all"]["all"]["accuracy"], "category_macro": round(sum(caps) / len(caps), 4) if caps else None,
               "count_exact_accuracy": acc(exact), "grounded_yes_accuracy": acc(grounded),
               "grounded_yes_n": grounded["n"]}
    return {"summary": summary, "breakdown": out, "per_question": per_q}


def markdown(res) -> str:
    s = res["summary"]
    lines = [f"**Accuracy {s['accuracy']:.3f}**, category macro {s['category_macro']:.3f}, exact counts "
             f"{s['count_exact_accuracy']}, grounded yes {s['grounded_yes_accuracy']} (n={s['grounded_yes_n']}); "
             f"{s['answered']}/{s['questions']} answered, {s['abstained']} abstained", ""]
    for k in ("category", "task", "capability", "source", "answer_type") + CONDITION_KEYS:
        lines += [f"| {k} | n | accuracy |", "|---|---|---|"]
        for v, g in sorted(res["breakdown"][k].items(), key=lambda kv: -kv[1]["n"]):
            lines.append(f"| {v} | {g['n']} | {g['accuracy']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=DEFAULT_Q)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--split", default="test", choices=("test", "dev", "all"))
    ap.add_argument("--variant", default="original", choices=("original", "natural", "vague"),
                    help="wording to score: the reference questions or the checked rewrites")
    ap.add_argument("--paraphrases", default=DEFAULT_P)
    ap.add_argument("--exclude-capability", nargs="*", default=[],
                    help="score a subset without these capabilities (e.g. posture falls)")
    ap.add_argument("--out", default=None, help="write the full result JSON here")
    args = ap.parse_args()
    qs = [json.loads(l) for l in open(args.questions) if l.strip()]
    if args.split != "all":
        qs = [q for q in qs if q["split"] == args.split]
    qs = [q for q in qs if q["capability"] not in set(args.exclude_capability)]
    qs = expand(qs, args.paraphrases, args.variant)
    preds = {}
    for l in open(args.predictions):
        if l.strip():
            p = json.loads(l)
            preds[p["qid"]] = p
    res = evaluate(qs, preds)
    print(markdown(res))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
