"""Sanity checks on the released files (run before every release).

    python benchmark/tools/validate.py
"""
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
TASK_TYPES = {"existence": {"yesno"}, "counting": {"count"}, "event_occurrence": {"yesno"},
              "event_counting": {"count"}, "temporal_localization": {"timestamp"}, "recognition": {"label"}}


def main():
    videos = {v["video_id"]: v for v in map(json.loads, open(os.path.join(DATA, "videos.jsonl")))}
    qs = [json.loads(l) for l in open(os.path.join(DATA, "questions.jsonl"))]
    timing_path = os.path.join(DATA, "questions_timing.jsonl")
    timing = [json.loads(l) for l in open(timing_path)] if os.path.exists(timing_path) else []
    main_ids = {q["qid"] for q in qs}
    qs = qs + timing
    errors = []
    err = errors.append
    ids = Counter(q["qid"] for q in qs)
    for k, n in ids.items():
        if n > 1:
            err(f"duplicate qid {k}")
    seen = defaultdict(set)
    for q in qs:
        v = videos.get(q["video_id"])
        if v is None:
            err(f"{q['qid']}: unknown video"); continue
        if q["split"] != v["split"]:
            err(f"{q['qid']}: split differs from its video")
        if q["answer_type"] not in TASK_TYPES[q["task"]]:
            err(f"{q['qid']}: task {q['task']} with answer type {q['answer_type']}")
        dur = v["duration_s"] + 0.5
        spans = list(q["evidence"]) + (q["answer"]["windows"] if q["answer_type"] == "timestamp" else [])
        for lo, hi in spans:
            if not (-0.5 <= lo <= hi <= dur + 2.5):
                err(f"{q['qid']}: span {lo}-{hi} outside the video (0-{dur:.1f} s)")
        if q["answer_type"] == "yesno" and q["answer"] is True and not q["evidence"] and q["provenance"]["label_quality"] != "title":
            err(f"{q['qid']}: yes answer without evidence")
        if q["answer_type"] == "count" and (not isinstance(q["answer"], int) or q["answer"] < 0):
            err(f"{q['qid']}: bad count")
        if q["answer_type"] == "timestamp" and not q["answer"]["windows"]:
            err(f"{q['qid']}: no timestamp window")
        key = q["question"].strip().lower()
        if key in seen[q["video_id"]]:
            err(f"{q['qid']}: same question twice for one video: {q['question']}")
        seen[q["video_id"]].add(key)
    if any(q["answer_type"] == "timestamp" for q in qs if q["qid"] in main_ids):
        err("timestamp questions in the main set (they belong in questions_timing.jsonl)")
    if any(q.get("category") not in ("objects", "animals", "vehicles", "people") for q in qs):
        err("question without one of the four categories")
    yn = Counter(q["answer"] for q in qs if q["answer_type"] == "yesno" and q["qid"] in main_ids)
    print(f"{len(main_ids)} questions (+{len(timing)} timing), {len(videos)} videos, yes/no balance {dict(yn)}")
    for e in errors[:50]:
        print("ERROR", e)
    if errors:
        sys.exit(f"{len(errors)} error(s)")
    print("all checks passed")


if __name__ == "__main__":
    main()
