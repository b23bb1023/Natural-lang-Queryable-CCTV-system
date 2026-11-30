"""Evaluate a question -> program translator (rules, or a small language model).

  python -m cctv_memory.qlang.datagen --out data/qlang                   (make the data once)
  python scripts/eval_query.py --data data/qlang/test.jsonl              (rules baseline)
  python scripts/eval_query.py --slm my_slm.py:translate                    (any function question -> JSON text)

Reports: validity (parsable, schema-valid), exact program match (variable-free), per-field accuracy, execution
accuracy (same answer as the gold program on copies of the memories), latency. Writes outputs/eval_query/<tag>.json.
"""
import argparse
import importlib.util
import json
import os
import shutil
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.qlang import ProgramExecutor, parse_program, rules_translate  # noqa: E402
from cctv_memory.qlang.compare import FIELDS, compare  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def load_slm(spec: str):
    path, fn = spec.rsplit(":", 1)
    mod_spec = importlib.util.spec_from_file_location("slm_under_test", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn)


def answer_key(a):
    return (a.count, a.yes, tuple(sorted((h.video_id, h.event_id if h.event_id is not None else -1, h.entity_id or -1)
                                         for h in a.hits)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "qlang", "test.jsonl"))
    ap.add_argument("--slm", default=None, help="path.py:function  (question -> program JSON / dict)")
    ap.add_argument("--predictions", default=None, help="score saved outputs (slm_run.py): only those questions")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--memories", nargs="*", default=[os.path.join(ROOT, "memory_external"), os.path.join(ROOT, "memory")])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-repair", action="store_true", help="score raw outputs (no repair of broken JSON / enums)")
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.data)]
    saved = None
    if args.predictions:   # outputs produced elsewhere (batched model runs): score exactly those questions
        saved = {}
        for l in open(args.predictions):
            d = json.loads(l)
            saved[d["question"]] = d
        recs = [r for r in recs if r["question"] in saved]
    if args.limit:
        recs = recs[:args.limit]
    if saved is not None:
        def translate(q):
            return saved[q]["output"]
    else:
        translate = load_slm(args.slm) if args.slm else rules_translate
    tag = args.tag or (os.path.basename(args.predictions)[5:-6] if args.predictions else
                       "rules" if not args.slm else os.path.splitext(os.path.basename(args.slm.split(":")[0]))[0])

    tmp = tempfile.mkdtemp()
    execs = []
    for m in args.memories:   # work on copies: the store may migrate its schema when opened
        if os.path.exists(os.path.join(m, "memory.db")):
            d = os.path.join(tmp, os.path.basename(os.path.normpath(m)))
            os.makedirs(d)
            shutil.copyfile(os.path.join(m, "memory.db"), os.path.join(d, "memory.db"))
            execs.append(ProgramExecutor(MemoryStore(d)))

    n = len(recs)
    valid = valid_raw = exact = exec_ok = exec_n = exec_fb = 0
    field_ok = {f: 0 for f in FIELDS}
    lat, by_family, failures = [], {}, []
    from cctv_memory.qlang.datagen import TEST_ONLY_TEMPLATES
    held = {"n": 0, "exact": 0, "exec": 0}   # question patterns that never appear in training
    for r in recs:
        gold = parse_program(r["program"])
        t0 = time.time()
        try:
            out = translate(r["question"])
            if hasattr(out, "entities"):
                pred = out
                valid_raw += 1
            else:
                try:
                    parse_program(out, repair_output=False)
                    valid_raw += 1
                except ValueError:
                    pass
                pred = parse_program(out, repair_output=not args.no_repair)
            ok = True
        except Exception as e:
            pred, ok = None, False
            err = str(e)[:200]
        lat.append(saved[r["question"]]["latency_s"] if saved is not None else time.time() - t0)
        fam = by_family.setdefault(r["family"], {"n": 0, "exact": 0, "exec": 0, "exec_n": 0})
        fam["n"] += 1
        if not ok:
            failures.append({"question": r["question"], "error": err})
            fb = rules_translate(r["question"])   # what the engine does with an invalid model output
            exec_fb += all(answer_key(x.answer("", fb)) == answer_key(x.answer("", gold)) for x in execs) if execs else 0
            if r.get("template") in TEST_ONLY_TEMPLATES:
                held["n"] += 1
            continue
        valid += 1
        ex, per = compare(pred, gold)
        exact += ex
        fam["exact"] += ex
        for f in FIELDS:
            field_ok[f] += per[f]
        same = True
        for ex_ in execs:
            try:
                same &= answer_key(ex_.answer("", pred)) == answer_key(ex_.answer("", gold))
            except Exception as e:
                same = False
        if execs:
            exec_n += 1
            exec_ok += same
            exec_fb += same
            fam["exec_n"] += 1
            fam["exec"] += same
        if r.get("template") in TEST_ONLY_TEMPLATES:
            held["n"] += 1
            held["exact"] += ex
            held["exec"] += same
        if not ex and len(failures) < 200:
            failures.append({"question": r["question"], "wrong": [f for f in FIELDS if not per[f]],
                             "pred": pred.model_dump(exclude_none=True, exclude_defaults=True)})
    res = {"tag": tag, "n": n, "valid": valid / n, "valid_raw": valid_raw / n, "repaired": (valid - valid_raw) / n,
           "exact": exact / n,
           "execution": exec_ok / n,                      # strict: an invalid output counts as a wrong answer
           "execution_with_fallback": exec_fb / n,        # invalid outputs answered by the rule parser (deployed)
           "execution_valid_only": exec_ok / max(exec_n, 1),
           "fields": {f: v / max(valid, 1) for f, v in field_ok.items()},
           "latency_ms_p50": 1000 * statistics.median(lat), "latency_ms_p95": 1000 * sorted(lat)[int(0.95 * (n - 1))],
           "by_family": {k: {"n": v["n"], "exact": round(v["exact"] / v["n"], 3),
                             "execution": round(v["exec"] / max(v["n"], 1), 3)} for k, v in sorted(by_family.items())},
           "held_out_templates": {"n": held["n"], "exact": held["exact"] / max(held["n"], 1),
                                  "execution": held["exec"] / max(held["n"], 1)},
           "memories": [os.path.basename(os.path.normpath(m)) for m in args.memories]}
    os.makedirs(os.path.join(ROOT, "outputs", "eval_query"), exist_ok=True)
    json.dump({**res, "failures": failures}, open(os.path.join(ROOT, "outputs", "eval_query", f"{tag}.json"), "w"), indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
