"""Run CCTV Memory on the benchmark: build one memory per benchmark video, answer every question through the query
layer, write predictions in the benchmark format and score them.

    python scripts/run_benchmark.py --build --jobs 3            # memories -> ../memory_bench/<video>/
    python scripts/run_benchmark.py --answer --tag slm_v2        # predictions + results -> ../benchmark/baselines/<tag>/
    python scripts/run_benchmark.py --answer --translator rules --tag rules

Memories use the video entry's segment (only the labelled frames) and wall-clock start time, so time filters in
questions ("after 11:22") mean the same thing to the system as to the labels. Detections cached by
scripts/eval_external.py are reused when the clip was processed before.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

BENCH = os.path.join(ROOT, "benchmark")
EXT = os.path.join(ROOT, "data", "external")
MEM = os.path.join(ROOT, "memory_bench")


def cache_name(v):
    """The name scripts/eval_external.py used for this clip (so its detection caches are found)."""
    src, vid = v["source"], v["video_id"].split("/", 1)[1]
    return {"MEVA": f"meva_{vid}", "UrbanTracker": f"urbantracker_{vid}", "CAVIAR": f"caviar2_{vid}",
            "PIROPO": "piropo", "Mall": "mall"}.get(src, vid.replace("/", "_"))


def store_dir(v):
    return os.path.join(MEM, v["video_id"].replace("/", "__"))


def make_source(v):
    from cctv_memory.video_io import FrameSource
    path = os.path.join(EXT, v["file"])
    full = FrameSource(path, fps=v["fps"])
    seg = v.get("segment")
    if not seg or (seg[0] == 0 and seg[1] >= len(full) - 1):
        return full, full, 0
    lo, hi = seg
    if full.paths is not None:
        return full, FrameSource(full.paths[lo:hi + 1], fps=v["fps"]), lo

    class Segment(FrameSource):
        """Frames [lo, hi] of a video, renumbered from 0."""
        def __init__(self):
            self.__dict__.update(full.__dict__)
            self.n_frames = hi - lo + 1

        def __iter__(self):
            cap = full._open_at(lo)
            for i in range(self.n_frames):
                ok, frame = cap.read()
                if not ok:
                    break
                yield i, frame
            cap.release()

        def read(self, idx):
            return full.read(lo + idx)

    return full, Segment(), lo


def build_one(job):
    v, a = job
    out = store_dir(v)
    if os.path.exists(os.path.join(out, "memory.db")) and not a["rebuild"]:
        return v["video_id"], "kept"
    from eval_external import cached_detections, load_tile_cache, save_tile_cache, tile_cache_path

    from cctv_memory.config import Config
    from cctv_memory.memory_store import MemoryStore
    from cctv_memory.pipeline import MemoryBuilder
    cfg = Config()
    builder = MemoryBuilder(cfg, person_weights=a["weights"])
    full, src, lo = make_source(v)
    name = cache_name(v)
    dets = cached_detections(builder, full, name, a["weights"], a["imgsz"])
    tpath = tile_cache_path(name, a["weights"], a["imgsz"], cfg)
    tiles_full = load_tile_cache(tpath)
    n0 = len(tiles_full)
    hi = lo + len(src) - 1

    def shift(k, d):
        return k + d if isinstance(k, int) else (k[0], k[1] + d)

    def frame_of(k):
        return k if isinstance(k, int) else k[1]

    tiles = {shift(k, -lo): x for k, x in tiles_full.items() if lo <= frame_of(k) <= hi}
    t0 = time.time()
    mem = builder.run(src, dets=dets[lo:hi + 1] if dets is not None else None, record_tracks=True, tile_cache=tiles)
    new = {shift(k, lo): x for k, x in tiles.items()}
    if len(new) + n0 > n0:
        tiles_full.update(new)
        if len(tiles_full) > n0:
            save_tile_cache(tpath, tiles_full)
    if os.path.exists(out):
        import shutil
        shutil.rmtree(out)
    store = MemoryStore(out)
    builder.save(mem, store, src, v["video_id"], datetime.fromisoformat(v["start_time"]))
    store.con.close()
    return v["video_id"], f"{mem['n_frames']} frames in {time.time() - t0:.0f} s"


def build(videos, a):
    jobs = [(v, a) for v in videos]
    if a["jobs"] > 1:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        with ProcessPoolExecutor(a["jobs"], mp_context=mp.get_context("spawn")) as ex:
            for vid, msg in ex.map(build_one, jobs):
                print(vid, msg, flush=True)
    else:
        for j in jobs:
            print(*build_one(j), flush=True)


# --------------------------------------------------------------------------------------------- answering
def to_prediction(q, program, ans, store):
    """Map the system's Answer onto the benchmark's typed answer."""
    hits = sorted(ans.hits, key=lambda h: h.t)
    t = hits[0].t if hits else None
    at = q["answer_type"]
    if getattr(program, "checkable", True) is False or (ans.yes is None and ans.text.lower().startswith("cannot tell")):
        # the system says it cannot tell: an abstention (scored wrong), not a "no"
        return {"qid": q["qid"], "answer": None, "time": None, "abstain": True}
    if at == "yesno":
        a = ans.yes if ans.yes is not None else bool(hits)
    elif at == "count":
        a = ans.count if ans.count is not None else len(hits)
    elif at == "timestamp":
        a = t
    else:   # label: the name of the best-matching entity
        a = None
        for h in ans.hits:
            if h.entity_id is None:
                continue
            row = store.con.execute("SELECT label, attrs FROM entities WHERE id=? AND video_id=?",
                                    (h.entity_id, h.video_id)).fetchone()
            if row:
                attrs = json.loads(row[1] or "{}")
                a = attrs.get("name") or row[0]
                break
    return {"qid": q["qid"], "answer": a, "time": t}


def answer(videos, questions, a):
    from cctv_memory.appearance import embedder_for
    from cctv_memory.memory_store import MemoryStore
    from cctv_memory.qlang import ProgramEngine
    tr = None
    if a["translator"] != "rules":
        from cctv_memory.qlang.slm import HFTranslator, MLXTranslator, default_translator
        tr = HFTranslator(a["slm_hf"], adapter=a["adapter"]) if a["slm_hf"] else \
            MLXTranslator(a["slm"]) if a["slm"] else default_translator()
        if a["slm_hf"] and a["zero_shot_prompt"]:
            import types
            from cctv_memory.qlang import SYSTEM_PROMPT, json_schema

            def full_prompt(self, question):   # the complete instructions + schema as the system message
                sysmsg = SYSTEM_PROMPT + "\n\nJSON schema:\n" + json.dumps(json_schema(), separators=(",", ":"))
                msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": question}]
                return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            tr.prompt = types.MethodType(full_prompt, tr)
    clip = None
    out_dir = os.path.join(BENCH, "baselines", a["tag"])
    os.makedirs(out_dir, exist_ok=True)
    by_video = {}
    for q in questions:
        by_video.setdefault(q["video_id"], []).append(q)
    preds, log = [], []
    for v in videos:
        qs = by_video.get(v["video_id"], [])
        if not qs:
            continue
        sd = store_dir(v)
        if not os.path.exists(os.path.join(sd, "memory.db")):
            print("no memory for", v["video_id"], "- its questions count as unanswered")
            continue
        store = MemoryStore(sd)
        if clip is None:
            clip = embedder_for(store)
        eng = ProgramEngine(store, clip, translator="rules" if tr is None else "slm" if a["no_fallback"] else "slm+rules",
                            slm=tr)
        for q in qs:
            t0 = time.time()
            try:
                prog = eng.translate(q["question"])
                ans = eng.executor.answer(q["question"], prog, video=None)
                p = to_prediction(q, prog, ans, store)
                p.update(latency_ms=round(1000 * (time.time() - t0)), translator=eng.last_source,
                         system_text=ans.text[:300], program=prog.model_dump(exclude_none=True, exclude_defaults=True))
            except Exception as e:   # a crash on one question is a wrong answer, not a crashed run
                p = {"qid": q["qid"], "answer": None, "time": None, "error": f"{type(e).__name__}: {e}"[:300]}
            preds.append(p)
        store.con.close()
        print(v["video_id"], len(qs), "questions", flush=True)
    path = os.path.join(out_dir, "predictions.jsonl")
    with open(path, "w") as f:
        for p in preds:
            f.write(json.dumps(p, default=str) + "\n")
    meta = {"system": "CCTV Memory", "translator": a["translator"], "slm": a["slm_hf"] or a["slm"] or "default",
            "adapter": a["adapter"], "fallback": not a["no_fallback"], "zero_shot_prompt": a["zero_shot_prompt"],
            "variant": a["variant"],
            "date": datetime.now().isoformat(timespec="seconds"), "questions": len(questions)}
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--answer", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--only", nargs="*", default=[], help="video ids (or prefixes) to process")
    ap.add_argument("--split", default="all", choices=("all", "dev", "test"))
    ap.add_argument("--translator", default="slm", choices=("slm", "rules"))
    ap.add_argument("--slm", default=None, help="MLX model folder (default: the configured default translator)")
    ap.add_argument("--tag", default="latest")
    ap.add_argument("--timing", action="store_true", help="answer the separate timing set (questions_timing.jsonl)")
    ap.add_argument("--slm-hf", default=None, help="a transformers model folder as translator (e.g. the base LFM2.5)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter for --slm-hf")
    ap.add_argument("--no-fallback", action="store_true", help="no rule-based fallback: invalid model output is wrong")
    ap.add_argument("--zero-shot-prompt", action="store_true",
                    help="give --slm-hf the full instructions and JSON schema (for models that were not fine-tuned)")
    ap.add_argument("--variant", default="original", choices=("original", "natural", "vague"),
                    help="question wording: the reference questions or the checked rewrites")
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "yolo26m.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    videos = [json.loads(l) for l in open(os.path.join(BENCH, "data", "videos.jsonl"))]
    qfile = "questions_timing.jsonl" if args.timing else "questions.jsonl"
    questions = [json.loads(l) for l in open(os.path.join(BENCH, "data", qfile))]
    if args.only:
        videos = [v for v in videos if any(v["video_id"].startswith(o) for o in args.only)]
    if args.split != "all":
        videos = [v for v in videos if v["split"] == args.split]
    ids = {v["video_id"] for v in videos}
    questions = [q for q in questions if q["video_id"] in ids]
    sys.path.insert(0, os.path.join(BENCH, "tools"))
    from evaluate import expand
    questions = expand(questions, variant=args.variant)
    a = vars(args)
    if args.build:
        build(videos, a)
    if args.answer:
        path = answer(videos, questions, a)
        from evaluate import evaluate, markdown
        preds = {}
        for l in open(path):
            p = json.loads(l)
            preds[p["qid"]] = p
        res = evaluate(questions, preds)     # the questions of the selected videos / split
        res["summary"]["selection"] = {"split": args.split, "only": args.only, "variant": args.variant}
        d = os.path.dirname(path)
        json.dump(res, open(os.path.join(d, "results.json"), "w"), indent=1)
        md = markdown(res)
        open(os.path.join(d, "results.md"), "w").write(md)
        print(md)


if __name__ == "__main__":
    main()
