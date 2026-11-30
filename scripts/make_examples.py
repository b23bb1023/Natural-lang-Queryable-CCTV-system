"""Example figures: the original frame next to the same frame with the memory's boxes, plus the question and the
answer. Only questions the system answered correctly are used.

    python scripts/make_examples.py --predictions benchmark/baselines/cctv_memory_original/predictions.jsonl
    python scripts/make_examples.py --qids <qid> <qid> ...

Writes docs/images/example_<category>.jpg (and example_timing.jpg).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "benchmark", "tools"))

from cctv_memory import paths  # noqa: E402
from evaluate import grade  # noqa: E402
from run_benchmark import make_source, store_dir  # noqa: E402

OUT = os.path.join(paths.ROOT, "docs", "images")
COLOURS = {"person": (60, 200, 60), "vehicle": (255, 160, 40), "animal": (60, 140, 255), "object": (230, 60, 230)}
WIDTH = 1600   # final image width (two panels)


def wrap(text, width_px, scale):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width_px and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    return lines + ([cur] if cur else [])


KINDS = {"animals": {"animal"}, "vehicles": {"vehicle", "person"}, "objects": {"object", "person"}, "people": {"person"}}


def draw_boxes(img, store, vid, frame, fps, focus, kinds=None):
    con = store.con
    out = img.copy()
    rows = con.execute("SELECT o.entity_id, o.x1, o.y1, o.x2, o.y2, e.kind, e.label, e.attrs FROM observations o "
                       "JOIN entities e ON e.video_id=o.video_id AND e.id=o.entity_id WHERE o.video_id=? AND "
                       "ABS(o.frame-?) <= ? ORDER BY ABS(o.frame-?)", (vid, frame, max(1, int(fps / 2)), frame)).fetchall()
    seen = set()
    boxes = []
    for eid, x1, y1, x2, y2, kind, label, attrs in rows:
        if eid in seen:
            continue
        seen.add(eid)
        a = json.loads(attrs or "{}")
        if a.get("rejected_as") or (kinds and kind not in kinds):
            continue
        boxes.append((eid, (x1, y1, x2, y2), kind, a.get("name") or label))
    t = frame / fps
    for eid, kind, label, attrs, box, t0, t1 in con.execute(
            "SELECT id, kind, label, attrs, last_box, t_first, t_last FROM entities WHERE video_id=? AND kind='object'",
            (vid,)).fetchall():
        a = json.loads(attrs or "{}")
        if (not kinds or "object" in kinds) and t0 - 0.5 <= t <= t1 + 0.5 and not a.get("rejected_as") and \
                eid not in seen and box:
            boxes.append((eid, tuple(json.loads(box)), "object", a.get("name") or label))
    th = max(2, img.shape[0] // 300)
    for eid, (x1, y1, x2, y2), kind, name in boxes:
        c = COLOURS.get(kind, (200, 200, 200))
        w = th * 2 if eid in focus else th
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), c, w)
        tag = f"{name} #{eid}"
        s = max(0.5, img.shape[0] / 900)
        (tw, tht), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, s, 1)
        cv2.rectangle(out, (int(x1), max(0, int(y1) - tht - 8)), (int(x1) + tw + 6, int(y1)), c, -1)
        cv2.putText(out, tag, (int(x1) + 3, int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def figure(q, pred, video, system_text, focus, shift_s=0.0):
    from cctv_memory.memory_store import MemoryStore
    store = MemoryStore(store_dir(video))
    _, src, lo = make_source(video)
    t = pred.get("time") or 0.0
    f = int(round(min(t + shift_s, video["duration_s"] - 0.2) * video["fps"]))
    img = src.read(f)
    if img is None:
        return None
    boxed = draw_boxes(img, store, 1, f, video["fps"], focus, KINDS.get(q.get("category")))
    store.con.close()
    h = int(img.shape[0] * (WIDTH / 2) / img.shape[1])
    left = cv2.resize(img, (WIDTH // 2, h))
    right = cv2.resize(boxed, (WIDTH // 2, h))
    for panel, title in ((left, "original video"), (right, "memory: detections and tracks")):
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(panel, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    top = np.hstack([left, np.full((h, 4, 3), 255, np.uint8), right])
    gt = q["answer"]
    truth = ("yes" if gt else "no") if q["answer_type"] == "yesno" else str(gt) if q["answer_type"] == "count" else \
        ", ".join(gt[:2]) if q["answer_type"] == "label" else \
        " or ".join(f"{lo_:.1f}-{hi:.1f} s" for lo_, hi in gt["windows"][:1])
    lines = [("Q: " + q["question"], (255, 255, 255)), ("System: " + system_text, (120, 230, 120)),
             (f"Ground truth: {truth}   ·   video {q['video_id'].split('/', 1)[0]}, t = {t:.1f} s", (200, 200, 200))]
    rendered = []
    for text, colour in lines:
        rendered += [(l, colour) for l in wrap(text, top.shape[1] - 30, 0.75)]
    band = np.full((22 + 34 * len(rendered), top.shape[1], 3), 24, np.uint8)
    for i, (l, colour) in enumerate(rendered):
        cv2.putText(band, l, (15, 38 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 1, cv2.LINE_AA)
    return np.vstack([top, band])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=os.path.join(paths.BENCH, "baselines", "cctv_memory_original", "predictions.jsonl"))
    ap.add_argument("--pick", nargs="*", default=[], help="name=qid pairs (output example_<name>.jpg)")
    args = ap.parse_args()
    videos = {v["video_id"]: v for v in map(json.loads, open(os.path.join(paths.BENCH, "data", "videos.jsonl")))}
    qs = {q["qid"]: q for f in ("questions.jsonl", "questions_timing.jsonl")
          for q in map(json.loads, open(os.path.join(paths.BENCH, "data", f)))}
    preds = {p["qid"]: p for p in map(json.loads, open(args.predictions))}
    chosen = {}
    if args.pick:
        chosen = {kv.split("=", 1)[0]: qs[kv.split("=", 1)[1]] for kv in args.pick}
    else:   # one correct, time-grounded test answer per category (largest video first), plus one timing answer
        for q in sorted(qs.values(), key=lambda q: -videos[q["video_id"]]["width"]):
            p = preds.get(q["qid"], {})
            if q["split"] != "test" or p.get("time") is None or not grade(q, p)[0]:
                continue
            key = "timing" if q["answer_type"] == "timestamp" else q["category"]
            if q["answer_type"] == "yesno" and q["answer"] is not True:
                continue
            chosen.setdefault(key, q)
    os.makedirs(OUT, exist_ok=True)
    from cctv_memory.appearance import embedder_for
    from cctv_memory.memory_store import MemoryStore
    from cctv_memory.qlang import ProgramEngine
    from cctv_memory.qlang.slm import default_translator
    tr, clip = default_translator(), None
    for key, q in chosen.items():
        v = videos[q["video_id"]]
        store = MemoryStore(store_dir(v))
        clip = clip or embedder_for(store)
        eng = ProgramEngine(store, clip, translator="slm+rules", slm=tr)
        ans = eng.executor.answer(q["question"], eng.translate(q["question"]), video=None)
        hits = sorted(ans.hits, key=lambda h: h.t)
        pred = dict(preds[q["qid"]])
        if hits:
            pred["time"] = hits[0].t
        focus = {h.entity_id for h in hits[:3] if h.entity_id is not None}
        store.con.close()
        # a fall is shown a moment after it starts, when the person is down
        shift = 1.2 if q["capability"] == "falls" and q["answer_type"] != "timestamp" else 0.0
        img = figure(q, pred, v, ans.text.split("\n")[0][:160], focus, shift)
        if img is None:
            print("no frame for", q["qid"])
            continue
        path = os.path.join(OUT, f"example_{key}.jpg")
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(path, q["qid"], "|", q["question"])


if __name__ == "__main__":
    main()
