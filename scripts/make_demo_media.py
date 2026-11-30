"""Short demo clips (GIF) and stills for the README: the video with the memory's boxes, the clock time, the question
and the system's answer.

    python scripts/make_demo_media.py            # writes docs/images/demo_*.gif / .jpg

Each demo names a benchmark video, a question, the answer the system gave, the time span to show, an optional crop
(in original pixels) and the entities to highlight. Answers are copied from the system's output for that question.
"""
import json
import os
import sys
from datetime import datetime, timedelta

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from cctv_memory import paths  # noqa: E402
from cctv_memory.memory_store import MemoryStore  # noqa: E402
from run_benchmark import make_source, store_dir  # noqa: E402

OUT = os.path.join(paths.ROOT, "docs", "images")
COLOURS = {"person": (60, 200, 60), "vehicle": (255, 160, 40), "animal": (60, 140, 255), "object": (230, 60, 230)}

DEMOS = [
    dict(name="person", video="urbantracker/atrium", q="Was anyone spotted on camera?",
         a="Yes. Person #2, seen from 10:31:14 to 10:31:19.", t=(14.0, 19.2), crop=None,
         kinds={"person"}, focus={2}, width=480, colors=128, interp=True),
    dict(name="red_car", video="meva/2018-03-07.16-50-00.16-55-00.bus.G340", q="Did any car drive off after 4:53 pm?",
         a="Yes. Car #6 started moving at 16:53:34.", t=(212.5, 221.5), crop=(860, 0, 1580, 300),
         kinds={"vehicle"}, focus={6}, width=480, colors=128),
    dict(name="fall", video="gmdcsa24/s2-fall-23", q="Has anyone fallen down?",
         a="Yes. Person #1 fell at 19:30:04.", t=(2.4, 6.4), crop=None, kinds={"person"}, focus={1}, width=480),
    dict(name="animal", video="animals/canada_lynx_trail_camera", q="Was any animal spotted?",
         a="Yes. A lynx, from 06:12:00 to 06:12:05.", t=(0.4, 4.8), crop=None,
         kinds={"animal"}, focus={1}, width=480),
    dict(name="bear", video="animals/black_bear_trail_camera", q="Did any animal come by?",
         a="Yes. A bear, last seen at 06:12:51.", t=(14.0, 19.0), crop=(120, 80, 1240, 800),
         kinds={"animal"}, focus={1}, width=480),
    dict(name="count", video="piropo/omni1B_test2", q="How many people were in the room at 9:15:06 am?",
         a="2 people.", t=(6.68, 6.68), crop=None, kinds={"person"}, focus=set(), width=480, still=True),
]


def boxes_at(store, frame, fps, kinds, tol=None):
    tol = max(1, int(fps / 3)) if tol is None else tol
    rows = store.con.execute(
        "SELECT o.entity_id, o.x1, o.y1, o.x2, o.y2, e.kind, e.label, e.attrs FROM observations o JOIN entities e "
        "ON e.video_id=o.video_id AND e.id=o.entity_id WHERE o.video_id=1 AND ABS(o.frame-?) <= ? "
        "ORDER BY ABS(o.frame-?)", (frame, tol, frame)).fetchall()
    out, seen = [], set()
    for eid, x1, y1, x2, y2, kind, label, attrs in rows:
        a = json.loads(attrs or "{}")
        if eid in seen or kind not in kinds or a.get("rejected_as"):
            continue
        seen.add(eid)
        out.append((eid, (x1, y1, x2, y2), kind, a.get("name") or label))
    if "object" in kinds:
        t = frame / fps
        for eid, label, attrs, box, t0, t1 in store.con.execute(
                "SELECT id, label, attrs, last_box, t_first, t_last FROM entities WHERE video_id=1 AND kind='object'"):
            a = json.loads(attrs or "{}")
            if eid not in seen and box and not a.get("rejected_as") and t0 <= t <= t1:
                out.append((eid, tuple(json.loads(box)), "object", a.get("name") or label))
    return out


def interp_boxes(store, frame, fps, kinds, reach=12):
    """Boxes at a frame, linearly interpolated between the stored observations either side (memories built from
    low-frame-rate footage keep one box every few frames, so the nearest one would lag a walking person)."""
    rows = store.con.execute(
        "SELECT o.entity_id, o.frame, o.x1, o.y1, o.x2, o.y2, e.kind, e.label, e.attrs FROM observations o "
        "JOIN entities e ON e.video_id=o.video_id AND e.id=o.entity_id WHERE o.video_id=1 AND o.frame BETWEEN ? AND ? "
        "ORDER BY o.frame", (frame - reach, frame + reach)).fetchall()
    by = {}
    for eid, f, x1, y1, x2, y2, kind, label, attrs in rows:
        a = json.loads(attrs or "{}")
        if kind in kinds and not a.get("rejected_as"):
            by.setdefault(eid, []).append((f, np.array([x1, y1, x2, y2]), kind, a.get("name") or label))
    out = []
    for eid, obs in by.items():
        before = [o for o in obs if o[0] <= frame]
        after = [o for o in obs if o[0] >= frame]
        if before and after:
            (f0, b0, kind, name), (f1, b1, _, _) = before[-1], after[0]
            w = 0.0 if f1 == f0 else (frame - f0) / (f1 - f0)
            out.append((eid, tuple(b0 + w * (b1 - b0)), kind, name))
        else:
            near = min(obs, key=lambda o: abs(o[0] - frame))
            if abs(near[0] - frame) <= max(1, int(fps / 3)):
                out.append((eid, tuple(near[1]), near[2], near[3]))
    return out


def render(img, boxes, focus, crop, width, clock):
    out = img.copy()
    th = max(2, img.shape[0] // 360)
    for eid, (x1, y1, x2, y2), kind, name in boxes:
        c = COLOURS.get(kind, (200, 200, 200))
        w = th * 2 if eid in focus else th
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), c, w)
        if eid in focus or not focus:
            tag = f"{name} #{eid}"
            s = max(0.6, img.shape[0] / 1000)
            (tw, tht), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
            cv2.rectangle(out, (int(x1), max(0, int(y1) - tht - 10)), (int(x1) + tw + 8, int(y1)), c, -1)
            cv2.putText(out, tag, (int(x1) + 4, int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 2, cv2.LINE_AA)
    if crop:
        x0, y0, x1, y1 = crop
        out = out[y0:y1, x0:x1]
    h = int(out.shape[0] * width / out.shape[1]) // 2 * 2
    out = cv2.resize(out, (width, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (118, 26), (0, 0, 0), -1)
    cv2.putText(out, clock, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def band(width, lines):
    """Lines of (text, bgr) on a dark band, wrapped to the width."""
    wrapped = []
    for text, colour in lines:
        cur = ""
        for w in text.split():
            t = (cur + " " + w).strip()
            if cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)[0][0] > width - 24 and cur:
                wrapped.append((cur, colour))
                cur = w
            else:
                cur = t
        wrapped.append((cur, colour))
    lines = wrapped
    h = 14 + 26 * len(lines)
    b = np.full((h, width, 3), 24, np.uint8)
    for i, (t, c) in enumerate(lines):
        cv2.putText(b, t, (12, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.58, c, 1, cv2.LINE_AA)
    return b


def make(d, fps_out=6):
    videos = {v["video_id"]: v for v in map(json.loads, open(os.path.join(paths.BENCH, "data", "videos.jsonl")))}
    v = videos[d["video"]]
    store = MemoryStore(store_dir(v))
    _, src, _ = make_source(v)
    start = datetime.fromisoformat(v["start_time"])
    fps = v["fps"]
    t0, t1 = d["t"]
    times = [t0] if d.get("still") else list(np.arange(t0, t1, 1.0 / fps_out))
    q = band(d["width"], [("Q: " + d["q"], (255, 255, 255))])
    a = band(d["width"], [("A: " + d["a"], (120, 230, 120))])
    frames = []
    for t in times:
        f = int(round(t * fps))
        img = src.read(f)
        if img is None:
            continue
        clock = (start + timedelta(seconds=t)).strftime("%H:%M:%S")
        bx = interp_boxes(store, f, fps, d["kinds"]) if d.get("interp") else \
            boxes_at(store, f, fps, d["kinds"], tol=int(fps) if d.get("still") else None)
        if d.get("focus_only"):
            bx = [b for b in bx if b[0] in d["focus"]]
        body = render(img, bx, d["focus"], d["crop"], d["width"], clock)
        frames.append(np.vstack([q, body, a]))
    store.con.close()
    if d.get("still"):
        path = os.path.join(OUT, f"demo_{d['name']}.jpg")
        cv2.imwrite(path, frames[0], [cv2.IMWRITE_JPEG_QUALITY, 85])
    else:
        path = os.path.join(OUT, f"demo_{d['name']}.gif")
        ims = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).quantize(colors=d.get("colors", 96), method=Image.Quantize.MEDIANCUT)
               for fr in frames]
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps_out), loop=0, optimize=True)
    print(path, len(frames), "frames", os.path.getsize(path) // 1024, "KB")


def main():
    os.makedirs(OUT, exist_ok=True)
    only = set(sys.argv[1:])
    for d in DEMOS:
        if not only or d["name"] in only:
            make(d)


if __name__ == "__main__":
    main()
