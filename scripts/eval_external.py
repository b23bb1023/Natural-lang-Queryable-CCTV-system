"""Build the memory for clips of the extra datasets (data/external) and score it against their ground truth.

  python scripts/eval_external.py --suite --tag baseline                 (the standard test suite)
  python scripts/eval_external.py --specs urbantracker:rouen --tag try1 --set use_stitching=true
  python scripts/eval_external.py --videos ../data/external/aboda/video1.avi    (no ground truth: memory only)
  python scripts/compare_external.py baseline try1                       (side-by-side table)

Scores per clip (outputs/eval_external/<tag>/<clip>.json):
  * tracking (datasets with complete boxes: CAVIAR set 2, UrbanTracker): MOTA / IDF1 / FP / FN / ID switches for
    people and for vehicles, inside the annotated frame range; predictions on 'unknown' annotated things ignored
  * events: ENTER / EXIT (people, vehicles) and APPEAR / DISAPPEAR within 2 s and a distance gate scaled to the
    image width (60 px at 384 px). MEVA is annotated per activity (only things taking part in one of its 37
    activities have boxes), so only its recall is meaningful and its object events use a 5 s tolerance
  * people count (PIROPO, Mall): per-frame MAE
  * clips without ground truth: number of object events (on animal / nature footage every one is false)
Detections are cached in ../data/dets_external (per clip, detector and image size), so re-runs that change
only the memory are fast. Memories go to ../memory_external (the demo memory is not touched).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory import external_datasets as X  # noqa: E402
from cctv_memory.config import Config, kind_of_label  # noqa: E402
from cctv_memory.detector import load_detection_cache, save_detection_cache  # noqa: E402
from cctv_memory.evaluation import match_events, mot_metrics, prf  # noqa: E402
from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.pipeline import MemoryBuilder  # noqa: E402
from cctv_memory.tracker import iou_matrix  # noqa: E402
from cctv_memory.video_io import FrameSource  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "outputs", "eval_external")
DETS = os.path.join(ROOT, "data", "dets_external")
EXT = os.path.join(ROOT, "data", "external")

SUITE_SPECS = ["caviar2:OneStopMoveEnter1cor", "caviar2:OneLeaveShop1front", "urbantracker:rouen",
               "urbantracker:stmarc", "urbantracker:sherbrooke", "urbantracker:atrium", "piropo",
               "meva:2018-03-15.15-15-00.15-20-00.bus.G331", "meva:2018-03-12.10-10-01.10-15-01.school.G423"]
SUITE_VIDEOS = ["aboda/video1.avi", "aboda/video3.avi", "animals_commons/wolf_trail_camera.webm",
                "animals_commons/canada_lynx_trail_camera.webm", "animals_commons/canada_geese_trail_camera.webm",
                "animals_commons/fox_family_cam.webm", "animals_commons/cat_meowing_into_camera.webm",
                "animals_commons/black_bear_trail_camera.webm", "animals_commons/weasel_trail_camera.webm",
                "animals_commons/jaguarundi_camera_trap.webm"]
# what the animal clips show (from their Commons titles): name -> acceptable names
ANIMAL_GT = {"wolf_trail_camera": {"wolf", "coyote", "dog"}, "canada_lynx_trail_camera": {"lynx", "bobcat"},
             "canada_geese_trail_camera": {"goose", "duck", "bird"}, "fox_family_cam": {"fox"},
             "cat_meowing_into_camera": {"cat"}, "black_bear_trail_camera": {"bear"},
             "weasel_trail_camera": {"weasel"}, "jaguarundi_camera_trap": {"jaguarundi", "cougar", "cat"}}


def _summ(m):
    p, r, f = prf(m["tp"], m["fp"], m["fn"])
    return {"tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "P": round(p, 3), "R": round(r, 3), "F1": round(f, 3),
            "mean_abs_err_s": round(float(np.mean(m["abs_err"])), 2) if m["abs_err"] else None}


def match_objects(pred, gt, fps, tol_s, dist_px):
    """Like evaluation.match_events, but a prediction must also be about the same thing: centre within
    max(3 object diagonals, dist_px / 2) and a box area within 1/9..9 of the labelled object's (a person-sized
    box is not a match for a bag next to it)."""
    from scipy.optimize import linear_sum_assignment

    def c(b):
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    def area(b):
        return max((b[2] - b[0]) * (b[3] - b[1]), 1.0)

    res = {}
    for typ in ("APPEAR", "DISAPPEAR"):
        P = [e for e in pred if e["type"] == typ]
        G = [e for e in gt if e["type"] == typ]
        tp, errs = 0, []
        if P and G:
            C = np.full((len(G), len(P)), 1e6)
            for i, g in enumerate(G):
                gd = float(np.hypot(g["box"][2] - g["box"][0], g["box"][3] - g["box"][1]))
                lim = max(3 * gd, dist_px / 2)
                for j, p in enumerate(P):
                    dt = abs(p["frame"] - g["frame"]) / fps
                    dd = float(np.linalg.norm(c(p["box"]) - c(g["box"])))
                    ar = area(p["box"]) / area(g["box"])
                    if dt <= tol_s and dd <= lim and 1 / 9 <= ar <= 9:
                        C[i, j] = dt / tol_s + dd / lim
            r, cc = linear_sum_assignment(C)
            for i, j in zip(r, cc):
                if C[i, j] < 1e5:
                    tp += 1
                    errs.append((P[j]["frame"] - G[i]["frame"]) / fps)
        res[typ] = {"tp": tp, "fp": len(P) - tp, "fn": len(G) - tp, "abs_err": [abs(e) for e in errs]}
    return res


def score_events(mem, gt: X.ExternalGT) -> dict:
    lo, hi = gt.annotated
    pred = [{"type": e.type, "frame": e.frame, "box": e.box, "label": e.label} for e in mem["events"]
            if lo <= e.frame <= hi and not e.meta.get("unexplained") and not e.meta.get("rejected")]
    dist = 60.0 * gt.width / 384.0
    res = {}
    for kind in ("person", "vehicle"):
        P = [p for p in pred if p["type"] in ("ENTER", "EXIT") and kind_of_label(p["label"]) == kind]
        G = [g for g in gt.events if g["type"] in ("ENTER", "EXIT") and g["label"] == kind]
        if G or P:
            m = match_events(P, G, gt.fps, dist_px=dist)
            for t in ("ENTER", "EXIT"):
                res[f"{kind}_{t}"] = _summ(m[t])
    P = [p for p in pred if p["type"] in ("APPEAR", "DISAPPEAR", "MOVE", "ABANDON")]
    P = [dict(p, type="APPEAR" if p["type"] == "ABANDON" else "DISAPPEAR" if p["type"] == "MOVE" else p["type"])
         for p in P]
    G = [g for g in gt.events if g["type"] in ("APPEAR", "DISAPPEAR")]
    if G or P:
        m = match_objects(P, G, gt.fps, tol_s=2.0 if gt.complete else 5.0, dist_px=dist)
        for t in ("APPEAR", "DISAPPEAR"):
            res[f"object_{t}"] = _summ(m[t])
    if not gt.complete:
        for v in res.values():
            v["note"] = "incomplete ground truth: false positives are not all errors, read recall"
    # per labelled object event: the closest prediction of the same type (for inspecting misses)
    tol = (2.0 if gt.complete else 5.0) * gt.fps
    det = []
    for g in G:
        cands = [p for p in P if p["type"] == g["type"] and abs(p["frame"] - g["frame"]) <= 3 * tol]
        best = min(cands, key=lambda p: abs(p["frame"] - g["frame"]), default=None)
        det.append({"type": g["type"], "t": round(g["frame"] / gt.fps, 1), "activity": g.get("activity"),
                    "box": [round(v) for v in g["box"]],
                    "nearest_pred": None if best is None else {"t": round(best["frame"] / gt.fps, 1), "label": best["label"],
                                                               "box": [round(v) for v in best["box"]]}})
    if det:
        res["object_details"] = det
    return res


def score_tracking(mem, gt: X.ExternalGT) -> dict:
    """MOTA / IDF1 per kind inside the annotated range (complete-annotation datasets only)."""
    lo, hi = gt.annotated
    ignore = {}   # frame -> boxes of annotated things of unknown type (a detection there is not an error)
    gtk = {"person": {}, "vehicle": {}}
    for t in gt.tracks.values():
        kind = "vehicle" if t.role in ("vehicle", "bicycle") else t.role
        for f, b in zip(t.frames, t.boxes):
            if lo <= f <= hi:
                (gtk[kind].setdefault(f, []) if kind in gtk else ignore.setdefault(f, [])).append((t.tid, b))
    # UrbanTracker annotates road users in traffic; a car parked for the whole clip is remembered by us but is not
    # in the ground truth, so vehicles that never move are left out of the vehicle tracking score
    # (decided from the image track itself, so the rule is the same whatever features are switched on)
    span = {}
    for f, eid, kind, x1, y1, x2, y2 in mem.get("mover_log", []):
        if kind == "vehicle":
            s = span.setdefault(eid, [np.inf, np.inf, -np.inf, -np.inf, []])
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            s[0], s[1], s[2], s[3] = min(s[0], cx), min(s[1], cy), max(s[2], cx), max(s[3], cy)
            s[4].append(x2 - x1)
    still = {eid for eid, s in span.items() if max(s[2] - s[0], s[3] - s[1]) < 0.5 * float(np.median(s[4]))}
    pred = {"person": {}, "vehicle": {}}
    for f, eid, _, *b in mem["track_log"]:
        pred["person"].setdefault(f, []).append((eid, tuple(b)))
    for f, eid, kind, *b in mem.get("mover_log", []):
        if kind in pred and eid not in still:
            pred[kind].setdefault(f, []).append((eid, tuple(b)))
    out = {}
    for kind in ("person", "vehicle"):
        if not gtk[kind]:
            continue
        p = {}
        for f, items in pred[kind].items():
            if not lo <= f <= hi:
                continue
            if f in ignore and items:
                ib = np.array([b for _, b in ignore[f]], np.float32)
                pb = np.array([b for _, b in items], np.float32)
                items = [it for it, m in zip(items, iou_matrix(pb, ib).max(1)) if m < 0.5]
            p[f] = items
        m = mot_metrics(p, gtk[kind], hi + 1)
        out[kind] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()
                     if k in ("MOTA", "IDF1", "IDSW", "FP", "FN", "GT", "n_gt_ids", "n_pred_ids")}
    return out


def score_counts(mem, gt: X.ExternalGT) -> dict:
    per_frame = {}
    for f, eid, _, *_b in mem["track_log"]:
        per_frame.setdefault(f, set()).add(eid)
    err = [abs(len(per_frame.get(f, ())) - c) for f, c in gt.counts.items() if f < mem["n_frames"]]
    return {"count_MAE": round(float(np.mean(err)), 2), "frames": len(err),
            "gt_mean_count": round(float(np.mean(list(gt.counts.values()))), 2)}


def cached_detections(builder: MemoryBuilder, src: FrameSource, name: str, weights: str, imgsz: int):
    tag = f"{os.path.splitext(os.path.basename(weights))[0]}_{imgsz}"
    path = os.path.join(DETS, tag, name + ".npz")
    if os.path.exists(path):
        return load_detection_cache(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t0 = time.time()
    dets = builder.detect_all(src, progress=lambda i, n, s: print(f"\r{name}: detecting {i}/{n} "
                                                                    f"({i / max(time.time() - t0, 1e-6):.1f} fps)",
                                                                    end="", flush=True))
    print()
    save_detection_cache(path, dets)
    return dets


def tile_cache_path(name, weights, imgsz, cfg):
    tag = f"{os.path.splitext(os.path.basename(weights))[0]}_{imgsz}_tiles{cfg.detector.tile_size}_{cfg.detector.tile_every_s}"
    return os.path.join(DETS, tag, name + ".npz")


def _save_dets(path, cache: dict):
    from cctv_memory.detector import Detections
    fr = sorted(cache)
    alld = Detections.concat([cache[f] for f in fr])
    np.savez_compressed(path, frames=np.array(fr, np.int64), lens=np.array([len(cache[f]) for f in fr], np.int64),
                        xyxy=alld.xyxy, conf=alld.conf, cls=alld.cls)


def _load_dets(path) -> dict:
    from cctv_memory.detector import Detections
    with np.load(path) as z:
        frames, lens, xyxy, conf, cls = z["frames"], z["lens"], z["xyxy"], z["conf"], z["cls"]
    out, k = {}, 0
    for f, n in zip(frames, lens):
        out[int(f)] = Detections(xyxy[k:k + n], conf[k:k + n], cls[k:k + n])
        k += n
    return out


def load_tile_cache(path) -> dict:
    """{frame: tile Detections, ('ov', frame): open-vocabulary Detections, ('pose', frame): [(box, kpts)]}"""
    out = {}
    if os.path.exists(path):
        out.update(_load_dets(path))
    if os.path.exists(path + ".ov.npz"):
        out.update({("ov", f): d for f, d in _load_dets(path + ".ov.npz").items()})
    if os.path.exists(path + ".pose.npz"):
        with np.load(path + ".pose.npz") as z:
            frames, lens, boxes, kpts = z["frames"], z["lens"], z["boxes"], z["kpts"]
        k = 0
        for f, n in zip(frames, lens):
            out[("pose", int(f))] = list(zip(boxes[k:k + n], kpts[k:k + n]))
            k += n
    return out


def save_tile_cache(path, cache: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tiles = {k: v for k, v in cache.items() if isinstance(k, int)}
    ov = {k[1]: v for k, v in cache.items() if isinstance(k, tuple) and k[0] == "ov"}
    pose = {k[1]: v for k, v in cache.items() if isinstance(k, tuple) and k[0] == "pose"}
    if tiles:
        _save_dets(path, tiles)
    if ov:
        _save_dets(path + ".ov.npz", ov)
    if pose:
        fr = sorted(pose)
        boxes = [b for f in fr for b, _ in pose[f]]
        kpts = [k for f in fr for _, k in pose[f]]
        np.savez_compressed(path + ".pose.npz", frames=np.array(fr, np.int64),
                            lens=np.array([len(pose[f]) for f in fr], np.int64),
                            boxes=np.array(boxes, np.float32).reshape(-1, 4),
                            kpts=np.array(kpts, np.float32).reshape(-1, 17, 3))


def apply_overrides(cfg: Config, pairs):
    """--set objects.change_needs_actor=false entity.stitch_mid_s=4 use_stitching=true"""
    for kv in pairs:
        key, val = kv.split("=", 1)
        obj = cfg
        *path, last = key.split(".")
        for p in path:
            obj = getattr(obj, p)
        cur = getattr(obj, last)
        v = json.loads(val.lower()) if val.lower() in ("true", "false", "null") else \
            type(cur)(val) if cur is not None and not isinstance(cur, (list, dict)) else json.loads(val)
        setattr(obj, last, v)


_BUILDER = {}


def run_one(job):
    """One clip (runs in a worker process when --jobs > 1)."""
    spec, has_gt, a = job
    cfg = Config()
    cfg.detector.imgsz = a["imgsz"]
    cfg.use_clip = not a["no_clip"]
    apply_overrides(cfg, a["overrides"])
    if "b" not in _BUILDER:
        _BUILDER["b"] = MemoryBuilder(cfg, person_weights=a["person_weights"])
    builder = _BUILDER["b"]
    gt = X.load(spec) if has_gt else None
    src = FrameSource(gt.source if gt else spec, fps=gt.fps if gt else None)
    name = spec.replace(":", "_").replace("/", "_") if gt else os.path.splitext(os.path.basename(spec))[0]
    dets = None if a["no_cache"] else cached_detections(builder, src, name, a["person_weights"], a["imgsz"])
    tpath = tile_cache_path(name, a["person_weights"], a["imgsz"], cfg)
    tiles = load_tile_cache(tpath) if not a["no_cache"] else {}
    n_tiles = len(tiles)
    t0 = time.time()
    quiet = a["jobs"] > 1

    def progress(i, n, stage):
        if not quiet:
            print(f"\r{name}: {stage} {i}/{n} ({i / max(time.time() - t0, 1e-6):.1f} fps)", end="", flush=True)

    mem = builder.run(src, dets=dets, progress=progress, record_tracks=True, tile_cache=tiles)
    if not a["no_cache"] and len(tiles) > n_tiles:
        save_tile_cache(tpath, tiles)
    vid = None
    if a["save"]:
        store = MemoryStore(os.path.join(a["memory"], name) if a["jobs"] > 1 else a["memory"])
        vid = builder.save(mem, store, src, name, datetime.fromisoformat(a["start"]), snapshots=a["snapshots"])
    ev = [e for e in mem["events"] if not e.meta.get("unexplained") and not e.meta.get("rejected")]
    res = {"spec": spec, "memory_video_id": vid, "frames": mem["n_frames"], "seconds": round(mem["seconds"], 1),
           "fps": round(mem["n_frames"] / max(mem["seconds"], 1e-6), 2),
           "entities": {k: sum(1 for e in mem["entities"] if e.kind == k) for k in ("person", "vehicle", "animal", "object")},
           "events": {t: sum(1 for e in ev if e.type == t) for t in
                      ("ENTER", "EXIT", "APPEAR", "DISAPPEAR", "MOVE", "ABANDON", "LOITER")},
           "unexplained_object_events": sum(1 for e in mem["events"] if e.meta.get("unexplained")),
           "scene": mem.get("scene")}
    if name in ANIMAL_GT:   # are the animals named right? (entity-level, verified name or detector label)
        an = [e for e in mem["entities"] if e.kind == "animal" and not e.attrs.get("rejected_as")]
        ok = [e for e in an if (e.attrs.get("name") or e.label) in ANIMAL_GT[name]]
        res["animal_naming"] = {"animals": len(an), "named_right": len(ok),
                                "names": sorted({e.attrs.get("name") or e.label for e in an})}
    if gt is not None:
        res["gt_note"] = gt.note
        if gt.events:
            res["scores"] = score_events(mem, gt)
        if gt.complete and gt.tracks:
            res["tracking"] = score_tracking(mem, gt)
        if gt.counts:
            res["counts"] = score_counts(mem, gt)
    json.dump(res, open(os.path.join(a["out_dir"], f"{name}.json"), "w"), indent=1, default=str)
    return name, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specs", nargs="*", default=[], help="dataset:clip (see external_datasets.load)")
    ap.add_argument("--videos", nargs="*", default=[], help="plain videos / frame folders without ground truth")
    ap.add_argument("--suite", action="store_true", help="the standard test suite (labelled + unlabelled clips)")
    ap.add_argument("--tag", default="latest", help="results go to outputs/eval_external/<tag>/")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides", help="config overrides, e.g. use_stitching=true")
    ap.add_argument("--jobs", type=int, default=1, help="clips processed in parallel (worker processes)")
    ap.add_argument("--memory", default=os.path.join(ROOT, "memory_external"))
    ap.add_argument("--no-save", action="store_true", help="score only, do not write the memory")
    ap.add_argument("--person-weights", default=os.path.join(ROOT, "models", "yolo26m.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--start", default="2026-11-05 12:00:00", help="wall-clock time of the first frame")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="run the detector inline instead of the cache")
    ap.add_argument("--snapshots", action="store_true", help="save event snapshots (slow on WebM / MPEG-1)")
    args = ap.parse_args()

    cfg = Config()
    apply_overrides(cfg, args.overrides)   # validate early
    out_dir = os.path.join(OUT, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    specs = args.specs + (SUITE_SPECS if args.suite else [])
    videos = args.videos + ([os.path.join(EXT, v) for v in SUITE_VIDEOS] if args.suite else [])
    a = {"imgsz": args.imgsz, "no_clip": args.no_clip, "overrides": args.overrides, "person_weights": args.person_weights,
         "no_cache": args.no_cache, "jobs": args.jobs, "save": not args.no_save, "memory": args.memory,
         "start": args.start, "snapshots": args.snapshots, "out_dir": out_dir}
    json.dump({"overrides": args.overrides, "config": cfg.to_dict(), "time": datetime.now().isoformat()},
              open(os.path.join(out_dir, "_run.json"), "w"), indent=1, default=str)
    # longest clips first, so parallel workers finish together
    jobs = [(s, True, a) for s in specs] + [(v, False, a) for v in videos]
    jobs.sort(key=lambda j: -(9000 if j[0].startswith("meva") else 2000))
    if args.jobs > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(run_one, j) for j in jobs]
            for fu in as_completed(futs):
                name, res = fu.result()
                print(name, json.dumps({k: res[k] for k in ("frames", "fps", "events")}), flush=True)
    else:
        for j in jobs:
            name, res = run_one(j)
            print()
            print(name, json.dumps({k: res[k] for k in ("frames", "fps", "entities", "events")}),
                  json.dumps(res.get("tracking", {})))


if __name__ == "__main__":
    main()
