"""Evaluation utilities: MOT metrics, event detection matching, and the query benchmark."""
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .datasets import GTSequence
from .tracker import iou_matrix

ORD_WORDS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}


# ==========================================================================================
# Multi-object tracking metrics (CLEAR-MOT + IDF1), implemented from the definitions
# ==========================================================================================
def gt_person_frames(gt: GTSequence) -> Dict[int, List[Tuple[int, tuple]]]:
    per = defaultdict(list)
    for t in gt.persons():
        for f, b in zip(t.frames, t.boxes):
            per[f].append((t.tid, b))
    return per


def mot_metrics(pred: Dict[int, List[Tuple[int, tuple]]], gt_frames: Dict[int, List[Tuple[int, tuple]]],
                n_frames: int, iou_thr: float = 0.5) -> dict:
    """pred/gt: frame -> list of (id, xyxy). Returns MOTA, IDF1, IDSW, FP, FN, ..."""
    fp = fn = idsw = n_gt = n_pred = matches_total = 0
    last_match: Dict[int, int] = {}
    pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    gt_count: Dict[int, int] = defaultdict(int)
    pr_count: Dict[int, int] = defaultdict(int)
    for f in range(n_frames):
        g = gt_frames.get(f, [])
        p = pred.get(f, [])
        n_gt += len(g)
        n_pred += len(p)
        for gid, _ in g:
            gt_count[gid] += 1
        for pid, _ in p:
            pr_count[pid] += 1
        if not g or not p:
            fn += len(g)
            fp += len(p)
            continue
        gb = np.array([b for _, b in g], np.float32)
        pb = np.array([b for _, b in p], np.float32)
        iou = iou_matrix(gb, pb)
        cost = 1 - iou
        cost[iou < iou_thr] = 1e6
        # CLEAR-MOT: keep previous correspondences when still valid
        matched_g, matched_p = set(), set()
        pairs = []
        pid_index = {pid: j for j, (pid, _) in enumerate(p)}
        for i, (gid, _) in enumerate(g):
            if gid in last_match and last_match[gid] in pid_index:
                j = pid_index[last_match[gid]]
                if iou[i, j] >= iou_thr and j not in matched_p:
                    matched_g.add(i)
                    matched_p.add(j)
                    pairs.append((i, j))
        rest_g = [i for i in range(len(g)) if i not in matched_g]
        rest_p = [j for j in range(len(p)) if j not in matched_p]
        if rest_g and rest_p:
            sub = cost[np.ix_(rest_g, rest_p)]
            r, c = linear_sum_assignment(sub)
            for a, b in zip(r, c):
                if sub[a, b] < 1e5:
                    pairs.append((rest_g[a], rest_p[b]))
                    matched_g.add(rest_g[a])
                    matched_p.add(rest_p[b])
        for i, j in pairs:
            gid, pid = g[i][0], p[j][0]
            if gid in last_match and last_match[gid] != pid:
                idsw += 1
            last_match[gid] = pid
        matches_total += len(pairs)
        fn += len(g) - len(pairs)
        fp += len(p) - len(pairs)
        # identity-level matches (IDF1, Ristani et al. 2016): every co-occurring (gt, pred) pair that overlaps
        # enough counts; the one-to-one identity mapping is decided once, globally, below. (Counting only the
        # per-frame CLEAR-MOT pairs, as before, can only lower IDTP.)
        for i, j in zip(*np.where(iou >= iou_thr)):
            pair_counts[(g[i][0], p[j][0])] += 1
    # IDF1: optimal one-to-one mapping between GT ids and predicted ids
    gids = sorted(gt_count)
    pids = sorted(pr_count)
    idtp = 0
    if gids and pids:
        M = np.zeros((len(gids), len(pids)))
        gi = {g: k for k, g in enumerate(gids)}
        pi = {p: k for k, p in enumerate(pids)}
        for (g, p), c in pair_counts.items():
            M[gi[g], pi[p]] = c
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    mota = 1 - (fn + fp + idsw) / max(n_gt, 1)
    idf1 = 2 * idtp / max(n_gt + n_pred, 1)
    return {"MOTA": mota, "IDF1": idf1, "IDSW": idsw, "FP": fp, "FN": fn, "GT": n_gt, "matches": matches_total,
            "n_gt_ids": len(gids), "n_pred_ids": len(pids), "IDTP": idtp, "n_pred": n_pred}


def track_log_to_pred(track_log, use_entity: bool) -> Dict[int, List[Tuple[int, tuple]]]:
    pred = defaultdict(list)
    for f, eid, tid, x1, y1, x2, y2 in track_log:
        pred[f].append((eid if use_entity else tid, (x1, y1, x2, y2)))
    return pred


def entity_to_gt(track_log, gt_frames, iou_thr=0.3) -> Dict[int, int]:
    """Map each predicted entity to the GT person it overlaps most often."""
    votes = defaultdict(lambda: defaultdict(int))
    for f, eid, tid, x1, y1, x2, y2 in track_log:
        g = gt_frames.get(f, [])
        if not g:
            continue
        iou = iou_matrix(np.array([[x1, y1, x2, y2]], np.float32), np.array([b for _, b in g], np.float32))[0]
        k = int(iou.argmax())
        if iou[k] >= iou_thr:
            votes[eid][g[k][0]] += 1
    return {e: max(v.items(), key=lambda kv: kv[1])[0] for e, v in votes.items()}


# ==========================================================================================
# Ground-truth events and event matching
# ==========================================================================================
def gt_events(gt: GTSequence, grace_s: float = 0.6) -> List[dict]:
    g = int(round(grace_s * gt.fps))
    out = []
    for t in gt.persons():
        if t.first > g:
            out.append({"type": "ENTER", "frame": t.first, "box": t.boxes[0], "gt_id": t.tid})
        if t.last < gt.n_frames - 1 - g:
            out.append({"type": "EXIT", "frame": t.last, "box": t.boxes[-1], "gt_id": t.tid})
    for t in gt.objects():
        if t.first > g:
            out.append({"type": "APPEAR", "frame": t.first, "box": t.boxes[0], "gt_id": t.tid})
        if t.last < gt.n_frames - 1 - g:
            out.append({"type": "DISAPPEAR", "frame": t.last, "box": t.boxes[-1], "gt_id": t.tid})
    return sorted(out, key=lambda e: e["frame"])


def _center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def match_events(pred: List[dict], gt: List[dict], fps: float, tol_s: float = 2.0, dist_px: float = 60.0) -> dict:
    """Optimal one-to-one matching per event type with temporal and spatial gating."""
    res = {}
    for typ in ("ENTER", "EXIT", "APPEAR", "DISAPPEAR"):
        P = [e for e in pred if e["type"] == typ]
        G = [e for e in gt if e["type"] == typ]
        tp, errs = 0, []
        if P and G:
            C = np.full((len(G), len(P)), 1e6)
            for i, g in enumerate(G):
                for j, p in enumerate(P):
                    dt = abs(p["frame"] - g["frame"]) / fps
                    dd = float(np.linalg.norm(_center(p["box"]) - _center(g["box"])))
                    if dt <= tol_s and dd <= dist_px:
                        C[i, j] = dt / tol_s + dd / dist_px
            r, c = linear_sum_assignment(C)
            for i, j in zip(r, c):
                if C[i, j] < 1e5:
                    tp += 1
                    errs.append((P[j]["frame"] - G[i]["frame"]) / fps)
        res[typ] = {"tp": tp, "fp": len(P) - tp, "fn": len(G) - tp, "abs_err": [abs(e) for e in errs],
                    "signed_err": errs}
    return res


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ==========================================================================================
# Query benchmark generated from ground truth
# ==========================================================================================
@dataclass
class BenchQuery:
    seq: str
    family: str          # enter_k, exit_k, count_enter_after, count_present, obj_appear, ...
    text: str
    kind: str            # time | count | person | set | yesno | none
    answer: object       # seconds / int / gt id / set of gt ids / bool / None
    meta: dict = field(default_factory=dict)


def _clock(start: datetime, t: float) -> str:
    return (start + timedelta(seconds=t)).strftime("%H:%M:%S")


def nearest_person(gt: GTSequence, frame: int, box, window: int = 50) -> Optional[int]:
    best, bd = None, 1e9
    c = _center(box)
    for t in gt.persons():
        for f, b in zip(t.frames, t.boxes):
            if abs(f - frame) <= window:
                d = float(np.linalg.norm(_center(b) - c)) + 0.5 * abs(f - frame)
                if d < bd:
                    best, bd = t.tid, d
    return best


def make_queries(gt: GTSequence, start: datetime) -> List[BenchQuery]:
    fps, D = gt.fps, gt.n_frames / gt.fps
    ev = gt_events(gt)
    enters = [e for e in ev if e["type"] == "ENTER"]
    exits = [e for e in ev if e["type"] == "EXIT"]
    Q: List[BenchQuery] = []
    s = gt.name
    for k in range(1, min(3, len(enters)) + 1):
        Q.append(BenchQuery(s, "enter_k", f"When did the {ORD_WORDS[k]} person enter?", "time", enters[k - 1]["frame"] / fps))
    if len(enters) >= 2:
        Q.append(BenchQuery(s, "enter_k", "When did the last person enter?", "time", enters[-1]["frame"] / fps))
    for k in range(1, min(2, len(exits)) + 1):
        Q.append(BenchQuery(s, "exit_k", f"When did the {ORD_WORDS[k]} person leave?", "time", exits[k - 1]["frame"] / fps))
    if len(exits) >= 2:
        Q.append(BenchQuery(s, "exit_k", "When did the last person leave?", "time", exits[-1]["frame"] / fps))
    Q.append(BenchQuery(s, "count_enter", "How many people entered?", "count", len(enters)))
    for frac in (0.3, 0.6):
        T = round(D * frac)
        n = sum(1 for e in enters if e["frame"] / fps > T)
        Q.append(BenchQuery(s, "count_enter_after", f"How many people entered after {_clock(start, T)}?", "count", n,
                            {"T": T}))
    for frac in (0.25, 0.5, 0.75):
        T = round(D * frac)
        lo, hi = int((T - 1) * fps), int((T + 1) * fps)
        n = sum(1 for t in gt.persons() if t.first <= hi and t.last >= lo)
        Q.append(BenchQuery(s, "count_present", f"How many people were in the scene at {_clock(start, T)}?", "count", n,
                            {"T": T}))
    objs = gt.objects()
    noun = "box" if "Box" in s else "bag"
    if objs:
        o = objs[0]
        Q.append(BenchQuery(s, "obj_appear", f"When was the {noun} left?", "time", o.first / fps))
        Q.append(BenchQuery(s, "obj_appear", "When was an object placed?", "time", o.first / fps))
        owner = nearest_person(gt, o.first, o.boxes[0])
        Q.append(BenchQuery(s, "who_placed", f"Who left the {noun}?", "person", owner))
        after = {t.tid for t in gt.persons() if t.first > o.first and t.first > int(0.6 * fps)}
        Q.append(BenchQuery(s, "who_after_anchor", f"Who entered after the {noun} was left?", "set", after))
        removed = o.last < gt.n_frames - 1 - int(0.6 * fps)
        Q.append(BenchQuery(s, "yesno_removed", f"Was the {noun} picked up?", "yesno", removed))
        if removed:
            Q.append(BenchQuery(s, "obj_disappear", f"When did the {noun} disappear?", "time", o.last / fps))
            Q.append(BenchQuery(s, "obj_disappear", f"When was the {noun} picked up?", "time", o.last / fps))
            taker = nearest_person(gt, o.last, o.boxes[-1])
            Q.append(BenchQuery(s, "who_took", f"Who took the {noun}?", "person", taker))
            lo, hi = o.last - int(2 * fps), o.last + int(2 * fps)
            present = {t.tid for t in gt.persons() if t.first <= hi and t.last >= lo}
            Q.append(BenchQuery(s, "who_present_anchor", f"Who was in the scene when the {noun} was picked up?", "set",
                                present))
    else:
        Q.append(BenchQuery(s, "negative", "When did the bag disappear?", "none", None))
        Q.append(BenchQuery(s, "negative", "Was a bag left unattended?", "yesno", False))
    return Q


def score(q: BenchQuery, pred, tol_s: float = 2.0) -> Tuple[float, Optional[float]]:
    """Return (score in [0,1], abs time error or None). pred is a time / int / id / set / bool / None."""
    if q.kind == "time":
        if pred is None:
            return 0.0, None
        err = abs(pred - q.answer)
        return float(err <= tol_s), err
    if q.kind == "count":
        return float(pred == q.answer), None
    if q.kind == "person":
        return float(pred is not None and pred == q.answer), None
    if q.kind == "yesno":
        return float(bool(pred) == bool(q.answer)), None
    if q.kind == "none":
        return float(pred is None), None
    if q.kind == "set":
        P, G = set(pred or []), set(q.answer)
        if not P and not G:
            return 1.0, None
        tp = len(P & G)
        p = tp / len(P) if P else 0.0
        r = tp / len(G) if G else 0.0
        return (2 * p * r / (p + r) if p + r else 0.0), None
    return 0.0, None


# ==========================================================================================
# Detection quality (person AP@0.5 on the test frames)
# ==========================================================================================
def detection_ap(dets_per_frame, gt: GTSequence, iou_thr: float = 0.5, cls: int = 0):
    """All-point interpolated AP@0.5 plus the arrays needed to pool several sequences."""
    gtf = gt_person_frames(gt)
    scores, tps = [], []
    n_gt = 0
    for f in range(gt.n_frames):
        g = np.array([b for _, b in gtf.get(f, [])], np.float32).reshape(-1, 4)
        n_gt += len(g)
        d = dets_per_frame[f]
        m = d.cls == cls
        boxes, conf = d.xyxy[m], d.conf[m]
        order = np.argsort(-conf)
        used = np.zeros(len(g), bool)
        iou = iou_matrix(boxes[order], g) if len(g) and len(boxes) else np.zeros((len(boxes), len(g)))
        for k, j in enumerate(order):
            scores.append(float(conf[j]))
            if len(g):
                cand = np.where(~used & (iou[k] >= iou_thr))[0]
                if len(cand):
                    used[cand[np.argmax(iou[k, cand])]] = True
                    tps.append(1)
                    continue
            tps.append(0)
    return np.array(scores), np.array(tps), n_gt


def ap_from(scores, tps, n_gt):
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    o = np.argsort(-scores)
    tp = np.cumsum(tps[o])
    fp = np.cumsum(1 - tps[o])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def expand_events(events) -> List[dict]:
    """Event objects -> dicts for matching. A MOVE is a disappearance at its origin plus an appearance at its
    destination, so it is scored as both."""
    out = []
    for e in events:
        if e.type == "MOVE":
            out.append({"type": "DISAPPEAR", "frame": e.frame, "box": e.box})
            if "to_box" in e.meta:
                out.append({"type": "APPEAR", "frame": int(e.meta.get("arrived_frame", e.frame)), "box": e.meta["to_box"]})
        else:
            out.append({"type": e.type, "frame": e.frame, "box": e.box})
    return out
