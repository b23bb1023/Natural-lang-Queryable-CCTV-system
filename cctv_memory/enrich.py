"""Events derived after a video is processed: posture changes, falls, vehicle stops / starts, and where people
came in or went out.

Everything here works on what the memory already stores (posture segments, per-frame boxes, ENTER / EXIT events)
plus one look at the scene for furniture and doors, so it runs at the end of a build and can be re-run on an
existing memory (scripts/enrich_memory.py) without processing the video again.

* Posture changes: SIT_DOWN, STAND_UP, LIE_DOWN events from consecutive posture segments (a short 'bending' segment
  in between is a transition, not a posture).
* Falls: upright (standing or sitting) and then lying within FALL_WINDOW_S, lying for at least FALL_MIN_LYING_S,
  and NOT on a bed or couch (lying down on furniture is LIE_DOWN; a fall onto a bed counts as lying down). On
  furniture: the boxes overlap sideways and the person's lowest point is above the furniture's bottom edge. Pose samples are ~3/s and a fall often passes
  through a brief 'bending' sample, which the older rule (1 s upright right before lying) missed.
* Vehicles: STOP when a vehicle that moved for >= 1.5 s stays still for >= 2 s; START the other way round. Speed is
  measured in box widths per second, so no camera calibration is needed.
* ENTER / EXIT get meta.via: 'door' (at a door / gate / doorway found by the open-vocabulary detector), 'edge' (at the
  image border) or 'inside' (somewhere else: a person picked up mid-frame, or a corridor end).
"""
import json
from typing import Dict, List, Optional, Tuple

import numpy as np

UPRIGHT = ("standing", "sitting")
FALL_WINDOW_S = 3.5        # upright -> lying within this long (missing pose samples during a fall are common)
FALL_MIN_LYING_S = 0.6
TRANSITION_MAX_S = 2.5     # a posture change: the next segment starts within this long
BEND_TRANSIENT_S = 1.5     # a 'bending' segment this short between two postures is part of the change
MOVING_WPS, STILL_WPS = 0.30, 0.08   # vehicle speed thresholds, box widths per second
FURNITURE = {57: "couch", 59: "bed"}  # COCO ids
DOOR_PROMPTS = ["door", "gate", "doorway", "entrance"]


def _postures(segs):
    """Merge away short bending segments that sit between two other postures."""
    out = []
    for i, (a, b, p) in enumerate(segs):
        if p == "bending" and b - a <= BEND_TRANSIENT_S and 0 < i < len(segs) - 1:
            continue
        out.append((a, b, p))
    return out


MIN_POSTURE_PX = 100       # pose is trusted on people at least this tall (upright box height, pixels)
SIT_SHRINK = 0.90          # sitting down: the box gets at least 10 % shorter; standing up: the reverse
LIE_SHRINK = 0.70          # lying / falling: at least 30 % shorter than when upright


def posture_events(segs: List[list], on_furniture=lambda t: False, height=None,
                   cut_off=lambda t0, t1: False) -> Tuple[List[tuple], List[float]]:
    """[(type, t_lo, t, t_hi)] for SIT_DOWN / STAND_UP / LIE_DOWN, and fall times.
    on_furniture(t): is the person lying on a bed or couch at time t.
    height(t0, t1): median box height (px) of the person over [t0, t1], or None. When given, a posture change must
    show in the box (sitting down shrinks it, standing up grows it, lying / falling shrinks it a lot) and the person
    must be tall enough for pose to be trusted; pose flicker on small or seated people is dropped this way.
    cut_off(t0, t1): the box is cut by the image border while the person is entering or leaving the view (a person
    walking out at the bottom of the frame looks short and wide, i.e. 'lying'); such changes are ignored."""
    raw = [tuple(s) for s in segs]

    def box_says(p0, s0, p1, s1):
        if height is None:
            return True
        if cut_off(*s0) or cut_off(*s1):
            return False
        h0, h1 = height(s0[0], s0[1]), height(s1[0], s1[1])
        if not h0 or not h1 or max(h0, h1) < MIN_POSTURE_PX:
            return False
        if p1 == "lying":   # against the last time the person stood (they may pass through sitting while falling)
            st = [x for x in raw if x[2] == "standing" and x[1] <= s1[0]]
            h_up = height(st[-1][0], st[-1][1]) if st else h0
            return bool(h_up) and h1 <= LIE_SHRINK * max(h_up, h0)
        if p0 == "standing" and p1 == "sitting":
            return h1 <= SIT_SHRINK * h0
        if p1 == "standing":
            return h0 <= SIT_SHRINK * h1
        return True
    ps = _postures(raw)
    events, falls = [], []
    for (a0, b0, p0), (a1, b1, p1) in zip(ps, ps[1:]):
        gap = a1 - b0
        if not box_says(p0, (a0, b0), p1, (a1, b1)):
            continue
        if p1 == "lying":
            # last upright moment before this lying segment (looking through short transitions / gaps)
            up = [s for s in raw if s[2] in UPRIGHT and s[1] <= a1 and a1 - s[1] <= FALL_WINDOW_S]
            if b1 - a1 >= FALL_MIN_LYING_S and up and not on_furniture((a1 + b1) / 2):
                falls.append(round((up[-1][1] + a1) / 2, 2))   # between the last upright moment and lying
                continue
            if gap <= TRANSITION_MAX_S and p0 in UPRIGHT + ("bending",):
                events.append(("LIE_DOWN", b0, a1, a1 + min(1.0, b1 - a1)))
            continue
        if gap > TRANSITION_MAX_S:
            continue
        if p0 == "standing" and p1 == "sitting":
            events.append(("SIT_DOWN", b0, a1, a1 + min(1.0, b1 - a1)))
        elif p0 in ("sitting", "lying") and p1 == "standing":
            events.append(("STAND_UP", b0, a1, a1 + min(1.0, b1 - a1)))
    # the body passes through sitting / lying while falling: those are not separate posture changes
    events = [e for e in events if not any(f - 2.0 <= e[2] <= f + 2.5 for f in falls)]
    return [(t, round(lo, 2), round(m, 2), round(hi, 2)) for t, lo, m, hi in events], falls


def vehicle_events(frames: np.ndarray, boxes: np.ndarray, fps: float, scale: str = "w",
                   moving=None, still=None) -> List[tuple]:
    """[(type, t_lo, t, t_hi)] STOP / START for one track (frames sorted, boxes xyxy). Speed is measured in box
    widths (vehicles) or heights (people, scale='h') per second."""
    if len(frames) < 4:
        return []
    moving = MOVING_WPS if moving is None else moving
    still = STILL_WPS if still is None else still
    t = frames / fps
    c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    w = np.maximum(boxes[:, 2] - boxes[:, 0] if scale == "w" else boxes[:, 3] - boxes[:, 1], 1.0)
    speed = np.zeros(len(t))
    for i in range(len(t)):   # displacement over about 1 s, in box widths per second
        j = np.searchsorted(t, t[i] - 1.0)
        dt = t[i] - t[j]
        if dt > 0.3:
            speed[i] = np.linalg.norm(c[i] - c[j]) / np.median(w[j:i + 1]) / dt
    state = np.where(speed >= moving, 1, np.where(speed <= still, 0, -1))
    runs = []   # (state, t_start, t_end)
    for i, s in enumerate(state):
        if s < 0:
            continue
        if runs and runs[-1][0] == s and t[i] - runs[-1][2] <= 1.0:
            runs[-1][2] = t[i]
        else:
            runs.append([s, t[i], t[i]])
    def travelled(a, b):   # net displacement over a run, in box sizes
        i, j = np.searchsorted(t, a), min(np.searchsorted(t, b), len(t) - 1)
        return np.linalg.norm(c[j] - c[i]) / max(float(np.median(w[i:j + 1])), 1.0)

    runs = [r for r in runs if r[0] == 0 or travelled(r[1], r[2]) >= 1.0]
    merged = []
    for r in runs:
        if merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(list(r))
    runs = merged
    out = []
    for (s0, a0, b0), (s1, a1, b1) in zip(runs, runs[1:]):
        if s0 == 1 and s1 == 0 and b0 - a0 >= 1.5 and b1 - a1 >= 2.0:
            out.append(("STOP", round(b0, 2), round(a1, 2), round(a1 + 1.0, 2)))
        if s0 == 0 and s1 == 1 and b0 - a0 >= 2.0 and b1 - a1 >= 1.5:
            out.append(("START", round(b0, 2), round(a1, 2), round(a1 + 1.0, 2)))
    return out


PERSON_MOVING_HPS, PERSON_STILL_HPS = 0.25, 0.06   # people: box heights per second (walking is ~0.7)
TURN_DEG, UTURN_DEG = 50.0, 140.0


def turn_events(frames: np.ndarray, boxes: np.ndarray, fps: float) -> List[tuple]:
    """[(type, t_lo, t, t_hi)] TURN_LEFT / TURN_RIGHT / U_TURN / REVERSE from the heading of a vehicle's moving path
    (REVERSE: the heading flips but the path stays on one line, i.e. backing up).
    Ground-plane orientation is kept by the image of a camera above the ground, so the turn direction on screen is the
    driver's: with image y pointing down, a left turn has a negative cross product of the headings."""
    if len(frames) < 8:
        return []
    t = frames / fps
    foot = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)   # ground contact point
    w = np.median(np.maximum(boxes[:, 2] - boxes[:, 0], 1.0))
    keep = [0]
    for i in range(1, len(t)):       # resample the path every ~0.6 box widths of travel
        if np.linalg.norm(foot[i] - foot[keep[-1]]) >= 0.6 * w:
            keep.append(i)
    if len(keep) < 5:
        return []
    p = foot[keep]
    tk = t[keep]
    head = np.diff(p, axis=0)
    out = []
    k = max(2, len(head) // 4)
    v0, v1 = head[:k].sum(0), head[-k:].sum(0)
    ang = np.degrees(np.arctan2(v0[0] * v1[1] - v0[1] * v1[0], v0 @ v1))
    if abs(ang) >= UTURN_DEG:
        # a U-turn sweeps sideways (an arc about a car length wide); backing out along the same line does not
        chord = p[-1] - p[0]
        axis = v0 / (np.linalg.norm(v0) + 1e-9)
        lateral = np.abs((p - p[0]) @ np.array([-axis[1], axis[0]]))
        typ = "U_TURN" if lateral.max() >= 1.0 * w else "REVERSE"
    elif abs(ang) >= TURN_DEG:
        typ = "TURN_LEFT" if ang < 0 else "TURN_RIGHT"
    else:
        return []
    # when: where the heading changes most
    turn = [abs(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))) for a, b in zip(head, head[1:])]
    j = int(np.argmax(turn)) + 1
    out.append((typ, round(float(tk[max(0, j - 2)]), 2), round(float(tk[j]), 2), round(float(tk[min(len(tk) - 1, j + 2)]), 2)))
    return out


def vehicle_contact(pbox, vboxes, reach=0.35) -> Optional[int]:
    """Index of a vehicle box the person box touches (within reach * vehicle width sideways), or None. The person's
    feet must be within the vehicle's vertical extent (same depth, roughly)."""
    for i, v in enumerate(vboxes):
        vw = v[2] - v[0]
        if pbox[2] < v[0] - reach * vw or pbox[0] > v[2] + reach * vw:
            continue
        if v[1] - 0.2 * (v[3] - v[1]) <= pbox[3] <= v[3] + 0.3 * (v[3] - v[1]):
            return i
    return None


def learned_doors(points: List[Tuple[float, float]], W: int, H: int, radius=0.06, min_n=3) -> List[Tuple[float, float]]:
    """Places where people repeatedly appear or vanish mid-frame: doorways the detector may not see."""
    r = radius * float(np.hypot(W, H))
    pts = np.array(points, float).reshape(-1, 2)
    centres, used = [], np.zeros(len(pts), bool)
    for i in range(len(pts)):
        if used[i]:
            continue
        near = np.linalg.norm(pts - pts[i], axis=1) <= r
        if near.sum() >= min_n:
            centres.append(tuple(pts[near].mean(0)))
            used |= near
    return centres


class SceneLook:
    """Furniture (COCO bed / couch) and doors (open-vocabulary) in a few frames of one video."""

    def __init__(self, src, models_dir: str):
        self.src = src
        self.models_dir = models_dir
        self._coco = self._ov = None
        self._furn = {}

    def _coco_model(self):
        if self._coco is None:
            import os
            from ultralytics import YOLO
            self._coco = YOLO(os.path.join(self.models_dir, "yolo26m.pt"))
        return self._coco

    def furniture(self, frame_idx: int) -> List[Tuple[float, float, float, float]]:
        key = int(frame_idx)
        if key not in self._furn:
            img = self.src.read(key)
            boxes = []
            if img is not None:
                r = self._coco_model().predict(img, classes=list(FURNITURE), conf=0.25, verbose=False)[0]
                boxes = [tuple(map(float, b)) for b in r.boxes.xyxy.cpu().numpy()]
            self._furn[key] = boxes
        return self._furn[key]

    def doors(self, n_frames: int = 3) -> List[Tuple[float, float, float, float]]:
        import os
        from ultralytics import YOLOE
        cwd = os.getcwd()
        try:   # the text encoder file lives in models/
            os.chdir(self.models_dir)
            m = YOLOE(os.path.join(self.models_dir, "yoloe-26m-seg.pt"))
            m.set_classes(DOOR_PROMPTS)
        finally:
            os.chdir(cwd)
        out = []
        n = len(self.src)
        for k in range(n_frames):
            img = self.src.read(int((k + 0.5) * n / n_frames))
            if img is None:
                continue
            r = m.predict(img, conf=0.15, verbose=False)[0]
            out += [tuple(map(float, b)) for b in r.boxes.xyxy.cpu().numpy()]
        return out


def _inside(box, region, pad=0.15) -> bool:
    x1, y1, x2, y2 = region
    px, py = pad * (x2 - x1), pad * (y2 - y1)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return x1 - px <= cx <= x2 + px and y1 - py <= cy <= y2 + py


def lying_on(box, furniture) -> bool:
    """A lying person is on a bed / couch when the boxes overlap sideways and the person's lowest point is above the
    furniture's floor line (on the floor beside a bed, the body reaches below it)."""
    x1, y1, x2, y2 = furniture
    ox = max(0.0, min(box[2], x2) - max(box[0], x1)) / max(box[2] - box[0], 1.0)
    return ox >= 0.3 and box[3] < y2 - 0.02 * (y2 - y1)


def _touches(box, region, pad=0.25) -> bool:
    x1, y1, x2, y2 = region
    px, py = pad * (x2 - x1), pad * (y2 - y1)
    return not (box[2] < x1 - px or box[0] > x2 + px or box[3] < y1 - py or box[1] > y2 + py)


def via(box, doors, width, height, margin=0.03) -> str:
    if any(_touches(box, d) for d in doors):
        return "door"
    if box[0] <= margin * width or box[2] >= (1 - margin) * width or box[1] <= margin * height \
            or box[3] >= (1 - margin) * height:
        return "edge"
    return "inside"


def enrich_store(store, vid: int, src, models_dir: str, look: Optional[SceneLook] = None) -> Dict[str, int]:
    """Add the derived events to a stored video (idempotent: earlier derived events are replaced)."""
    con = store.con
    fps = float(src.fps)
    W, H = src.width, src.height
    look = look or SceneLook(src, models_dir)
    con.execute("DELETE FROM events WHERE video_id=? AND json_extract(meta, '$.derived') = 1", (vid,))
    next_id = int(con.execute("SELECT COALESCE(MAX(id), 0) FROM events WHERE video_id=?", (vid,)).fetchone()[0]) + 1
    rows, stats = [], {"SIT_DOWN": 0, "STAND_UP": 0, "LIE_DOWN": 0, "FALL": 0, "STOP": 0, "START": 0}
    learned = []

    def add(typ, eid, label, lo, t, hi, box, meta=None):
        nonlocal next_id
        f = int(round(t * fps))
        rows.append((vid, next_id, typ, f, int(round(lo * fps)), int(round(hi * fps)), t, lo, hi, eid, None, label,
                     json.dumps([float(x) for x in box]), 0.8, json.dumps({"derived": 1, **(meta or {})}), None))
        next_id += 1
        stats[typ] = stats.get(typ, 0) + 1

    def obs(eid):
        r = con.execute("SELECT frame, x1, y1, x2, y2 FROM observations WHERE video_id=? AND entity_id=? ORDER BY frame",
                        (vid, eid)).fetchall()
        return (np.array([x[0] for x in r], float), np.array([x[1:] for x in r], float)) if r else (None, None)

    for eid, attrs_s in con.execute("SELECT id, attrs FROM entities WHERE video_id=? AND kind='person'", (vid,)).fetchall():
        attrs = json.loads(attrs_s or "{}")
        segs = attrs.get("postures")
        if not segs:
            continue
        frames, boxes = obs(eid)

        def box_at(t):
            if frames is None:
                return (0.0, 0.0, 0.0, 0.0)
            return tuple(boxes[int(np.argmin(np.abs(frames - t * fps)))])

        def on_furniture(t):
            b = box_at(t)
            return any(lying_on(b, f) for f in look.furniture(int(t * fps)))

        def height(t0, t1):
            if frames is None:
                return None
            m = (frames >= t0 * fps - 1) & (frames <= t1 * fps + 1)
            if not m.any():
                m = np.abs(frames - (t0 + t1) / 2 * fps) <= fps
            return float(np.median(boxes[m, 3] - boxes[m, 1])) if m.any() else None

        row = con.execute("SELECT t_first, t_last FROM entities WHERE video_id=? AND id=?", (vid, eid)).fetchone()
        t_first, t_last = row
        t_end = len(src) / fps

        def cut_off(t0, t1, margin=0.02, near_s=1.5):
            if frames is None:
                return False
            m = (frames >= t0 * fps - 1) & (frames <= t1 * fps + 1)
            if not m.any():
                return False
            b = boxes[m]
            at_edge = (b[:, 0] <= margin * W).any() or (b[:, 2] >= (1 - margin) * W).any() or \
                (b[:, 1] <= margin * H).any() or (b[:, 3] >= (1 - margin) * H).any()
            entering = t0 - t_first <= near_s and t_first > 0.5
            leaving = t_last - t1 <= near_s and t_last < t_end - 0.5
            return bool(at_edge and (entering or leaving))

        evs, falls = posture_events(segs, on_furniture, height, cut_off)
        for typ, lo, t, hi in evs:
            add(typ, eid, "person", lo, t, hi, box_at(t))
        attrs.pop("fell_at_s", None)
        if falls:   # the query layer turns attrs.fell_at_s into FALL events
            attrs["fell_at_s"] = falls
            stats["FALL"] += len(falls)
        con.execute("UPDATE entities SET attrs=? WHERE video_id=? AND id=?", (json.dumps(attrs), vid, eid))

    vtracks, vmotion = {}, {}
    for eid, label in con.execute("SELECT id, label FROM entities WHERE video_id=? AND kind='vehicle'", (vid,)).fetchall():
        frames, boxes = obs(eid)
        if frames is None:
            continue
        vtracks[eid] = (label, frames, boxes)
        for typ, lo, t, hi in vehicle_events(frames, boxes, fps) + turn_events(frames, boxes, fps):
            add(typ, eid, label, lo, t, hi, tuple(boxes[int(np.argmin(np.abs(frames - t * fps)))]))
            vmotion.setdefault(eid, []).append((typ, t))
        n_f = len(src)
        if frames[0] > fps:   # arrived during the video: counts as having just stopped there for getting out
            vmotion.setdefault(eid, []).append(("STOP", frames[0] / fps))
        if frames[-1] < n_f - fps:   # left during the video
            vmotion.setdefault(eid, []).append(("START", frames[-1] / fps))

    def vehicles_at(f):
        out = []
        for veid, (vl, vf, vb) in vtracks.items():
            if vf[0] - fps <= f <= vf[-1] + fps:
                out.append((veid, vl, vb[int(np.argmin(np.abs(vf - f)))]))
        return out

    n_frames = len(src)
    for eid, t_first, t_last in con.execute("SELECT id, t_first, t_last FROM entities WHERE video_id=? AND kind='person'",
                                            (vid,)).fetchall():
        frames, boxes = obs(eid)
        if frames is None:
            continue
        for typ, lo, t, hi in vehicle_events(frames, boxes, fps, scale="h", moving=PERSON_MOVING_HPS,
                                             still=PERSON_STILL_HPS):
            add(typ, eid, "person", lo, t, hi, tuple(boxes[int(np.argmin(np.abs(frames - t * fps)))]), {"pause": True})
        # getting into / out of a vehicle: the track ends / starts mid-frame touching a vehicle
        for typ, f, b, at_bound in (("GET_IN", frames[-1], boxes[-1], frames[-1] >= n_frames - fps),
                                    ("GET_OUT", frames[0], boxes[0], frames[0] <= fps)):
            if at_bound or via(tuple(b), [], W, H) == "edge":
                continue
            vs = vehicles_at(f)
            i = vehicle_contact(tuple(b), [v[2] for v in vs])
            if i is None:
                continue
            t = f / fps
            veid = vs[i][0]
            # a person vanishing next to a parked car is usually just behind it: getting in needs the car to drive
            # off within a minute afterwards, getting out needs it to have arrived within a minute before
            moves = vmotion.get(veid, [])
            ok = any(m == "START" and 0 <= mt - t <= 60 for m, mt in moves) if typ == "GET_IN" else \
                any(m == "STOP" and 0 <= t - mt <= 60 for m, mt in moves)
            if ok:
                add(typ, eid, "person", max(0.0, t - 1.0), t, t + 1.0, tuple(b), {"vehicle_id": veid})

    crossings = con.execute("SELECT id, meta, box FROM events WHERE video_id=? AND type IN ('ENTER','EXIT')",
                            (vid,)).fetchall()
    doors = look.doors() if crossings else []
    tags = {}
    for eid_, meta_s, box_s in crossings:
        tags[eid_] = (json.loads(meta_s or "{}"), json.loads(box_s))
        tags[eid_][0]["via"] = via(tags[eid_][1], doors, W, H)
    # doorways learned from where people keep appearing / vanishing mid-frame (feet points)
    inside = {k: ((b[0] + b[2]) / 2, b[3]) for k, (m, b) in tags.items() if m["via"] == "inside"}
    learned = learned_doors(list(inside.values()), W, H)
    r = 0.06 * float(np.hypot(W, H))
    for k, pt in inside.items():
        if any(np.hypot(pt[0] - c[0], pt[1] - c[1]) <= r for c in learned):
            tags[k][0]["via"] = "door"
            tags[k][0]["door"] = "learned"
    for eid_, (meta, _) in tags.items():
        con.execute("UPDATE events SET meta=? WHERE video_id=? AND id=?", (json.dumps(meta), vid, eid_))
    con.executemany("INSERT OR REPLACE INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    scene = con.execute("SELECT data FROM scene WHERE video_id=?", (vid,)).fetchone()
    if scene is not None:
        d = json.loads(scene[0] or "{}")
        d["doors"] = [[round(x, 1) for x in b] for b in doors]
        d["learned_doors"] = [[round(x, 1) for x in c] for c in learned]
        con.execute("UPDATE scene SET data=? WHERE video_id=?", (json.dumps(d), vid))
    con.commit()
    stats["doors"] = len(doors)
    stats["learned_doors"] = len(learned)
    return stats
