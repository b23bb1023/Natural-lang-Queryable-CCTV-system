"""Physically grounded motion of everything that moves: ground-plane trajectories (metres), speeds (m/s),
heading (toward / away from the camera, left / right), running, and relations between pairs (met, walked
together, approached, separated). Computed once at the end of a video from the stored observations and the
scene calibration, and written to the memory so that a query layer can filter on facts like "running",
"moving away from the camera" or "two people separating" without asking an image model to reason about them.
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .scene_geometry import SceneCalibration

WALK_MPS = 1.35                   # typical walking speed (used to self-calibrate the lens angle)
RUN_MPS = {"person": 2.5, "animal": 3.0, "vehicle": 8.0}   # vehicle: "fast" (about 30 km/h)
MOVING_MPS = {"person": 0.4, "animal": 0.4, "vehicle": 1.0}
NEAR_M = {"person": 2.0, "other": 4.0}   # "near each other": person-person / anything with a vehicle or animal


def _feet(box) -> Tuple[float, float]:
    return (box[0] + box[2]) / 2.0, box[3]


MIN_BOX_PX = 30                   # people / animals smaller than this are too small to place reliably
MAX_MPS = {"person": 9.0, "animal": 20.0, "vehicle": 45.0}   # faster than this is a measurement error


def ground_track(ent, cal: SceneCalibration, img_h: int) -> List[Tuple[int, float, float]]:
    """[(frame, X, Z)] from the entity's observations, median-smoothed over ~5 observations.

    Skipped: feet cut by the image bottom, boxes too small to place, and feet that jump up while the box height
    shrinks (feet hidden by someone in front), which would otherwise read as a jump in depth."""
    pts = []
    for f, b in ent.obs:
        if b[3] >= img_h - 2 or (b[3] - b[1]) < MIN_BOX_PX:
            continue
        pts.append((int(f), b))
    if ent.kind == "person" and len(pts) >= 3:   # feet occluded: the box is much shorter than this person's usual
        hs = np.array([b[3] - b[1] for _, b in pts])
        ref = np.array([np.median(hs[max(0, i - 6):i + 7]) for i in range(len(hs))])
        pts = [p for p, h, r in zip(pts, hs, ref) if h >= 0.8 * r]
    out = []
    for f, b in pts:
        g = cal.ground(*_feet(b))
        if g is not None:
            out.append((f, g[0], g[1]))
    if len(out) >= 5:   # running median: box jitter far from the camera is metres of depth
        a = np.array(out, np.float64)
        sm = a.copy()
        for i in range(len(a)):
            sm[i, 1:] = np.median(a[max(0, i - 2):i + 3, 1:], axis=0)
        out = [(int(f), float(x), float(z)) for f, x, z in sm]
    return out


def _speeds(track: List[Tuple[int, float, float]], fps: float, span_s: float = 1.0) -> np.ndarray:
    """Speed at each point: displacement over about `span_s` around it (robust to box jitter)."""
    if len(track) < 2:
        return np.zeros(len(track))
    a = np.array(track, np.float64)
    f, xy = a[:, 0], a[:, 1:]
    # the window must hold at least two observations (low frame rates: observations can be > 0.5 s apart)
    span_s = max(span_s, 2.2 * float(np.median(np.diff(f))) / fps)
    sp = np.zeros(len(a))
    for i in range(len(a)):
        lo = np.searchsorted(f, f[i] - span_s * fps / 2)
        hi = min(len(a) - 1, np.searchsorted(f, f[i] + span_s * fps / 2, side="right") - 1)
        if hi <= lo or f[hi] - f[lo] < 0.3 * fps or f[hi] - f[lo] > 3 * span_s * fps:
            sp[i] = np.nan   # too short a window, or a tracking gap
            continue
        sp[i] = float(np.linalg.norm(xy[hi] - xy[lo])) / ((f[hi] - f[lo]) / fps)
    return sp


def refine_focal(cal: SceneCalibration, person_tracks: List[list], fps: float) -> Optional[float]:
    """Pick the lens angle so that people who clearly walk move at a typical walking speed.

    Lateral motion does not depend on the focal length, depth motion scales with it. Walking segments are chosen
    without the focal length (image displacement of at least 0.25 body heights per second); among those that
    move mostly in depth, the depth scale s minimising |median speed - 1.35 m/s| is searched in [0.5, 2.5].
    Needs >= 15 such segments. Perspective mode only."""
    if cal.mode != "perspective":
        return None
    segs = []
    for track in person_tracks:   # track: [(frame, box)], observations every few frames
        frames = np.array([f for f, _ in track])
        i = 0
        while i < len(track) - 1:
            j = int(np.searchsorted(frames, frames[i] + fps))   # the observation about 1 s later
            if j >= len(track):
                break
            (f0, b0), (f1, b1) = track[i], track[j]
            i = j
            dt = (f1 - f0) / fps
            if not 0.5 <= dt <= 2.0:
                continue
            h = max((b0[3] - b0[1] + b1[3] - b1[1]) / 2, 1.0)
            if math.hypot(*np.subtract(_feet(b1), _feet(b0))) / h / dt < 0.25:
                continue
            g0, g1 = cal.ground(*_feet(b0)), cal.ground(*_feet(b1))
            if g0 and g1:
                segs.append(((g1[0] - g0[0]) / dt, (g1[1] - g0[1]) / dt))
    # only segments that move mostly in depth say anything about the focal length; ties prefer no change
    s = np.array([g for g in segs if abs(g[1]) > abs(g[0])])
    if len(s) < 15:
        return None
    best, best_err = 1.0, float("inf")
    for k in np.linspace(0.5, 2.5, 41):
        err = abs(float(np.median(np.hypot(s[:, 0], k * s[:, 1]))) - WALK_MPS) + 0.02 * abs(math.log(k))
        if err < best_err:
            best, best_err = k, err
    f_new = cal.focal_px * best
    return math.degrees(2 * math.atan(cal.width / (2 * f_new)))


def summarise(ent, track, speeds: np.ndarray, fps: float) -> dict:
    kind = ent.kind
    speeds = np.where(speeds > MAX_MPS.get(kind, 9.0), np.nan, speeds)   # physically impossible: drop
    ok = ~np.isnan(speeds)
    if len(track) < 2 or not ok.any():
        return {}
    a = np.array(track, np.float64)
    sp = speeds[ok]
    frames = a[:, 0]
    dt_each = np.diff(frames, append=frames[-1]) / fps
    dt_each = np.where(dt_each > 2.0, 0.0, dt_each)   # do not count tracking gaps
    run = speeds > RUN_MPS.get(kind, 2.5)
    mov = speeds > MOVING_MPS.get(kind, 0.4)
    path = float(np.sum(np.linalg.norm(np.diff(a[:, 1:], axis=0), axis=1)))
    net = a[-1, 1:] - a[0, 1:]
    if np.linalg.norm(net) < 1.0:
        heading = "stayed in place"
    else:
        dx, dz = net
        heading = ("away from the camera" if dz > 0 else "toward the camera") if abs(dz) >= abs(dx) else \
            ("to the right" if dx > 0 else "to the left")
    # 'ran': running for at least 1 s without interruption (isolated fast samples are measurement noise)
    longest, cur = 0.0, 0.0
    for r_, o_, d_ in zip(run, ok, dt_each):
        cur = cur + d_ if (r_ and o_) else 0.0
        longest = max(longest, cur)
    return {"speed_median_mps": round(float(np.median(sp)), 2), "speed_max_mps": round(float(np.percentile(sp, 95)), 2),
            "running_s": round(float(np.sum(dt_each[run & ok])), 1), "moving_s": round(float(np.sum(dt_each[mov & ok])), 1),
            "path_m": round(path, 1), "net_m": round(float(np.linalg.norm(net)), 1), "heading": heading,
            "ran": bool(longest >= 1.0)}


def _nanstat(fn, x) -> float:
    """fn over the non-NaN values, -inf when there are none (no warnings)."""
    if x is None or len(x) == 0 or np.all(np.isnan(x)):
        return -np.inf
    return float(fn(x))


def _resample(track, fps: float, step_s: float = 0.5):
    """Track -> (times on a regular grid, positions); interpolation only across gaps shorter than 2 s."""
    a = np.array(track, np.float64)
    t = a[:, 0] / fps
    grid = np.arange(math.ceil(t[0] / step_s) * step_s, t[-1] + 1e-9, step_s)
    if len(grid) == 0:
        return grid, np.zeros((0, 2))
    idx = np.searchsorted(t, grid)
    gap = np.zeros(len(grid), bool)
    inner = (idx > 0) & (idx < len(t))
    gap[inner] = (t[idx[inner]] - t[idx[inner] - 1]) > 2.0
    pos = np.stack([np.interp(grid, t, a[:, 1]), np.interp(grid, t, a[:, 2])], axis=1)
    return grid[~gap], pos[~gap]


def relations(ents: List, tracks: Dict[int, list], speeds: Dict[int, np.ndarray], fps: float,
              step_s: float = 0.5) -> List[dict]:
    """Pairwise relations between movers from their ground tracks.

    For every pair whose distance drops below NEAR_M: one 'met' (or 'walked together' when both kept moving
    side by side for >= 4 s) relation for the time they were near, plus 'approached' / 'separated' when the
    distance changed by >= 2 m within 4 s before / after."""
    res = {e.id: _resample(tracks[e.id], fps, step_s) for e in ents if len(tracks.get(e.id, [])) >= 2}
    byid = {e.id: e for e in ents}
    out = []
    ids = sorted(res)
    for i, a in enumerate(ids):
        ta, pa = res[a]
        if len(ta) == 0:
            continue
        for b in ids[i + 1:]:
            tb, pb = res[b]
            if len(tb) == 0 or tb[0] > ta[-1] or ta[0] > tb[-1]:
                continue
            common, ia, ib = np.intersect1d(np.round(ta / step_s).astype(int), np.round(tb / step_s).astype(int),
                                            return_indices=True)
            if len(common) < 2:
                continue
            d = np.linalg.norm(pa[ia] - pb[ib], axis=1)
            t = common * step_s
            ka, kb = byid[a].kind, byid[b].kind
            near_m = NEAR_M["person"] if ka == kb == "person" else NEAR_M["other"]
            near = d < near_m
            k = 0
            while k < len(near):
                if not near[k]:
                    k += 1
                    continue
                s = k
                while k < len(near) and near[k] and (k == s or common[k] - common[k - 1] == 1):
                    k += 1
                e = k - 1
                dur = t[e] - t[s]
                if dur < 1.0:
                    continue
                win = int(4.0 / step_s)
                before = d[max(0, s - win):s + 1]
                after = d[e:min(len(d), e + win + 1)]
                dmin = float(d[s:e + 1].min())
                sa, sb = _nanstat(np.nanmedian, speeds.get(a)), _nanstat(np.nanmedian, speeds.get(b))
                moving_a = _nanstat(np.nanmax, speeds.get(a)) > MOVING_MPS.get(ka, 0.4)
                moving_b = _nanstat(np.nanmax, speeds.get(b)) > MOVING_MPS.get(kb, 0.4)
                if not (moving_a or moving_b):
                    continue  # two parked cars, two seated people: being near is not an interaction
                together = dur >= 4.0 and min(sa, sb) > MOVING_MPS.get(ka, 0.4)
                base = {"a": a, "b": b, "kinds": [ka, kb], "d_min_m": round(dmin, 2)}
                out.append(dict(base, type="walked together" if together else "met", t_lo=float(t[s]), t_hi=float(t[e])))
                if len(before) > 1 and before.max() - dmin >= 2.0:
                    out.append(dict(base, type="approached", t_lo=float(t[max(0, s - win)]), t_hi=float(t[s]),
                                    d_from_m=round(float(before.max()), 2)))
                if len(after) > 1 and after.max() - dmin >= 2.0:
                    j = e + int(np.argmax(after))
                    out.append(dict(base, type="separated", t_lo=float(t[e]), t_hi=float(t[j]),
                                    d_to_m=round(float(after.max()), 2)))
    return out


def analyse(entities: List, cal: Optional[SceneCalibration], fps: float, img_h: int) -> Tuple[dict, List[dict]]:
    """Fill ent.obs_motion {frame: (X, Z, speed)} and ent.attrs['motion'] for persons, vehicles and animals.
    Returns (scene info, relations)."""
    if cal is None:
        return {"calibrated": False}, []
    movers = [e for e in entities if e.kind in ("person", "vehicle", "animal") and len(e.obs) >= 2]
    hfov = refine_focal(cal, [e.obs for e in movers if e.kind == "person"], fps)
    if hfov is not None:
        cal.hfov_deg = float(np.clip(hfov, 25.0, 120.0))
    tracks, speeds = {}, {}
    for e in movers:
        tr = ground_track(e, cal, img_h)
        if len(tr) < 2:
            continue
        sp = _speeds(tr, fps)
        sp = np.where(sp > MAX_MPS.get(e.kind, 9.0), np.nan, sp)
        tracks[e.id], speeds[e.id] = tr, sp
        e.obs_motion = {f: (round(x, 2), round(z, 2), None if np.isnan(v) else round(float(v), 2))
                        for (f, x, z), v in zip(tr, sp)}
        m = summarise(e, tr, sp, fps)
        if m:
            e.attrs["motion"] = m
    rel = relations([e for e in movers if e.id in tracks], tracks, speeds, fps)
    scene = cal.to_dict()
    scene["hfov_self_calibrated"] = hfov is not None
    return scene, rel
