"""Body posture from keypoints (YOLO26-pose, COCO 17-keypoint layout), sampled a few times per second.

Postures: standing, sitting, lying, bending (reaching down: bent torso or crouch). They are stored per person
as time segments, a fall is a change from upright to lying within 2 s, and "who bent down near the object"
decides who placed or took an object when several people were near it.
"""
import math
import os
from typing import List, Optional, Tuple

import numpy as np
from . import paths as _paths

NOSE, L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
KP_CONF = 0.35


def _mid(k, a, b):
    pa, pb = k[a], k[b]
    ok = [p for p in (pa, pb) if p[2] >= KP_CONF]
    if not ok:
        return None
    return np.mean([p[:2] for p in ok], axis=0)


def _angle_from_vertical(top, bottom) -> float:
    """Angle (degrees) of the segment bottom -> top from straight up."""
    dx, dy = top[0] - bottom[0], top[1] - bottom[1]
    return math.degrees(math.atan2(abs(dx), max(-dy, 1e-6))) if dy < 0 else 90.0 + math.degrees(math.atan2(dy, abs(dx) + 1e-6))


def classify(kpts: np.ndarray, box) -> Optional[str]:
    """kpts: (17, 3) x, y, confidence in image pixels. None when too few keypoints are visible."""
    sh, hip = _mid(kpts, L_SH, R_SH), _mid(kpts, L_HIP, R_HIP)
    w, h = box[2] - box[0], box[3] - box[1]
    if sh is None or hip is None:
        return "lying" if w > 1.4 * h else None
    torso = _angle_from_vertical(sh, hip)
    torso_len = float(np.hypot(*(sh - hip)))
    if torso > 65 or (w > 1.3 * h and torso > 45):
        # a lying body makes a wide box; a tall box with a 'horizontal' skeleton is a view from above
        return "lying" if w >= 1.1 * h else None
    knee, ank = _mid(kpts, L_KNEE, R_KNEE), _mid(kpts, L_ANK, R_ANK)
    if torso > 35:
        return "bending"
    if knee is not None:
        thigh = _angle_from_vertical(hip, knee)   # hip above knee: angle of knee -> hip from vertical
        drop = (knee[1] - hip[1]) / max(torso_len, 1.0)
        if drop < 0.35 and ank is not None and (ank[1] - knee[1]) / max(torso_len, 1.0) > 0.5:
            # thighs nearly horizontal and shins down: sitting (or a deep crouch, see below)
            return "bending" if (ank[1] - hip[1]) / max(torso_len, 1.0) < 0.6 else "sitting"
        if thigh > 55 and drop < 0.6:
            return "sitting"
    return "standing"


class PoseEstimator:
    def __init__(self, weights: str = "yolo26m-pose.pt", device=None, imgsz: int = 640, conf: float = 0.3):
        from ultralytics import YOLO

        from .detector import default_device
        here = _paths.MODELS
        if not os.path.isabs(weights) and os.path.isdir(here):
            weights = os.path.join(here, weights)
        self.model = YOLO(weights)
        self.device = device if device is not None else default_device()
        self.imgsz, self.conf = imgsz, conf

    def __call__(self, frame) -> List[Tuple[np.ndarray, np.ndarray]]:
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return []
        return list(zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()))


def segments(samples: List[Tuple[int, str]], fps: float, max_gap_s: float = 1.5) -> List[list]:
    """[(frame, posture)] -> [[t_lo, t_hi, posture]] merging consecutive equal samples (after a 3-sample
    majority filter, so a single misread sample does not split a segment)."""
    samples = sorted(samples)
    labels = [p for _, p in samples]
    sm = []
    for i in range(len(labels)):
        win = labels[max(0, i - 1):i + 2]
        best = max(set(win), key=win.count)
        sm.append(best if win.count(best) >= 2 else labels[i])
    out = []
    for (f, _), p in zip(samples, sm):
        t = f / fps
        if out and out[-1][2] == p and t - out[-1][1] <= max_gap_s:
            out[-1][1] = t
        else:
            out.append([t, t, p])
    return [[round(a, 2), round(b, 2), p] for a, b, p in out]


def falls(segs: List[list], within_s: float = 2.0, min_s: float = 1.0) -> List[float]:
    """Times at which a person who had been upright for >= min_s went to lying (for >= min_s) within within_s."""
    out = []
    for prev, cur in zip(segs, segs[1:]):
        if cur[2] == "lying" and prev[2] in ("standing", "bending", "sitting") and cur[0] - prev[1] <= within_s \
                and prev[1] - prev[0] >= min_s and cur[1] - cur[0] >= min_s:
            out.append(cur[0])
    return out
