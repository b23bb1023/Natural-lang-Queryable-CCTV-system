"""Multi-object tracker (our implementation, ByteTrack-style).

* constant-velocity Kalman filter on (cx, cy, aspect, h)
* two-stage association: high-score detections first, then low-score detections are used to
  keep occluded / blurred tracks alive (Zhang et al., ByteTrack, ECCV'22)
* Hungarian matching on an IoU cost fused with detection confidence
* class-group gating (a 'handbag' may continue a 'backpack' track, a person never continues a bag)
* tentative -> confirmed after `min_hits` hits; lost tracks are kept for `track_buffer` frames
"""
from typing import Dict, List, Optional

import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment


# ------------------------------------------------------------------------------------------
# geometry helpers
# ------------------------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between xyxy boxes a (N,4) and b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return (inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)).astype(np.float32)


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h], dtype=np.float64)


def xyah_to_xyxy(m):
    cx, cy, a, h = m[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


# ------------------------------------------------------------------------------------------
# Kalman filter (8-d state: cx, cy, a, h and their velocities)
# ------------------------------------------------------------------------------------------
class KalmanFilterXYAH:
    def __init__(self):
        ndim, dt = 4, 1.0
        self._F = np.eye(2 * ndim)
        for i in range(ndim):
            self._F[i, ndim + i] = dt
        self._H = np.eye(ndim, 2 * ndim)
        self._w_pos = 1.0 / 20
        self._w_vel = 1.0 / 160

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self._w_pos * h, 2 * self._w_pos * h, 1e-2, 2 * self._w_pos * h,
               10 * self._w_vel * h, 10 * self._w_vel * h, 1e-5, 10 * self._w_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self._w_pos * h, self._w_pos * h, 1e-2, self._w_pos * h,
               self._w_vel * h, self._w_vel * h, 1e-5, self._w_vel * h]
        Q = np.diag(np.square(std))
        mean = self._F @ mean
        cov = self._F @ cov @ self._F.T + Q
        return mean, cov

    def project(self, mean, cov):
        h = mean[3]
        std = [self._w_pos * h, self._w_pos * h, 1e-1, self._w_pos * h]
        R = np.diag(np.square(std))
        return self._H @ mean, self._H @ cov @ self._H.T + R

    def update(self, mean, cov, z):
        pm, pc = self.project(mean, cov)
        chol, lower = scipy.linalg.cho_factor(pc, lower=True, check_finite=False)
        K = scipy.linalg.cho_solve((chol, lower), (cov @ self._H.T).T, check_finite=False).T
        innov = z - pm
        return mean + innov @ K.T, cov - K @ pc @ K.T


# ------------------------------------------------------------------------------------------
# Track
# ------------------------------------------------------------------------------------------
TENTATIVE, TRACKED, LOST, REMOVED = 0, 1, 2, 3


class Track:
    _kf = KalmanFilterXYAH()

    def __init__(self, tid: int, box: np.ndarray, score: float, cls: int, group: str, frame: int):
        self.id = tid
        self.mean, self.cov = self._kf.initiate(xyxy_to_xyah(box))
        self.score = float(score)
        self.cls_votes: Dict[int, float] = {int(cls): float(score)}
        self.group = group
        self.state = TENTATIVE
        self.hits = 1
        self.start_frame = frame
        self.last_frame = frame          # last frame with a matched detection
        self.confirmed_frame: Optional[int] = None
        self.det_box = box.astype(np.float32)   # last matched detection box (not the KF box)

    @property
    def cls(self) -> int:
        return max(self.cls_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def box(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)

    @property
    def confirmed(self) -> bool:
        return self.confirmed_frame is not None

    def predict(self):
        if self.state != TRACKED:
            self.mean[7] = 0.0  # do not let lost tracks drift in height
        self.mean, self.cov = self._kf.predict(self.mean, self.cov)

    def update(self, box, score, cls, frame, min_hits):
        self.mean, self.cov = self._kf.update(self.mean, self.cov, xyxy_to_xyah(box))
        self.score = float(score)
        self.cls_votes[int(cls)] = self.cls_votes.get(int(cls), 0.0) + float(score)
        self.det_box = box.astype(np.float32)
        if frame == self.last_frame + 1 or self.state == TRACKED:
            self.hits += 1
        else:
            self.hits = max(self.hits, 1)
        self.last_frame = frame
        self.state = TRACKED
        if self.confirmed_frame is None and self.hits >= min_hits:
            self.confirmed_frame = frame


# ------------------------------------------------------------------------------------------
# Tracker
# ------------------------------------------------------------------------------------------
class ByteTracker:
    def __init__(self, high_thresh=0.45, low_thresh=0.1, new_track_thresh=0.5, match_thresh=0.8,
                 second_match_thresh=0.5, unconfirmed_match_thresh=0.7, track_buffer=30,
                 min_hits=3, group_fn=None, id_offset=0):
        self.high, self.low, self.new_thr = high_thresh, low_thresh, new_track_thresh
        self.match_thr, self.second_thr, self.unconf_thr = match_thresh, second_match_thresh, unconfirmed_match_thresh
        self.buffer, self.min_hits = track_buffer, min_hits
        self.group_fn = group_fn or (lambda c: str(c))
        self.tracks: List[Track] = []
        self._next_id = id_offset + 1
        self.removed: List[Track] = []   # tracks removed during the last update (for the memory)

    # ---------------------------------------------------------------------------------
    def _cost(self, tracks: List[Track], boxes, scores, groups, fuse=True):
        if not tracks or len(boxes) == 0:
            return np.zeros((len(tracks), len(boxes)), dtype=np.float32)
        tb = np.stack([t.box for t in tracks])
        iou = iou_matrix(tb, boxes)
        sim = iou * scores[None, :] if fuse else iou
        cost = 1.0 - sim
        tg = np.array([t.group for t in tracks])
        cost[tg[:, None] != np.asarray(groups)[None, :]] = 1e5  # class-group gating
        return cost

    @staticmethod
    def _assign(cost, thresh):
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        r, c = linear_sum_assignment(cost)
        matches, ur, uc = [], set(range(cost.shape[0])), set(range(cost.shape[1]))
        for i, j in zip(r, c):
            if cost[i, j] <= thresh:
                matches.append((i, j))
                ur.discard(i)
                uc.discard(j)
        return matches, sorted(ur), sorted(uc)

    # ---------------------------------------------------------------------------------
    def update(self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, frame: int) -> List[Track]:
        """Advance one frame. Returns confirmed tracks matched in this frame."""
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        classes = np.asarray(classes, dtype=np.int64).reshape(-1)
        groups = np.array([self.group_fn(int(c)) for c in classes], dtype=object)
        self.removed = []

        for t in self.tracks:
            t.predict()

        hi = scores >= self.high
        lo = (scores >= self.low) & ~hi
        hi_idx, lo_idx = np.where(hi)[0], np.where(lo)[0]

        active = [t for t in self.tracks if t.state in (TRACKED, LOST) and t.confirmed]
        unconfirmed = [t for t in self.tracks if not t.confirmed and t.state != REMOVED]

        # stage 1: high-score detections <-> confirmed (tracked + lost) tracks
        c1 = self._cost(active, boxes[hi_idx], scores[hi_idx], groups[hi_idx])
        m1, u_trk1, u_det1 = self._assign(c1, self.match_thr)
        for i, j in m1:
            d = hi_idx[j]
            active[i].update(boxes[d], scores[d], classes[d], frame, self.min_hits)

        # stage 2: low-score detections <-> remaining *tracked* tracks
        rem = [active[i] for i in u_trk1 if active[i].state == TRACKED]
        c2 = self._cost(rem, boxes[lo_idx], scores[lo_idx], groups[lo_idx], fuse=False)
        m2, u_trk2, _ = self._assign(c2, self.second_thr)
        for i, j in m2:
            d = lo_idx[j]
            rem[i].update(boxes[d], scores[d], classes[d], frame, self.min_hits)
        for i in u_trk2:
            rem[i].state = LOST

        # stage 3: remaining high detections <-> tentative tracks
        left_hi = hi_idx[u_det1]
        c3 = self._cost(unconfirmed, boxes[left_hi], scores[left_hi], groups[left_hi])
        m3, u_unc, u_det3 = self._assign(c3, self.unconf_thr)
        for i, j in m3:
            d = left_hi[j]
            unconfirmed[i].update(boxes[d], scores[d], classes[d], frame, self.min_hits)
        for i in u_unc:
            unconfirmed[i].state = REMOVED

        # new tracks
        for j in u_det3:
            d = left_hi[j]
            if scores[d] >= self.new_thr:
                t = Track(self._next_id, boxes[d], scores[d], classes[d], groups[d], frame)
                self._next_id += 1
                if self.min_hits <= 1:
                    t.confirmed_frame = frame
                t.state = TRACKED
                self.tracks.append(t)

        # retire tracks
        keep = []
        for t in self.tracks:
            if t.state == LOST and frame - t.last_frame > self.buffer:
                t.state = REMOVED
            if t.state == REMOVED:
                if t.confirmed:
                    self.removed.append(t)
                continue
            keep.append(t)
        self.tracks = keep
        return [t for t in self.tracks if t.state == TRACKED and t.confirmed and t.last_frame == frame]

    def flush(self) -> List[Track]:
        """End of video: return all confirmed tracks still alive."""
        alive = [t for t in self.tracks if t.confirmed]
        self.tracks = []
        return alive
