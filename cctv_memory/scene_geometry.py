"""Scene geometry from the people in view: people are the calibration target.

For a roughly level camera, the image height of a standing person grows linearly with the image row of their
feet: h = a (v - v0), where v0 is the horizon row (Hoiem, Efros & Hebert, "Putting objects in perspective",
2006). Fitting a and v0 to confident person boxes gives
  * the scale at every row: pixels per metre at the depth of a ground point seen at row v (h / 1.7 m),
  * the camera height: 1.7 m / a,
  * with an assumed horizontal field of view (focal length): ground-plane positions in metres, hence speeds
    in m/s, motion toward / away from the camera and distances between people.
None of this needs user input; a camera looking straight down, or one with too few people, stays uncalibrated
and everything that depends on it falls back gracefully.
"""
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import nms_group

PERSON_HEIGHT_M = 1.7

# plausible box heights in metres (box height in the image, which for an elevated camera also contains some of
# the object's depth). Generous on purpose: only gross violations are rejected (see SIZE_SLACK).
SIZE_PRIORS_M: Dict[str, Tuple[float, float]] = {
    "person": (0.6, 2.3),
    "car": (0.9, 5.0),           # group: car / truck / bus
    "bike": (0.5, 2.4),          # group: bicycle / motorcycle
    "pet": (0.15, 1.4),          # group: cat / dog
    "livestock": (0.4, 2.8), "bear": (0.4, 2.8),
    "elephant": (0.8, 6.5), "giraffe": (0.8, 6.5), "zebra": (0.6, 3.0),
    "object": (0.04, 1.8),       # portable objects (lower bound only: they can sit on tables and shelves)
}
SIZE_SLACK = 1.8                 # accepted range: [lo / SLACK, hi * SLACK]
NO_SIZE_CHECK = {"bird"}         # can fly: the ground model does not apply


@dataclass
class SceneCalibration:
    """Person height in pixels as a function of the foot row: h = a v + b.

    mode 'perspective': an ordinary CCTV view; the horizon v0 = -b / a lies above the people and the camera
                        height (1.7 m / a) is believable. Ground positions follow Hoiem et al.
    mode 'scale':       a steep or far view (people are about the same size everywhere); only the local scale
                        is trusted, and ground positions integrate it along the image rows."""
    width: int
    height: int
    a: float
    b: float
    mode: str = "perspective"
    hfov_deg: float = 75.0        # assumed horizontal field of view (depth in metres, perspective mode only)
    person_h: float = PERSON_HEIGHT_M
    n_obs: int = 0
    n_tracks: int = 0
    rel_resid: float = 0.0        # median |residual| / height of the fit

    @property
    def v0(self) -> Optional[float]:
        return -self.b / self.a if self.a > 1e-9 else None

    @property
    def camera_height_m(self) -> Optional[float]:
        return self.person_h / self.a if self.mode == "perspective" else None

    @property
    def focal_px(self) -> float:
        return self.width / (2.0 * math.tan(math.radians(self.hfov_deg) / 2.0))

    def ppm(self, v: float) -> Optional[float]:
        """Pixels per metre for things standing on the ground at image row v (None above the horizon)."""
        h = self.a * v + self.b
        return h / self.person_h if h > 1.0 else None

    def ground(self, u: float, v: float) -> Optional[Tuple[float, float]]:
        """Image point on the ground (e.g. the feet) -> (X to the right, Z away from the camera) in metres."""
        p = self.ppm(v)
        if p is None:
            return None
        if self.mode == "perspective":
            d = v - self.v0
            yc = self.camera_height_m
            return (u - self.width / 2.0) * yc / d, self.focal_px * yc / d
        # scale mode: dZ = -dv / ppm(v) integrated from the bottom row, X from the local scale
        x = (u - self.width / 2.0) / p
        if self.a > 1e-6:
            z = self.person_h / self.a * math.log(max(self.a * self.height + self.b, 1.0) / (self.a * v + self.b))
        else:
            z = (self.height - v) * self.person_h / self.b
        return x, z

    def height_m(self, box) -> Optional[float]:
        p = self.ppm(float(box[3]))
        return (float(box[3]) - float(box[1])) / p if p else None

    def plausible(self, box, label: str) -> bool:
        """False only for a gross size violation for something standing at the box's bottom row."""
        if label in NO_SIZE_CHECK:
            return True
        g = nms_group(label)
        lo, hi = SIZE_PRIORS_M.get(label, SIZE_PRIORS_M.get(g, SIZE_PRIORS_M["object"]))
        h = self.height_m(box)
        if h is None:
            return True   # at / above the horizon: no ground contact to reason about
        if h < lo / SIZE_SLACK:
            return False
        if label == "person" or (g in SIZE_PRIORS_M and g != "object"):
            return h <= hi * SIZE_SLACK   # movers stand on the ground; portable objects may be on a table
        return True

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(calibrated=True, v0=self.v0, camera_height_m=self.camera_height_m, focal_px=round(self.focal_px, 1))
        return d


class SceneCalibrator:
    """Collects confident, upright, untruncated person boxes and fits h = a (v - v0) robustly."""

    def __init__(self, width: int, height: int, hfov_deg: float = 75.0, min_obs: int = 60, min_tracks: int = 4,
                 min_span: float = 0.12, max_obs: int = 6000, seed: int = 0):
        self.W, self.H, self.hfov = width, height, hfov_deg
        self.min_obs, self.min_tracks, self.min_span, self.max_obs = min_obs, min_tracks, min_span, max_obs
        self.obs: List[Tuple[float, float, int]] = []      # (foot row, height, track id)
        self._seen = 0
        self._rng = np.random.default_rng(seed)
        self.calib: Optional[SceneCalibration] = None
        self._last_fit_n = 0

    def add(self, box, conf: float, track_id: int):
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        h, w = y2 - y1, x2 - x1
        m = 0.02 * self.H
        if conf < 0.5 or h < 16 or w <= 0 or y1 <= m or y2 >= self.H - m or x1 <= 1 or x2 >= self.W - 1:
            return   # truncated by the image border: its height is not the person's height
        if not 1.6 <= h / w <= 5.0:
            return   # sitting, bending, lying, or two people in one box
        self._seen += 1
        item = (y2, h, int(track_id))
        if len(self.obs) < self.max_obs:
            self.obs.append(item)
        else:   # reservoir sampling keeps an unbiased sample of the whole video
            k = int(self._rng.integers(0, self._seen))
            if k < self.max_obs:
                self.obs[k] = item

    def maybe_fit(self, every: int = 150) -> Optional[SceneCalibration]:
        if self._seen - self._last_fit_n >= every:
            self.fit()
        return self.calib

    def fit(self) -> Optional[SceneCalibration]:
        from scipy.stats import theilslopes

        self._last_fit_n = self._seen
        if len(self.obs) < self.min_obs or len({t for _, _, t in self.obs}) < self.min_tracks:
            return self.calib
        arr = np.array(self.obs, np.float64)
        v, h = arr[:, 0], arr[:, 1]
        if np.percentile(v, 95) - np.percentile(v, 5) < self.min_span * self.H:
            return self.calib  # everybody at the same distance: the slope is not observable
        idx = self._rng.choice(len(v), size=min(len(v), 900), replace=False)
        a, b = theilslopes(h[idx], v[idx])[:2]
        if a <= 0:
            return self.calib
        # refit without people who are much shorter than expected (sitting, partly hidden) or much taller
        pred = a * v + b
        keep = (h > 0.8 * pred) & (h < 1.35 * pred)
        if keep.sum() >= self.min_obs // 2:
            vi, hi_ = v[keep], h[keep]
            idx = self._rng.choice(len(vi), size=min(len(vi), 900), replace=False)
            a, b = theilslopes(hi_[idx], vi[idx])[:2]
        if a < 0:
            return self.calib
        pred = a * v + b
        rel = float(np.median(np.abs(h - pred) / np.maximum(pred, 1.0)))
        if rel > 0.22 or a * self.H + b <= 1.0 or a * 0 + b <= 1.0 and a * np.percentile(v, 2) + b <= 1.0:
            return self.calib   # the model does not explain the data, or predicts non-positive heights in view
        yc = PERSON_HEIGHT_M / a if a > 1e-9 else float("inf")
        v0 = -b / a if a > 1e-9 else -float("inf")
        perspective = 0.8 <= yc <= 15.0 and v0 < np.percentile(v, 2) - 5
        self.calib = SceneCalibration(self.W, self.H, float(a), float(b), "perspective" if perspective else "scale",
                                      self.hfov, PERSON_HEIGHT_M, len(self.obs), len({t for _, _, t in self.obs}), rel)
        return self.calib
