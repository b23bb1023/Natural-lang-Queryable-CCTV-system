"""Class-agnostic static-change detection (dual-rate background model).

A pixel whose appearance differs from the *long-term* background but agrees with the
*short-term* background has changed and then stayed changed: something was placed there or
removed from there. Pixels covered by people are masked out (people standing still are not
objects) and their evidence is frozen, not reset, while occluded. When a change region has
been static for `static_s` seconds it is reported once and absorbed into the long-term model,
so that a later removal of the same object shows up as a new change.

Added vs. removed is decided by comparing structure (gradient energy) inside the region in
the current frame and in the long-term background: a bag on a floor adds edges, its removal
takes them away.
"""
from dataclasses import dataclass
from typing import List, Sequence

import cv2
import numpy as np


@dataclass
class ChangeRegion:
    box: np.ndarray          # xyxy in full-resolution pixels
    kind: str                # 'added' | 'removed'
    onset_frame: int         # estimated frame at which the change happened
    report_frame: int
    area: float              # full-res pixel area
    cur_patch: np.ndarray    # BGR crop of the current frame (full-res)
    bg_patch: np.ndarray     # BGR crop of the long-term background (what used to be there)
    edge_ratio: float


def _u8(x: np.ndarray) -> np.ndarray:
    """float image -> uint8 with saturation (a plain astype wraps 256 -> 0)."""
    return np.clip(x, 0, 255).astype(np.uint8)


class StaticChangeDetector:
    def __init__(self, width: int, height: int, fps: float, alpha_long=0.0015, alpha_short=0.04,
                 diff_thresh=22.0, static_s=2.0, min_area=60, max_area_frac=0.05, person_pad=0.15,
                 edge_ratio=1.2, work_width=320, nuisance_prior=None):
        self.W, self.H = width, height
        self.s = min(1.0, work_width / float(width))
        self.w, self.h = int(round(width * self.s)), int(round(height * self.s))
        r = 25.0 / fps  # learning rates are specified for 25 fps
        self.aL, self.aS = 1 - (1 - alpha_long) ** r, 1 - (1 - alpha_short) ** r
        self.th = diff_thresh
        self.static_frames = max(1, int(round(static_s * fps)))
        self.warmup = int(round(3.0 * fps))
        self.min_area = min_area          # at working resolution
        self.max_area = max_area_frac * self.w * self.h
        self.pad = person_pad
        self.edge_ratio = edge_ratio
        self.bgL = None   # colour long-term background (float32, working res)
        self.bgS = None
        self.count = None
        self.onset = None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.nuisance_prior = None
        if nuisance_prior is not None:
            npr = np.load(nuisance_prior) if isinstance(nuisance_prior, str) else nuisance_prior
            self.nuisance_prior = cv2.resize(npr.astype(np.float32), (self.w, self.h), interpolation=cv2.INTER_NEAREST)
        self.ever_fired = None

    # ------------------------------------------------------------------------------------
    def _person_mask(self, boxes: Sequence) -> np.ndarray:
        m = np.zeros((self.h, self.w), np.uint8)
        for b in boxes:
            x1, y1, x2, y2 = [float(v) * self.s for v in b[:4]]
            pw, ph = (x2 - x1) * self.pad, (y2 - y1) * self.pad
            cv2.rectangle(m, (int(x1 - pw), int(y1 - ph)), (int(x2 + pw), int(y2 + ph)), 1, -1)
        return m.astype(bool)

    @staticmethod
    def _edge_energy(gray: np.ndarray) -> float:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.mean(np.sqrt(gx * gx + gy * gy)))

    def update(self, frame_idx: int, frame: np.ndarray, person_boxes: Sequence) -> List[ChangeRegion]:
        small = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        cur = cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)
        pmask = self._person_mask(person_boxes)
        free = ~pmask
        if self.bgL is None:
            self.bgL, self.bgS = cur.copy(), cur.copy()
            self.count = np.zeros((self.h, self.w), np.int32)
            self.onset = np.full((self.h, self.w), -1, np.int32)
            self.known = free.copy()            # background behind people in frame 0 is unknown
            self.nuisance = np.zeros((self.h, self.w), np.float32)
            if self.nuisance_prior is not None:
                self.nuisance += 2.0 * (self.nuisance_prior > 0.5)
            self.ever_fired = np.zeros((self.h, self.w), bool)
            return []
        # first sight of background that was hidden at start-up: take it as is
        if not self.known.all():
            reveal = free & ~self.known
            if reveal.any():
                self.bgL[reveal] = cur[reveal]
                self.bgS[reveal] = cur[reveal]
                self.known |= reveal
        # global gain compensation (auto-exposure, slow daylight changes); medians on a sub-grid
        sub = free[::4, ::4]
        if sub.sum() > 50:
            g_cur = cur[::4, ::4].mean(axis=2)[sub]
            g_bg = self.bgL[::4, ::4].mean(axis=2)[sub]
            gain = float(np.clip(np.median(g_cur) / max(np.median(g_bg), 1e-3), 0.5, 2.0))
        else:
            gain = 1.0
        # (clipped: when the scene darkens, gain < 1 and bright pixels would leave the 0..255 range, which
        # later wraps around in every uint8 conversion and poisons the long-term background)
        cur_c = np.clip(cur * (1.0 / gain), 0, 255) if abs(gain - 1.0) > 1e-3 else cur
        dL = cv2.absdiff(cur_c, self.bgL).max(axis=2) > self.th
        dS = cv2.absdiff(cur_c, self.bgS).max(axis=2) > self.th
        static = dL & ~dS & free

        # evidence: grows when static, decays when the pixel is visible and back to normal,
        # frozen under people (occlusion is not evidence of anything)
        self.count += static
        dec = free & ~static & ~dL
        np.subtract(self.count, 3 * dec, out=self.count)
        np.maximum(self.count, 0, out=self.count)
        # onset = first frame at which the change was *visible* (not hidden by a person)
        vis_changed = dL & free
        self.onset[vis_changed & (self.onset < 0)] = frame_idx
        self.onset[free & ~dL] = -1

        # selective background update (never learn people) - masked running averages
        free_u8 = free.view(np.uint8)
        cv2.accumulateWeighted(cur_c, self.bgS, self.aS, mask=free_u8)
        learn_L = (free & (self.count == 0)).view(np.uint8)
        cv2.accumulateWeighted(cur_c, self.bgL, self.aL, mask=learn_L)

        core = self.count >= self.static_frames
        if not core.any():
            return []
        # region extent: pixels at least half-way through the static test (a region becomes static
        # gradually; using only the core would cut it into fragments)
        ext = (self.count >= self.static_frames // 2).astype(np.uint8)
        ext = cv2.morphologyEx(ext, cv2.MORPH_CLOSE, self.kernel)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(ext, connectivity=8)
        regions = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            comp = lab == i
            if not core[comp].any():
                continue
            if area > self.max_area:
                self._absorb(comp, cur_c)  # too large: global illumination change, forget it
                continue
            if self.onset[comp].max() >= 0 and np.median(self.onset[comp][self.onset[comp] >= 0]) < self.warmup:
                self._absorb(comp, cur_c)  # start-up artefact: the first frames are not a reliable background
                continue
            if area < self.min_area:
                if self.count[comp].max() >= 3 * self.static_frames:
                    self._absorb(comp, cur_c)  # persistent speckle noise
                continue
            onset_vals = self.onset[comp]
            onset_vals = onset_vals[onset_vals >= 0]
            onset = int(np.median(onset_vals)) if len(onset_vals) else frame_idx - self.static_frames
            # added vs removed: structure in current frame vs long-term background
            x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(self.w, x + w + 2), min(self.h, y + h + 2)
            e_cur = self._edge_energy(cv2.cvtColor(_u8(cur_c[y0:y1, x0:x1]), cv2.COLOR_BGR2GRAY))
            e_bg = self._edge_energy(cv2.cvtColor(_u8(self.bgL[y0:y1, x0:x1]), cv2.COLOR_BGR2GRAY))
            ratio = (e_cur + 1e-3) / (e_bg + 1e-3)
            nuis = float(self.nuisance[comp].mean())
            self.nuisance[comp] += 1.0
            self.ever_fired |= comp
            touches_border = x <= 1 or y <= 1 or x + w >= self.w - 1 or y + h >= self.h - 1
            if ratio >= self.edge_ratio:
                kind = "added"
            elif ratio <= 1.0 / self.edge_ratio:
                kind = "removed"
            else:
                kind = None  # no clear gain/loss of structure: lighting, foliage, reflections
            if kind is None or touches_border or nuis >= 2.0:
                # ambiguous, partially out of view, or a place that keeps changing (learned nuisance)
                self._absorb(comp, cur_c)
                continue
            inv = 1.0 / self.s
            box = np.array([x * inv, y * inv, (x + w) * inv, (y + h) * inv], np.float32)
            bx1, by1, bx2, by2 = box.astype(int)
            bg_full = cv2.resize(_u8(self.bgL), (self.W, self.H))
            cur_patch = frame[max(0, by1 - 4):by2 + 4, max(0, bx1 - 4):bx2 + 4].copy()
            bg_patch = (bg_full[max(0, by1 - 4):by2 + 4, max(0, bx1 - 4):bx2 + 4] * gain).clip(0, 255).astype(np.uint8)
            regions.append(ChangeRegion(box, kind, onset, frame_idx, float(area) * inv * inv, cur_patch, bg_patch,
                                        float(ratio)))
            self._absorb(comp, cur_c)
        return regions

    def _absorb(self, comp: np.ndarray, cur_c: np.ndarray):
        # include the fringe: pixels around the component that were still below the extent threshold
        # would otherwise keep their counts and fire again later with the same onset (double report)
        ring = cv2.dilate(comp.astype(np.uint8), self.kernel, iterations=2).astype(bool)
        ring &= (self.count > 0) | comp
        self.bgL[ring] = cur_c[ring]
        self.bgS[ring] = cur_c[ring]
        self.count[ring] = 0
        self.onset[ring] = -1

    def background(self) -> np.ndarray:
        return cv2.resize(_u8(self.bgL), (self.W, self.H))
