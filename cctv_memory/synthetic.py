"""Semi-synthetic object-permanence benchmark (CAVIAR-OP).

Real object crops (the bags / box left in the CAVIAR lobby) are composited into real test
sequences. Each object is *placed* while an annotated person stands over the spot and, in most
cases, *picked up* later while a person again covers it -- the visual signature of a real drop /
pick-up. People always stay in front of the object: their pixels are recovered with a
background-median foreground mask inside their ground-truth boxes. The schedule gives exact
APPEAR / DISAPPEAR ground truth, including events that happen under occlusion and long periods
in which people walk over an object that does not move (which must *not* trigger a disappearance).
"""
import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np

from .datasets import GTSequence
from .video_io import FrameSource

# (sequence, frame, xyxy) of real left objects that are fully visible at that frame
SPRITE_SOURCES = [
    ("LeftBag", 1150, (300, 99, 320, 125)),
    ("LeftBag_PickedUp", 800, (208, 25, 230, 43)),
    ("LeftBox", 760, (136, 150, 156, 173)),
    ("LeftBag_AtChair", 700, (61, 120, 75, 133)),
]


@dataclass
class SynthObject:
    sprite_id: int
    x: int            # top-left corner
    y: int
    place: int        # first frame visible
    remove: Optional[int]  # first frame no longer visible (None: stays until the end)
    angle: int
    scale: float
    hue: int

    def box(self, sprites):
        h, w = sprites[self.sprite_id].shape[:2]
        return (self.x, self.y, self.x + w, self.y + h)


def load_sprites(caviar_root: str, load_fn) -> List[np.ndarray]:
    out = []
    for seq, f, (x1, y1, x2, y2) in SPRITE_SOURCES:
        gt = load_fn(caviar_root, seq)
        img = cv2.imread(gt.frame_paths[f])
        out.append(img[y1:y2, x1:x2].copy())
    return out


def transform_sprite(sp: np.ndarray, angle: int, scale: float, hue: int) -> np.ndarray:
    k = (angle // 90) % 4
    sp = np.ascontiguousarray(np.rot90(sp, k))
    sp = cv2.resize(sp, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    if hue:
        hsv = cv2.cvtColor(sp, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(int) + hue) % 180
        hsv[..., 1] = np.clip(hsv[..., 1].astype(int) + 60, 0, 255)
        sp = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return sp


def soft_alpha(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    r = np.sqrt(((yy - cy) / (h / 2)) ** 2 + ((xx - cx) / (w / 2)) ** 2)
    return np.clip((1.15 - r) / 0.3, 0, 1)


def background_median(gt: GTSequence, n: int = 60) -> np.ndarray:
    idx = np.linspace(0, gt.n_frames - 1, n).astype(int)
    stack = np.stack([cv2.imread(gt.frame_paths[i]) for i in idx])
    return np.median(stack, axis=0).astype(np.uint8)


def make_schedule(gt: GTSequence, rng: np.random.Generator, n_objects: int = 3, avoid=None,
                  sprite_shapes=None) -> List[SynthObject]:
    """Choose locations on people's paths and times when a person covers the spot."""
    fps = gt.fps
    persons = gt.persons()
    occupied: List[tuple] = []
    for t in gt.objects():  # keep away from real left objects
        occupied.append(tuple(int(v) for v in t.boxes[len(t.boxes) // 2]))
    objs: List[SynthObject] = []
    tries = 0
    while len(objs) < n_objects and tries < 400:
        tries += 1
        tr = persons[rng.integers(len(persons))]
        if len(tr.frames) < fps * 2:
            continue
        k = rng.integers(len(tr.frames))
        f_p = tr.frames[k]
        if f_p < 2 * fps or f_p > gt.n_frames - 12 * fps:
            continue
        bx = tr.boxes[k]
        cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
        sid = int(rng.integers(len(sprite_shapes)))
        angle = int(rng.choice([0, 90, 180, 270]))
        scale = float(rng.uniform(0.9, 1.3))
        hue = int(rng.choice([0, 0, 30, 60, 100, 150]))
        h, w = sprite_shapes[sid]
        if angle in (90, 270):
            h, w = w, h
        h, w = int(h * scale), int(w * scale)
        x, y = int(cx - w / 2 + rng.integers(-6, 7)), int(cy - h / 2 + rng.integers(-6, 7))
        if x < 12 or y < 12 or x + w > gt.width - 12 or y + h > gt.height - 12:
            continue
        box = (x, y, x + w, y + h)
        if avoid is not None and avoid[y:y + h, x:x + w].mean() > 0.3:
            continue
        if any(not (box[2] + 15 < o[0] or o[2] + 15 < box[0] or box[3] + 15 < o[1] or o[3] + 15 < box[1])
               for o in occupied):
            continue
        # removal: first time >= 8 s later that some person covers the spot
        cover = []
        for t in persons:
            for f, b in zip(t.frames, t.boxes):
                if f > f_p + 8 * fps and f < gt.n_frames - 4 * fps:
                    ix = max(0, min(b[2], box[2]) - max(b[0], box[0]))
                    iy = max(0, min(b[3], box[3]) - max(b[1], box[1]))
                    if ix * iy > 0.4 * w * h:
                        cover.append(f)
        remove = None
        if cover and rng.random() < 0.85:
            cover.sort()
            # middle of the first contiguous covering interval
            run = [cover[0]]
            for f in cover[1:]:
                if f - run[-1] <= 2:
                    run.append(f)
                else:
                    break
            remove = run[len(run) // 2]
        elif rng.random() < 0.5 and f_p + 10 * fps < gt.n_frames - 5 * fps:
            remove = int(rng.integers(f_p + 10 * fps, gt.n_frames - 5 * fps))  # vanishes unoccluded
        occupied.append(box)
        objs.append(SynthObject(sid, x, y, int(f_p), None if remove is None else int(remove), angle, scale, hue))
    return objs


class SyntheticSource(FrameSource):
    """FrameSource that composites the scheduled objects on the fly."""

    def __init__(self, gt: GTSequence, objs: List[SynthObject], sprites: List[np.ndarray], bg: np.ndarray,
                 box_occlusion: bool = False):
        super().__init__(gt.frame_paths, fps=gt.fps)
        self.box_occlusion = box_occlusion  # hide the object under the whole person box (long-occlusion test)
        self.gt, self.objs, self.bg = gt, objs, bg
        self.sprites = [transform_sprite(sprites[o.sprite_id], o.angle, o.scale, o.hue) for o in objs]
        self.alphas = [soft_alpha(*s.shape[:2]) for s in self.sprites]
        self.person_boxes: Dict[int, list] = {}
        for t in gt.persons():
            for f, b in zip(t.frames, t.boxes):
                self.person_boxes.setdefault(f, []).append(b)

    def boxes(self):
        return [(o.x, o.y, o.x + s.shape[1], o.y + s.shape[0]) for o, s in zip(self.objs, self.sprites)]

    def _compose(self, idx: int, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        for o, sp, al in zip(self.objs, self.sprites, self.alphas):
            if idx < o.place or (o.remove is not None and idx >= o.remove):
                continue
            h, w = sp.shape[:2]
            x, y = o.x, o.y
            region = out[y:y + h, x:x + w].astype(np.float32)
            a = al.copy()
            # people stay in front of the object
            for b in self.person_boxes.get(idx, []):
                bx1, by1 = int(max(b[0], x)) - x, int(max(b[1], y)) - y
                bx2, by2 = int(min(b[2], x + w)) - x, int(min(b[3], y + h)) - y
                if bx2 <= bx1 or by2 <= by1:
                    continue
                diff = np.abs(frame[y + by1:y + by2, x + bx1:x + bx2].astype(np.int16) -
                              self.bg[y + by1:y + by2, x + bx1:x + bx2].astype(np.int16)).max(axis=2)
                fg = (diff > 25).astype(np.float32)
                if self.box_occlusion:
                    fg[:] = 1.0
                fg = cv2.dilate(fg, np.ones((3, 3), np.uint8))
                a[by1:by2, bx1:bx2] *= (1 - fg)
            a3 = a[..., None]
            out[y:y + h, x:x + w] = (region * (1 - a3) + sp.astype(np.float32) * a3).clip(0, 255).astype(np.uint8)
        return out

    def __iter__(self):
        for i, p in enumerate(self.paths):
            yield i, self._compose(i, cv2.imread(p))

    def read(self, idx: int):
        idx = min(max(idx, 0), len(self.paths) - 1)
        return self._compose(idx, cv2.imread(self.paths[idx]))

    def gt_events(self) -> List[dict]:
        ev = []
        for k, (o, b) in enumerate(zip(self.objs, self.boxes())):
            ev.append({"type": "APPEAR", "frame": o.place, "box": b, "gt_id": 1000 + k})
            if o.remove is not None:
                ev.append({"type": "DISAPPEAR", "frame": o.remove, "box": b, "gt_id": 1000 + k})
        return ev


def save_schedule(path, schedules: Dict[str, List[SynthObject]]):
    with open(path, "w") as f:
        json.dump({k: [o.__dict__ for o in v] for k, v in schedules.items()}, f, indent=1)


def load_schedule(path) -> Dict[str, List[SynthObject]]:
    with open(path) as f:
        d = json.load(f)
    return {k: [SynthObject(**o) for o in v] for k, v in d.items()}


def make_occlusion_schedule(gt: GTSequence, rng: np.random.Generator, sprite_shapes, still_s: float = 3.0,
                            max_objects: int = 3) -> List[SynthObject]:
    """Stress test for object permanence: put an object where a real person will later *stand still* for at
    least `still_s` seconds (long occlusion). Objects are never removed, so every DISAPPEAR is a false alarm."""
    fps = gt.fps
    need = int(still_s * fps)
    objs: List[SynthObject] = []
    used = []
    for t in gt.persons():
        if len(objs) >= max_objects:
            break
        f, b = np.array(t.frames), np.array(t.boxes)
        c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
        k = 0
        while k + need < len(f) and len(objs) < max_objects:
            seg = c[k:k + need]
            if f[k + need - 1] - f[k] == need - 1 and np.linalg.norm(seg - seg.mean(0), axis=1).max() < 4.0:
                a = int(f[k])
                place = a - int(rng.integers(int(3 * fps), int(6 * fps)))
                if place < int(4 * fps):
                    k += need
                    continue
                sid = int(rng.integers(len(sprite_shapes)))
                h, w = sprite_shapes[sid]
                cx, cy = seg.mean(0)
                x, y = int(cx - w / 2), int(cy - h / 2)
                box = (x, y, x + w, y + h)
                if x < 12 or y < 12 or x + w > gt.width - 12 or y + h > gt.height - 12 or any(
                        not (box[2] + 15 < u[0] or u[2] + 15 < box[0] or box[3] + 15 < u[1] or u[3] + 15 < box[1])
                        for u in used):
                    k += need
                    continue
                used.append(box)
                objs.append(SynthObject(sid, x, y, place, None, 0, 1.0, int(rng.choice([0, 60, 100]))))
                k += 4 * need
            else:
                k += 5
    return objs
