"""Object detection (Ultralytics YOLO) with batching and an on-disk detection cache.

Two detectors can be combined: a person detector (optionally fine-tuned to the camera domain)
and a general COCO object detector for portable objects. On ordinary cameras one COCO model
does both jobs."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import ANIMALS, OPEN_OBJECTS, PERSON, PORTABLE_OBJECTS, VEHICLES
from . import paths as _paths


def default_device():
    """CUDA if present, else Apple-silicon GPU (MPS), else CPU."""
    import torch

    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Detections:
    xyxy: np.ndarray    # (N,4) float32
    conf: np.ndarray    # (N,)  float32
    cls: np.ndarray     # (N,)  int64 (COCO ids; person = 0)

    @staticmethod
    def empty():
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))

    def select(self, mask):
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask])

    def __len__(self):
        return len(self.conf)

    @staticmethod
    def concat(items):
        items = [d for d in items if len(d)]
        if not items:
            return Detections.empty()
        return Detections(np.concatenate([d.xyxy for d in items]), np.concatenate([d.conf for d in items]),
                          np.concatenate([d.cls for d in items]))


class YoloDetector:
    def __init__(self, weights: str, classes: Optional[Sequence[int]] = None, imgsz: int = 640,
                 conf: float = 0.08, iou: float = 0.6, half: bool = True, device=None,
                 class_map: Optional[Dict[int, int]] = None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.classes = list(classes) if classes is not None else None
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.device = device if device is not None else default_device()
        self.half = half and self.device not in ("cpu", "mps")   # fp16 only on CUDA
        self.class_map = class_map  # map model class ids -> COCO ids (fine-tuned single-class models)
        self.names = self.model.names

    def __call__(self, frames: List[np.ndarray]) -> List[Detections]:
        kw = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou, classes=self.classes, device=self.device,
                  verbose=False)
        if getattr(self, "_legacy_half", False):
            res = self.model.predict(frames, half=self.half, **kw)
        else:
            try:   # Ultralytics >= 8.4: precision via `quantize`
                res = self.model.predict(frames, quantize=16 if self.half else None, **kw)
            except (SyntaxError, TypeError, KeyError) as e:   # older releases only know `half`
                if "quantize" not in str(e):
                    raise
                self._legacy_half = True
                res = self.model.predict(frames, half=self.half, **kw)
        out = []
        for r in res:
            b = r.boxes
            cls = b.cls.cpu().numpy().astype(np.int64)
            if self.class_map is not None:
                cls = np.array([self.class_map.get(int(c), -1) for c in cls], dtype=np.int64)
            out.append(Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32), cls))
        return out


class DetectorBank:
    """Runs a person detector and (optionally) a separate COCO object detector.

    * person_weights is a COCO model and object_weights is None -> one model detects persons
      and portable objects (the default for ordinary cameras / phone videos).
    * person_weights is a domain fine-tuned person model -> object_weights (a COCO model)
      supplies the portable objects, or None to rely on the class-agnostic change channel only.
    """

    def __init__(self, person_weights: str = "yolo26m.pt", object_weights: Optional[str] = None,
                 imgsz: int = 640, conf: float = 0.08, half: bool = True, device=None, movers: bool = True):
        probe = YoloDetector(person_weights, imgsz=imgsz, conf=conf, half=half, device=device)
        coco = len(probe.names) >= 80
        others = list(PORTABLE_OBJECTS) + (list(VEHICLES) + list(ANIMALS) if movers else [])
        self.objects = None
        if coco and object_weights is None:
            probe.classes = [PERSON] + others
            self.person = probe
        else:
            probe.classes = [PERSON] if coco else None
            self.person = probe
            if object_weights:
                self.objects = YoloDetector(object_weights, classes=others, imgsz=imgsz,
                                            conf=max(conf, 0.15), half=half, device=device)

    def __call__(self, frames: List[np.ndarray]) -> List[Detections]:
        p = self.person(frames)
        if self.objects is None:
            return p
        o = self.objects(frames)
        return [Detections.concat([a, b]) for a, b in zip(p, o)]

    def detect_open_vocab(self, frame: np.ndarray, weights: str = "yoloe-26m-seg.pt", conf: float = 0.25,
                          imgsz: Optional[int] = None) -> Detections:
        """Portable things COCO does not know (config.OPEN_OBJECTS), with a text-prompted YOLOE model."""
        if getattr(self, "_ov", None) is None:
            import os

            from ultralytics import YOLOE
            here = _paths.MODELS
            w = os.path.join(here, weights) if not os.path.isabs(weights) and os.path.isdir(here) else weights
            self._ov = YOLOE(w)
            # the text encoder (mobileclip2_b.ts) is looked up / downloaded in the working directory: use models/
            cwd = os.getcwd()
            try:
                if os.path.isdir(here):
                    os.chdir(here)
                self._ov.set_classes(list(OPEN_OBJECTS.values()))
            finally:
                os.chdir(cwd)
            self._ov_ids = np.array(list(OPEN_OBJECTS), np.int64)
        H, W = frame.shape[:2]
        sz = imgsz or (1280 if W >= 1280 else 640)
        r = self._ov.predict(frame, imgsz=sz, conf=conf, device=self.person.device, verbose=False)[0]
        if len(r.boxes) == 0:
            return Detections.empty()
        cls = self._ov_ids[r.boxes.cls.cpu().numpy().astype(np.int64)]
        return Detections(r.boxes.xyxy.cpu().numpy().astype(np.float32), r.boxes.conf.cpu().numpy().astype(np.float32), cls)

    def detect_objects_tiled(self, frame: np.ndarray, tile: int = 960, overlap: int = 64) -> Detections:
        """Portable objects only, on overlapping tiles of the full-resolution frame (small things in HD video)."""
        model = self.objects if self.objects is not None else (self.person if len(self.person.names) >= 80 else None)
        if model is None:
            return Detections.empty()
        H, W = frame.shape[:2]
        cols, rows = max(1, int(np.ceil(W / tile))), max(1, int(np.ceil(H / tile)))
        tw, th = int(np.ceil(W / cols)) + overlap, int(np.ceil(H / rows)) + overlap
        crops, offs = [], []
        for r in range(rows):
            for c in range(cols):
                x0 = min(max(0, c * (W // cols) - overlap // 2), max(0, W - tw))
                y0 = min(max(0, r * (H // rows) - overlap // 2), max(0, H - th))
                crops.append(frame[y0:y0 + th, x0:x0 + tw])
                offs.append((x0, y0))
        saved = model.classes
        model.classes = list(PORTABLE_OBJECTS)
        try:
            outs = model(crops)
        finally:
            model.classes = saved
        parts = []
        for d, (x0, y0) in zip(outs, offs):
            if len(d):
                parts.append(Detections(d.xyxy + np.array([x0, y0, x0, y0], np.float32), d.conf, d.cls))
        return Detections.concat(parts)


def save_detection_cache(path: str, dets: List[Detections]):
    lens = np.array([len(d) for d in dets], dtype=np.int64)
    all_d = Detections.concat(dets)
    np.savez_compressed(path, lens=lens, xyxy=all_d.xyxy, conf=all_d.conf, cls=all_d.cls)


def load_detection_cache(path: str) -> List[Detections]:
    with np.load(path) as z:   # read each array once (indexing an NpzFile decompresses it every time)
        lens, xyxy, conf, cls = z["lens"], z["xyxy"], z["conf"], z["cls"]
    out, k = [], 0
    for n in lens:
        out.append(Detections(xyxy[k:k + n], conf[k:k + n], cls[k:k + n]))
        k += n
    return out
