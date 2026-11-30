"""Frame sources (video files or image folders) and clip export."""
import os
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
# containers whose frame count / frame seeking OpenCV gets wrong (no index: MPEG program/elementary
# streams, WebM / Ogg). For these we count by decoding once and read frames sequentially.
UNINDEXED_EXTS = (".mpg", ".mpeg", ".m1v", ".m2v", ".vob", ".ts", ".webm", ".ogv", ".ogg")


class FrameSource:
    """Uniform access to a video file or an ordered list of image files."""

    def __init__(self, source, fps: Optional[float] = None):
        self.paths: Optional[List[str]] = None
        if isinstance(source, (list, tuple)):
            self.paths = list(source)
        elif os.path.isdir(source):
            self.paths = sorted(os.path.join(source, f) for f in os.listdir(source) if f.lower().endswith(IMAGE_EXTS))
        self.source = source
        self.seek_ok = True
        if self.paths is not None:
            if not self.paths:
                raise IOError(f"no images ({', '.join(IMAGE_EXTS)}) found in {source!r}")
            first = cv2.imread(self.paths[0])
            if first is None:
                raise IOError(f"cannot read image {self.paths[0]}")
            self.height, self.width = first.shape[:2]
            self.n_frames = len(self.paths)
            self.fps = fps or 25.0
        else:
            if not os.path.exists(source):
                raise IOError(f"video not found: {source}")
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise IOError(f"cannot open video {source}")
            self.fps = fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.seek_ok = not source.lower().endswith(UNINDEXED_EXTS)
            if n <= 1 or not self.seek_ok:
                # the container's frame count is missing or unreliable (e.g. MPEG-1 reports 3 for 295 frames):
                # count by decoding once (grab() does not convert to BGR, so this is fast)
                n = 0
                while cap.grab():
                    n += 1
            cap.release()
            self.n_frames = n

    def __len__(self):
        return self.n_frames

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        if self.paths is not None:
            for i, p in enumerate(self.paths):
                frame = cv2.imread(p)
                if frame is None:
                    raise IOError(f"cannot read image {p}")
                yield i, frame
        else:
            cap = cv2.VideoCapture(self.source)
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield i, frame
                i += 1
            cap.release()
            self.n_frames = i

    def _open_at(self, idx: int) -> cv2.VideoCapture:
        """A capture positioned so that the next read() returns frame `idx`."""
        cap = cv2.VideoCapture(self.source)
        if self.seek_ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        else:
            for _ in range(idx):   # seeking lands on key frames in these containers: decode up to idx
                if not cap.grab():
                    break
        return cap

    def read(self, idx: int) -> Optional[np.ndarray]:
        if self.paths is not None:
            return cv2.imread(self.paths[min(max(idx, 0), len(self.paths) - 1)])
        cap = self._open_at(max(0, idx))
        ok, frame = cap.read()
        cap.release()
        return frame if ok else None


def export_clip(src: FrameSource, f0: int, f1: int, out_path: str, boxes=None, label: str = "",
                max_width: int = 640) -> str:
    """Write frames [f0, f1] to a browser-playable clip with optional per-frame boxes and return its path.

    H.264 (.mp4) is tried first, then WebM/VP8 (both play in browsers), then MPEG-4 Part 2 (.mp4).
    The extension of `out_path` is replaced accordingly. Raises if the range is empty, no codec can be
    opened, or no frame could be decoded.
    boxes: dict frame -> list of (xyxy, text, bgr)"""
    f0, f1 = max(0, int(f0)), min(len(src) - 1, int(f1))
    if f1 < f0:
        raise ValueError(f"empty frame range [{f0}, {f1}] for a source of {len(src)} frames")
    scale = min(1.0, max_width / src.width)
    size = (int(src.width * scale) // 2 * 2, int(src.height * scale) // 2 * 2)
    size = (max(size[0], 2), max(size[1], 2))
    writer = None
    base = os.path.splitext(out_path)[0]
    for ext, fourcc in ((".mp4", "avc1"), (".webm", "VP80"), (".mp4", "mp4v")):
        out_path = base + ext
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), src.fps, size)
        if writer.isOpened():
            break
        writer.release()
        writer = None
    if writer is None:
        raise IOError("no video codec available (tried H.264, VP8/WebM and MPEG-4)")
    cap = src._open_at(f0) if src.paths is None else None
    written = 0
    for f in range(f0, f1 + 1):
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = cv2.imread(src.paths[f])
            if frame is None:
                continue
        if boxes and f in boxes:
            for xyxy, text, col in boxes[f]:
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                if text:
                    cv2.putText(frame, text, (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        if label:
            cv2.putText(frame, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        writer.write(cv2.resize(frame, size))
        written += 1
    writer.release()
    if cap is not None:
        cap.release()
    if written == 0:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise IOError(f"no frame could be decoded in [{f0}, {f1}] from {src.source}")
    return out_path
