"""Dataset helpers: CAVIAR ground-truth parsing, frame listing and the train/test split."""
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

CAVIAR_FPS = 25.0

# Sequence-level split. Detector fine-tuning only ever sees TRAIN (+VAL for model selection).
# DEV (LeftBag) was used to debug the full system during development and is reported separately.
# Test numbers are computed on the 11 TEST sequences. (Disclosure: raw change-channel outputs on some
# test sequences were looked at early in development; no threshold was tuned on test metrics.)
CAVIAR_DEV = ["LeftBag"]
CAVIAR_TEST = [
    "LeftBag_AtChair", "LeftBag_BehindChair", "LeftBag_PickedUp", "LeftBox",
    "Walk2", "Browse2", "Browse_WhileWaiting2", "Meet_WalkSplit", "Meet_Crowd",
    "Fight_RunAway2", "Rest_SlumpOnFloor",
]
CAVIAR_VAL = ["Meet_WalkTogether2", "Browse3"]
CAVIAR_TRAIN = [
    "Walk1", "Walk3", "Browse1", "Browse4", "Browse_WhileWaiting1", "Rest_InChair",
    "Rest_FallOnFloor", "Rest_WiggleOnFloor", "Meet_WalkTogether1", "Meet_Split_3rdGuy",
    "Split", "Fight_RunAway1", "Fight_OneManDown", "Fight_Chase",
]


@dataclass
class GTTrack:
    tid: int
    role: str                       # 'walker', 'browser', 'leaving object', ...
    frames: List[int] = field(default_factory=list)
    boxes: List[Tuple[float, float, float, float]] = field(default_factory=list)  # xyxy

    @property
    def is_object(self) -> bool:
        return "object" in self.role

    @property
    def first(self) -> int:
        return self.frames[0]

    @property
    def last(self) -> int:
        return self.frames[-1]


@dataclass
class GTSequence:
    name: str
    n_frames: int
    width: int
    height: int
    fps: float
    tracks: Dict[int, GTTrack]
    frame_paths: List[str]

    def persons(self) -> List[GTTrack]:
        return [t for t in self.tracks.values() if not t.is_object]

    def objects(self) -> List[GTTrack]:
        return [t for t in self.tracks.values() if t.is_object]

    def boxes_at(self, frame: int, objects: bool = False):
        out = []
        for t in self.tracks.values():
            if t.is_object != objects:
                continue
            # frames are sorted -> binary search would be faster, sequences are small
            try:
                i = t.frames.index(frame)
            except ValueError:
                continue
            out.append((t.tid, t.boxes[i]))
        return out


def list_caviar_frames(seq_dir: str, seq: str) -> List[str]:
    pat = re.compile(r"^" + re.escape(seq) + r"(\d+)\.jpg$")
    items = []
    for f in os.listdir(os.path.join(seq_dir, "frames")):
        m = pat.match(f)
        if m:
            items.append((int(m.group(1)), os.path.join(seq_dir, "frames", f)))
    items.sort()
    # frame numbers are contiguous and start at 0
    return [p for _, p in items]


def _text(node, tag):
    e = node.find(".//" + tag)
    return e.text.strip().lower() if e is not None and e.text else ""


def load_caviar(root: str, seq: str) -> GTSequence:
    seq_dir = os.path.join(root, seq)
    frames = list_caviar_frames(seq_dir, seq)
    xml = ET.parse(os.path.join(seq_dir, "gt.xml")).getroot()
    tracks: Dict[int, GTTrack] = {}
    n_gt = 0
    for fr in xml.findall("frame"):
        n = int(fr.get("number"))
        n_gt = max(n_gt, n + 1)
        ol = fr.find("objectlist")
        if ol is None:
            continue
        for o in ol.findall("object"):
            b = o.find("box")
            xc, yc, w, h = (float(b.get(k)) for k in ("xc", "yc", "w", "h"))
            tid = int(o.get("id"))
            role = _text(o, "role")
            t = tracks.setdefault(tid, GTTrack(tid, role))
            if "object" in role:
                t.role = role
            t.frames.append(n)
            t.boxes.append((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
    n_frames = min(n_gt, len(frames))
    return GTSequence(seq, n_frames, 384, 288, CAVIAR_FPS, tracks, frames[:n_frames])
