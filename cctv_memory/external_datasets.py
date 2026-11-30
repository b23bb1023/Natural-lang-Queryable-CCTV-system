"""Loaders for the extra datasets in data/external (sources, licences and layout: data/external/MANIFEST.md).

Every loader returns an ExternalGT: the footage (a video path or a list of frame files), its geometry, ground-
truth tracks (GTTrack, `role` = what the thing is) and ground-truth events in the format used by
evaluation.match_events: {"type", "frame", "box", "gt_id", "label"}.

  CAVIAR set 2 (Lisbon)   people, complete boxes          -> ENTER / EXIT
  UrbanTracker            pedestrians, cars, bikes, complete boxes in the annotated range -> ENTER / EXIT
  MEVA (KPF)              activity-centric: only things taking part in an annotated activity have boxes, so
                          the events are taken from the activities (enters / exits through a structure,
                          puts down / picks up an object, abandons a package). Scores on MEVA are recall-
                          oriented: an unannotated person walking by is not an error of the system.
  PIROPO (overhead)       people as points, per frame     -> people-count ground truth
  Mall (CUHK)             head positions, per frame       -> people-count ground truth
"""
import ast
import glob
import os
import re
import sqlite3
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Union

from .datasets import GTTrack
from . import paths as _paths

HERE = os.path.dirname(os.path.abspath(__file__))
EXTERNAL = _paths.EXTERNAL


@dataclass
class ExternalGT:
    name: str
    source: Union[str, List[str]]        # video file, or ordered frame files
    fps: float
    n_frames: int
    width: int
    height: int
    tracks: Dict[int, GTTrack] = field(default_factory=dict)
    events: List[dict] = field(default_factory=list)
    counts: Dict[int, int] = field(default_factory=dict)   # frame -> number of people (count datasets)
    annotated: Tuple[int, int] = (0, 0)  # frame range that carries annotations
    complete: bool = True                # False: only some things are annotated (recall-oriented scoring)
    note: str = ""


def _track_events(tracks: Dict[int, GTTrack], lo: int, hi: int, grace: int, kinds=("person", "vehicle", "animal"),
                  label_of=lambda role: role) -> List[dict]:
    """ENTER / EXIT from track births and deaths inside the annotated range [lo, hi]."""
    out = []
    for t in tracks.values():
        kind = label_of(t.role)
        if kind not in kinds or not t.frames:
            continue
        if t.first > lo + grace:
            out.append({"type": "ENTER", "frame": t.first, "box": t.boxes[0], "gt_id": t.tid, "label": kind})
        if t.last < hi - grace:
            out.append({"type": "EXIT", "frame": t.last, "box": t.boxes[-1], "gt_id": t.tid, "label": kind})
    return sorted(out, key=lambda e: e["frame"])


# ------------------------------------------------------------------------------------------ CAVIAR 2
def caviar2_sequences(root: str = os.path.join(EXTERNAL, "caviar_set2_lisbon")) -> List[str]:
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def load_caviar2(seq: str, root: str = os.path.join(EXTERNAL, "caviar_set2_lisbon"), grace_s: float = 0.6) -> ExternalGT:
    """CAVIAR set 2: MPEG-1 video + CAVIAR XML (same <box xc yc w h> format as set 1)."""
    d = os.path.join(root, seq)
    video = glob.glob(os.path.join(d, "*.mpg"))[0]
    xml = ET.parse(glob.glob(os.path.join(d, "*.xml"))[0]).getroot()
    tracks: Dict[int, GTTrack] = {}
    n = 0
    for fr in xml.findall("frame"):
        f = int(fr.get("number"))
        n = max(n, f + 1)
        ol = fr.find("objectlist")
        for o in (ol.findall("object") if ol is not None else []):
            b = o.find("box")
            xc, yc, w, h = (float(b.get(k)) for k in ("xc", "yc", "w", "h"))
            tid = int(o.get("id"))
            t = tracks.setdefault(tid, GTTrack(tid, "person"))
            t.frames.append(f)
            t.boxes.append((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
    g = int(round(grace_s * 25))
    return ExternalGT(seq, video, 25.0, n, 384, 288, tracks, _track_events(tracks, 0, n - 1, g), annotated=(0, n - 1))


# ------------------------------------------------------------------------------------------ UrbanTracker
def load_urbantracker(scene: str, root: str = os.path.join(EXTERNAL, "urbantracker"), grace_s: float = 0.6) -> ExternalGT:
    """UrbanTracker (Polytrack sqlite): every pedestrian, car and bike in the annotated range."""
    import cv2

    d = os.path.join(root, scene)
    video = os.path.join(d, f"{scene}_video.avi")
    db = glob.glob(os.path.join(d, "annotations", "*", f"{scene}_gt.sqlite"))[0]
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    type_names = {r[0]: (r[1] or "").lower() for r in con.execute("SELECT road_user_type, type_string FROM objects_type")}

    def role(code):   # objects_type: car, pedestrians, motorcycle, bicycle, bus, truck, unknown
        s = type_names.get(code, "")
        if "ped" in s:
            return "person"
        if s == "bicycle":
            return "bicycle"
        return "vehicle" if s in ("car", "motorcycle", "bus", "truck") else "unknown"

    # (descriptions are free text in Latin-1, so only the ids and types are read)
    roles = {oid: role(rt) for oid, rt in con.execute("SELECT object_id, road_user_type FROM objects")}
    tracks: Dict[int, GTTrack] = {}
    for oid, f, x1, y1, x2, y2 in con.execute("SELECT object_id, frame_number, x_top_left, y_top_left, "
                                              "x_bottom_right, y_bottom_right FROM bounding_boxes "
                                              "ORDER BY object_id, frame_number"):
        t = tracks.setdefault(oid, GTTrack(oid, roles.get(oid, "unknown")))
        t.frames.append(int(f))
        t.boxes.append((float(x1), float(y1), float(x2), float(y2)))
    lo, hi = con.execute("SELECT MIN(frame_number), MAX(frame_number) FROM bounding_boxes").fetchone()
    con.close()
    cap = cv2.VideoCapture(video)
    fps, W, H = cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(3)), int(cap.get(4))
    cap.release()
    from .video_io import FrameSource
    n = len(FrameSource(video))
    g = int(round(grace_s * fps))
    ev = _track_events(tracks, lo, hi, g, kinds=("person", "vehicle"), label_of=lambda r: "vehicle" if r == "bicycle" else r)
    return ExternalGT(scene, video, fps, n, W, H, tracks, ev, annotated=(int(lo), int(hi)),
                      note="bicycles are scored as vehicles")


# ------------------------------------------------------------------------------------------ MEVA
MEVA_EVENTS = {   # MEVA activity -> (memory event, which actor carries the box: 'object' | 'person')
    "person_enters_scene_through_structure": ("ENTER", "person"),
    "person_exits_scene_through_structure": ("EXIT", "person"),
    "person_puts_down_object": ("APPEAR", "object"),
    "person_abandons_package": ("APPEAR", "object"),
    "person_picks_up_object": ("DISAPPEAR", "object"),
    "vehicle_starts": (None, None),   # kept as activities only
}


def _kpf(path: str) -> List[dict]:
    """KPF YAML: one flow mapping per line. Most files use Python-style quoting (fast path); a few use bare
    YAML scalars, which go through the YAML parser."""
    import yaml

    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line.startswith("- {"):
                continue
            try:
                out.append(ast.literal_eval(line[2:]))
            except (ValueError, SyntaxError):
                d = yaml.safe_load(line[2:])
                if isinstance(d, dict):
                    out.append(d)
    return out


def meva_clips(root: str = os.path.join(EXTERNAL, "meva_kf1")) -> List[str]:
    return sorted(re.sub(r"\.r13\.avi$", "", os.path.basename(p)) for p in glob.glob(os.path.join(root, "videos", "*.avi")))


def load_meva(clip: str, root: str = os.path.join(EXTERNAL, "meva_kf1")) -> ExternalGT:
    """MEVA KPF annotations (geom / types / activities .yml) for one 5-minute clip."""
    import cv2

    video = glob.glob(os.path.join(root, "videos", clip + "*.avi"))[0]
    ann = os.path.join(root, "annotations", clip)
    types = {}
    for r in _kpf(ann + ".types.yml"):
        t = r.get("types")
        if t:
            types[t["id1"]] = max(t["cset3"].items(), key=lambda kv: kv[1])[0]
    tracks: Dict[int, GTTrack] = {}
    for r in _kpf(ann + ".geom.yml"):
        g = r.get("geom")
        if not g:
            continue
        x1, y1, x2, y2 = (float(v) for v in g["g0"].split())
        tid = g["id1"]
        role = types.get(tid, "other")
        role = "object" if role in ("bag", "other") else role     # GTTrack.is_object looks for 'object'
        t = tracks.setdefault(tid, GTTrack(tid, role))
        t.frames.append(int(g["ts0"]))
        t.boxes.append((x1, y1, x2, y2))
    for t in tracks.values():
        order = sorted(range(len(t.frames)), key=lambda k: t.frames[k])
        t.frames = [t.frames[k] for k in order]
        t.boxes = [t.boxes[k] for k in order]
    events, activities = [], []
    for r in _kpf(ann + ".activities.yml"):
        a = r.get("act")
        if not a:
            continue
        name = max(a["act2"].items(), key=lambda kv: kv[1])[0]
        lo, hi = a["timespan"][0]["tsr0"]
        actors = [x["id1"] for x in a.get("actors", [])]
        activities.append({"name": name, "frame_lo": lo, "frame_hi": hi, "actors": actors})
        typ, who = MEVA_EVENTS.get(name, (None, None))
        if typ is None:
            continue
        cand = [tracks[i] for i in actors if i in tracks and (tracks[i].is_object if who == "object"
                                                              else tracks[i].role == "person")]
        if not cand:
            continue
        t = cand[0]
        f = hi if typ in ("APPEAR", "EXIT") else lo   # put down: the object is on the floor at the end
        k = min(range(len(t.frames)), key=lambda j: abs(t.frames[j] - f))
        events.append({"type": typ, "frame": int(f), "box": t.boxes[k], "gt_id": t.tid, "label": t.role,
                       "activity": name})
    cap = cv2.VideoCapture(video)
    fps, W, H, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
    cap.release()
    gt = ExternalGT(clip, video, fps, n, W, H, tracks, sorted(events, key=lambda e: e["frame"]),
                    annotated=(0, n - 1), complete=False,
                    note="activity-centric annotation: events come from MEVA activities; score recall")
    gt.activities = activities
    return gt


# ------------------------------------------------------------------------------------------ PIROPO
def load_piropo(seq: str = "omni1B_test2", root: str = os.path.join(EXTERNAL, "piropo_overhead")) -> ExternalGT:
    """PIROPO overhead fisheye: per-frame person positions (CSV: frame, x1, y1, x2, y2, ...; 0,0 = absent)."""
    import cv2

    frames = sorted(glob.glob(os.path.join(root, seq, "frames", "*.jpg")))
    counts = {}
    csv = os.path.join(root, "ground_truth", f"groundTruth_{seq}.csv")
    for line in open(csv):
        v = [float(x) for x in line.strip().split(",") if x.strip() != ""]
        if not v:
            continue
        pts = [(v[i], v[i + 1]) for i in range(1, len(v) - 1, 2) if (v[i], v[i + 1]) != (0.0, 0.0)]
        counts[int(v[0]) - 1] = len(pts)
    h, w = cv2.imread(frames[0]).shape[:2]
    return ExternalGT(seq, frames, 25.0, len(frames), w, h, counts=counts, annotated=(0, len(frames) - 1),
                      note="fps is nominal (frames are timestamped stills); ground truth is a people count")


# ------------------------------------------------------------------------------------------ Mall
def load_mall(root: str = os.path.join(EXTERNAL, "mall_dataset")) -> ExternalGT:
    """CUHK Mall: 2000 frames, per-frame head positions -> people counts."""
    import cv2
    from scipy.io import loadmat

    base = root if os.path.isdir(os.path.join(root, "frames")) else os.path.join(root, "mall_dataset")
    frames = sorted(glob.glob(os.path.join(base, "frames", "*.jpg")))
    m = loadmat(os.path.join(base, "mall_gt.mat"))
    counts = {k: int(c) for k, c in enumerate(m["count"].ravel())}
    h, w = cv2.imread(frames[0]).shape[:2]
    return ExternalGT("mall", frames, 2.0, len(frames), w, h, counts=counts, annotated=(0, len(frames) - 1),
                      note="about 2 fps; ground truth is a people count")


LOADERS = {"caviar2": load_caviar2, "urbantracker": load_urbantracker, "meva": load_meva, "piropo": load_piropo,
           "mall": load_mall}


def load(spec: str) -> ExternalGT:
    """'caviar2:OneLeaveShop1front', 'urbantracker:rouen', 'meva:<clip>', 'piropo', 'mall'."""
    kind, _, name = spec.partition(":")
    fn = LOADERS[kind]
    return fn(name) if name else fn()
