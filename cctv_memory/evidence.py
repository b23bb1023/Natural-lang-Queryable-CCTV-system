"""Evidence export: cut the relevant part of the footage for an answer and draw what matters."""
import os

from .datasets import load_caviar
from .memory_store import MemoryStore
from .video_io import FrameSource, export_clip
from . import paths as _paths

HERE = os.path.dirname(os.path.abspath(__file__))
CAVIAR_DIR = os.path.join(_paths.DATA, "caviar")


def source_for(store: MemoryStore, video_id: int) -> FrameSource:
    """Re-open the footage a memory was built from (video file, frame folder, or CAVIAR sequence)."""
    v = store.video(video_id)
    if v.source.startswith("frames:"):          # an explicit list of images from one folder
        return FrameSource(v.source.split(":", 1)[1], fps=v.fps)
    if v.source == "frames":                    # older memories: CAVIAR image sequences referenced by name
        if not os.path.isdir(os.path.join(CAVIAR_DIR, v.name)):
            raise FileNotFoundError(f"footage for '{v.name}' is not available: the memory refers to the CAVIAR "
                                    f"sequence, but {os.path.normpath(CAVIAR_DIR)} does not contain it "
                                    f"(put the CAVIAR sequences in data/caviar)")
        gt = load_caviar(CAVIAR_DIR, v.name)
        return FrameSource(gt.frame_paths, fps=v.fps)
    if not os.path.exists(v.source):
        raise FileNotFoundError(f"footage for '{v.name}' was moved or deleted: {v.source}")
    return FrameSource(v.source, fps=v.fps)


def export_evidence(store: MemoryStore, hit, pad_s: float = 3.0, max_len_s: float = 40.0) -> str:
    v = store.video(hit.video_id)
    src = source_for(store, hit.video_id)
    lo, hi = hit.t_lo - pad_s, hit.t_hi + pad_s
    if hi - lo > max_len_s:  # long intervals: centre on the answer time
        lo, hi = hit.t - max_len_s / 2, hit.t + max_len_s / 2
    f0, f1 = int(max(0, lo) * v.fps), int(hi * v.fps)
    hold = max(1, int(round(0.4 * v.fps)))  # draw a stored observation for at most this many frames
    boxes = {}
    for eid, col in ((hit.entity_id, (40, 40, 240)), (hit.actor_id, (60, 220, 60))):
        if eid is None:
            continue
        obs = store.observations(v.id, eid)
        for k, (fr, x1, y1, x2, y2) in enumerate(obs):
            nxt = obs[k + 1][0] if k + 1 < len(obs) else fr + hold
            for f in range(fr, min(nxt, fr + hold)):   # do not freeze the box across tracking gaps
                boxes.setdefault(f, []).append(((x1, y1, x2, y2), f"#{eid}", col))
    ev_box = (hit.extra or {}).get("box")
    out = os.path.join(store.root, "clips", f"v{v.id}_{int(hit.t * 1000)}_{hit.event_id or hit.entity_id}.mp4")
    label = f"{v.name}  {v.wall(hit.t).strftime('%H:%M:%S')}"
    if ev_box is not None:   # the event's own box: around the event interval only
        e0, e1 = int(max(0.0, hit.t_lo - 1.0) * v.fps), int((hit.t_hi + 1.0) * v.fps)
        for f in range(max(f0, e0), min(f1, e1) + 1):
            boxes.setdefault(f, []).append((ev_box, "", (0, 200, 255)))
    return export_clip(src, f0, f1, out, boxes=boxes, label=label)
