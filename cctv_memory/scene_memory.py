"""Scene memory: entities, object permanence and events.

EntityManager   turns (fragmented) person tracks into persistent entities. Fragments are
                stitched with a motion + appearance test; only unexplained births / deaths
                become ENTER / EXIT events.
ObjectMemory    keeps an explicit inventory of static objects ("slots"). Each slot is checked
                every frame: detected? occluded by a person? does it still look the same
                (template NCC)? Only *visible absence* accumulates evidence, so an object hidden
                behind a person is never reported missing. It emits APPEAR / DISAPPEAR / MOVE /
                ABANDON events and attributes them to the person who was interacting with it.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .appearance import crop, dominant_colors, hist_similarity, hsv_hist
from .config import EntityConfig, ObjectMemoryConfig, class_group
from .tracker import iou_matrix


# ------------------------------------------------------------------------------------------
@dataclass
class Event:
    id: int
    type: str                       # ENTER EXIT APPEAR DISAPPEAR MOVE ABANDON LOITER
    frame: int                      # representative frame
    frame_lo: int                   # uncertainty interval [frame_lo, frame_hi]
    frame_hi: int
    entity_id: int                  # subject (person for ENTER/EXIT, object otherwise)
    label: str
    box: Tuple[float, float, float, float]
    actor_id: Optional[int] = None  # person who caused it (placed / took / moved)
    confidence: float = 1.0
    meta: dict = field(default_factory=dict)


@dataclass
class Entity:
    id: int
    kind: str                       # 'person' | 'vehicle' | 'animal' | 'object'
    label: str
    first_frame: int
    last_frame: int
    first_box: Tuple[float, float, float, float]
    last_box: Tuple[float, float, float, float]
    track_ids: List[int] = field(default_factory=list)
    obs: List[Tuple[int, Tuple[float, float, float, float]]] = field(default_factory=list)
    crops: List[Tuple[float, int, np.ndarray]] = field(default_factory=list)   # (quality, frame, BGR crop)
    hist: Optional[np.ndarray] = None
    state: str = "active"           # active | pending | closed
    present_at_start: bool = False
    present_at_end: bool = False
    lost_near_border: bool = False
    velocity: Tuple[float, float] = (0.0, 0.0)
    colors: List[str] = field(default_factory=list)
    emb: Optional[np.ndarray] = None
    attrs: dict = field(default_factory=dict)
    n_frames: int = 0
    obs_motion: dict = field(default_factory=dict)   # frame -> (X m, Z m, speed m/s) when the scene is calibrated
    embs: list = field(default_factory=list)         # image-text embeddings of several crops (emb is their mean)
    reid: Optional[np.ndarray] = None                # person re-identification embedding (computed when lost)
    recent: list = field(default_factory=list)       # the last few crops (for re-ID when the track is lost)

    def add_crop(self, quality: float, frame_idx: int, patch: np.ndarray, k: int = 4):
        if patch is None:
            return
        self.crops.append((quality, frame_idx, patch.copy()))
        self.crops.sort(key=lambda c: -c[0])
        del self.crops[k:]


def _center(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def _near_border(b, W, H, margin):
    mx, my = margin * W, margin * H
    return b[0] <= mx or b[1] <= my or b[2] >= W - mx or b[3] >= H - my


def _crop_quality(b, conf, W, H):
    area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    trunc = 0.5 if _near_border(b, W, H, 0.01) else 1.0
    return float(conf) * np.sqrt(area) * trunc


# ------------------------------------------------------------------------------------------
class EventLog:
    def __init__(self):
        self.events: List[Event] = []
        self._next = 1

    def add(self, **kw) -> Event:
        e = Event(id=self._next, **kw)
        self._next += 1
        self.events.append(e)
        return e

    def remove_for_entity(self, eid: int):
        self.events = [e for e in self.events if e.entity_id != eid]


class IdAllocator:
    def __init__(self):
        self._n = 0

    def __call__(self) -> int:
        self._n += 1
        return self._n


# re-linking reach in a calibrated scene: (slack in metres, extra metres per second of gap) around the position
# predicted from the last velocity. People rarely change speed by more than ~2.5 m/s within a gap.
STITCH_REACH = {"person": (0.8, 2.5), "vehicle": (2.0, 6.0), "animal": (1.0, 4.0)}


# ------------------------------------------------------------------------------------------
class EntityManager:
    """Things that move by themselves (persons, vehicles, animals) -> persistent entities with
    ENTER / EXIT (and, for persons, LOITER) events. One manager per kind."""

    def __init__(self, cfg: EntityConfig, fps: float, W: int, H: int, events: EventLog, new_id: IdAllocator,
                 stitching: bool = True, kind: str = "person", consolidate: bool = True,
                 names: Optional[Dict[int, str]] = None):
        self.cfg, self.fps, self.W, self.H = cfg, fps, W, H
        self.events, self.new_id = events, new_id
        self.stitching = stitching
        self.consolidate = consolidate
        self.abandon_s, self.abandon_radius = 10.0, 5.0   # set from ObjectMemoryConfig by the pipeline
        self.kind = kind
        self.names = names or {}
        self.entities: Dict[int, Entity] = {}
        self.track2ent: Dict[int, int] = {}
        self.f = lambda s: int(round(s * fps))
        self.history: Deque[Tuple[int, List[Tuple[int, np.ndarray]]]] = deque(maxlen=self.f(15.0))
        self.kill_tracks: List[int] = []   # old tracker tracks superseded by a stitched fragment
        self.ppm = None                    # callable foot row -> pixels per metre (calibrated scene)
        self.postures: Dict[int, List[Tuple[int, str]]] = {}   # person id -> [(frame, posture)]
        self.reid_fn = None                # callable (frame, [xyxy]) -> [embedding or None] (persons)
        # learned doorways: where tracks of this kind keep starting with nobody lost nearby, or ending with
        # nobody reappearing (doors, shop entrances, a car park exit). A loss there is a real exit.
        self.zones = np.zeros((12, 16), np.float32)

    # --------------------------------------------------------------------------------
    def _embed(self, frame, boxes) -> list:
        if self.reid_fn is None or not boxes:
            return [None] * len(boxes)
        out = []
        for v in self.reid_fn(frame, boxes):
            out.append(None if v is None else np.asarray(v, np.float32) / (np.linalg.norm(v) + 1e-9))
        return out

    def _embed_entity(self, ent: Entity):
        """Re-ID embedding of an entity from its last crops (only when needed: the track was lost, or at the end)."""
        if self.reid_fn is None or ent.reid is not None and ent.state == "active":
            return
        vs = []
        for p in ent.recent[-2:]:
            if p is not None and min(p.shape[:2]) >= 8:
                v = self._embed(p, [(0.0, 0.0, float(p.shape[1]), float(p.shape[0]))])[0]
                if v is not None:
                    vs.append(v)
        if vs:
            m = np.mean(vs, axis=0) if ent.reid is None else 0.5 * ent.reid + 0.5 * np.mean(vs, axis=0)
            ent.reid = m / (np.linalg.norm(m) + 1e-9)

    def _stitch_candidate(self, track, box, frame_idx, frame, emb_new=None) -> Optional[Entity]:
        # (a) stationary re-acquisition: a track reborn on (almost) the same box where an entity was lost a
        #     few seconds ago is the same stationary thing (a person standing still, or an object)
        if self.cfg.reacquire_s > 0:
            nb = np.array([box], np.float32)
            best, best_iou = None, self.cfg.reacquire_iou
            for ent in self.entities.values():
                if ent.state == "closed" or ent.kind != self.kind:
                    continue
                gap = track.start_frame - ent.last_frame
                if 1 <= gap <= self.f(self.cfg.reacquire_s):
                    iou = float(iou_matrix(np.array([ent.last_box], np.float32), nb)[0, 0])
                    if iou >= best_iou:
                        best, best_iou = ent, iou
            if best is not None:
                return best
        if not self.stitching:
            return None
        best, best_score = None, -1.0
        c_new = _center(box)
        h_new = hsv_hist(crop(frame, box)) if crop(frame, box) is not None else None
        for ent in self.entities.values():
            if ent.state == "closed" or ent.kind != self.kind:
                continue
            gap = track.start_frame - ent.last_frame
            if gap < 1:
                continue  # temporally overlapping: two different people
            win = self.cfg.stitch_border_s if ent.lost_near_border else self.cfg.stitch_mid_s
            if gap > self.f(win):
                continue
            gap_s = gap / self.fps
            pred = _center(ent.last_box) + np.array(ent.velocity) * min(gap, self.f(1.0))
            hgt = max(ent.last_box[3] - ent.last_box[1], ent.last_box[2] - ent.last_box[0], 10.0)
            radius = self.cfg.stitch_dist_factor * hgt + self.cfg.stitch_speed_px_s * gap_s
            p = self.ppm(float(ent.last_box[3])) if self.ppm is not None else None
            if p:   # physically bounded: how far could this kind of thing have got in the gap?
                r0, vmax = STITCH_REACH.get(self.kind, (1.0, 3.0))
                radius = (r0 + vmax * gap_s) * p
            d = float(np.linalg.norm(c_new - pred))
            d0 = float(np.linalg.norm(c_new - _center(ent.last_box)))
            d = min(d, d0)
            if d > radius:
                continue
            if emb_new is not None and ent.reid is not None:   # learned person appearance
                app = float(ent.reid @ emb_new)
                if app < self.cfg.reid_min_sim:
                    continue
            else:
                app = hist_similarity(ent.hist, h_new) if (ent.hist is not None and h_new is not None) else 0.5
                if app < self.cfg.stitch_min_app_sim:
                    continue
            score = app - 0.5 * d / radius - 0.1 * gap_s / max(win, 1e-3)
            if score > best_score:
                best, best_score = ent, score
        return best

    def update(self, frame_idx: int, frame: np.ndarray, tracks, removed_tracks):
        """tracks: confirmed tracks matched in this frame; removed_tracks: retired this frame."""
        current = []
        for t in tracks:
            box = tuple(float(v) for v in t.det_box)
            eid = self.track2ent.get(t.id)
            if eid is None:
                emb_new = self._embed(frame, [box])[0] if self.reid_fn is not None and self.stitching else None
                ent = self._stitch_candidate(t, box, frame_idx, frame, emb_new)
                if ent is not None:
                    ent.state = "active"
                    ent.attrs["stitched"] = ent.attrs.get("stitched", 0) + 1
                    if ent.track_ids:
                        self.kill_tracks.append(ent.track_ids[-1])
                else:
                    eid = self.new_id()
                    first = t.start_frame
                    label = self._label(t)
                    ent = Entity(eid, self.kind, label, first, frame_idx, box, box)
                    ent.present_at_start = first <= self.f(self.cfg.start_grace_s)
                    self.entities[eid] = ent
                    if not ent.present_at_start:
                        self.events.add(type="ENTER", frame=first, frame_lo=first, frame_hi=frame_idx,
                                        entity_id=eid, label=label, box=box)
                ent.track_ids.append(t.id)
                self.track2ent[t.id] = ent.id
                eid = ent.id
            ent = self.entities[eid]
            if self.kind != "person":   # class votes (a van flickers between car / truck / bus)
                votes = ent.attrs.setdefault("cls_votes", {})
                name = self._label(t)
                votes[name] = votes.get(name, 0.0) + float(t.score)
            # motion state
            if frame_idx > ent.last_frame:
                dt = frame_idx - ent.last_frame
                v = (_center(box) - _center(ent.last_box)) / dt
                ent.velocity = tuple(0.7 * np.array(ent.velocity) + 0.3 * v)
            ent.last_frame, ent.last_box = frame_idx, box
            ent.n_frames += 1
            if ent.n_frames % self.cfg.obs_every == 1 or not ent.obs:
                ent.obs.append((frame_idx, box))
                p = crop(frame, box)
                if p is not None:
                    h = hsv_hist(p)
                    ent.hist = h if ent.hist is None else (0.8 * ent.hist + 0.2 * h)
                    ent.add_crop(_crop_quality(box, t.score, self.W, self.H), frame_idx, crop(frame, box, pad=0.08))
                    if self.reid_fn is not None and self.kind == "person":
                        ent.recent = (ent.recent + [p.copy()])[-3:]
            # loitering
            if self.kind == "person" and "loiter" not in ent.attrs and \
                    frame_idx - ent.first_frame >= self.f(self.cfg.loiter_s):
                ent.attrs["loiter"] = True
                self.events.add(type="LOITER", frame=frame_idx, frame_lo=ent.first_frame, frame_hi=frame_idx,
                                entity_id=ent.id, label="person", box=box,
                                meta={"duration_s": (frame_idx - ent.first_frame) / self.fps})
            current.append((ent.id, np.array(box)))

        for t in removed_tracks:
            eid = self.track2ent.get(t.id)
            if eid is None:
                continue
            ent = self.entities[eid]
            if ent.track_ids and ent.track_ids[-1] != t.id:
                continue  # an older fragment of an entity that has already been stitched
            ent.state = "pending"
            if self.stitching:
                self._embed_entity(ent)   # its appearance, for re-linking a track that starts nearby soon
            ent.lost_near_border = _near_border(ent.last_box, self.W, self.H, self.cfg.border_margin) or \
                self._in_doorway(ent.last_box)

        # close entities whose stitching window has expired -> EXIT
        for ent in self.entities.values():
            if ent.state != "pending":
                continue
            win = self.cfg.stitch_border_s if ent.lost_near_border else self.cfg.stitch_mid_s
            if not self.stitching:
                win = 0.0
            if not ent.lost_near_border:
                win = max(win, self.cfg.reacquire_s)
            if frame_idx - ent.last_frame > self.f(win) + 1:
                self._close(ent)
        self.history.append((frame_idx, current))
        return current

    def _label(self, track) -> str:
        if self.kind == "person":
            return "person"
        return self.names.get(int(track.cls), self.kind)

    def bent_down(self, eid: int, frame_lo: int, frame_hi: int) -> bool:
        """Did this person bend down / crouch in [frame_lo, frame_hi]? (pose samples)"""
        return any(frame_lo <= f <= frame_hi and p == "bending" for f, p in self.postures.get(eid, ()))

    def _is_person(self, eid: int) -> bool:
        e = self.entities.get(eid)
        return e is not None and e.kind == "person" and not e.attrs.get("duplicate")

    def _nearest_person(self, frame_lo, frame_hi, box, exclude) -> Optional[int]:
        """Nearest other person (by stored trajectories) to `box` within [frame_lo, frame_hi]."""
        b = np.array(box)
        best, bd = None, 1e9
        diag = float(np.hypot(b[2] - b[0], b[3] - b[1]))
        for e in self.entities.values():
            if e.id == exclude or not self._is_person(e.id) or e.last_frame < frame_lo or e.first_frame > frame_hi:
                continue
            for f, pb in e.obs:
                if frame_lo <= f <= frame_hi:
                    dx = max(0.0, max(b[0] - pb[2], pb[0] - b[2]))
                    dy = max(0.0, max(b[1] - pb[3], pb[1] - b[3]))
                    d = float(np.hypot(dx, dy))
                    if d < bd:
                        best, bd = e.id, d
        return best if bd <= max(4.0 * diag, 60.0) else None

    def _is_static_object(self, ent: Entity) -> bool:
        """People cannot teleport: an entity born in the middle of the scene that never moves is an object
        that was put down (e.g. a bag mistaken for a person by a detector), not a person who entered."""
        if not self.consolidate or ent.present_at_start or len(ent.obs) < 3:
            return False
        if _near_border(ent.first_box, self.W, self.H, self.cfg.border_margin):
            return False
        if ent.last_frame - ent.first_frame < self.f(self.cfg.consolidate_min_s):
            return False
        c = np.array([_center(b) for _, b in ent.obs])
        diag = np.median([np.hypot(b[2] - b[0], b[3] - b[1]) for _, b in ent.obs])
        return float(np.linalg.norm(c - np.median(c, axis=0), axis=1).max()) <= self.cfg.consolidate_still * diag

    def _person_sized(self, ent: Entity) -> bool:
        """Calibrated scenes only: is the (static) entity at least 0.9 m tall, i.e. a seated or standing person
        rather than a bag? Without calibration nothing can be said (False keeps the old behaviour)."""
        if self.ppm is None:
            return False
        hs = []
        for _, b in ent.obs:
            p = self.ppm(float(b[3]))
            if p:
                hs.append((b[3] - b[1]) / p)
        return bool(hs) and float(np.median(hs)) >= self.cfg.static_person_min_m

    def _to_object(self, ent: Entity, at_end: bool, n_frames: int):
        ent.kind, ent.label = "object", "object"
        ent.attrs["reclassified"] = "static entity born mid-scene"
        self.events.remove_for_entity(ent.id)
        f = self.f
        ent.present_at_end = at_end and ent.last_frame >= n_frames - 1 - f(self.cfg.end_grace_s)

        def dup(typ, frame, box):
            for e in self.events.events:
                if e.type == typ and abs(e.frame - frame) <= f(5.0) and \
                        iou_matrix(np.array([e.box], np.float32), np.array([box], np.float32))[0, 0] > 0.3:
                    return True
            return False

        if not dup("APPEAR", ent.first_frame, ent.first_box):
            self.events.add(type="APPEAR", frame=ent.first_frame, frame_lo=ent.first_frame, frame_hi=ent.first_frame,
                            entity_id=ent.id, label="object", box=ent.first_box,
                            actor_id=self._nearest_person(ent.first_frame - f(3.0), ent.first_frame + f(0.5),
                                                          ent.first_box, ent.id),
                            meta={"source": "consolidation"})
        # abandonment: the person who put it down went away (farther than `abandon_radius` object diagonals)
        owner_id = next((e.actor_id for e in self.events.events if e.entity_id == ent.id and e.type == "APPEAR"), None)
        owner = self.entities.get(owner_id) if owner_id is not None else None
        if owner is not None:
            b = np.array(ent.first_box)
            radius = self.abandon_radius * float(np.hypot(b[2] - b[0], b[3] - b[1]))
            far = None
            for fr, pb in owner.obs:
                if fr > ent.first_frame and np.linalg.norm(_center(pb) - _center(b)) > radius:
                    far = fr
                    break
            if far is None and owner.state == "closed" and owner.last_frame > ent.first_frame:
                far = owner.last_frame
            if far is not None and ent.last_frame - far >= f(self.abandon_s):
                fa = far + f(self.abandon_s)
                self.events.add(type="ABANDON", frame=fa, frame_lo=far, frame_hi=fa, entity_id=ent.id, label="object",
                                box=ent.first_box, actor_id=owner_id,
                                meta={"source": "consolidation", "unattended_s": (ent.last_frame - far) / self.fps})
        if not ent.present_at_end and not dup("DISAPPEAR", ent.last_frame, ent.last_box):
            self.events.add(type="DISAPPEAR", frame=ent.last_frame, frame_lo=ent.last_frame, frame_hi=ent.last_frame,
                            entity_id=ent.id, label="object", box=ent.last_box,
                            actor_id=self._nearest_person(ent.last_frame - f(1.5), ent.last_frame + f(1.5),
                                                          ent.last_box, ent.id),
                            meta={"source": "consolidation"})

    def _is_duplicate(self, ent: Entity) -> bool:
        """A second box on an already-tracked entity (a person split in two detections, a box covering two
        people): it lies inside another, *more established* entity for most of its life.

        The test is asymmetric so that two real people walking together are never both removed: an entity
        can only be absorbed by one that lived longer (ties: the older id), never by one already flagged as
        a duplicate, and two boxes of the same size that co-exist for about the same period are taken to be
        two people side by side, not a duplicate."""
        if not self.consolidate or ent.present_at_start or not ent.obs:
            return False
        span = ent.last_frame - ent.first_frame
        hits = 0
        for f, b in ent.obs:
            b = np.array(b)
            area = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
            for o in self.entities.values():
                if o.id == ent.id or o.kind != ent.kind or o.attrs.get("duplicate") or \
                        o.first_frame > f or o.last_frame < f:
                    continue
                o_span = o.last_frame - o.first_frame
                if (o_span, -o.id) <= (span, -ent.id):
                    continue  # only a longer-lived (or, on a tie, older) entity can absorb this one
                same_period = span >= 0.75 * o_span
                hit = False
                for ff, pb in o.obs:
                    if abs(ff - f) > self.cfg.obs_every:
                        continue
                    pa = max((pb[2] - pb[0]) * (pb[3] - pb[1]), 1.0)
                    inter = max(0.0, min(b[2], pb[2]) - max(b[0], pb[0])) * max(0.0, min(b[3], pb[3]) - max(b[1], pb[1]))
                    if inter / min(area, pa) <= 0.6:
                        continue
                    if same_period and 0.6 <= area / pa <= 1.0 / 0.6:
                        continue  # same size, same period: two people walking together
                    hit = True
                    break
                if hit:
                    hits += 1
                    break
        return hits > 0.5 * len(ent.obs)

    def _zone_cell(self, box):
        cx, cy = (box[0] + box[2]) / 2.0, box[3]
        return min(11, max(0, int(cy / self.H * 12))), min(15, max(0, int(cx / self.W * 16)))

    def _in_doorway(self, box) -> bool:
        if not self.cfg.learn_doorways:
            return False
        r, c = self._zone_cell(box)
        return float(self.zones[max(0, r - 1):r + 2, max(0, c - 1):c + 2].sum()) >= 3.0

    def _learn_doorway(self, box):
        if not _near_border(box, self.W, self.H, self.cfg.border_margin):
            r, c = self._zone_cell(box)
            self.zones[r, c] += 1.0

    def _close(self, ent: Entity, at_end: bool = False, n_frames: int = 0):
        ent.state = "closed"
        if self._is_duplicate(ent):
            ent.attrs["duplicate"] = True
            self.events.remove_for_entity(ent.id)
            return
        if self._is_static_object(ent):
            if self.kind == "person" and not self._person_sized(ent):
                self._to_object(ent, at_end, n_frames)
                return
            if self.kind == "person":
                # as tall as a (seated) person: someone who was there all along and whose track restarted
                # after an occlusion, not a bag. No arrival, no departure, still a person.
                ent.attrs["stationary"] = True
                self.events.remove_for_entity(ent.id)
                ent.present_at_end = at_end and ent.last_frame >= n_frames - 1 - self.f(self.cfg.end_grace_s)
                return
            # a vehicle / animal that never moved and was first detected mid-scene: a parked car or a
            # resting animal the detector picked up late, not an arrival
            ent.attrs["stationary"] = True
            self.events.remove_for_entity(ent.id)
            ent.present_at_start = True
            ent.present_at_end = at_end and ent.last_frame >= n_frames - 1 - self.f(self.cfg.end_grace_s)
            return
        if not ent.present_at_start and ent.last_frame - ent.first_frame >= self.f(2.0):
            self._learn_doorway(ent.first_box)      # a real arrival: nobody was lost there
        if at_end and ent.last_frame >= n_frames - 1 - self.f(self.cfg.end_grace_s):
            ent.present_at_end = True
            return
        if ent.last_frame - ent.first_frame >= self.f(2.0):
            self._learn_doorway(ent.last_box)       # a real departure: nobody reappeared there
        self.events.add(type="EXIT", frame=ent.last_frame, frame_lo=ent.last_frame, frame_hi=ent.last_frame,
                        entity_id=ent.id, label=ent.label, box=ent.last_box)

    def finalize(self, n_frames: int):
        for ent in self.entities.values():
            if ent.state != "closed":
                self._close(ent, at_end=True, n_frames=n_frames)
            if ent.kind == "person" and ent.reid is None:
                self._embed_entity(ent)   # for the long-term "same person as #N" links
            ent.recent = []
        # drop spurious short entities and duplicate boxes (and their events)
        for eid in [e.id for e in self.entities.values()
                    if (e.last_frame - e.first_frame) < self.f(self.cfg.min_track_s) or e.attrs.get("duplicate")]:
            self.events.remove_for_entity(eid)
            del self.entities[eid]
        from .pose import falls, segments
        for ent in self.entities.values():
            if ent.crops:
                ent.colors = dominant_colors(ent.crops[0][2])
            samples = self.postures.get(ent.id)
            if samples:
                segs = segments(samples, self.fps)
                ent.attrs["postures"] = segs
                tot = {}
                for a, b, p in segs:
                    tot[p] = round(tot.get(p, 0.0) + max(b - a, 1.0 / max(self.fps, 1.0)), 1)
                ent.attrs["posture_s"] = tot
                fl = falls(segs)
                if fl:
                    ent.attrs["fell_at_s"] = fl
            votes = ent.attrs.get("cls_votes")
            if votes and ent.kind != "object":   # final label = class with the most evidence over the track
                ent.label = max(votes.items(), key=lambda kv: kv[1])[0]
                for e in self.events.events:
                    if e.entity_id == ent.id:
                        e.label = ent.label

    def movers_near(self, frame_lo: int, frame_hi: int, box, max_dist: float) -> Dict[int, float]:
        """Like persons_near, for this manager's own kind (vehicles, animals)."""
        out: Dict[int, float] = {}
        b = np.array(box)
        for f, items in self.history:
            if f < frame_lo or f > frame_hi:
                continue
            for eid, pb in items:
                e = self.entities.get(eid)
                if e is None or e.kind == "object" or e.attrs.get("duplicate"):
                    continue
                d = float(np.hypot(max(0.0, b[0] - pb[2], pb[0] - b[2]), max(0.0, b[1] - pb[3], pb[1] - b[3])))
                if d <= max_dist:
                    out[eid] = min(out.get(eid, 1e9), d)
        return out

    def persons_near(self, frame_lo: int, frame_hi: int, box, max_dist: float) -> Dict[int, float]:
        """Return {entity_id: min normalised distance} of persons close to `box` in [frame_lo, frame_hi].
        Entities that turned out not to be people (reclassified objects, duplicate boxes) are skipped."""
        out: Dict[int, float] = {}
        b = np.array(box)
        for f, items in self.history:
            if f < frame_lo or f > frame_hi:
                continue
            for eid, pb in items:
                if not self._is_person(eid):
                    continue
                dx = max(0.0, max(b[0] - pb[2], pb[0] - b[2]))
                dy = max(0.0, max(b[1] - pb[3], pb[1] - b[3]))
                d = float(np.hypot(dx, dy))
                if d <= max_dist:
                    out[eid] = min(out.get(eid, 1e9), d)
        return out


# ------------------------------------------------------------------------------------------
@dataclass
class Slot:
    entity: Entity
    group: str
    source: str                     # 'detector' | 'change'
    box: np.ndarray
    template: Optional[np.ndarray]  # grey patch for NCC verification
    placed_frame: int
    last_present: int
    owner: Optional[int] = None
    initial: bool = False
    state: str = "present"          # present | gone
    absent_frames: int = 0
    first_absent: Optional[int] = None
    unattended_since: Optional[int] = None
    abandoned: bool = False
    occluded_frames: int = 0
    gone_frame: Optional[int] = None
    disappear_event: Optional[Event] = None
    removal_evidence: bool = False
    hist: Optional[np.ndarray] = None   # colour histogram of the object (move / re-identification test)
    muted: bool = False                 # registered in a learned nuisance place: its events are flagged


class ObjectMemory:
    def __init__(self, cfg: ObjectMemoryConfig, fps: float, W: int, H: int, events: EventLog, new_id: IdAllocator,
                 persons: EntityManager, names: Dict[int, str]):
        self.cfg, self.fps, self.W, self.H = cfg, fps, W, H
        self.events, self.new_id, self.persons, self.names = events, new_id, persons, names
        self.slots: List[Slot] = []
        self.f = lambda s: int(round(s * fps))
        self.track_hist: Dict[int, Deque] = {}   # object track id -> deque of (frame, box, inside_person)
        self.clip = None                         # optional ClipEmbedder for naming change regions
        self.background = None                   # callable -> long-term background frame (change channel)
        self.state_log: List[Tuple[int, int, str]] = []  # (frame, object entity id, verdict) for analysis
        self.others: List[EntityManager] = []    # vehicle / animal managers: agents too, but never owners
        self.ppm = None                          # callable foot row -> pixels per metre (calibrated scene)
        self.nuisance = np.zeros((24, 32), np.float32)   # where unexplained object events keep happening

    # -------------------------------------------------------------------------------- physical plausibility
    def _cells(self, box):
        gx0, gx1 = int(box[0] / self.W * 32), int(np.ceil(box[2] / self.W * 32))
        gy0, gy1 = int(box[1] / self.H * 24), int(np.ceil(box[3] / self.H * 24))
        return slice(max(0, gy0), max(gy0 + 1, min(24, gy1))), slice(max(0, gx0), max(gx0 + 1, min(32, gx1)))

    def _agent_near(self, frame_lo, frame_hi, box) -> bool:
        """Was anything that can move objects (a person, a vehicle, an animal) near the box at the time?"""
        b = np.asarray(box, np.float32)
        r = max(3.0 * float(np.hypot(b[2] - b[0], b[3] - b[1])), 40.0)
        if self.ppm is not None:
            p = self.ppm(float(b[3]))
            if p:
                r = max(r, 1.5 * p)   # at least 1.5 m
        if self.persons.persons_near(frame_lo, frame_hi, b, r):
            return True
        return any(m.movers_near(frame_lo, frame_hi, b, r) for m in self.others)

    def _object_event(self, slot: Optional["Slot"], window, **kw) -> Optional[Event]:
        """Emit an APPEAR / DISAPPEAR for an object, checking that something could have caused it."""
        if self.cfg.unexplained != "keep":
            explained = self._agent_near(window[0], window[1], kw["box"]) and not (slot is not None and slot.muted)
            if not explained:
                ys, xs = self._cells(kw["box"])
                self.nuisance[ys, xs] += 1.0
                if self.cfg.unexplained == "drop":
                    return None
                kw["meta"] = dict(kw.get("meta") or {}, unexplained=True)
                kw["confidence"] = 0.3 * float(kw.get("confidence", 1.0))
        return self.events.add(**kw)

    # --------------------------------------------------------------------------------
    @staticmethod
    def _grey_patch(frame, box, pad=0.15):
        p = crop(frame, box, pad=pad)
        if p is None:
            return None
        return cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)

    def _ncc(self, frame, slot: Slot) -> float:
        if slot.template is None:
            return 0.0
        b = slot.box
        bw, bh = b[2] - b[0], b[3] - b[1]
        m = 0.15 + 4.0 / max(min(bw, bh), 4.0)   # search margin: pad + a few pixels
        cur = self._grey_patch(frame, b, pad=m)
        if cur is None or cur.shape[0] < slot.template.shape[0] or cur.shape[1] < slot.template.shape[1]:
            return 0.0
        if slot.template.std() < 1e-3:
            return 0.0
        r = cv2.matchTemplate(cur, slot.template, cv2.TM_CCOEFF_NORMED)
        return float(r.max())

    def _attribute(self, frame_lo, frame_hi, box) -> Optional[int]:
        b = np.array(box)
        diag = float(np.hypot(b[2] - b[0], b[3] - b[1]))
        near = self.persons.persons_near(frame_lo, frame_hi, box, max_dist=max(3.0 * diag, 40.0))
        if not near:
            return None
        # whoever bent down near it (pose) placed or took it, even if someone else stood closer
        lo, hi = frame_lo - self.f(1.0), frame_hi + self.f(1.0)
        bent = {k: v for k, v in near.items() if self.persons.bent_down(k, lo, hi)}
        return min((bent or near).items(), key=lambda kv: kv[1])[0]

    def _find_moved_source(self, group, placed_frame, hist=None) -> Optional[Slot]:
        """A recently vanished object of the same kind *and* similar appearance -> it was moved."""
        cands = []
        for s in self.slots:
            if s.state != "gone" or s.group != group or s.gone_frame is None:
                continue
            if not -self.f(5.0) <= placed_frame - s.gone_frame <= self.f(self.cfg.move_window_s):
                continue
            sim = hist_similarity(s.hist, hist) if (s.hist is not None and hist is not None) else 0.0
            if sim >= self.cfg.move_sim:
                cands.append((sim, s))
        return max(cands, key=lambda c: c[0])[1] if cands else None

    def _existed_before(self, box, patch_grey) -> bool:
        """Did the long-term background already look like this? (object first *detected* late)"""
        if self.background is None or patch_grey is None:
            return False
        bg = self.background()
        if bg is None:
            return False
        bgp = self._grey_patch(bg, box)
        if bgp is None or bgp.shape != patch_grey.shape or patch_grey.std() < 2 or bgp.std() < 2:
            return False
        ncc = float(cv2.matchTemplate(bgp, patch_grey, cv2.TM_CCOEFF_NORMED).max())
        return ncc >= 0.7

    # --------------------------------------------------------------------------------
    def _register(self, frame_idx, frame, box, label, source, placed_frame, conf=1.0) -> Optional[Slot]:
        box = np.asarray(box, np.float32)
        group = class_group(label)
        for s in self.slots:
            if s.state == "present" and iou_matrix(s.box[None], box[None])[0, 0] > 0.2:
                return None  # already known
        initial = placed_frame <= self.f(self.cfg.init_s)
        p_col = crop(frame, box)
        hist = hsv_hist(p_col) if p_col is not None else None
        tmpl = self._grey_patch(frame, box)
        # moved / back? (an object of the same kind and look vanished recently). Checked before the
        # background test: a remembered object re-detected after a dropout also "existed before".
        src = None if initial else self._find_moved_source(group, placed_frame, hist)
        if src is None and not initial and source == "detector" and self._existed_before(box, tmpl):
            initial = True   # it was already part of the scene, only the detector noticed it late
        moved = src is not None
        same_place = moved and iou_matrix(src.box[None], box[None])[0, 0] > 0.3
        absence = (placed_frame - src.last_present) if moved else 0
        returned = same_place and absence > self.f(self.cfg.retract_max_s)   # taken away and put back
        if moved:
            ent = src.entity
            src.state = "moved"
        else:
            ent = Entity(self.new_id(), "object", label, placed_frame, frame_idx, tuple(box), tuple(box))
            ent.present_at_start = initial
        p = crop(frame, box, pad=0.1)
        ent.add_crop(conf * 10.0, frame_idx, p)
        slot = Slot(ent, group, source, box, tmpl, placed_frame, frame_idx, initial=initial, hist=hist)
        ys, xs = self._cells(box)
        slot.muted = bool(self.nuisance[ys, xs].mean() >= 2.0)   # a place where things keep 'happening' alone
        win = (placed_frame - self.f(self.cfg.owner_window_s), placed_frame + self.f(0.5))
        actor = None if initial else self._attribute(*win, box)
        slot.owner = actor
        self.slots.append(slot)
        if returned:
            # gone for a while and back at the same spot: somebody took it and put it back. Keep the
            # DISAPPEAR, add an APPEAR; whoever put it back now owns it (it can be abandoned again)
            ent.attrs.setdefault("returned", []).append([int(src.last_present), int(placed_frame)])
            self._object_event(slot, win, type="APPEAR", frame=placed_frame, frame_lo=placed_frame, frame_hi=frame_idx,
                               entity_id=ent.id, label=label, box=tuple(float(v) for v in box), actor_id=actor,
                               confidence=float(conf), meta={"source": source, "returned": True})
        elif moved and same_place:
            # it came back to the same spot quickly: the disappearance was a dropout -> retract it
            if src.disappear_event is not None and src.disappear_event in self.events.events:
                self.events.events.remove(src.disappear_event)
            ent.attrs.setdefault("temporarily_absent", []).append([int(src.last_present), int(placed_frame)])
            slot.owner = src.owner
            slot.initial = src.initial
            slot.abandoned, slot.unattended_since = src.abandoned, src.unattended_since   # one ABANDON per stay
        elif moved:
            ev = src.disappear_event
            # the object did not leave the scene: turn the DISAPPEAR into a MOVE
            if ev is not None:
                ev.type = "MOVE"
                ev.meta.update({"to_box": [float(v) for v in box], "arrived_frame": int(placed_frame),
                                "from_box": [float(v) for v in src.box]})
                ev.frame_hi = max(ev.frame_hi, placed_frame)
                if ev.meta.get("unexplained") and self._agent_near(*win, box):
                    ev.meta.pop("unexplained")   # nobody near where it left, but someone where it arrived
                    ev.confidence = min(1.0, ev.confidence / 0.3)
        elif not initial:
            self._object_event(slot, win, type="APPEAR", frame=placed_frame, frame_lo=placed_frame, frame_hi=frame_idx,
                               entity_id=ent.id, label=label, box=tuple(float(v) for v in box), actor_id=actor,
                               confidence=float(conf), meta={"source": source})
        return slot

    # --------------------------------------------------------------------------------
    def update(self, frame_idx: int, frame: np.ndarray, obj_tracks, obj_dets, person_boxes, change_regions,
               other_boxes=()):
        """obj_tracks: confirmed object tracks matched this frame; obj_dets: Detections of objects;
        person_boxes: list of (entity_id or -1, xyxy); change_regions: list of ChangeRegion;
        other_boxes: xyxy of other movers (vehicles, animals) - they can hide an object, but do not own it."""
        cfg = self.cfg
        pb = np.array([b for _, b in person_boxes], np.float32).reshape(-1, 4)
        occ = np.concatenate([pb, np.array(list(other_boxes), np.float32).reshape(-1, 4)])

        # 1) register static detector objects ---------------------------------------
        for t in obj_tracks:
            h = self.track_hist.setdefault(t.id, deque(maxlen=self.f(cfg.stable_s) + 1))
            box = t.det_box.copy()
            inside = 0.0
            if len(pb):
                ix1 = np.maximum(pb[:, 0], box[0]); iy1 = np.maximum(pb[:, 1], box[1])
                ix2 = np.minimum(pb[:, 2], box[2]); iy2 = np.minimum(pb[:, 3], box[3])
                inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
                inside = float((inter / max((box[2] - box[0]) * (box[3] - box[1]), 1.0)).max())
            h.append((frame_idx, box, inside))
            if len(h) < 2 or h[-1][0] - h[0][0] < self.f(cfg.stable_s):
                continue
            cov = len(h) / (h[-1][0] - h[0][0] + 1)
            cs = np.array([_center(x[1]) for x in h])
            diag = float(np.hypot(box[2] - box[0], box[3] - box[1]))
            drift = float(np.linalg.norm(cs - cs.mean(0), axis=1).max())
            held = np.mean([x[2] > 0.8 for x in h]) > 0.8
            if cov >= cfg.stable_cov and drift <= cfg.still_frac * diag and not held:
                label = self.names.get(t.cls, str(t.cls))
                self._register(frame_idx, frame, np.mean([x[1] for x in h], axis=0), label, "detector",
                               placed_frame=t.start_frame, conf=t.score)

        # 2) class-agnostic change regions -------------------------------------------
        for r in change_regions:
            overl = [s for s in self.slots if s.state == "present" and
                     iou_matrix(s.box[None], r.box[None])[0, 0] > 0.15]
            if r.kind == "removed":
                if overl:
                    for s in overl:  # strong evidence that a known object is gone
                        s.removal_evidence = True
                        s.first_absent = min(s.first_absent, r.onset_frame) if s.first_absent is not None                             else r.onset_frame
                    continue
                recent = [s for s in self.slots if s.state in ("gone", "moved") and s.gone_frame is not None and
                          r.onset_frame - s.gone_frame <= self.f(10.0) and
                          iou_matrix(s.box[None], r.box[None])[0, 0] > 0.15]
                if recent:
                    continue  # the memory already knows this object left
                actor = self._attribute(r.onset_frame - self.f(cfg.owner_window_s) - self.f(cfg.absent_s),
                                        r.onset_frame, r.box)
                if actor is None and cfg.change_needs_actor:
                    continue  # nobody was there to take it: lighting, a reflection, a shadow
                label, ok = self._name(r.bg_patch)
                if not ok:
                    continue
                # an object that was part of the background (never seen by the detector) has left
                ent = Entity(self.new_id(), "object", label, 0, r.onset_frame, tuple(r.box), tuple(r.box))
                ent.present_at_start = True
                ent.add_crop(1.0, r.onset_frame, r.bg_patch)
                slot = Slot(ent, class_group(label), "change", r.box, None, 0, r.onset_frame, initial=True,
                            state="gone", gone_frame=r.onset_frame, hist=hsv_hist(r.bg_patch))
                self.slots.append(slot)
                slot.disappear_event = self.events.add(
                    type="DISAPPEAR", frame=r.onset_frame, frame_lo=max(0, r.onset_frame - self.f(cfg.owner_window_s)),
                    frame_hi=r.onset_frame, entity_id=ent.id, label=label, box=tuple(float(v) for v in r.box),
                    actor_id=actor, meta={"source": "change"})
            else:
                if overl:
                    continue
                if cfg.change_needs_actor and self._attribute(r.onset_frame - self.f(cfg.owner_window_s),
                                                              r.onset_frame + self.f(0.5), r.box) is None:
                    continue  # nobody was there to put it down
                label, ok = self._name(r.cur_patch)
                if not ok:
                    continue
                self._register(frame_idx, frame, r.box, label, "change", placed_frame=r.onset_frame, conf=0.5)

        # 3) presence check of every remembered object --------------------------------
        od_boxes = obj_dets.xyxy if obj_dets is not None and len(obj_dets) else np.zeros((0, 4), np.float32)
        od_groups = [class_group(self.names.get(int(c), str(c))) for c in obj_dets.cls] if len(od_boxes) else []
        for s in self.slots:
            if s.state != "present":
                continue
            if s.removal_evidence:
                self._disappear(s, frame_idx)
                continue
            present = False
            if len(od_boxes):
                ious = iou_matrix(s.box[None], od_boxes)[0]
                for j in np.where(ious >= cfg.match_iou)[0]:
                    if od_groups[j] == s.group:
                        present = True
                        break
            occluded = False
            if not present and cfg.use_occlusion and len(occ):
                b = s.box
                ix1 = np.maximum(occ[:, 0], b[0]); iy1 = np.maximum(occ[:, 1], b[1])
                ix2 = np.minimum(occ[:, 2], b[2]); iy2 = np.minimum(occ[:, 3], b[3])
                inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
                frac = inter / max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
                occluded = bool(frac.max() >= cfg.occl_frac)
            if not present and not occluded and cfg.use_verification:
                present = self._ncc(frame, s) >= cfg.verify_ncc
            self.state_log.append((frame_idx, s.entity.id, "present" if present else "occluded" if occluded else "absent"))
            if present:
                s.last_present = frame_idx
                s.absent_frames = 0
                s.first_absent = None
                s.entity.last_frame = frame_idx
                s.occluded_frames = 0
            elif occluded:
                s.occluded_frames += 1
            else:
                s.absent_frames += 1
                if s.first_absent is None:
                    s.first_absent = frame_idx
            if s.absent_frames >= self.f(cfg.absent_s):
                self._disappear(s, frame_idx)

        # 4) abandonment ---------------------------------------------------------------
        for s in self.slots:
            if s.state != "present" or s.initial or s.owner is None or s.abandoned:
                continue
            radius = cfg.abandon_radius * float(np.hypot(*(s.box[2:] - s.box[:2])))
            p = self.ppm(float(s.box[3])) if self.ppm is not None else None
            if p:
                radius = max(radius, 3.0 * p)   # unattended means the owner is more than 3 m away
            near = self.persons.persons_near(frame_idx, frame_idx, s.box, max_dist=radius)
            if s.owner in near:
                s.unattended_since = None
            else:
                s.unattended_since = s.unattended_since if s.unattended_since is not None else frame_idx
                if frame_idx - s.unattended_since >= self.f(cfg.abandon_s):
                    s.abandoned = True
                    self.events.add(type="ABANDON", frame=frame_idx, frame_lo=s.unattended_since, frame_hi=frame_idx,
                                    entity_id=s.entity.id, label=s.entity.label, box=tuple(float(v) for v in s.box),
                                    actor_id=s.owner, meta={"unattended_s": (frame_idx - s.unattended_since) / self.fps})

    # --------------------------------------------------------------------------------
    def _disappear(self, s: Slot, frame_idx: int):
        s.state = "gone"
        # interval = last verified presence .. first visible absence. A change-region onset can precede the
        # last 'present' verdict (it is a median over pixel onsets), so order the two ends.
        lo, hi = sorted((s.last_present, s.first_absent if s.first_absent is not None else frame_idx))
        s.gone_frame = hi
        s.entity.last_frame = lo
        actor = self._attribute(lo - self.f(1.0), hi, s.box)
        s.disappear_event = self._object_event(
            s, (lo - self.f(1.0), hi + self.f(0.5)),
            type="DISAPPEAR", frame=int(round((lo + hi) / 2)), frame_lo=lo, frame_hi=hi, entity_id=s.entity.id,
            label=s.entity.label, box=tuple(float(v) for v in s.box), actor_id=actor,
            meta={"source": s.source, "owner": s.owner})

    def _name(self, patch) -> Tuple[str, bool]:
        """Open-vocabulary naming of a class-agnostic change region with CLIP."""
        from .appearance import NON_OBJECT_VOCAB, OBJECT_VOCAB

        if self.clip is None or patch is None or patch.size == 0 or min(patch.shape[:2]) < 32:
            return "object", True   # too small to name reliably: remembered as an unnamed object
        label, p = self.clip.zero_shot([patch], OBJECT_VOCAB + NON_OBJECT_VOCAB)[0]
        # CLIP is only trusted to *reject* a region when the patch is big enough to be recognisable
        if label in NON_OBJECT_VOCAB and p > 0.85 and min(patch.shape[:2]) >= 40:
            return label, False
        if label in NON_OBJECT_VOCAB:
            # second best object label
            img = self.clip.images([patch])
            txt = self.clip.texts([f"a photo of {l}" for l in OBJECT_VOCAB])
            label = OBJECT_VOCAB[int((img @ txt.T).argmax())]
        return label, True

    def finalize(self, n_frames: int):
        for s in self.slots:
            if s.state == "present":
                s.entity.last_frame = max(s.entity.last_frame, s.last_present)
                s.entity.present_at_end = True

    def entities(self) -> List[Entity]:
        seen, out = set(), []
        for s in self.slots:
            if s.entity.id not in seen:
                seen.add(s.entity.id)
                out.append(s.entity)
        return out
