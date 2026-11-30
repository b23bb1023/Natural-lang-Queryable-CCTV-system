"""End-to-end memory construction: video -> detections -> tracks -> entities/objects/events -> store."""
import os
import time
from datetime import datetime
from typing import Callable, List, Optional

import cv2
import numpy as np

from .appearance import ClipEmbedder, dominant_colors
from .change_detector import StaticChangeDetector
from .config import COCO_NAMES, MOVER_KIND, OPEN_OBJECTS, PERSON, PORTABLE_OBJECTS, Config, nms_group
from .detector import DetectorBank, Detections
from .memory_store import MemoryStore
from .motion import analyse as analyse_motion
from .scene_geometry import SceneCalibrator
from .pose import PoseEstimator
from .pose import classify as classify_posture
from .tracker import iou_matrix
from .verify import verify_and_embed
from .scene_memory import EntityManager, EventLog, IdAllocator, ObjectMemory
from .tracker import LOST, ByteTracker
from .video_io import FrameSource
from . import paths as _paths

COLORS = {"person": (60, 220, 60), "object": (40, 40, 240), "vehicle": (240, 160, 40), "animal": (200, 60, 200)}


def group_nms(d: Detections, groups, iou_thr: float) -> Detections:
    """Greedy NMS across classes of the same group: YOLO's NMS is per class, so a van can come out as
    both 'car' and 'truck' and would start two tracks."""
    if len(d) < 2:
        return d
    from .tracker import iou_matrix

    order = np.argsort(-d.conf)
    iou = iou_matrix(d.xyxy, d.xyxy)
    keep = np.ones(len(d), bool)
    for a_i, a in enumerate(order):
        if not keep[a]:
            continue
        for b in order[a_i + 1:]:
            if keep[b] and groups[a] == groups[b] and iou[a, b] > iou_thr:
                keep[b] = False
    return d.select(keep)


class MemoryBuilder:
    def __init__(self, cfg: Optional[Config] = None, detector: Optional[DetectorBank] = None,
                 clip: Optional[ClipEmbedder] = None, person_weights: str = "yolo26m.pt",
                 object_weights: Optional[str] = None):
        self.cfg = cfg or Config()
        self._detector = detector
        self._person_weights, self._object_weights = person_weights, object_weights
        self.clip = clip
        if self.clip is None and self.cfg.use_clip:
            self.clip = ClipEmbedder(self.cfg.memory.clip_model, self.cfg.memory.clip_pretrained)

    @property
    def reid_model(self):
        if getattr(self, "_reid_model", None) is None:
            try:
                from ultralytics.trackers.utils.reid import ReID
                here = _paths.MODELS
                w = self.cfg.entity.reid_weights
                w = os.path.join(here, w) if not os.path.isabs(w) and os.path.isdir(here) else w
                self._reid_model = ReID(w, device="cpu")
            except Exception as e:   # no weights / no onnxruntime: colour histograms only
                print("re-identification disabled:", e)
                self._reid_model = False
        return self._reid_model or None

    @property
    def pose_estimator(self):
        if getattr(self, "_pose", None) is None:
            try:
                self._pose = PoseEstimator(self.cfg.pose.weights, device=self.cfg.detector.device)
            except Exception as e:   # no pose weights / no network: run without postures
                print("pose estimation disabled:", e)
                self._pose = False
        return self._pose or None

    @property
    def detector(self) -> DetectorBank:
        if self._detector is None:
            d = self.cfg.detector
            self._detector = DetectorBank(self._person_weights, self._object_weights, imgsz=d.imgsz, conf=d.conf,
                                          half=d.half, device=d.device, movers=self.cfg.track_movers)
        return self._detector

    # ---------------------------------------------------------------------------------
    def detect_all(self, src: FrameSource, progress: Optional[Callable] = None) -> List[Detections]:
        dets, batch = [], []
        for i, frame in src:
            batch.append(frame)
            if len(batch) == self.cfg.detector.batch:
                dets += self.detector(batch)
                batch = []
                if progress:
                    progress(i + 1, len(src), "detecting")
        if batch:
            dets += self.detector(batch)
        return dets

    def _ignore(self, d: Detections, W, H) -> Detections:
        if not self.cfg.ignore_zones or len(d) == 0:
            return d
        cx = (d.xyxy[:, 0] + d.xyxy[:, 2]) / 2 / W
        cy = (d.xyxy[:, 1] + d.xyxy[:, 3]) / 2 / H
        keep = np.ones(len(d), bool)
        for x1, y1, x2, y2 in self.cfg.ignore_zones:
            keep &= ~((cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2))
        return d.select(keep)

    # ---------------------------------------------------------------------------------
    def run(self, src: FrameSource, dets: Optional[List[Detections]] = None,
            progress: Optional[Callable] = None, record_tracks: bool = False,
            tile_cache: Optional[dict] = None) -> dict:
        """Process a video and return the in-memory scene memory (entities, events, keyframes)."""
        cfg, fps, W, H = self.cfg, src.fps, src.width, src.height
        t0 = time.time()
        f = lambda s: max(1, int(round(s * fps)))
        tc = cfg.tracker
        names = dict(COCO_NAMES)
        group_of = lambda c: nms_group(names.get(c, str(c)))  # noqa: E731
        ptrk = ByteTracker(tc.high_thresh, tc.low_thresh, tc.new_track_thresh, tc.match_thresh, tc.second_match_thresh,
                           tc.unconfirmed_match_thresh, f(tc.track_buffer_s), tc.min_hits)
        otrk = ByteTracker(tc.object_high_thresh, tc.low_thresh, tc.object_new_track_thresh, tc.match_thresh,
                           tc.second_match_thresh, tc.unconfirmed_match_thresh, f(tc.object_track_buffer_s), tc.min_hits,
                           group_fn=group_of, id_offset=10 ** 6)
        events, new_id = EventLog(), IdAllocator()
        persons = EntityManager(cfg.entity, fps, W, H, events, new_id, stitching=cfg.use_stitching,
                                consolidate=cfg.use_consolidation)
        # vehicles and animals: one tracker + entity manager per kind (ENTER / EXIT like people)
        movers = {}
        if cfg.track_movers:
            for k, kind in enumerate(("vehicle", "animal")):
                trk = ByteTracker(tc.mover_high_thresh, tc.low_thresh, tc.mover_new_track_thresh, tc.match_thresh,
                                  tc.second_match_thresh, tc.unconfirmed_match_thresh, f(tc.mover_track_buffer_s),
                                  tc.min_hits, group_fn=group_of, id_offset=(k + 2) * 10 ** 6)
                mgr = EntityManager(cfg.entity, fps, W, H, events, new_id, stitching=cfg.use_stitching, kind=kind,
                                    consolidate=cfg.use_consolidation, names=names)
                movers[kind] = (trk, mgr)
        persons.abandon_s, persons.abandon_radius = cfg.objects.abandon_s, cfg.objects.abandon_radius
        reid = self.reid_model if cfg.entity.use_reid else None
        if reid is not None:
            persons.reid_fn = lambda fr, boxes: reid(fr, np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0],
                                                                    b[3] - b[1]] for b in boxes], np.float32))
        objects = ObjectMemory(cfg.objects, fps, W, H, events, new_id, persons, names)
        objects.clip = self.clip
        cc = cfg.change
        change = StaticChangeDetector(W, H, fps, cc.alpha_long, cc.alpha_short, cc.diff_thresh, cc.static_s,
                                      cc.min_area, cc.max_area_frac, cc.person_pad, cc.edge_ratio,
                                      work_width=cc.work_width, nuisance_prior=cc.nuisance_prior) \
            if cc.enabled else None
        if change is not None:
            objects.background = lambda: change.background() if change.bgL is not None else None
        objects.others = [mgr for _, mgr in movers.values()]

        calibrator = SceneCalibrator(W, H, hfov_deg=cfg.scene.hfov_deg) if cfg.scene.enabled else None
        n_dropped = [0]
        dc = cfg.detector
        tiling = dc.tile and W >= dc.tile_min_width
        tile_every = f(dc.tile_every_s)
        ov_every = f(dc.open_vocab_every_s)
        held = [Detections.empty()]     # tile detections, held until the next tile pass
        held_ov = [Detections.empty()]  # open-vocabulary detections, held until the next pass
        pc = cfg.pose
        pose = self.pose_estimator if pc.enabled else None
        pose_every = f(pc.every_s)
        tile_cache = {} if tile_cache is None else tile_cache

        key_every = f(cfg.memory.keyframe_every_s)
        key_frames, key_embs, key_buf = [], [], []
        frame_iter = iter(src)
        frames_batch = []
        n = 0
        t_det = 0.0
        track_log = []   # (frame, entity_id, track_id, x1, y1, x2, y2) for MOT evaluation
        mover_log = []   # (frame, entity_id, kind, x1, y1, x2, y2) for vehicles / animals

        def process(i, frame, d: Detections):
            if tiling and i % tile_every == 0:
                if i not in tile_cache:
                    tile_cache[i] = self.detector.detect_objects_tiled(frame, dc.tile_size)
                held[0] = tile_cache[i]
            if dc.open_vocab and i % ov_every == 0:
                key = ("ov", i)
                if key not in tile_cache:
                    tile_cache[key] = self.detector.detect_open_vocab(frame, dc.open_vocab_weights, dc.open_vocab_conf)
                ov = tile_cache[key]
                pdb = d.xyxy[(d.cls == PERSON) & (d.conf >= 0.25)]
                if len(ov) and len(pdb):   # things on a person (carried, worn) are not left objects
                    ix1 = np.maximum(ov.xyxy[:, None, 0], pdb[None, :, 0]); iy1 = np.maximum(ov.xyxy[:, None, 1], pdb[None, :, 1])
                    ix2 = np.minimum(ov.xyxy[:, None, 2], pdb[None, :, 2]); iy2 = np.minimum(ov.xyxy[:, None, 3], pdb[None, :, 3])
                    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
                    area = np.maximum((ov.xyxy[:, 2] - ov.xyxy[:, 0]) * (ov.xyxy[:, 3] - ov.xyxy[:, 1]), 1.0)
                    ov = ov.select((inter / area[:, None]).max(1) < 0.5)
                ov = ov.select(np.isin(ov.cls, list(OPEN_OBJECTS)))   # (older caches may hold removed classes)
                held_ov[0] = ov
            extra = Detections.concat([held[0], held_ov[0]])
            if len(extra):   # merge with the full-frame object detections (keep the best box per object)
                is_obj = np.isin(d.cls, list(PORTABLE_OBJECTS) + list(OPEN_OBJECTS))
                o = Detections.concat([d.select(is_obj), extra])
                o = group_nms(o, [group_of(int(c)) for c in o.cls], 0.5)
                d = Detections.concat([d.select(~is_obj), o])
            d = self._ignore(d, W, H)
            cal = calibrator.maybe_fit() if calibrator is not None else None
            objects.ppm = cal.ppm if cal is not None else None
            for m in [persons] + [mgr for _, mgr in movers.values()]:
                m.ppm = objects.ppm
            if cal is not None and cfg.scene.size_check and len(d):
                # physically impossible sizes for the position in the scene (a 'person' 30 cm tall near the
                # camera, a 'car' the size of a door) are dropped before tracking
                keep = np.array([cal.plausible(b, names.get(int(c), str(c))) for b, c in zip(d.xyxy, d.cls)])
                n_dropped[0] += int((~keep).sum())
                d = d.select(keep)
            is_p = d.cls == PERSON
            kinds = np.array([MOVER_KIND.get(int(c), "") for c in d.cls], dtype=object)
            is_m = kinds != ""
            pd, od = d.select(is_p), d.select(~is_p & ~is_m & (d.cls >= 0))
            ptracks = ptrk.update(pd.xyxy, pd.conf, pd.cls, i)
            current = persons.update(i, frame, ptracks, ptrk.removed)
            if calibrator is not None and i % 3 == 0:
                for t in ptracks:
                    calibrator.add(t.det_box, t.score, t.id)
            if pose is not None and i % pose_every == 0:
                big = [(eid, b) for eid, b in current if b[3] - b[1] >= pc.min_box_px]
                if big:
                    key = ("pose", i)
                    if key not in tile_cache:
                        tile_cache[key] = pose(frame)
                    res = tile_cache[key]
                    if res:
                        iou = iou_matrix(np.array([b for _, b in big], np.float32),
                                         np.array([r[0] for r in res], np.float32))
                        for k, (eid, _) in enumerate(big):
                            j = int(iou[k].argmax())
                            if iou[k, j] >= 0.4:
                                p = classify_posture(res[j][1], res[j][0])
                                if p:
                                    persons.postures.setdefault(eid, []).append((i, p))
            if record_tracks:
                for t in ptracks:
                    track_log.append((i, persons.track2ent.get(t.id, -1), t.id, *[float(v) for v in t.det_box]))
            if persons.kill_tracks:
                kill = set(persons.kill_tracks)
                ptrk.tracks = [t for t in ptrk.tracks if t.id not in kill]
                persons.kill_tracks.clear()
            otracks = otrk.update(od.xyxy, od.conf, od.cls, i)
            # vehicles / animals
            mover_boxes = []
            for kind, (trk, mgr) in movers.items():
                md = d.select(kinds == kind)
                md = group_nms(md, [group_of(int(c)) for c in md.cls], tc.mover_nms_iou)
                cur_m = mgr.update(i, frame, trk.update(md.xyxy, md.conf, md.cls, i), trk.removed)
                if record_tracks:
                    mover_log.extend((i, eid, kind, *[float(v) for v in b]) for eid, b in cur_m)
                mover_boxes += [b for _, b in cur_m]
                mover_boxes += [t.box for t in trk.tracks if t.state == LOST and i - t.last_frame <= f(1.0)]
                mover_boxes += [b for b, c in zip(md.xyxy, md.conf) if c >= 0.35]
            # person boxes: tracked entities + recently lost predictions + confident raw detections
            pboxes = [(eid, b) for eid, b in current]
            for t in ptrk.tracks:
                if t.state == LOST and i - t.last_frame <= f(1.0):
                    pboxes.append((-1, t.box))
            for b, c in zip(pd.xyxy, pd.conf):
                if c >= 0.25:
                    pboxes.append((-1, b))
            # nothing that moves by itself may enter the background model
            regions = change.update(i, frame, [b for _, b in pboxes] + mover_boxes) if change is not None else []
            objects.update(i, frame, otracks, od, pboxes, regions, other_boxes=mover_boxes)
            if self.clip is not None and i % key_every == 0:
                key_frames.append(i)
                key_buf.append(cv2.resize(frame, (224, int(224 * H / W)) if W >= H else (int(224 * W / H), 224)))
                if len(key_buf) >= 64:
                    key_embs.append(self.clip.images(key_buf))
                    key_buf.clear()

        for i, frame in frame_iter:
            if dets is not None:
                process(i, frame, dets[i] if i < len(dets) else Detections.empty())
            else:
                frames_batch.append((i, frame))
                if len(frames_batch) == cfg.detector.batch:
                    td = time.time()
                    out = self.detector([fr for _, fr in frames_batch])
                    t_det += time.time() - td
                    for (j, fr), d in zip(frames_batch, out):
                        process(j, fr, d)
                    frames_batch = []
            n = i + 1
            if progress and n % 50 == 0:
                progress(n, len(src), "building memory")
        if frames_batch:
            td = time.time()
            out = self.detector([fr for _, fr in frames_batch])
            t_det += time.time() - td
            for (j, fr), d in zip(frames_batch, out):
                process(j, fr, d)
        if key_buf:
            key_embs.append(self.clip.images(key_buf))

        # end of video -------------------------------------------------------------------
        persons.finalize(n)
        for _, mgr in movers.values():
            mgr.finalize(n)
        objects.finalize(n)
        ents = list(persons.entities.values()) + [e for _, m in movers.values() for e in m.entities.values()] \
            + objects.entities()
        for e in ents:   # objects get colour names too ("the red backpack")
            if not e.colors and e.crops:
                e.colors = dominant_colors(e.crops[0][2])
        # metres, speeds, heading, running and pairwise relations (needs a calibrated scene)
        scene, rels = analyse_motion(ents, calibrator.fit() if calibrator is not None else None, fps, H)
        scene["size_check_dropped"] = n_dropped[0]
        person_ids = {e.id for e in persons.entities.values() if e.kind == "person"}
        verify_stats = {}
        if self.clip is not None:
            # several embeddings per entity + a second opinion on every non-person track (reject / rename)
            verify_stats = verify_and_embed(ents, events.events, self.clip, k=cfg.memory.track_embeddings,
                                            verify=cfg.memory.verify_tracks)
        self._reid(persons, events)
        elapsed = time.time() - t0
        return {"entities": ents, "events": sorted(events.events, key=lambda e: e.frame),
                "key_frames": key_frames, "key_embs": np.concatenate(key_embs) if key_embs else np.zeros((0, 512)),
                "n_frames": n, "fps": fps, "W": W, "H": H, "seconds": elapsed, "det_seconds": t_det,
                "background": change.background() if change is not None else None, "track_log": track_log, "mover_log": mover_log, "person_ids": person_ids,
                "change_fired": change.ever_fired if change is not None else None,
                "object_states": objects.state_log, "scene": scene, "relations": rels, "tile_cache": tile_cache,
                "verify": verify_stats}

    def _reid(self, persons: EntityManager, events: EventLog):
        """Long-term re-identification: link a newly entering person to someone who left earlier (re-ID
        embeddings; without them nothing is linked: image-text embeddings do not identify people)."""
        ents = sorted([e for e in persons.entities.values() if e.reid is not None and e.kind == "person"],
                      key=lambda e: e.first_frame)
        for i, e in enumerate(ents):
            if e.present_at_start:
                continue
            best, best_s = None, self.cfg.entity.reid_same_as
            for o in ents[:i]:
                if o.last_frame >= e.first_frame:
                    continue
                s = float(o.reid @ e.reid)
                if s > best_s:
                    best, best_s = o, s
            if best is not None:
                e.attrs["same_as"] = best.id
                e.attrs["same_as_sim"] = round(best_s, 3)

    # ---------------------------------------------------------------------------------
    def save(self, mem: dict, store: MemoryStore, src: FrameSource, name: str, start_time: datetime,
             snapshots: bool = True) -> int:
        store.delete_video(name)
        vid = store.add_video(name, source_ref(src), mem["fps"],
                              mem["n_frames"], mem["W"], mem["H"], start_time, mem["seconds"], self.cfg.to_dict())
        thumbs = {}
        for e in mem["entities"]:
            if e.crops:
                p = f"thumbs/v{vid}_e{e.id}.jpg"
                c = e.crops[0][2]
                s = self.cfg.memory.thumb_size / max(c.shape[:2])
                if s < 1:
                    c = cv2.resize(c, None, fx=s, fy=s)
                elif s > 2:
                    c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(f"{store.root}/{p}", c)
                thumbs[e.id] = p
        store.add_entities(vid, mem["fps"], mem["entities"], thumbs)
        snaps = {}
        if snapshots:
            ent_by_id = {e.id: e for e in mem["entities"]}
            for ev in mem["events"]:
                snaps[ev.id] = self._snapshot(ev, src, store, vid, ent_by_id)
        store.add_events(vid, mem["fps"], mem["events"], snaps)
        if len(mem["key_frames"]):
            store.add_keyframes(vid, mem["fps"], mem["key_frames"], mem["key_embs"])
        if mem.get("background") is not None:
            cv2.imwrite(f"{store.root}/thumbs/v{vid}_background.jpg", mem["background"])
        if mem.get("scene") is not None:
            store.add_scene(vid, mem["scene"])
        if mem.get("relations"):
            store.add_relations(vid, mem["fps"], mem["relations"])
        if self.cfg.enrich:
            try:   # posture changes, falls, vehicle stops / starts, where people came in (see enrich.py)
                from .enrich import enrich_store
                models = _paths.MODELS
                enrich_store(store, vid, src, os.path.normpath(models))
            except Exception as e:   # derived events are optional; the memory is complete without them
                print(f"enrichment skipped: {type(e).__name__}: {e}")
        return vid

    def _snapshot(self, ev, src: FrameSource, store: MemoryStore, vid: int, ent_by_id) -> Optional[str]:
        def draw(frame, box, col, text):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            tx = int(min(max(0, x1), frame.shape[1] - tw - 2))
            ty = int(max(th + 2, y1 - 4))
            cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        def actor_box(fr):
            if ev.actor_id is None or ev.actor_id not in ent_by_id:
                return None
            obs = ent_by_id[ev.actor_id].obs
            if not obs:
                return None
            k = min(range(len(obs)), key=lambda j: abs(obs[j][0] - fr))
            return obs[k][1] if abs(obs[k][0] - fr) <= max(5, src.fps * 0.3) else None

        is_obj = ev.type in ("APPEAR", "DISAPPEAR", "MOVE", "ABANDON")
        kind = getattr(ent_by_id.get(ev.entity_id), "kind", "person")
        col = COLORS["object"] if is_obj else COLORS.get(kind, COLORS["person"])
        if ev.type in ("DISAPPEAR", "MOVE", "APPEAR"):
            fa = max(0, ev.frame_lo - int(src.fps)) if ev.type != "APPEAR" else max(0, ev.frame_lo - int(src.fps))
            fb = min(len(src) - 1, ev.frame_hi + int(src.fps))
            a, b = src.read(fa), src.read(fb)
            if a is None or b is None:
                return None
            draw(a, ev.box, col, f"{ev.label} (before)")
            box_b = ev.meta.get("to_box", ev.box)
            draw(b, box_b, col, f"{ev.label} (after)")
            for img_, fr_ in ((a, fa), (b, fb)):
                ab = actor_box(fr_)
                if ab is not None:
                    draw(img_, ab, COLORS["person"], f"P{ev.actor_id}")
            img = np.hstack([a, b])
        else:
            img = src.read(ev.frame)
            if img is None:
                return None
            draw(img, ev.box, col, f"{ev.type} {ev.label} #{ev.entity_id}")
            ab = actor_box(ev.frame)
            if ab is not None and is_obj:
                draw(img, ab, COLORS["person"], f"P{ev.actor_id}")
        s = 720.0 / img.shape[1]
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s)
        p = f"events/v{vid}_ev{ev.id}.jpg"
        cv2.imwrite(f"{store.root}/{p}", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return p


def source_ref(src: FrameSource) -> str:
    """How the store refers to the footage: the video path, the frame folder, or (for an explicit list of
    image files, e.g. CAVIAR) 'frames:<folder>' so that evidence clips can be cut later."""
    if isinstance(src.source, str):
        return os.path.abspath(src.source)
    if src.paths:
        folders = {os.path.dirname(os.path.abspath(p)) for p in src.paths}
        if len(folders) == 1:
            return "frames:" + folders.pop()
    return "frames"
