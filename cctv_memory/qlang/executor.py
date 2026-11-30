"""Run a query program against the memory.

Per video: resolve the time window, find candidate entities for every entity variable (kind, label, id, colours,
motion, presence; appearance scored with the memory's own image-text model), candidate events for every event
variable, then join everything (event subjects / actors, relations, before / after / during) by backtracking.
Ordinals are applied once over all videos in wall-clock order. Answers reuse the wording helpers of the classic
QueryEngine, so both paths read the same.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import class_group
from ..memory_store import MemoryStore, VideoInfo
from ..query_engine import OBJECT_EVENTS, Answer, Hit, QueryEngine
from .datagen import _pl
from .schema import EntitySpec, EventSpec, Program


def _plural(noun: str, n: int) -> str:
    return noun if n == 1 else _pl(noun)      # foxes, geese, buses, people

DAY = 86400.0
DURING_PAD_S = 2.0
MAX_SOLUTIONS = 20000
HEADING_ATTR = {"toward_camera": "toward the camera", "away_from_camera": "away from the camera",
                "left": "to the left", "right": "to the right", "stayed": "stayed in place"}
RUN_MPS = {"person": 2.5, "animal": 3.0, "vehicle": 8.0}
EVENT_WORD = {"SIT_DOWN": "sat down", "STAND_UP": "stood up", "LIE_DOWN": "lay down", "STOP": "stopped",
              "START": "started moving", "GET_IN": "got into a vehicle", "GET_OUT": "got out of a vehicle",
              "TURN_LEFT": "turned left", "TURN_RIGHT": "turned right", "U_TURN": "made a U-turn", "REVERSE": "reversed", "FALL": "fell", "ENTER": "entered", "EXIT": "left", "APPEAR": "was placed", "DISAPPEAR": "was taken / disappeared",
              "MOVE": "was moved", "ABANDON": "was left unattended", "LOITER": "loitered", "SEEN": "was seen"}


def _clock_s(s: str) -> Optional[float]:
    import re

    m = re.match(r"^\s*(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*$", str(s))
    if not m:
        return None
    h, mi, se = int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0)
    if h > 24 or mi > 59 or se > 59:
        return None
    return h * 3600 + mi * 60 + se


@dataclass
class Solution:
    video: VideoInfo
    ents: Dict[str, dict] = field(default_factory=dict)
    evs: Dict[str, dict] = field(default_factory=dict)
    lo: float = 0.0          # the time window of the question in this video (s from its start)
    hi: float = 0.0


class ProgramExecutor:
    def __init__(self, store: MemoryStore, clip=None, include_unexplained: bool = False, appearance_margin: float = 0.0):
        self.store = store
        self.clip = clip
        self.margin = appearance_margin
        self.qe = QueryEngine(store, clip=None, include_unexplained=include_unexplained)   # data + wording helpers
        self.qe.clip = clip
        self._multi = None

    def reload(self):
        self.qe.reload()
        self._multi = None

    # ------------------------------------------------------------------------------------------- time
    def window(self, p: Program, v: VideoInfo) -> Tuple[float, float]:
        dur = v.n_frames / v.fps
        lo, hi = 0.0, dur
        t = p.time
        if t is None:
            return lo, hi
        if t.kind == "last":
            return max(0.0, dur - float(t.seconds or 0.0)), dur
        if t.kind == "video":
            a = float(t.start) if t.start not in (None, "") else 0.0
            b = float(t.end) if t.end not in (None, "") else dur
            return a, b
        if t.kind == "day_part":
            parts = {"morning": (6, 12), "afternoon": (12, 17), "evening": (17, 21), "night": (21, 24),
                     "noon": (12, 12.02)}
            a, b = parts.get(t.part or "", (0, 24))
            s_lo, s_hi = a * 3600.0, b * 3600.0
            shifts = [0.0]
        else:
            s_lo = _clock_s(t.start) if t.start else None
            s_hi = _clock_s(t.end) if t.end else None
            shifts = [0.0, 12 * 3600.0] if t.ampm_unknown else [0.0]
        midnight = datetime.combine(v.start_time.date(), datetime.min.time())
        base = (v.start_time - midnight).total_seconds()

        def rel(x, sh):
            r = x + sh - base
            if r < 0 and base + dur > DAY:
                r += DAY
            return r

        best = None
        for sh in shifts:   # "at 5": whichever reading (05:00 / 17:00) falls inside the video
            a = rel(s_lo, sh) if s_lo is not None else 0.0
            b = rel(s_hi, sh) if s_hi is not None else dur
            ov = min(b, dur) - max(a, 0.0)
            if best is None or ov > best[0]:
                best = (ov, a, b)
        return best[1], best[2]

    # ------------------------------------------------------------------------------------------- entities
    def _multi_embs(self):
        if self._multi is None:
            self._multi = {}
            try:
                for vid, eid, _, emb in self.store.entity_embeddings():
                    if emb is not None:
                        self._multi.setdefault((vid, eid), []).append(emb)
            except Exception:   # older memories have no per-view embeddings
                pass
        return self._multi

    def _appearance(self, spec: EntitySpec, ents: List[dict]) -> Dict[int, float]:
        """entity id -> margin of 'a photo of a <noun> <appearance>' over 'a photo of a <noun>' (kept if > margin)."""
        if not spec.appearance or self.clip is None or not ents:
            return {e["id"]: 0.0 for e in ents}
        noun = "person" if spec.kind in ("person", "any") and not spec.label else (spec.label or spec.kind)
        txt, base = self.clip.texts([f"a photo of a {noun} {spec.appearance}", f"a photo of a {noun}"])
        multi = self._multi_embs()
        out = {}
        for e in ents:
            embs = multi.get((e["video_id"], e["id"])) or ([e["emb"]] if e.get("emb") is not None else [])
            if not embs or len(embs[0]) != len(txt):
                continue   # no embedding, or a memory built with another image-text model
            m = max(float(x @ txt) - float(x @ base) for x in embs)
            if m > self.margin:
                out[e["id"]] = m
        return out

    def _entity_ok(self, spec: EntitySpec, e: dict, named: bool = False) -> bool:
        """named: this video's memory has verified fine names (then an unnamed 'dog' is a dog, not a fox)."""
        a = e.get("attrs") or {}
        if a.get("rejected_as"):
            return False   # the verifier says this is not a thing (foliage, shadow, reflection, text overlay)
        if spec.id is not None and e["id"] != spec.id:
            return False
        if spec.name:
            nm = a.get("name")
            if nm and nm != spec.name and spec.name not in nm:
                return False   # the verifier named it, and it is something else
            if not nm and named:
                return False   # verified as its broad class (a plain dog), not the fine name asked for
        if spec.kind != "any" and e["kind"] != spec.kind:
            return False
        if spec.label:
            lab, name = e["label"], (e.get("attrs") or {}).get("name")
            if not (lab == spec.label or class_group(lab) == class_group(spec.label) or name == spec.label
                    or lab in ("object", "unknown") and spec.kind == "object"):
                return False
        if spec.colors and not self.qe._color_hits(spec.colors, e.get("colors") or []):
            return False
        if spec.posture is not None and (a.get("posture_s") or {}).get(spec.posture, 0.0) <= 0.0:
            return False
        if spec.fell is not None and bool(a.get("fell_at_s")) != spec.fell:
            return False
        mo = a.get("motion") or {}
        if spec.motion is not None:
            m = spec.motion
            if m.ran is not None and bool(mo.get("ran")) != m.ran:
                return False
            if m.heading is not None and mo.get("heading") != HEADING_ATTR[m.heading]:
                return False
            if m.min_speed_mps is not None and (mo.get("speed_max_mps") or 0.0) < m.min_speed_mps:
                return False
            if m.stationary is not None:
                still = bool(a.get("stationary")) or (bool(mo) and (mo.get("speed_max_mps") or 0) < 0.3)
                if still != m.stationary:
                    return False
        if spec.presence is not None:
            pr = spec.presence
            if pr.at_start is not None and bool(e["present_at_start"]) != pr.at_start:
                return False
            if pr.at_end is not None and bool(e["present_at_end"]) != pr.at_end:
                return False
            if pr.min_duration_s is not None and e["t_last"] - e["t_first"] < pr.min_duration_s:
                return False
        return True

    def _candidates(self, p: Program, v: VideoInfo) -> Dict[str, Dict[int, dict]]:
        ents_v = [e for (vv, _), e in self.qe.entities.items() if vv == v.id]
        named = any((e.get("attrs") or {}).get("name") for e in ents_v)
        out = {}
        for spec in p.entities:
            c = [e for e in ents_v if self._entity_ok(spec, e, named)]
            if spec.appearance:
                sc = self._appearance(spec, c)
                c = [e for e in c if e["id"] in sc]
                for e in c:
                    e["_score"] = sc[e["id"]]
            out[spec.var] = {e["id"]: e for e in c}
        return out

    # ------------------------------------------------------------------------------------------- events
    def _vias(self, via: Optional[str], v: VideoInfo):
        """Accepted meta.via values for a 'through a door' crossing. Where the scene has no detected door, a door can
        still be at the image border, so 'edge' counts too. Events without meta.via (memories built before the
        enrichment) are never filtered out."""
        if via is None:
            return None
        if via != "door":
            return {via}
        if not hasattr(self, "_doors"):
            self._doors = {}
        if v.id not in self._doors:
            try:
                self._doors[v.id] = bool((self.store.scene(v.id) or {}).get("doors"))
            except Exception:
                self._doors[v.id] = False
        return {"door"} if self._doors[v.id] else {"door", "edge"}

    def _event_cands(self, p: Program, spec: EventSpec, v: VideoInfo, cands, lo, hi, anchor_only: bool) -> List[dict]:
        subj, act = cands[spec.subject], (cands[spec.actor] if spec.actor else None)
        out = []
        if spec.type == "FALL":   # falls are stored on the person (attrs.fell_at_s)
            for e in subj.values():
                for t in (e.get("attrs") or {}).get("fell_at_s") or []:
                    ev = {"type": "FALL", "video_id": v.id, "id": None, "entity_id": e["id"], "actor_id": None,
                          "t": float(t), "t_lo": float(t) - 1.0, "t_hi": float(t) + 1.0, "label": e["label"],
                          "box": e["last_box"], "snapshot": e.get("thumb"), "meta": {}}
                    if anchor_only or (ev["t_hi"] >= lo - 1e-6 and ev["t_lo"] <= hi + 1e-6):
                        out.append(ev)
            return out
        if spec.type == "SEEN":
            for e in subj.values():
                ev = {"type": "SEEN", "video_id": v.id, "id": None, "entity_id": e["id"], "actor_id": None,
                      "t": e["t_first"], "t_lo": e["t_first"], "t_hi": e["t_last"], "label": e["label"],
                      "box": e["first_box"], "snapshot": e.get("thumb"), "meta": {}}
                if anchor_only or (ev["t_hi"] >= lo - 1e-6 and ev["t_lo"] <= hi + 1e-6):
                    out.append(ev)
            return out
        types = {spec.type} if spec.type != "ANY" else None
        vias = self._vias(spec.via, v)
        for ev in self.qe.events:
            if ev["video_id"] != v.id or ev["entity_id"] not in subj or (types and ev["type"] not in types):
                continue
            if vias is not None:
                ev_via = (ev.get("meta") or {}).get("via")
                if ev_via is None and ev["type"] not in ("ENTER", "EXIT"):
                    continue          # 'through a door': only crossings
                if ev_via is not None and ev_via not in vias:
                    continue
            if act is not None and ev.get("actor_id") not in act:
                continue
            if not anchor_only and (ev["t_hi"] < lo - 1e-6 or ev["t_lo"] > hi + 1e-6):
                continue
            out.append(ev)
        if spec.nth is not None and out:   # "the first time the bag was left" (per video)
            out.sort(key=lambda ev: ev["t"])
            k = spec.nth
            out = [out[-1]] if k == -1 else ([out[k - 1]] if 0 < k <= len(out) else [])
        return out

    @staticmethod
    def _order_ok(when: str, ev: dict, anc: dict) -> bool:
        if when == "after":
            return ev["t"] >= anc["t_lo"] - 1e-6 and ev["t_hi"] >= anc["t"]
        if when == "before":
            return ev["t"] <= anc["t_hi"] + 1e-6 and ev["t_lo"] <= anc["t"]
        return ev["t_hi"] >= anc["t_lo"] - DURING_PAD_S and ev["t_lo"] <= anc["t_hi"] + DURING_PAD_S

    # ------------------------------------------------------------------------------------------- join
    def solve(self, p: Program, v: VideoInfo) -> List[Solution]:
        lo, hi = self.window(p, v)
        if lo > hi:
            return []
        cands = self._candidates(p, v)
        anchors = {o.anchor for o in p.order} - {o.event for o in p.order} - {p.target_var()}
        ev_c = {e.var: self._event_cands(p, e, v, cands, lo, hi, e.var in anchors) for e in p.events}
        rels = self.store.relations(v.id) if p.relations else []
        rel_pairs = {}
        for r in rels:
            rel_pairs.setdefault(r["type"].replace(" ", "_"), set()).update({(r["a"], r["b"]), (r["b"], r["a"])})
        ev_vars = sorted(ev_c, key=lambda k: len(ev_c[k]))
        bound_by_events = {x for e in p.events for x in (e.subject, e.actor) if x}
        free_ents = [s.var for s in p.entities if s.var not in bound_by_events]
        sols: List[Solution] = []

        def consistent(sol: Solution) -> bool:
            for o in p.order:
                if o.event in sol.evs and o.anchor in sol.evs and not self._order_ok(o.when, sol.evs[o.event],
                                                                                     sol.evs[o.anchor]):
                    return False
            for r in p.relations:
                if r.a in sol.ents and r.b in sol.ents:
                    if (sol.ents[r.a]["id"], sol.ents[r.b]["id"]) not in rel_pairs.get(r.type, set()):
                        return False
            # different variables of the same kind are different things
            ids = [(e["kind"], e["id"]) for e in sol.ents.values()]
            return len(ids) == len(set(ids))

        def bind_entity(sol: Solution, var: str, eid) -> bool:
            if eid is None:
                return False
            e = cands[var].get(eid)
            if e is None:
                return False
            if var in sol.ents:
                return sol.ents[var]["id"] == eid
            sol.ents[var] = e
            return True

        def rec(i: int, sol: Solution):
            if len(sols) >= MAX_SOLUTIONS:
                return
            if i < len(ev_vars):
                var = ev_vars[i]
                spec = p.event(var)
                for ev in ev_c[var]:
                    s2 = Solution(v, dict(sol.ents), dict(sol.evs), lo, hi)
                    s2.evs[var] = ev
                    if not bind_entity(s2, spec.subject, ev["entity_id"]):
                        continue
                    if spec.actor and not bind_entity(s2, spec.actor, ev.get("actor_id")):
                        continue
                    if consistent(s2):
                        rec(i + 1, s2)
                return
            j = i - len(ev_vars)
            if j < len(free_ents):
                var = free_ents[j]
                for e in cands[var].values():
                    if not (e["t_first"] <= hi + 1e-6 and e["t_last"] >= lo - 1e-6):
                        continue   # entities that only have to be there: in view during the window
                    s2 = Solution(v, dict(sol.ents), dict(sol.evs), lo, hi)
                    s2.ents[var] = e
                    if consistent(s2):
                        rec(i + 1, s2)
                return
            sols.append(sol)

        rec(0, Solution(v, lo=lo, hi=hi))
        return sols

    # ------------------------------------------------------------------------------------------- answer
    @staticmethod
    def _var_time(sol: Solution, var: str, answer: str = "") -> float:
        if var in sol.evs:
            return sol.evs[var]["t"]
        return sol.ents[var]["t_last"] if answer == "where" else sol.ents[var]["t_first"]

    @staticmethod
    def _var_key(sol: Solution, var: str):
        if var in sol.evs:
            ev = sol.evs[var]
            return (sol.video.id, "ev", ev["id"] if ev["id"] is not None else (ev["type"], ev["entity_id"], ev["t"]))
        return (sol.video.id, "ent", sol.ents[var]["id"])

    def run(self, p: Program, video: Optional[str] = None) -> Tuple[List[Solution], List[str]]:
        notes = []
        vids = [v for v in self.qe.videos.values()
                if (video is None or v.name == video) and (p.camera is None or p.camera.lower() in v.name.lower())]
        if p.camera and not vids:   # a camera name that matches nothing: answer over all videos, say so
            notes.append(f"no camera / video named like '{p.camera}', so all were searched")
            vids = [v for v in self.qe.videos.values() if video is None or v.name == video]
        sols = []
        for v in vids:
            sols += self.solve(p, v)
        if any(e.appearance for e in p.entities) and self.clip is None:
            notes.append("appearance was not checked (no image-text model loaded)")
        if p.ordinal is not None and sols:
            of = p.ordinal.of
            firsts = {}
            for s in sols:   # one time per distinct thing, in wall-clock order across all videos
                k = self._var_key(s, of)
                t = s.video.wall(self._var_time(s, of))
                firsts[k] = min(firsts.get(k, t), t)
            order = sorted(firsts, key=lambda k: firsts[k])
            n = p.ordinal.n
            pick = order[-1] if n == -1 else (order[n - 1] if 0 < n <= len(order) else None)
            sols = [s for s in sols if self._var_key(s, of) == pick] if pick is not None else []
        return sols, notes

    def answer(self, question: str, p: Program, video: Optional[str] = None) -> Answer:
        if not p.checkable:   # the main action is not in the memory: say so instead of answering a stand-in
            what = "; ".join(p.unsupported) or "this action"
            a = Answer(question, p, f"Cannot tell: the memory does not record {what}.", [], count=None, yes=None)
            a.program = p
            return a
        sols, notes = self.run(p, video)
        if p.answer == "count" and p.count_mode == "max_at_once":
            return self._max_at_once(question, p, sols, notes)
        tv = p.target_var()
        seen, hits = set(), []
        for s in sorted(sols, key=lambda s: s.video.wall(self._var_time(s, tv, p.answer))):
            k = self._var_key(s, tv)
            if k in seen:
                continue
            seen.add(k)
            hits.append(self._hit(p, s, tv))
        count = len({(h.video_id, h.entity_id) for h in hits if h.event_id is not None}) \
            if p.answer == "who" and p.is_event(tv) else len(hits)
        text = self._compose(p, hits, count, notes)
        yes = bool(hits) if p.answer == "yesno" else None
        a = Answer(question, p, text, hits, count=count, yes=yes)
        a.program = p
        return a

    def _segments(self, v: VideoInfo, e: dict, gap_s: float = 2.0) -> List[Tuple[float, float]]:
        """When an entity was in view: its stored observations split at gaps, else [t_first, t_last]."""
        try:
            frames = [o[0] for o in self.store.observations(v.id, e["id"])]
        except Exception:
            frames = []
        if len(frames) < 2:
            return [(e["t_first"], e["t_last"])]
        segs, a, prev = [], frames[0], frames[0]
        for f in frames[1:]:
            if (f - prev) / v.fps > gap_s:
                segs.append((a / v.fps, prev / v.fps))
                a = f
            prev = f
        segs.append((a / v.fps, prev / v.fps))
        return segs

    @staticmethod
    def _posture_spans(e: dict, posture: Optional[str], lo: float = -1e18, hi: float = 1e18) -> List[Tuple[float, float]]:
        """When the entity was in this posture (attrs.postures: [(start s, end s, posture)]), inside [lo, hi]."""
        if not posture:
            return []
        return [(max(a, lo), min(b, hi)) for a, b, q in (e.get("attrs") or {}).get("postures") or []
                if q == posture and b >= lo and a <= hi]

    def _max_at_once(self, question: str, p: Program, sols: List[Solution], notes: List[str]) -> Answer:
        """count_mode max_at_once: the most matching things in view at the same moment (per video; the answer is
        the busiest video), with the moment it happened."""
        tv = p.target_var()
        var = p.event(tv).subject if p.is_event(tv) else tv
        spec = p.entity(var)
        per_video: Dict[int, Tuple[Solution, Dict[int, dict]]] = {}
        for s in sols:
            e = s.ents.get(var)
            if e is not None:
                per_video.setdefault(s.video.id, (s, {}))[1][e["id"]] = e
        best = []   # (count, t, video solution, ids present)
        for vid, (s0, ents) in per_video.items():
            marks = []
            for eid, e in ents.items():
                spans = self._posture_spans(e, spec.posture) or self._segments(s0.video, e)   # sitting at once
                for a, b in spans:
                    a, b = max(a, s0.lo), min(b, s0.hi)
                    if b >= a:
                        marks += [(a, 0, eid), (b, 1, eid)]   # starts before ends at the same time
            cur, top, t_top, ids_top = set(), 0, None, set()
            for t, kind, eid in sorted(marks):
                if kind == 0:
                    cur.add(eid)
                    if len(cur) > top:
                        top, t_top, ids_top = len(cur), t, set(cur)
                else:
                    cur.discard(eid)
            if top:
                best.append((top, t_top, s0, ids_top))
        best.sort(key=lambda b: (-b[0], b[2].video.wall(b[1])))
        noun_base = spec.name or spec.label or ("person" if spec.kind in ("person", "any") else spec.kind)
        tail = ""
        if p.unsupported:
            tail += "\n(Not checked, the memory has no information about: " + "; ".join(p.unsupported) + ".)"
        if notes:
            tail += "\n(" + "; ".join(notes) + ".)"
        if not best:
            a = Answer(question, p, f"No {_plural(noun_base, 2)} in view at any moment.{tail}", [], count=0)
            a.program = p
            return a
        n, t, s0, ids = best[0]
        v = s0.video
        hits = []
        for eid in sorted(ids):
            h = self.qe._entity_hit(v, per_video[v.id][1][eid], t=t)
            h.extra = dict(h.extra or {}, at_once=n)
            hits.append(h)
        text = f"At most {n} {_plural(noun_base, n)} at the same time: {self.qe._clock(v, t)} in {v.name} (t={t:.1f}s)."
        if len(best) > 1:
            text += "\nPer video: " + "; ".join(f"{b[2].video.name} {b[0]} at {self.qe._clock(b[2].video, b[1])}"
                                                for b in best[:6]) + ("; ..." if len(best) > 6 else "")
        a = Answer(question, p, text + tail, hits, count=n)
        a.program = p
        return a

    def _hit(self, p: Program, s: Solution, var: str) -> Hit:
        v, qe = s.video, self.qe
        if var in s.evs:
            ev = s.evs[var]
            if ev["type"] == "SEEN":
                e = s.ents[p.event(var).subject]
                ps = self._posture_spans(e, p.entity(p.event(var).subject).posture, s.lo, s.hi)
                return qe._entity_hit(v, e, t=ps[0][0] if ps else None)   # 'when was he sitting': the posture
            if ev["type"] == "FALL":
                e = s.ents[p.event(var).subject]
                return Hit(v.id, ev["t"], ev["t_lo"], ev["t_hi"],
                           f"person #{e['id']} fell at {qe._clock(v, ev['t'])} [{v.name} t={ev['t']:.1f}s]",
                           entity_id=e["id"], image=e.get("thumb"), extra={"type": "FALL"})
            txt = qe._event_text(v, ev)
            if ev["type"] in ("SIT_DOWN", "STAND_UP", "LIE_DOWN", "STOP", "START", "GET_IN", "GET_OUT", "TURN_LEFT",
                              "TURN_RIGHT", "U_TURN", "REVERSE"):
                txt = txt.replace(f" {ev['type'].lower()} ", f" {EVENT_WORD[ev['type']]} ", 1)
            via = (ev.get("meta") or {}).get("via")
            if via == "door" and ev["type"] in ("ENTER", "EXIT"):
                txt += " (through a door)"
            pid = ev.get("actor_id") if ev["type"] in OBJECT_EVENTS else ev["entity_id"]
            if p.answer == "who" and pid is not None and (v.id, pid) in qe.entities:
                txt += f" -> {qe._describe_person(v, qe.entities[(v.id, pid)])}"
            return Hit(v.id, ev["t"], ev["t_lo"], ev["t_hi"], txt, entity_id=pid if p.answer == "who" else ev["entity_id"],
                       event_id=ev["id"], actor_id=ev.get("actor_id"), image=ev.get("snapshot"),
                       extra={"type": ev["type"]})
        e = s.ents[var]
        if p.answer == "where":
            shim = type("Q", (), {"first_seen": False, "seen": True, "qtype": "where"})()
            return qe._where_hit(v, shim, e)
        # the time that made this entity an answer: its first bound event, else when it was first in view
        anchors = {o.anchor for o in p.order}
        evts = [ev for k, ev in s.evs.items() if k not in anchors and ev["type"] != "SEEN"
                and (ev["entity_id"] == e["id"] or ev.get("actor_id") == e["id"])]
        if evts:
            t = min(ev["t"] for ev in evts)
        else:   # only had to be there: the moment inside the question's window (or around the anchor event)
            t = max(e["t_first"], s.lo)
            ps = self._posture_spans(e, p.entity(var).posture, s.lo, s.hi)
            if ps:
                t = ps[0][0]                 # the moment it was in the asked posture
            for o in p.order:
                sv = s.evs.get(o.event)
                if sv is not None and sv["type"] == "SEEN" and sv["entity_id"] == e["id"] and o.anchor in s.evs:
                    t = max(e["t_first"], s.evs[o.anchor]["t_lo"] - DURING_PAD_S)
        h = qe._entity_hit(v, e, t=t)
        if e.get("_score"):
            h.score = e["_score"]
        mo = (e.get("attrs") or {}).get("motion")
        if mo and any(s_.motion for s_ in p.entities if s_.var == var):
            h.text += f"; top speed {mo.get('speed_max_mps')} m/s, {mo.get('heading')}"
        return h

    def _compose(self, p: Program, hits: List[Hit], count: int, notes: List[str]) -> str:
        tail = ""
        if p.unsupported:
            tail += "\n(Not checked, the memory has no information about: " + "; ".join(p.unsupported) + ".)"
        if notes:
            tail += "\n(" + "; ".join(notes) + ".)"
        if p.answer == "count":
            tv = p.target_var()
            if p.is_event(tv):
                ev = p.event(tv)
                spec = p.entity(ev.subject if ev.type not in OBJECT_EVENTS or p.answer != "who" else ev.actor)
                noun = _plural(spec.name or spec.label or ("person" if spec.kind in ("person", "any") else spec.kind), count)
                what = EVENT_WORD.get(ev.type, ev.type.lower())
                what = what.replace("was ", "were ") if count != 1 else what
            else:
                spec = p.entity(tv)
                noun = _plural(spec.name or spec.label or ("person" if spec.kind in ("person", "any") else spec.kind), count)
                what = "present" if not (p.relations or p.events) else "matched"
            return f"{count} {noun} {what}.{tail}"
        if not hits:
            return ("No. " if p.answer == "yesno" else "") + "Nothing in the memory matches this question." + tail
        if p.answer == "yesno":
            return "Yes. " + hits[0].text + tail
        lines = [h.text for h in hits[:10]]
        more = f"\n... and {len(hits) - 10} more" if len(hits) > 10 else ""
        return "\n".join(lines) + more + tail
