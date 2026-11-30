"""Answer natural-language questions from the visual memory.

parse(question) -> ParsedQuery -> resolve time window (clock / video-relative / anchored on another
event) -> select events or entities -> rank by appearance (CLIP + colour) -> order / ordinal ->
answer sentence + evidence (snapshots, thumbnails, clip intervals)."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import class_group, kind_of_label
from .memory_store import MemoryStore, VideoInfo
from .query_parser import ParsedQuery, parse, subject_kind

EVENT_VERB = {"ENTER": "entered", "EXIT": "left", "APPEAR": "was placed", "DISAPPEAR": "disappeared",
              "MOVE": "was moved", "ABANDON": "was left unattended", "LOITER": "loitered"}
OBJECT_EVENTS = ("APPEAR", "DISAPPEAR", "MOVE", "ABANDON")
PLURAL = {"person": "people", "bus": "buses", "sheep": "sheep", "box": "boxes", "glass": "glasses"}
DAY = 86400.0


def _plural(noun: str, n: int = 2) -> str:
    if n == 1:
        return noun
    return PLURAL.get(noun, noun if noun.endswith("s") else noun + "s")


@dataclass
class Hit:
    video_id: int
    t: float                      # seconds from the video start
    t_lo: float
    t_hi: float
    text: str
    entity_id: Optional[int] = None
    event_id: Optional[int] = None
    actor_id: Optional[int] = None
    image: Optional[str] = None   # snapshot / thumbnail path (relative to store root)
    score: float = 1.0
    extra: dict = field(default_factory=dict)


@dataclass
class Answer:
    question: str
    parsed: ParsedQuery
    text: str
    hits: List[Hit]
    count: Optional[int] = None
    yes: Optional[bool] = None


def _fmt_dur(s: float) -> str:
    s = max(0.0, s)
    return f"{int(s // 60):02d}:{s % 60:04.1f}"


class QueryEngine:
    def __init__(self, store: MemoryStore, clip=None, attr_margin: float = 0.03, include_unexplained: bool = False):
        self.store = store
        self.clip = clip
        self.attr_margin = attr_margin
        self.include_unexplained = include_unexplained   # object events nobody could have caused (see memory)
        self.reload()

    def reload(self):
        self.videos: Dict[int, VideoInfo] = {v.id: v for v in self.store.videos()}
        self.events = [e for e in self.store.events()
                       if self.include_unexplained or not ((e.get("meta") or {}).get("unexplained") or
                                                           (e.get("meta") or {}).get("rejected"))]
        self.entities = {(e["video_id"], e["id"]): e for e in self.store.entities()}

    # ---------------------------------------------------------------------------------
    def _clock(self, v: VideoInfo, t: float) -> str:
        return v.wall(t).strftime("%H:%M:%S")

    def _window(self, q: ParsedQuery, v: VideoInfo) -> Tuple[float, float]:
        dur = v.n_frames / v.fps
        lo, hi = 0.0, dur
        te = q.time
        if te is not None:
            if te.kind == "video":
                lo = te.lo if te.lo is not None else lo
                hi = te.hi if te.hi is not None else hi
            elif te.kind == "last":
                lo = max(0.0, dur - te.lo)
            elif te.kind == "clock":
                midnight = datetime.combine(v.start_time.date(), datetime.min.time())
                base = (v.start_time - midnight).total_seconds()
                shifts = [0.0, 12 * 3600.0] if te.ampm_free else [0.0]

                def rel(x, shift):
                    r = x + shift - base
                    if r < 0 and base + dur > DAY:   # the video crosses midnight: the time is on the next day
                        r += DAY
                    return r

                best = None
                for sh in shifts:   # "at 5 o'clock": take the reading (05:00 or 17:00) that falls in the video
                    a = rel(te.lo, sh) if te.lo is not None else 0.0
                    b = rel(te.hi, sh) if te.hi is not None else dur
                    overlap = min(b, dur) - max(a, 0.0)
                    if best is None or overlap > best[0]:
                        best = (overlap, a, b)
                _, a, b = best
                if te.lo is not None:
                    lo = a
                if te.hi is not None:
                    hi = b
        return lo, hi

    def _label_match(self, label: str, subject: Optional[str]) -> bool:
        if subject in ("vehicle", "animal"):
            return kind_of_label(label) == subject
        if subject in (None, "object") or label in ("object", "unknown"):
            return True  # unnamed objects (too small to recognise) can answer any object question
        return class_group(label) == class_group(subject) or label == subject

    def _entity_matches(self, e: dict, subject: Optional[str]) -> bool:
        """Does a stored entity answer a question about `subject` (person / object label / vehicle / animal)?"""
        sk = subject_kind(subject)
        kind = e["kind"]
        if sk in (None,):
            return True
        if sk == "person":
            return kind == "person"
        if sk == "object":
            return kind == "object" and self._label_match(e["label"], subject)
        return kind == sk and self._label_match(e["label"], subject)

    def _events(self, vid, types, subject, lo, hi, entity_ref=None) -> List[dict]:
        out = []
        sk = subject_kind(subject)
        for e in self.events:
            if e["video_id"] != vid or (types and e["type"] not in types):
                continue
            if e["type"] in OBJECT_EVENTS:
                if sk in ("vehicle", "animal") or not self._label_match(e["label"], subject if sk == "object" else None):
                    continue
            elif sk is not None and sk != "object":   # ENTER / EXIT / LOITER of the right kind of thing
                if not self._label_match(e["label"], subject) if sk != "person" else e["label"] != "person":
                    continue
            elif sk == "object" and not types:
                continue
            if entity_ref is not None and entity_ref not in (e["entity_id"], e["actor_id"]):
                continue
            # an event matches a window if its uncertainty interval intersects it
            if e["t_hi"] < lo - 1e-6 or e["t_lo"] > hi + 1e-6:
                continue
            out.append(e)
        return sorted(out, key=lambda e: e["t"])

    @staticmethod
    def _color_hits(colors: List[str], ent_colors: List[str]) -> int:
        n = 0
        for c in colors:
            if c in ent_colors or (c == "dark" and any(k in ent_colors for k in ("black", "gray", "brown", "blue"))) \
                    or (c == "light" and any(k in ent_colors for k in ("white", "gray", "yellow"))):
                n += 1
        return n

    def _attr_scores(self, attribute: Optional[str], colors: List[str], ents: List[dict], noun: str = "person"):
        """-> (score used for ranking, bool mask of entities that match at all).

        Colours are an absolute test (at least one requested colour among the entity's colour names). A free-
        text attribute is checked with CLIP: the entity must be closer to "a photo of a person <attribute>" than
        to "a photo of a person"; without CLIP it cannot be checked and does not filter."""
        s = np.zeros(len(ents))
        ok = np.ones(len(ents), bool)
        if colors:
            hits = np.array([self._color_hits(colors, e.get("colors") or []) for e in ents])
            s += 0.05 * hits
            ok &= hits > 0
        if self.clip is not None and attribute:
            txt, base = self.clip.texts([f"a photo of a {noun} {attribute}", f"a photo of a {noun}"])
            for i, e in enumerate(ents):
                if e.get("emb") is None:
                    continue
                sim, sim0 = float(e["emb"] @ txt), float(e["emb"] @ base)
                s[i] += sim
                if not colors:   # colour questions are already decided by the colour test
                    ok[i] &= sim > sim0
        return s, ok

    def _apply_attr(self, q, items, key_entity, attribute=None, colors=None, noun="person"):
        """Keep the items whose entity matches the requested appearance, best match first. Returns [] when
        nobody matches (the old version kept everyone when no colour matched)."""
        attribute = q.attribute if attribute is None else attribute
        colors = q.colors if colors is None else colors
        if not (attribute or colors) or not items:
            return items
        ents = [self.entities.get(key_entity(it)) or {} for it in items]
        s, ok = self._attr_scores(attribute, colors, ents, noun)
        if not ok.any():
            return []
        best = s[ok].max()
        keep = [(it, sc) for it, sc, k in zip(items, s, ok) if k and sc >= best - self.attr_margin]
        return [it for it, _ in sorted(keep, key=lambda p: -p[1])]

    def _apply_subject_colors(self, q, items, key_entity):
        """'the red backpack', 'the white truck': colours of the thing asked about, not of a person."""
        if not q.subject_colors or not items:
            return items
        noun = q.subject or "object"
        return self._apply_attr(q, items, key_entity, attribute="", colors=q.subject_colors, noun=noun)

    def _rel_ids(self, q: ParsedQuery, v: VideoInfo) -> Optional[set]:
        """Persons involved in the relative clause ("the person who took the bag"): actors of object events,
        the entity itself for ENTER / EXIT / LOITER. None when the question has no clause."""
        if q.rel is None:
            return None
        sub = q.rel
        lo, hi = self._window(sub, v)
        evs = self._events(v.id, sub.events, sub.subject, lo, hi, sub.entity_ref)
        evs = self._apply_subject_colors(sub, evs, lambda e: (v.id, e["entity_id"]))
        evs = self._ordinal(sub, evs) if sub.ordinal is not None else evs
        return {e["actor_id"] if e["type"] in OBJECT_EVENTS else e["entity_id"] for e in evs} - {None}

    def _ordinal(self, q, items):
        if q.ordinal is None or not items:
            return items
        k = q.ordinal
        if k == -1:
            return [items[-1]]
        return [items[k - 1]] if len(items) >= k else []

    def _resolve_anchor(self, q: ParsedQuery, v: VideoInfo) -> Optional[Tuple[float, float, dict]]:
        sub = q.anchor
        lo, hi = self._window(sub, v)
        evs = self._events(v.id, sub.events, sub.subject, lo, hi, sub.entity_ref)
        evs = self._apply_subject_colors(sub, evs, lambda e: (v.id, e["entity_id"]))
        evs = self._apply_attr(sub, evs, lambda e: (v.id, e["actor_id"] if e["type"] in OBJECT_EVENTS and
                                                    e["actor_id"] is not None else e["entity_id"]))
        evs = self._ordinal(sub, evs) if sub.ordinal is not None else evs
        if not evs:
            return None
        e = evs[0]
        return e["t_lo"], e["t_hi"], e

    def _person_hit(self, v, ent, t=None, text=None) -> Hit:
        t = ent["t_first"] if t is None else t
        return Hit(v.id, t, ent["t_first"], ent["t_last"], text or self._describe_person(v, ent), entity_id=ent["id"],
                   image=ent["thumb"])

    def _describe_person(self, v, ent) -> str:
        cols = ", ".join(ent.get("colors") or [])
        name = "person" if ent["kind"] == "person" else ent["attrs"].get("name") or ent["label"]
        start = "present from the start" if ent["present_at_start"] else f"entered {self._clock(v, ent['t_first'])}"
        end = "still present at the end" if ent["present_at_end"] else f"last seen {self._clock(v, ent['t_last'])}"
        same = f"; looks like person #{ent['attrs']['same_as']} seen earlier" if ent["attrs"].get("same_as") else ""
        return f"{name} #{ent['id']} ({cols}) - {start}, {end}{same}"

    def _event_text(self, v, e) -> str:
        ent = self.entities.get((v.id, e["entity_id"])) or {}
        name = (ent.get("attrs") or {}).get("name") or e["label"]   # verified name (fox) over the COCO family (dog)
        who = f"{name} #{e['entity_id']}" if e["type"] in ("ENTER", "EXIT", "LOITER") else f"the {name}"
        verb = EVENT_VERB.get(e["type"], e["type"].lower())
        when = self._clock(v, e["t"])
        span = ""
        if e["t_hi"] - e["t_lo"] > 1.0 and e["type"] in ("DISAPPEAR", "MOVE"):
            span = f" (last seen {self._clock(v, e['t_lo'])}, confirmed gone {self._clock(v, e['t_hi'])})"
        actor = ""
        if e.get("actor_id") is not None and e["type"] in OBJECT_EVENTS:
            role = {"APPEAR": "placed by", "DISAPPEAR": "taken by / near", "MOVE": "moved by / near",
                    "ABANDON": "owner"}[e["type"]]
            actor = f"; {role} person #{e['actor_id']}"
        return f"{who} {verb} at {when} [{v.name} t={_fmt_dur(e['t'])}]{span}{actor}"

    # ---------------------------------------------------------------------------------
    def _entity_hit(self, v, ent, t=None) -> Hit:
        if ent["kind"] != "object":
            return self._person_hit(v, ent, t=t)
        cols = ", ".join(ent.get("colors") or [])
        start = "present from the start" if ent["present_at_start"] else f"placed {self._clock(v, ent['t_first'])}"
        end = "still there at the end" if ent["present_at_end"] else f"gone after {self._clock(v, ent['t_last'])}"
        t = ent["t_first"] if t is None else t
        return Hit(v.id, t, ent["t_first"], ent["t_last"], f"{ent['label']} #{ent['id']} ({cols}) - {start}, {end}",
                   entity_id=ent["id"], image=ent["thumb"])

    def _where_hit(self, v, q, e) -> Hit:
        gone = [ev for ev in self.events if ev["video_id"] == v.id and ev["entity_id"] == e["id"]
                and ev["type"] in ("DISAPPEAR", "EXIT")]
        moved = [ev for ev in self.events if ev["video_id"] == v.id and ev["entity_id"] == e["id"]
                 and ev["type"] == "MOVE"]
        box = moved[-1]["meta"].get("to_box", e["last_box"]) if moved else e["last_box"]
        cx, cy = (box[0] + box[2]) / 2 / v.width, (box[1] + box[3]) / 2 / v.height
        where = ("top" if cy < 0.33 else "bottom" if cy > 0.66 else "middle") + "-" + \
                ("left" if cx < 0.33 else "right" if cx > 0.66 else "centre")
        if gone and gone[-1]["type"] == "EXIT":
            status = f"left at {self._clock(v, gone[-1]['t'])}"
        elif gone:
            status = f"it is no longer there (gone since {self._clock(v, gone[-1]['t'])})"
        elif e["present_at_end"]:
            status = "still there at the end of the recording"
        else:
            status = f"last seen {self._clock(v, e['t_last'])}"
        seen = f"seen {self._clock(v, e['t_first'])}-{self._clock(v, e['t_last'])}, "
        t_ans = e["t_first"] if (q.first_seen or (q.seen and q.qtype == "when")) else e["t_last"]
        return Hit(v.id, t_ans, e["t_first"], e["t_last"],
                   f"{e['label']} #{e['id']}: {seen}{where} of the view, {status} [{v.name}]",
                   entity_id=e["id"], image=(gone[-1]["snapshot"] if gone else e["thumb"]), extra={"box": box})

    def _filter_entities(self, q, v, ents, rel_ids):
        """Appearance + relative-clause filters on entity candidates."""
        key = lambda e: (v.id, e["id"])  # noqa: E731
        if q.entity_ref is not None:
            ents = [e for e in ents if e["id"] == q.entity_ref]
        if rel_ids is not None:
            ents = [e for e in ents if e["id"] in rel_ids]
        if subject_kind(q.subject) in (None, "person"):
            ents = self._apply_attr(q, ents, key)
        return self._apply_subject_colors(q, ents, key)

    def ask(self, question: str, video: Optional[str] = None) -> Answer:
        q = parse(question)
        vids = [v for v in self.videos.values() if video is None or v.name == video]
        hits: List[Hit] = []
        count = 0
        anchor_note = ""
        selected: List[Tuple[VideoInfo, dict]] = []   # events of all videos; the ordinal is applied once, globally
        event_question = False
        for v in vids:
            lo, hi = self._window(q, v)
            if q.anchor is not None:
                a = self._resolve_anchor(q, v)
                if a is None:
                    continue
                a_lo, a_hi, a_ev = a
                anchor_note = f" (anchor: {self._event_text(v, a_ev)})"
                if q.relation == "after":
                    lo = max(lo, a_lo)
                elif q.relation == "before":
                    hi = min(hi, a_hi)
                else:
                    lo, hi = max(lo, a_lo - 2.0), min(hi, a_hi + 2.0)
            if lo > hi:
                continue
            rel_ids = self._rel_ids(q, v)
            if rel_ids is not None and not rel_ids:
                continue  # nobody did what the relative clause says
            ents_v = [e for (vv, _), e in self.entities.items() if vv == v.id]
            subj = q.subject or "person"

            # ---- presence: who / how many / which things were there --------------------
            if q.presence and not q.events:
                ps = [e for e in ents_v if self._entity_matches(e, subj) and e["t_first"] <= hi and e["t_last"] >= lo]
                ps = self._filter_entities(q, v, ps, rel_ids)
                count += len(ps)
                hits += [self._entity_hit(v, e, t=max(lo, e["t_first"])) for e in ps]
                continue

            # ---- where / when seen / last seen / first seen of an entity -------------------
            if q.qtype == "where" or q.last_seen or q.seen or (q.first_seen and not q.events):
                cand = [e for e in ents_v if self._entity_matches(e, subj)]
                if q.events:   # "where did the man leave": only entities that did it, in the window
                    evs = self._events(v.id, q.events, q.subject, lo, hi)
                    ids = {e["entity_id"] for e in evs} | \
                          {e["actor_id"] for e in evs if e["type"] in OBJECT_EVENTS and subj == "person"}
                    cand = [e for e in cand if e["id"] in ids]
                cand = [e for e in cand if e["t_first"] <= hi and e["t_last"] >= lo]
                cand = self._filter_entities(q, v, cand, rel_ids)
                hits += [self._where_hit(v, q, e) for e in sorted(cand, key=lambda e: e["t_last"])]
                count += len(cand)
                continue

            # ---- event questions -----------------------------------------------------
            types = list(q.events)
            sk = subject_kind(q.subject)
            if not types:
                if q.qtype == "what" or q.qtype == "show" and q.subject is None:
                    types = []  # everything
                elif sk == "object":
                    types = list(OBJECT_EVENTS)
                elif sk in ("vehicle", "animal"):
                    types = ["ENTER", "EXIT"]
                elif q.subject == "person" and q.qtype in ("show",):
                    ps = [e for e in ents_v if e["kind"] == "person" and e["t_first"] <= hi and e["t_last"] >= lo]
                    ps = self._filter_entities(q, v, ps, rel_ids)
                    hits += [self._person_hit(v, e) for e in ps]
                    count += len(ps)
                    continue
            event_question = True
            evs = self._events(v.id, types, q.subject, lo, hi, q.entity_ref)
            if q.relation == "after" and q.anchor is not None:
                evs = [e for e in evs if e["t"] >= lo]  # strictly after the anchor
            if q.relation == "before" and q.anchor is not None:
                evs = [e for e in evs if e["t"] <= hi]
            person_of = lambda e: e["actor_id"] if e["type"] in OBJECT_EVENTS else e["entity_id"]  # noqa: E731
            if rel_ids is not None:
                evs = [e for e in evs if person_of(e) in rel_ids]
            # colour of the thing asked about ("the red backpack", "the white truck")
            evs = self._apply_subject_colors(q, evs, lambda e: (v.id, e["entity_id"]))
            # appearance of the person involved
            if q.attribute or q.colors:
                evs = self._apply_attr(q, evs, lambda e: (v.id, e["actor_id"] if e["type"] in OBJECT_EVENTS and
                                                          e["actor_id"] is not None else e["entity_id"]))
            selected += [(v, e) for e in sorted(evs, key=lambda e: e["t"])]

        if event_question:
            # one chronological list over all videos, then the ordinal ("the last person who left")
            selected.sort(key=lambda ve: ve[0].wall(ve[1]["t"]))
            selected = self._ordinal(q, selected)
            for v, e in selected:
                if q.qtype == "who":
                    pid = e["actor_id"] if e["type"] in OBJECT_EVENTS else e["entity_id"]
                    if pid is None:
                        hits.append(Hit(v.id, e["t"], e["t_lo"], e["t_hi"],
                                        self._event_text(v, e) + " - no person could be associated", event_id=e["id"],
                                        image=e["snapshot"]))
                        continue
                    ent = self.entities.get((v.id, pid))
                    txt = self._event_text(v, e)
                    if ent:
                        txt += f" -> {self._describe_person(v, ent)}"
                    hits.append(Hit(v.id, e["t"], e["t_lo"], e["t_hi"], txt, entity_id=pid, event_id=e["id"],
                                    actor_id=pid, image=e["snapshot"] or (ent or {}).get("thumb")))
                else:
                    hits.append(Hit(v.id, e["t"], e["t_lo"], e["t_hi"], self._event_text(v, e),
                                    entity_id=e["entity_id"], event_id=e["id"], actor_id=e.get("actor_id"),
                                    image=e["snapshot"], extra={"type": e["type"]}))
            if q.qtype == "who":
                count += len({(h.video_id, h.entity_id) for h in hits if h.event_id is not None})
            elif q.events and set(q.events) <= {"ENTER", "EXIT"} or \
                    not q.events and subject_kind(q.subject) in ("vehicle", "animal"):
                count += len({(v.id, e["entity_id"]) for v, e in selected})
            else:
                count += len(selected)

        # fall back to open-vocabulary search when nothing structured matched --------
        if not hits and self.clip is not None and not q.events and q.subject in (None, "object") \
                and q.qtype in ("show", "when", "what") and not q.presence:
            return self.search(question)

        hits.sort(key=lambda h: (self.videos[h.video_id].wall(h.t)))
        text = self._compose(q, hits, count, anchor_note)
        yes = (len(hits) > 0) if q.qtype == "yesno" else None
        return Answer(question, q, text, hits, count=count, yes=yes)

    def _compose(self, q: ParsedQuery, hits: List[Hit], count: int, anchor_note: str) -> str:
        if q.qtype == "count":
            subj = q.subject or "person"
            noun = _plural("object" if subj == "object" else subj, count)
            if q.subject_colors:
                noun = " ".join(q.subject_colors) + " " + noun
            if q.events:
                what = " or ".join(EVENT_VERB.get(e, e) for e in q.events)
                what = what.replace("was ", "were ") if count != 1 else what
            else:
                what = "present" if q.presence else ""
            return f"{count} {noun} {what}{anchor_note}.".replace("  ", " ").replace(" .", ".")
        if not hits:
            prefix = "No. " if q.qtype == "yesno" else ""
            return prefix + "Nothing in the memory matches this question" + anchor_note + "."
        if q.qtype == "yesno":
            return "Yes. " + hits[0].text + anchor_note
        lines = [h.text for h in hits[:10]]
        more = f"\n... and {len(hits) - 10} more" if len(hits) > 10 else ""
        return "\n".join(lines) + more + (f"\n{anchor_note.strip()}" if anchor_note else "")

    # ---------------------------------------------------------------------------------
    def search(self, text: str, k: int = 8) -> Answer:
        """Open-vocabulary search over entity crops and keyframes with CLIP."""
        q = parse(text)
        q.qtype = "search"
        hits: List[Hit] = []
        if self.clip is None:
            return Answer(text, q, "CLIP is not available for free-text search.", [])
        tv = self.clip.texts([f"a photo of {text}"])[0]
        ents = [e for e in self.entities.values() if e.get("emb") is not None]
        for e in ents:
            s = float(e["emb"] @ tv)
            v = self.videos[e["video_id"]]
            hits.append(Hit(v.id, e["t_first"], e["t_first"], e["t_last"],
                            f"{e['kind']} #{e['id']} ({e['label']}) seen {self._clock(v, e['t_first'])}-"
                            f"{self._clock(v, e['t_last'])} [{v.name}] (sim {s:.2f})",
                            entity_id=e["id"], image=e["thumb"], score=s))
        meta, embs = self.store.keyframes()
        if len(meta):
            sims = embs @ tv
            for i in np.argsort(-sims)[:k]:
                vid, fr, t = meta[i]
                v = self.videos[vid]
                hits.append(Hit(vid, t, max(0, t - 2), t + 2, f"frame at {self._clock(v, t)} [{v.name}] "
                                f"(sim {float(sims[i]):.2f})", score=float(sims[i]), extra={"frame": fr}))
        hits.sort(key=lambda h: -h.score)
        hits = hits[:k]
        return Answer(text, q, "\n".join(h.text for h in hits) or "No match.", hits)
