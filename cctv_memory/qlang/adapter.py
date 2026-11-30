"""Rule parser output (ParsedQuery) -> query program.

Everything the rule parser understands fits in a program, so the rules serve as (a) the fallback when a language
model's output is invalid, (b) the baseline in the query evaluation, (c) a teacher for simple training examples.
"""
import re
from typing import List, Optional

from ..query_engine import OBJECT_EVENTS
from ..query_parser import ParsedQuery, TimeExpr, parse, subject_kind
from .schema import EntitySpec, EventSpec, Ordinal, OrderSpec, Program, TimeSpec, normalise

ANSWER = {"when": "when", "who": "who", "count": "count", "where": "where", "what": "list", "yesno": "yesno",
          "show": "show", "search": "show"}


def _hms(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def time_spec(te: Optional[TimeExpr]) -> Optional[TimeSpec]:
    if te is None:
        return None
    if te.kind == "last":
        return TimeSpec(kind="last", seconds=float(te.lo or 0.0))
    if te.kind == "video":
        return TimeSpec(kind="video", start=None if te.lo is None else str(float(te.lo)),
                        end=None if te.hi is None else str(float(te.hi)))
    return TimeSpec(kind="clock", start=None if te.lo is None else _hms(te.lo),
                    end=None if te.hi is None else _hms(min(te.hi, 24 * 3600)), ampm_unknown=bool(te.ampm_free))


class _Builder:
    def __init__(self):
        self.entities: List[EntitySpec] = []
        self.events: List[EventSpec] = []
        self.order: List[OrderSpec] = []
        self._n = 0
        self._e = 0

    def entity(self, **kw) -> str:
        var = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[self._n]
        self._n += 1
        self.entities.append(EntitySpec(var=var, **kw))
        return var

    def event(self, **kw) -> str:
        self._e += 1
        var = f"e{self._e}"
        self.events.append(EventSpec(var=var, **kw))
        return var

    def get(self, var) -> EntitySpec:
        return next(e for e in self.entities if e.var == var)


def _subject_entity(b: _Builder, q: ParsedQuery) -> Optional[str]:
    """The thing the question is about (None when there is no subject)."""
    sk = subject_kind(q.subject)
    if sk is None:
        return None
    if sk == "person":
        return b.entity(kind="person", colors=list(q.colors), appearance=q.attribute, id=q.entity_ref)
    label = None if q.subject in ("object", "vehicle", "animal") else q.subject
    return b.entity(kind=sk, label=label, colors=list(q.subject_colors), id=q.entity_ref)


def _person_entity(b: _Builder, q: ParsedQuery, existing: Optional[str]) -> str:
    if existing is not None and b.get(existing).kind == "person":
        return existing
    return b.entity(kind="person", colors=list(q.colors), appearance=q.attribute)


def _main_events(b: _Builder, q: ParsedQuery, subj: Optional[str]) -> List[str]:
    """Event variables for q.events (with the person involved when the question constrains that person)."""
    out = []
    sk = subject_kind(q.subject)
    person_constrained = bool(q.colors or q.attribute or q.rel)
    person = None
    for t in q.events:
        if t in OBJECT_EVENTS:
            obj = subj if sk == "object" else b.entity(kind="object")
            actor = None
            if person_constrained or (sk == "person" and subj is not None):
                person = person or _person_entity(b, q, subj if sk == "person" else None)
                actor = person
            out.append(b.event(type=t, subject=obj, actor=actor))
        else:
            s = subj if sk in ("person", "vehicle", "animal") else None
            if s is None:
                s = b.entity(kind="person", colors=list(q.colors), appearance=q.attribute)
            out.append(b.event(type=t, subject=s))
    return out


def _clause_events(b: _Builder, sub: ParsedQuery, person: Optional[str] = None, nth_default=None) -> List[str]:
    """Events of an anchor / relative clause ('after the bag was left', 'the person who took the laptop')."""
    sk = subject_kind(sub.subject)
    out = []
    for t in sub.events:
        if t in OBJECT_EVENTS:
            label = None if sub.subject in (None, "object", "person") or sk != "object" else sub.subject
            obj = b.entity(kind="object", label=label, colors=list(sub.subject_colors))
            out.append(b.event(type=t, subject=obj, actor=person, nth=sub.ordinal or nth_default))
        else:
            if person is not None:
                s = person
            elif sk in ("vehicle", "animal"):
                s = b.entity(kind=sk, label=None if sub.subject in ("vehicle", "animal") else sub.subject,
                             colors=list(sub.subject_colors))
            else:
                s = b.entity(kind="person", colors=list(sub.colors), appearance=sub.attribute)
            out.append(b.event(type=t, subject=s, nth=sub.ordinal or nth_default))
    return out


def from_parsed(q: ParsedQuery) -> Program:
    b = _Builder()
    answer = ANSWER.get(q.qtype, "list")
    subj = _subject_entity(b, q)
    sk = subject_kind(q.subject)
    target = None
    ordinal = None

    # relative clause: "the person who took the bag" -> that person, through the clause's events
    if q.rel is not None:
        person = subj if sk == "person" else _person_entity(b, q, None)
        _clause_events(b, q.rel, person=person)
        if sk != "person":
            subj = subj or person
        if q.rel.ordinal is not None and b.events:
            ordinal = Ordinal(of=b.events[-1].var, n=q.rel.ordinal)

    main = _main_events(b, q, subj) if q.events else []
    if main:
        target = main[0]
    elif q.presence or q.last_seen or q.first_seen or q.seen or q.qtype == "where":
        if subj is None:
            subj = b.entity(kind="person", colors=list(q.colors), appearance=q.attribute)
        if q.seen and q.qtype == "when":
            target = b.event(type="SEEN", subject=subj)
        else:
            target = subj
            if answer == "list":
                answer = "show"
    else:
        # no event named: what happened (to the subject)?
        if subj is None and q.qtype in ("what", "show", "when", "yesno", "count"):
            subj = b.entity(kind="any")
        if subj is not None and q.qtype == "show" and sk == "person":
            target = subj
        elif subj is not None:
            target = b.event(type="ANY", subject=subj)

    # temporal anchor: "after the laptop disappeared", "when the bag was picked up"
    if q.anchor is not None and q.anchor.events:
        anchors = _clause_events(b, q.anchor)   # any occurrence, unless the question says first / last
        if anchors:
            if target is None or not any(e.var == target for e in b.events):
                # presence during / around the anchor: the target's time in view
                tv = target or subj or b.entity(kind="person")
                target_ev = b.event(type="SEEN", subject=tv)
                b.order.append(OrderSpec(event=target_ev, when=q.relation or "during", anchor=anchors[0]))
                target = tv
            else:
                b.order.append(OrderSpec(event=target, when=q.relation or "during", anchor=anchors[0]))

    if q.ordinal is not None and ordinal is None and not (q.last_seen or q.first_seen):
        of = target if target is not None else (subj or b.entities[0].var)
        ordinal = Ordinal(of=of, n=q.ordinal)
    if not b.entities:
        b.entity(kind="any")
    p = Program(answer=answer, target=target, entities=b.entities, events=b.events, order=b.order,
                time=time_spec(q.time), camera=q.video, ordinal=ordinal)
    return normalise(p)


MAX_AT_ONCE = re.compile(r"\b(at (the )?most|at (the )?same time|at once|at one time|at a time|simultaneous(ly)?|"
                         r"at (its|the) (busiest|peak)|max(imum)? (number|count)|most crowded|peak (count|number))\b",
                         re.I)


def rules_translate(question: str) -> Program:
    p = from_parsed(parse(question))
    if MAX_AT_ONCE.search(question) and (p.answer == "count" or re.match(r"\s*how many\b", question, re.I)):
        p.answer, p.count_mode = "count", "max_at_once"
    return p
