"""Comparing programs independently of variable names and list order (for evaluation and tests)."""
import json
from typing import Dict, Tuple

from ..config import class_group
from .schema import Program


def _ent_sig(e) -> str:
    d = {"kind": e.kind, "label": class_group(e.label) if e.label else None, "colors": sorted(e.colors),
         "appearance": bool(e.appearance), "id": e.id, "name": e.name, "posture": e.posture, "fell": e.fell,
         "motion": e.motion.model_dump(exclude_none=True) if e.motion else None,
         "presence": e.presence.model_dump(exclude_none=True) if e.presence else None}
    return json.dumps({k: v for k, v in d.items() if v not in (None, [], {}, False)}, sort_keys=True)


def _canonical(p: Program) -> Program:
    """Equivalent spellings -> one form: a lone SEEN event on the answer entity (nothing else refers to it) is the
    same as asking for the entity itself (in view during the window)."""
    tv = p.target_var()
    refs = {o.event for o in p.order} | {o.anchor for o in p.order} | ({p.ordinal.of} if p.ordinal else set())
    lone = [e for e in p.events if e.type == "SEEN" and e.var not in refs and
            (e.var == tv or (p.target is None and e is p.events[0]))]
    if not lone:
        return p
    q = p.model_copy(deep=True)
    e = lone[0]
    q.events = [x for x in q.events if x.var != e.var]
    q.target = e.subject
    return q


def signature(p: Program) -> Dict[str, object]:
    """Canonical, variable-free description of a program, field by field."""
    p = _canonical(p)
    es = {e.var: _ent_sig(e) for e in p.entities}

    def ev_sig(v):
        e = p.event(v)
        return json.dumps({"type": e.type, "subject": es[e.subject], "actor": es.get(e.actor) if e.actor else None,
                           "nth": e.nth}, sort_keys=True)

    tv = p.target_var()
    t = p.time.model_dump(exclude_none=True, exclude_defaults=True) if p.time else None
    return {
        "answer": p.answer + (":max_at_once" if p.count_mode == "max_at_once" else "") + ("" if p.checkable else ":uncheckable"),
        "target": ev_sig(tv) if p.is_event(tv) else es[tv],
        "entities": sorted(es.values()),
        "events": sorted(ev_sig(e.var) for e in p.events),
        "relations": sorted(json.dumps([r.type, sorted([es[r.a], es[r.b]])]) for r in p.relations),
        "order": sorted(json.dumps([ev_sig(o.event), o.when, ev_sig(o.anchor)]) for o in p.order),
        "time": json.dumps(t, sort_keys=True) if t else None,
        "camera": (p.camera or "").lower() or None,
        "ordinal": json.dumps([p.ordinal.n, ev_sig(p.ordinal.of) if p.is_event(p.ordinal.of) else es[p.ordinal.of]])
        if p.ordinal else None,
        "unsupported": bool(p.unsupported),
    }


FIELDS = ("answer", "target", "entities", "events", "relations", "order", "time", "camera", "ordinal", "unsupported")


def compare(pred: Program, gold: Program) -> Tuple[bool, Dict[str, bool]]:
    """-> (exact match, {field: equal})."""
    a, b = signature(pred), signature(gold)
    per = {f: a[f] == b[f] for f in FIELDS}
    return all(per.values()), per
