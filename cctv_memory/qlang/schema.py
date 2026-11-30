"""The query program: what a translator (rules or a small language model) produces from a question, and what
the executor runs against the memory. See QUERY_LAYER_DESIGN.md.

One function call, `search_memory(program)`. Variables name the things involved (entities A, B, ... and events
e1, e2, ...); facts become filters on the memory, appearance text goes to the image-text model, and conditions
the memory cannot check go to `unsupported`.
"""
import json
import re
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..query_parser import COLOR_WORDS, MOVER_SYNONYMS, OBJECT_SYNONYMS, subject_kind

Kind = Literal["person", "vehicle", "animal", "object", "any"]
EventType = Literal["ENTER", "EXIT", "APPEAR", "DISAPPEAR", "MOVE", "ABANDON", "LOITER", "SEEN", "ANY", "FALL",
                    "SIT_DOWN", "STAND_UP", "LIE_DOWN", "STOP", "START", "GET_IN", "GET_OUT", "TURN_LEFT", "TURN_RIGHT",
                    "U_TURN", "REVERSE"]
Via = Literal["door", "edge", "inside"]
Posture = Literal["standing", "sitting", "lying", "bending"]
AnswerType = Literal["when", "who", "count", "where", "yesno", "show", "list"]
Heading = Literal["toward_camera", "away_from_camera", "left", "right", "stayed"]
RelType = Literal["met", "walked_together", "approached", "separated"]

_STRICT = ConfigDict(extra="forbid")


class Motion(BaseModel):
    model_config = _STRICT
    ran: Optional[bool] = Field(None, description="ran (people / animals) or drove fast (vehicles) at some point")
    heading: Optional[Heading] = Field(None, description="overall direction; 'me' / 'the camera' = the camera")
    min_speed_mps: Optional[float] = Field(None, description="at least this fast at some point (m/s)")
    stationary: Optional[bool] = Field(None, description="never moved (parked car, seated person)")


class Presence(BaseModel):
    model_config = _STRICT
    at_start: Optional[bool] = Field(None, description="already there when the recording starts")
    at_end: Optional[bool] = Field(None, description="still there when the recording ends")
    min_duration_s: Optional[float] = Field(None, description="in view for at least this long")


class EntitySpec(BaseModel):
    model_config = _STRICT
    var: str = Field(description="variable name: A, B, C, ...")
    kind: Kind = "any"
    label: Optional[str] = Field(None, description="noun: bag, car, dog, laptop, ... (synonyms are normalised)")
    name: Optional[str] = Field(None, description="fine-grained name when the question uses one: fox, lynx, van, "
                                                  "cardboard box (label keeps the broad class)")
    posture: Optional[Posture] = Field(None, description="people: was in this posture at some point")
    fell: Optional[bool] = Field(None, description="people: fell over")
    appearance: Optional[str] = Field(None, description="visual description for the image model, e.g. 'yellow jacket'")
    colors: List[str] = Field(default_factory=list, description="colour words that describe this thing")
    motion: Optional[Motion] = None
    presence: Optional[Presence] = None
    id: Optional[int] = Field(None, description="entity number if the question names one ('person #7')")


class EventSpec(BaseModel):
    model_config = _STRICT
    var: str = Field(description="variable name: e1, e2, ...")
    type: EventType = Field(description="SEEN = the entity's time in view; ANY = any event of the subject; "
                                        "FALL = a person fell; SIT_DOWN / STAND_UP / LIE_DOWN = a posture CHANGE "
                                        "('sat down', 'stood up'); STOP / START = a vehicle (or a person: a pause) "
                                        "stopped / started moving; GET_IN / GET_OUT = a person got into / out of a "
                                        "vehicle; TURN_LEFT / TURN_RIGHT / U_TURN = a vehicle turned; REVERSE = a "
                                        "vehicle backed up")
    via: Optional[Via] = Field(None, description="ENTER / EXIT / ANY: where the crossing happened; 'door' = through "
                                                 "a door, gate, doorway, entrance or shop door")
    subject: str = Field(description="entity variable the event is about (the object for object events)")
    actor: Optional[str] = Field(None, description="entity variable of the person who placed / took / moved it")
    nth: Optional[int] = Field(None, description="only the n-th such event in each video (1 = first, -1 = last)")


class RelationSpec(BaseModel):
    model_config = _STRICT
    type: RelType
    a: str
    b: str


class OrderSpec(BaseModel):
    model_config = _STRICT
    event: str = Field(description="event variable that is constrained")
    when: Literal["after", "before", "during"]
    anchor: str = Field(description="event variable it is compared with")


class TimeSpec(BaseModel):
    model_config = _STRICT
    kind: Literal["last", "clock", "video", "day_part"]
    seconds: Optional[float] = Field(None, description="kind=last: the last N seconds")
    start: Optional[str] = Field(None, description="kind=clock: 'HH:MM[:SS]' 24 h; kind=video: seconds from start")
    end: Optional[str] = Field(None, description="kind=clock: 'HH:MM[:SS]' 24 h; kind=video: seconds from start")
    ampm_unknown: bool = Field(False, description="hours were said without am / pm ('at 5')")
    part: Optional[Literal["morning", "afternoon", "evening", "night", "noon"]] = None


class Ordinal(BaseModel):
    model_config = _STRICT
    of: str = Field(description="variable whose time order counts (usually an event)")
    n: int = Field(description="1 = first, 2 = second, ..., -1 = last")


class Program(BaseModel):
    """search_memory: what to look for in the video memory."""
    model_config = _STRICT
    answer: AnswerType
    target: Optional[str] = Field(None, description="variable the answer is about (default: first event, else first entity)")
    entities: List[EntitySpec] = Field(default_factory=list)
    events: List[EventSpec] = Field(default_factory=list)
    relations: List[RelationSpec] = Field(default_factory=list)
    order: List[OrderSpec] = Field(default_factory=list)
    time: Optional[TimeSpec] = None
    camera: Optional[str] = Field(None, description="camera / video name if the question names one")
    ordinal: Optional[Ordinal] = None
    count_mode: Literal["total", "max_at_once"] = Field(
        "total", description="answer=count: 'total' = how many different ones; 'max_at_once' = the most in view at the "
                             "same moment ('at most', 'at the same time', 'at once', 'at its busiest')")
    unsupported: List[str] = Field(default_factory=list, description="conditions the memory cannot check")
    checkable: bool = Field(True, description="false when the memory records nothing for the question's MAIN action "
                                              "(vehicle doors, car trunks, loading / unloading, handing an "
                                              "object to someone): the answer is 'cannot tell', never a stand-in event")

    @field_validator("entities")
    @classmethod
    def _unique_entity_vars(cls, v):
        names = [e.var for e in v]
        if len(names) != len(set(names)):
            raise ValueError("entity variables must be unique")
        return v

    @model_validator(mode="after")
    def _references(self):
        ents = {e.var for e in self.entities}
        evs = {e.var for e in self.events}
        if ents & evs:
            raise ValueError(f"names used for both an entity and an event: {sorted(ents & evs)}")
        for e in self.events:
            if e.subject not in ents:
                raise ValueError(f"event {e.var}: unknown subject {e.subject}")
            if e.actor is not None and e.actor not in ents:
                raise ValueError(f"event {e.var}: unknown actor {e.actor}")
        for r in self.relations:
            if r.a not in ents or r.b not in ents:
                raise ValueError(f"relation {r.type}: unknown entity {r.a} / {r.b}")
        for o in self.order:
            if o.event not in evs or o.anchor not in evs:
                raise ValueError(f"order: unknown event {o.event} / {o.anchor}")
        if self.target is not None and self.target not in ents | evs:
            raise ValueError(f"unknown target {self.target}")
        if self.ordinal is not None and self.ordinal.of not in ents | evs:
            raise ValueError(f"unknown ordinal variable {self.ordinal.of}")
        if not self.entities:
            raise ValueError("at least one entity is needed")
        return self

    # ------------------------------------------------------------------ helpers
    def target_var(self) -> str:
        if self.target:
            return self.target
        return self.events[0].var if self.events else self.entities[0].var

    def entity(self, var: str) -> EntitySpec:
        return next(e for e in self.entities if e.var == var)

    def event(self, var: str) -> EventSpec:
        return next(e for e in self.events if e.var == var)

    def is_event(self, var: str) -> bool:
        return any(e.var == var for e in self.events)


# ---------------------------------------------------------------------------------------------- normalising
_SYN = {}
for _table in (OBJECT_SYNONYMS, MOVER_SYNONYMS):
    for _canon, _words in _table.items():
        for _w in _words:
            _SYN.setdefault(_w, _canon)
_PERSON = {"person", "people", "man", "men", "woman", "women", "guy", "guys", "lady", "boy", "girl", "child", "kid",
           "someone", "somebody", "anyone", "anybody", "visitor", "intruder", "thief", "individual", "staff"}
_HEADING = {"away": "away_from_camera", "away from camera": "away_from_camera", "away from me": "away_from_camera",
            "toward": "toward_camera", "towards": "toward_camera", "toward camera": "toward_camera",
            "toward me": "toward_camera", "towards me": "toward_camera"}


# animals the detector has no class for: kind animal, no label, the word as the fine name (the verifier names
# animals within their family, so 'deer' matches an entity whose attrs.name is deer). COCO animals keep a label.
_COCO_ANIMALS = {"elephant", "giraffe", "zebra"}
EXTRA_ANIMALS = {"deer", "moose", "elk", "boar", "pig", "goat", "weasel", "stoat", "raccoon", "squirrel", "rabbit",
                 "hare", "badger", "otter", "skunk", "possum", "opossum", "hedgehog", "mouse", "rat", "monkey",
                 "jaguarundi", "puma", "leopard", "tiger", "lion", "jaguar", "ocelot", "marten", "mink", "beaver",
                 "porcupine", "armadillo", "kangaroo", "camel", "donkey", "mule", "llama", "alpaca"}
# "cat" is the cat family (lynx, jaguarundi, house cat); these words mean the domestic animal only (name = label)
DOMESTIC = {"house cat": "cat", "housecat": "cat", "domestic cat": "cat", "pet cat": "cat", "pet dog": "dog",
            "domestic dog": "dog"}
# places in a scene; never camera names ("come in through the gate" is not "on the gate camera")
SCENE_NOUNS = {"door", "doors", "gate", "gates", "shop", "store", "entrance", "exit", "window", "shop window", "doorway",
               "hallway", "corridor", "room", "inside", "outside", "floor", "bench", "counter", "desk", "stairs",
               "front door", "back door", "the door", "a door or gate", "door or gate"}
# synonyms that mean the broad class itself, not a finer kind of it
NOT_FINE = {"bike", "cyclist", "bicyclist", "rider", "motorbike", "lorry", "cattle", "kitten", "puppy", "automobile",
            "coach", "doggy", "kitty"}
GENERIC_MOVERS = {"animal", "animals", "pet", "pets", "wildlife", "creature", "creatures", "vehicle", "vehicles",
                  "automobile", "automobiles"}


_IRREGULAR = {"geese": "goose", "wolves": "wolf", "mice": "mouse", "calves": "calf", "knives": "knife",
              "children": "child", "oxen": "ox", "deer": "deer", "sheep": "sheep", "moose": "moose"}


def _singular(w: str) -> str:
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "uses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us")) and w not in ("moose",):
        return w[:-1]
    return w


def normalise_label(label: Optional[str]):
    """Free noun -> (kind, canonical label or None). Unknown nouns stay as given (open vocabulary)."""
    if not label:
        return None, None
    w = label.strip().lower()
    w = re.sub(r"^(a|an|the)\s+", "", w)
    if w in _PERSON:
        return "person", None
    if w in _COCO_ANIMALS or _singular(w) in _COCO_ANIMALS:
        return "animal", _singular(w)
    if w in EXTRA_ANIMALS or _singular(w) in EXTRA_ANIMALS:
        return "animal", None
    if _singular(w) in DOMESTIC:
        return "animal", DOMESTIC[_singular(w)]
    if w.endswith("ss") and w[:-1] in _SYN:      # 'buss' (a common typo of buses)
        w = w[:-1]
    for cand in (w, w[:-1] if w.endswith("s") else w, w[:-2] if w.endswith("es") else w):
        if cand in _SYN:
            canon = _SYN[cand]
            k = subject_kind(canon)
            return k, None if canon in ("object", "vehicle", "animal") else canon
    return None, w


def normalise(p: Program) -> Program:
    """Map synonyms onto the memory's vocabulary, fill kinds from labels, clean colours and headings.
    Idempotent; never changes the meaning."""
    for e in p.entities:
        raw = (e.label or "").strip().lower()
        k, lab = normalise_label(e.label)
        if k is not None and e.kind == "any":
            e.kind = k
        raw = re.sub(r"^(a|an|the)\s+", "", raw)
        if _singular(raw) in DOMESTIC and e.name is None:
            e.name = DOMESTIC[_singular(raw)]
        if raw and e.name is None and k in ("animal", "vehicle") and raw not in GENERIC_MOVERS \
                and _singular(raw) != lab and raw != lab and raw[:-1] != lab and _singular(raw) not in NOT_FINE:
            e.name = _singular(raw)       # fox -> label dog, name fox; deer -> no label, name deer
        if k == "person" or (k in ("animal", "vehicle") and lab is None):
            e.label = None                # generic ('animals') or a name the detector has no class for ('deer')
        elif lab is not None:
            e.label = lab
        e.colors = sorted({("gray" if c.lower() == "grey" else c.lower()) for c in e.colors
                           if c.lower() in COLOR_WORDS or c.lower() == "grey"})
        if e.appearance:
            e.appearance = e.appearance.strip() or None
    if p.camera:
        p.camera = p.camera.strip()
        if re.sub(r"^(the|a|an)\s+", "", p.camera.lower()) in SCENE_NOUNS:
            p.camera = None            # 'through the gate' names a place in the scene, not a camera
    if p.time is not None and p.time.kind == "clock":   # canonical HH:MM:SS
        for f in ("start", "end"):
            v = getattr(p.time, f)
            m = re.match(r"^\s*(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*$", v or "")
            if m:
                setattr(p.time, f, f"{int(m.group(1)):02d}:{int(m.group(2) or 0):02d}:{int(m.group(3) or 0):02d}")
    p.unsupported = [u.strip() for u in p.unsupported if u and u.strip()]
    _fix_object_event_roles(p)
    return p


_OBJ_EVENTS = ("APPEAR", "DISAPPEAR", "MOVE", "ABANDON")


def _described(e: "EntitySpec") -> bool:
    return any([e.appearance, e.colors, e.posture, e.fell, e.motion, e.presence, e.id is not None, e.name, e.label])


def _fix_object_event_roles(p: Program):
    """Object events (placed / taken / moved / abandoned) are about the OBJECT; the person who did it is the actor.
    A model sometimes writes 'did anyone pick up an object' as a person-subject DISAPPEAR, which never matches.
    Repair: the subject becomes an object entity; a described person ('the man in red') becomes the actor, a plain
    'anyone' is dropped (an actor the memory did not record would make every event fail to match)."""
    for ev in p.events:
        if ev.type not in _OBJ_EVENTS:
            continue
        subj = next((e for e in p.entities if e.var == ev.subject), None)
        if subj is None or subj.kind != "person":
            continue
        used = {x.subject for x in p.events if x is not ev and x.type in _OBJ_EVENTS}
        obj = next((e for e in p.entities if e.kind == "object" and e.var not in used), None)
        if obj is None:
            names = {e.var for e in p.entities} | {x.var for x in p.events}
            var = next(c for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in names)
            obj = EntitySpec(var=var, kind="object")
            p.entities.append(obj)
        person = subj.var
        ev.subject = obj.var
        if _described(subj):
            ev.actor = ev.actor or person
        elif ev.actor == person:
            ev.actor = None
        refs = {x.subject for x in p.events} | {x.actor for x in p.events if x.actor} | \
               {r.a for r in p.relations} | {r.b for r in p.relations} | ({p.ordinal.of} if p.ordinal else set())
        if person not in refs and not _described(subj):
            p.entities = [e for e in p.entities if e.var != person]     # 'anyone' no longer needed
            if p.target == person:
                p.target = ev.var


# ---------------------------------------------------------------------------------------------- repairing
# Small models sometimes break the format in ways whose intent is obvious: a missing '}' or ',', an enum value
# outside the schema, an event whose subject names an event. repair() fixes those without guessing meaning; what it
# cannot map is dropped and reported in `unsupported`, so the executor never silently checks something else.
_REL_SYN = {"walked_together": ("together", "walk", "accompan", "side_by_side", "came_together", "left_together",
                                "arrived_together", "with"),
            "met": ("meet", "met", "talk", "spoke", "speak", "chat", "greet", "interact", "hug", "shook", "handshake"),
            "approached": ("approach", "went_up", "walked_up", "came_up", "go_up", "toward", "near"),
            "separated": ("separat", "split", "part", "apart", "diverg", "different_direction", "went_separate")}
_EVENT_SYN = {"LEAVE": "EXIT", "LEFT": "EXIT", "EXITED": "EXIT", "GONE": "EXIT", "ARRIVE": "ENTER", "ARRIVED": "ENTER",
              "ENTRY": "ENTER", "ENTERED": "ENTER", "CAME": "ENTER", "FELL": "FALL", "FALLEN": "FALL", "FALLING": "FALL",
              "PLACE": "APPEAR", "PLACED": "APPEAR", "PUT": "APPEAR", "DROP": "APPEAR", "DROPPED": "APPEAR",
              "TAKE": "DISAPPEAR", "TAKEN": "DISAPPEAR", "TOOK": "DISAPPEAR", "PICKUP": "DISAPPEAR",
              "MOVED": "MOVE", "ABANDONED": "ABANDON", "LOITERED": "LOITER", "LOITERING": "LOITER", "PRESENT": "SEEN",
              "SIT": "SIT_DOWN", "SAT": "SIT_DOWN", "SAT_DOWN": "SIT_DOWN", "SITDOWN": "SIT_DOWN",
              "STAND": "STAND_UP", "STOOD_UP": "STAND_UP", "GOT_UP": "STAND_UP", "GET_UP": "STAND_UP", "STANDUP": "STAND_UP",
              "LIE": "LIE_DOWN", "LAY_DOWN": "LIE_DOWN", "LAY": "LIE_DOWN", "LIEDOWN": "LIE_DOWN",
              "STOPPED": "STOP", "PARK": "STOP", "PARKED": "STOP", "HALT": "STOP",
              "STARTED": "START", "START_MOVING": "START", "DROVE_OFF": "START", "MOVE_OFF": "START",
              "GOT_IN": "GET_IN", "GETIN": "GET_IN", "ENTER_VEHICLE": "GET_IN", "BOARD": "GET_IN", "BOARDED": "GET_IN",
              "GOT_OUT": "GET_OUT", "GETOUT": "GET_OUT", "EXIT_VEHICLE": "GET_OUT",
              "LEFT_TURN": "TURN_LEFT", "TURNED_LEFT": "TURN_LEFT", "RIGHT_TURN": "TURN_RIGHT", "TURNED_RIGHT": "TURN_RIGHT",
              "UTURN": "U_TURN", "U-TURN": "U_TURN", "TURN_AROUND": "U_TURN", "PAUSE": "STOP", "PAUSED": "STOP",
              "REVERSED": "REVERSE", "REVERSING": "REVERSE", "BACK_UP": "REVERSE", "BACKED_UP": "REVERSE", "BACK_OUT": "REVERSE"}
_ANSWER_SYN = {"how_many": "count", "number": "count", "what": "list", "which": "list", "when_": "when",
               "time": "when", "whether": "yesno", "yes_no": "yesno", "bool": "yesno", "location": "where"}
_POSTURE_SYN = {"sit": "sitting", "sat": "sitting", "seated": "sitting", "stand": "standing", "stood": "standing",
                "lie": "lying", "lay": "lying", "laying": "lying", "lying_down": "lying", "bend": "bending",
                "bent": "bending", "crouching": "bending", "kneeling": "bending"}
_OBJECT_EVENTS = {"APPEAR", "DISAPPEAR", "MOVE", "ABANDON"}


def repair_json(s: str) -> str:
    """Close what the model forgot to close and add missing commas between values. Strings are left alone."""
    out, stack, i, n = [], [], 0, len(s)
    expect = "value"        # what may come next: value | key | comma (after a value) | colon
    while i < n:
        c = s[i]
        if c == '"':        # copy a whole string
            j = i + 1
            while j < n and s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            tok = s[i:j + 1] if j < n else s[i:] + '"'
            if expect == "comma":             # "a" "b" -> "a", "b"
                out.append(",")
                expect = "key" if stack and stack[-1] == "{" else "value"
            out.append(tok)
            expect = "colon" if expect == "key" else "comma"
            i = j + 1
            continue
        if c in "{[":
            if expect == "comma":             # }{ -> },{
                out.append(",")
            elif expect == "key":             # {"a":{...},{  -> the object before the comma was not closed
                while out and out[-1].isspace():
                    out.pop()
                if out and out[-1] == ",":
                    out.pop()
                    out.append("},")
                    stack.pop()
            stack.append(c)
            out.append(c)
            expect = "key" if c == "{" else "value"
        elif c in "}]":
            if stack:
                top = stack[-1]
                if (top == "{" and c == "]") or (top == "[" and c == "}"):
                    out.append("}" if top == "{" else "]")   # close the inner one first
                    stack.pop()
                    if stack:
                        stack.pop()
                    out.append(c)
                else:
                    stack.pop()
                    out.append(c)
            expect = "comma"
        elif c == ",":
            if out and out[-1] == ",":
                pass                           # ,, -> ,
            else:
                out.append(c)
            expect = "key" if stack and stack[-1] == "{" else "value"
        elif c == ":":
            out.append(c)
            expect = "value"
        elif c.isspace():
            out.append(c)
        else:                                  # true / false / null / numbers
            j = i
            while j < n and s[j] not in ',:{}[]" \n\t':
                j += 1
            if expect == "comma":
                out.append(",")
            out.append(s[i:j])
            expect = "comma"
            i = j
            continue
        i += 1
    text = "".join(out)
    text = re.sub(r",\s*([}\]])", r"\1", text)   # trailing commas
    return text + "".join("}" if c == "{" else "]" for c in reversed(stack))


def _key(v) -> str:
    return re.sub(r"[^a-z]+", "_", str(v).lower()).strip("_")


def repair(d: dict, notes: Optional[list] = None) -> dict:
    """Map out-of-schema values onto the schema where the intent is unambiguous; drop the rest (into
    `unsupported`). `notes` collects what was changed."""
    notes = notes if notes is not None else []
    if not isinstance(d, dict):
        return d
    unsup = d.setdefault("unsupported", []) if isinstance(d.get("unsupported", []), list) else []
    allowed_top = set(Program.model_fields)
    for k in [k for k in d if k not in allowed_top]:
        notes.append(f"dropped field {k}")
        d.pop(k)
    if isinstance(d.get("answer"), str) and d["answer"] not in AnswerType.__args__:
        a = _ANSWER_SYN.get(_key(d["answer"]))
        notes.append(f"answer {d['answer']} -> {a or 'list'}")
        d["answer"] = a or "list"
    ents = [e for e in d.get("entities", []) or [] if isinstance(e, dict)]
    d["entities"] = ents
    for e in ents:
        for k in [k for k in e if k not in EntitySpec.model_fields]:
            v = e.pop(k)
            if k in ("color", "colour", "colours") and v:
                e["colors"] = list(e.get("colors") or []) + (v if isinstance(v, list) else [v])
                notes.append(f"{k} -> colors")
            else:
                notes.append(f"dropped entity field {k}")
        if e.get("kind") is not None and e["kind"] not in Kind.__args__:
            k, lab = normalise_label(str(e["kind"]))
            notes.append(f"kind {e['kind']} -> {k or 'any'}")
            if not e.get("label") and lab:
                e["label"] = lab
            e["kind"] = k or "any"
        if e.get("posture") is not None and e["posture"] not in Posture.__args__:
            p = _POSTURE_SYN.get(_key(e["posture"]))
            notes.append(f"posture {e['posture']} -> {p}")
            e["posture"] = p
            if p is None:
                e.pop("posture")
        mo = e.get("motion")
        if isinstance(mo, dict):
            for k in [k for k in mo if k not in Motion.model_fields]:
                mo.pop(k)
            h = mo.get("heading")
            if isinstance(h, str):
                h2 = _HEADING.get(h.lower().replace("_", " "), h)
                if h2 not in Heading.__args__:
                    notes.append(f"dropped heading {h}")
                    mo.pop("heading")
                else:
                    mo["heading"] = h2
        pr = e.get("presence")
        if isinstance(pr, dict):
            for k in [k for k in pr if k not in Presence.model_fields]:
                pr.pop(k)
    ent_vars = [e.get("var") for e in ents]
    evs = [ev for ev in d.get("events", []) or [] if isinstance(ev, dict)]
    d["events"] = evs
    for ev in evs:
        for k in [k for k in ev if k not in EventSpec.model_fields]:
            ev.pop(k)
        if ev.get("via") is not None and ev["via"] not in Via.__args__:
            notes.append(f"dropped via {ev['via']}")
            ev["via"] = "door" if str(ev["via"]).lower() in ("gate", "doorway", "entrance", "shop") else None
        t = ev.get("type")
        if isinstance(t, str) and t not in EventType.__args__:
            t2 = _EVENT_SYN.get(t.upper().replace(" ", "_"))
            notes.append(f"event type {t} -> {t2 or 'ANY'}")
            ev["type"] = t2 or "ANY"
    used = {ev.get("subject") for ev in evs}
    for ev in evs:   # a subject / actor that is not an entity: the obvious entity of the right kind, if one
        if ev.get("subject") not in ent_vars:
            if ev.get("type") in _OBJECT_EVENTS:
                pool = [e["var"] for e in ents if e.get("kind") != "person"]
            else:
                pool = [e["var"] for e in ents if e.get("kind", "any") in ("person", "any") and not e.get("label")] \
                    or [e["var"] for e in ents]
            free = [v for v in pool if v not in used] or pool
            if len(free) >= 1:
                notes.append(f"event {ev.get('var')}: subject {ev.get('subject')} -> {free[0]}")
                ev["subject"] = free[0]
                used.add(free[0])
        if ev.get("actor") is not None and ev["actor"] not in ent_vars:
            people = [e["var"] for e in ents if e.get("kind") in ("person", "any") and e["var"] != ev.get("subject")]
            notes.append(f"event {ev.get('var')}: actor {ev['actor']} -> {people[0] if len(people) == 1 else None}")
            ev["actor"] = people[0] if len(people) == 1 else None
    rels = []
    for r in d.get("relations", []) or []:
        if not isinstance(r, dict):
            continue
        t = r.get("type")
        if t not in RelType.__args__:
            k = _key(t)
            t2 = next((rt for rt, keys in _REL_SYN.items() if any(w in k for w in keys)), None)
            notes.append(f"relation {t} -> {t2}")
            if t2 is None:
                unsup.append(f"relation '{t}'")
                continue
            r["type"] = t2
        rels.append({k: r[k] for k in ("type", "a", "b") if k in r})
    d["relations"] = rels
    names = {e.get("var") for e in ents}
    for r in rels:   # a relation partner the model forgot to declare: another thing of the same kind
        for end, other in (("a", "b"), ("b", "a")):
            v = r.get(end)
            if isinstance(v, str) and v not in names and not any(ev.get("var") == v for ev in evs):
                ok = next((e for e in ents if e.get("var") == r.get(other)), None)
                ents.append({"var": v, "kind": (ok or {}).get("kind", "person") or "person"})
                names.add(v)
                notes.append(f"declared missing entity {v}")
    ev_names = {ev.get("var") for ev in evs}
    if d.get("order"):
        keep = [o for o in d["order"] if isinstance(o, dict) and o.get("event") in ev_names and o.get("anchor") in ev_names]
        if len(keep) != len(d["order"]):
            notes.append("dropped order with unknown events")
        d["order"] = keep
    if d.get("target") is not None and d["target"] not in names | ev_names:
        notes.append(f"dropped unknown target {d['target']}")
        d.pop("target")
    if isinstance(d.get("ordinal"), dict) and d["ordinal"].get("of") not in names | ev_names:
        notes.append("dropped ordinal with unknown variable")
        d.pop("ordinal")
    if "checkable" in d and not isinstance(d["checkable"], bool):
        d["checkable"] = str(d["checkable"]).lower() not in ("false", "0", "no")
    if d.get("count_mode") not in (None, "total", "max_at_once"):
        notes.append(f"count_mode {d['count_mode']} -> total")
        d["count_mode"] = "total"
    if not unsup:
        d.pop("unsupported", None)
    return d


def parse_program(text_or_dict, repair_output: bool = True, notes: Optional[list] = None) -> Program:
    """JSON text / dict (e.g. from a language model) -> validated, normalised Program. Accepts a bare program or a
    function call {"name": "search_memory", "arguments": {...}}. With repair_output (default), broken JSON and
    out-of-schema values are repaired first (see repair()); `notes` collects what was repaired. Raises ValueError
    on anything still invalid."""
    d = text_or_dict
    if isinstance(d, str):
        s = d.strip()
        start = s.find("{")
        if start < 0:
            raise ValueError("no JSON object in the model output")
        end = s.rfind("}")
        body = s[start:end + 1] if end > start else s[start:]
        try:
            d = json.loads(body)
        except json.JSONDecodeError as ex:
            if not repair_output:
                raise ValueError(str(ex)) from ex
            try:
                d = json.loads(repair_json(s[start:]))
            except json.JSONDecodeError:
                try:
                    d = json.loads(repair_json(body))
                except json.JSONDecodeError as ex2:
                    raise ValueError(str(ex2)) from ex2
            if notes is not None:
                notes.append("repaired JSON syntax")
    if isinstance(d, dict) and "arguments" in d and isinstance(d["arguments"], (dict, str)):
        d = d["arguments"] if isinstance(d["arguments"], dict) else json.loads(d["arguments"])
    if isinstance(d, dict):   # tolerant spellings small models produce
        for e in d.get("entities", []) or []:
            if isinstance(e, dict) and isinstance(e.get("motion"), dict) and isinstance(e["motion"].get("heading"), str):
                e["motion"]["heading"] = _HEADING.get(e["motion"]["heading"].lower().replace("_", " "),
                                                      e["motion"]["heading"])
    try:
        return normalise(Program.model_validate(d))
    except ValidationError as ex:
        if not repair_output or not isinstance(d, dict):
            raise ValueError(str(ex)) from ex
        import copy
        d2 = repair(copy.deepcopy(d), notes)
        try:
            return normalise(Program.model_validate(d2))
        except ValidationError as ex2:
            raise ValueError(str(ex2)) from ex2


def json_schema() -> dict:
    """JSON schema of the program (for grammar-constrained decoding)."""
    return Program.model_json_schema()


def tool_definition() -> dict:
    """Function-calling tool definition (FunctionGemma / OpenAI-style tools)."""
    return {"type": "function",
            "function": {"name": "search_memory",
                         "description": "Search the CCTV memory: entities (people, vehicles, animals, objects), their "
                                        "events, motion and relations, with time limits. Appearance words go in "
                                        "'appearance' / 'colors'; conditions the memory cannot check in 'unsupported'.",
                         "parameters": json_schema()}}
