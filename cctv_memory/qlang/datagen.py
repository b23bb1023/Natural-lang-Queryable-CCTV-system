"""Synthetic (question, program) pairs for training and testing a translator.

Generated in the safe direction: a program is sampled first from the memory's vocabulary, then rendered into
English with templates, so every target is correct by construction. Each template has an id; train / val / test
are split by template (and the test set also holds out some surface words), so the test measures generalisation
to new phrasings rather than memorisation.

  python -m cctv_memory.qlang.datagen --out data/qlang --n 6000
"""
import argparse
import json
import os
import random
import re
from typing import Callable, Dict, List, Tuple

from .schema import Program, normalise
from .. import paths as _paths

# ------------------------------------------------------------------------------------------- vocabulary
PERSON = ["person", "man", "woman", "guy", "lady", "kid", "boy", "girl", "individual", "visitor"]
PERSON_Q = ["anyone", "anybody", "someone", "somebody"]
COLORS = ["black", "white", "gray", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown"]
CLOTHES = ["jacket", "shirt", "coat", "hoodie", "dress", "t-shirt", "sweater", "cap", "hat", "trousers"]
EXTRA_LOOKS = ["with a backpack", "with glasses", "with a beard", "carrying a box", "with long hair",
               "in a suit", "with a cap", "in a uniform", "with a stroller", "holding a phone"]
OBJECTS = {"bag": ["bag", "backpack", "rucksack", "handbag", "suitcase", "luggage", "briefcase"],
           "laptop": ["laptop", "computer"], "phone": ["phone", "mobile"], "box": ["box", "package", "parcel"],
           "bottle": ["bottle"], "umbrella": ["umbrella"], "book": ["book"], "cup": ["cup", "mug"]}
VEHICLES = {"car": ["car", "sedan", "taxi", "van"], "truck": ["truck", "lorry"], "bus": ["bus"],
            "motorcycle": ["motorcycle", "motorbike", "scooter"], "bicycle": ["bicycle", "bike"]}
ANIMALS = {"dog": ["dog", "puppy", "fox", "wolf", "coyote"], "cat": ["cat", "kitten", "lynx", "bobcat"],
           "bird": ["bird", "pigeon", "goose", "duck", "crow"], "horse": ["horse"], "bear": ["bear"],
           "sheep": ["sheep"], "cow": ["cow"], "deer": ["deer"], "weasel": ["weasel"], "raccoon": ["raccoon"],
           "rabbit": ["rabbit"], "squirrel": ["squirrel"], "moose": ["moose"], "boar": ["boar"]}
GENERIC_ANIMAL = ["animal", "animals", "wildlife", "creature", "critter"]
GENERIC_VEHICLE = ["vehicle", "vehicles"]
PLURAL = {"fox": "foxes", "wolf": "wolves", "goose": "geese", "deer": "deer", "sheep": "sheep", "moose": "moose",
          "puppy": "puppies", "bus": "buses", "box": "boxes", "person": "people", "man": "men", "woman": "women",
          "kid": "kids", "boar": "boars", "wildlife": "wildlife", "luggage": "luggage", "lady": "ladies",
          "individual": "individuals", "cattle": "cattle", "glass": "glasses", "briefcase": "briefcases",
          "animals": "animals", "vehicles": "vehicles"}
CAMERAS = [("on the lobby camera", "lobby"), ("on the parking lot camera", "parking lot"), ("in the atrium video", "atrium"),
           ("on camera 2", "camera 2"), ("on cam3", "cam3"), ("in the bus video", "bus"), ("on the front cam", "front"),
           ("on the trail cam", "trail"), ("in the garden camera", "garden"), ("in video3", "video3"),
           ("on the north camera", "north"), ("in the school footage", "school")]
POSTURE = {"sitting": ["sitting", "sitting down", "seated"],
           "lying": ["lying down", "lying on the ground", "lying on the floor", "laying down", "lying"],
           "bending": ["crouching", "bending over", "kneeling", "squatting", "bent over"],
           "standing": ["standing", "standing up"]}
FALL_PAST = ["fell", "fell down", "fell over", "took a fall", "tripped and fell", "collapsed"]
FALL_BASE = {"fell": "fall", "fell down": "fall down", "fell over": "fall over", "took a fall": "take a fall",
             "tripped and fell": "trip and fall", "collapsed": "collapse"}
MAX_PHRASE = ["at most", "at the same time", "at once", "at one time", "at the busiest moment", "at the peak",
              "simultaneously", "at any one time"]
UNSUPPORTED = ["looked angry", "was shouting", "seemed nervous", "was talking on the radio", "was named John",
               "was drunk", "was lost", "was arguing", "looked suspicious", "was crying"]

EV_PERSON = {"ENTER": ["entered", "came in", "arrived", "walked in", "showed up", "came through", "turned up"],
             "EXIT": ["left", "went out", "exited", "walked out", "departed", "headed out", "walked off"],
             "LOITER": ["loitered", "hung around", "lingered"]}
EV_VEHICLE = {"ENTER": ["arrived", "came in", "drove in", "pulled in", "showed up", "entered"],
              "EXIT": ["left", "drove away", "departed", "drove out", "exited"]}
EV_OBJECT_ACT = {"APPEAR": ["put down", "left", "placed", "dropped"], "DISAPPEAR": ["took", "picked up", "stole", "grabbed"],
                 "MOVE": ["moved"]}
EV_OBJECT_PASSIVE = {"APPEAR": ["put down", "left", "placed", "dropped off", "dumped"],
                     "DISAPPEAR": ["taken", "picked up", "stolen", "removed", "nicked"],
                     "MOVE": ["moved"], "ABANDON": ["left unattended", "abandoned"]}
ORDINAL = {1: ["first"], 2: ["second"], 3: ["third"], -1: ["last", "latest", "final"]}
HEADING = {"away_from_camera": ["away from the camera", "away from me", "away from us"],
           "toward_camera": ["toward the camera", "towards me", "toward us"],
           "left": ["to the left"], "right": ["to the right"]}
RELATION = {"walked_together": ["walked together with", "walked with", "was walking alongside", "walked off together with"],
            "met": ["met", "stopped to talk to", "met up with", "talked to"],
            "separated": ["split up from", "walked away from", "separated from"],
            "approached": ["approached", "walked up to", "went up to"]}
HELD_OUT_WORDS = {"lorry", "briefcase", "scooter", "kitten", "hoodie", "departed", "grabbed", "lingered", "walked up to",
                  "bobcat", "boar", "critter", "collapsed", "simultaneously", "kneeling"}


def _pl(noun: str) -> str:
    if noun in PLURAL:
        return PLURAL[noun]
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    if noun.endswith("y") and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


CAMERA_P = 0.0   # questions are about one single-camera clip: place words are scene details, never a camera


def _cam(rng, p: float = 0.15):
    """optional camera phrase -> (' on camera 2', 'camera 2') or ('', None). Disabled (CAMERA_P): benchmark and app
    questions are asked about one single-camera clip, so the translator should never set `camera`."""
    if CAMERA_P > 0 and rng.random() < p * CAMERA_P:
        phr, name = _pick(rng, CAMERAS)
        return " " + phr, name
    return "", None


def _pick(rng, xs):
    return xs[rng.randrange(len(xs))]


def _a(word: str) -> str:
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


# ------------------------------------------------------------------------------------------- time phrases
def _time(rng) -> Tuple[str, dict]:
    k = rng.randrange(7)
    if k == 0:
        n = _pick(rng, [1, 2, 5, 10, 15, 30])
        unit = _pick(rng, ["minutes", "mins"]) if n > 1 else "minute"
        return _pick(rng, [f"in the last {n} {unit}", f"in the past {n} {unit}", f"within the last {n} {unit}"]), \
            {"kind": "last", "seconds": n * 60.0}
    if k == 1:
        return _pick(rng, ["in the last hour", "in the past hour"]), {"kind": "last", "seconds": 3600.0}
    h = rng.randrange(1, 12)
    m = _pick(rng, [0, 0, 15, 30, 45])
    pm = rng.random() < 0.6
    hh = h + 12 if pm else h
    spoken = f"{h}:{m:02d}" if m else f"{h}"
    if k == 2:
        return f"after {spoken} {'pm' if pm else 'am'}", {"kind": "clock", "start": f"{hh:02d}:{m:02d}"}
    if k == 3:
        return f"before {spoken} {'pm' if pm else 'am'}", {"kind": "clock", "end": f"{hh:02d}:{m:02d}"}
    if k == 4:
        h = min(h, 10)
        spoken = f"{h}:{m:02d}" if m else f"{h}"
        hh = h + 12 if pm else h
        h2 = h + 1
        return f"between {spoken} and {h2} {'pm' if pm else 'am'}", \
            {"kind": "clock", "start": f"{hh:02d}:{m:02d}", "end": f"{h2 + (12 if pm else 0):02d}:00"}
    if k == 5:
        return f"after {h} o'clock", {"kind": "clock", "start": f"{h:02d}:00", "ampm_unknown": True}
    part = _pick(rng, ["morning", "afternoon", "evening", "night"])
    phr = {"morning": ["in the morning", "this morning"], "afternoon": ["in the afternoon", "this afternoon"],
           "evening": ["in the evening", "this evening"], "night": ["at night", "last night"]}[part]
    return _pick(rng, phr), {"kind": "day_part", "part": part}


# ------------------------------------------------------------------------------------------- appearance
def _look(rng) -> Tuple[str, dict]:
    """person description phrase -> entity fields"""
    k = rng.randrange(4)
    if k == 0:
        c, cl = _pick(rng, COLORS), _pick(rng, CLOTHES)
        return f"in {_a(c)} {cl}", {"appearance": f"{c} {cl}", "colors": [c]}
    if k == 1:
        c, cl = _pick(rng, COLORS), _pick(rng, CLOTHES)
        return f"wearing {_a(c)} {cl}", {"appearance": f"{c} {cl}", "colors": [c]}
    if k == 2:
        c = _pick(rng, COLORS)
        return f"in {c}", {"colors": [c]}
    x = _pick(rng, EXTRA_LOOKS)
    return x, {"appearance": x}


# ------------------------------------------------------------------------------------------- families
Family = Callable[[random.Random], Tuple[str, dict, str]]   # -> (question, program dict, template id)


def f_person_event(rng):
    ev = _pick(rng, ["ENTER", "EXIT"])
    verb = _pick(rng, EV_PERSON[ev])
    noun = _pick(rng, PERSON)
    look, lf = _look(rng) if rng.random() < 0.5 else ("", {})
    who = f"the {noun}{' ' + look if look else ''}"
    tq, tp = _time(rng) if rng.random() < 0.4 else ("", None)
    k = rng.randrange(5)
    ent = {"var": "A", "kind": "person", **lf}
    evs = [{"var": "e1", "type": ev, "subject": "A"}]
    if k == 0:
        q, ans, tid = f"When did {who} {_base(verb)}?", "when", "pe_when"
    elif k == 1:
        q, ans, tid = f"Did {_pick(rng, PERSON_Q)}{' ' + look if look else ''} {_base(verb)}{' ' + tq if tq else ''}?", "yesno", "pe_yesno"
    elif k == 2:
        q, ans, tid = f"How many people {verb}{' ' + tq if tq else ''}?", "count", "pe_count"
        ent = {"var": "A", "kind": "person"}
    elif k == 3:
        q, ans, tid = f"Who {verb}{' ' + tq if tq else ''}?", "who", "pe_who"
        ent = {"var": "A", "kind": "person"}
    else:
        n = _pick(rng, [1, 2, 3, -1])
        q, ans, tid = f"When did the {_pick(rng, ORDINAL[n])} {noun} {_base(verb)}?", "when", "pe_ordinal"
        ent = {"var": "A", "kind": "person"}
        return q, {"answer": ans, "entities": [ent], "events": evs, "ordinal": {"of": "e1", "n": n}}, tid
    p = {"answer": ans, "entities": [ent], "events": evs}
    if tq and k in (1, 2, 3):
        p["time"] = tp
    return q, p, tid


BASE = {"drove out": "drive out", "exited": "exit", "entered": "enter", "entered": "enter", "came in": "come in", "arrived": "arrive", "walked in": "walk in", "showed up": "show up",
        "left": "leave", "went out": "go out", "exited": "exit", "walked out": "walk out", "departed": "depart",
        "loitered": "loiter", "hung around": "hang around", "lingered": "linger", "drove in": "drive in",
        "pulled in": "pull in", "drove off": "drive off", "drove away": "drive away", "put down": "put down",
        "placed": "place", "dropped": "drop", "took": "take", "picked up": "pick up", "stole": "steal",
        "grabbed": "grab", "moved": "move", "walked together with": "walk together with", "walked with": "walk with",
        "was walking alongside": "walk alongside", "met": "meet", "stopped to talk to": "stop to talk to",
        "met up with": "meet up with", "split up from": "split up from", "walked away from": "walk away from",
        "separated from": "separate from", "approached": "approach", "walked up to": "walk up to",
        "went up to": "go up to", "came through": "come through", "turned up": "turn up", "headed out": "head out",
        "walked off": "walk off", "pulled up": "pull up", "pulled out": "pull out", "walked off together with":
        "walk off together with", "talked to": "talk to"}


def _base(verb: str) -> str:
    return BASE[verb]


def f_object_who(rng):
    canon = _pick(rng, list(OBJECTS))
    noun = _pick(rng, OBJECTS[canon])
    ev = _pick(rng, ["APPEAR", "DISAPPEAR", "MOVE"])
    verb = _pick(rng, EV_OBJECT_ACT[ev])
    col = _pick(rng, COLORS) if rng.random() < 0.4 else None
    obj = {"var": "B", "kind": "object", "label": noun, **({"colors": [col]} if col else {})}
    the = f"the {col + ' ' if col else ''}{noun}"
    k = rng.randrange(3)
    if k == 0:
        return f"Who {verb} {the}?", {"answer": "who", "entities": [obj], "events": [{"var": "e1", "type": ev, "subject": "B"}]}, "ow_who"
    if k == 1:
        look, lf = _look(rng)
        q = f"Did {_a(_pick(rng, PERSON))} {look} {_base(verb)} {the}?"
        return q, {"answer": "yesno", "entities": [{"var": "A", "kind": "person", **lf}, obj],
                   "events": [{"var": "e1", "type": ev, "subject": "B", "actor": "A"}]}, "ow_yesno_actor"
    pas = _pick(rng, EV_OBJECT_PASSIVE[ev])
    return f"When was {the} {pas}?", {"answer": "when", "entities": [obj], "events": [{"var": "e1", "type": ev, "subject": "B"}]}, "ow_when"


def f_anchor(rng):
    rel = _pick(rng, ["after", "before"])
    canon = _pick(rng, list(OBJECTS))
    noun = _pick(rng, OBJECTS[canon])
    aev = _pick(rng, ["APPEAR", "DISAPPEAR"])
    apas = _pick(rng, EV_OBJECT_PASSIVE[aev])
    mev = _pick(rng, ["ENTER", "EXIT"])
    k = rng.randrange(2)
    if k == 0:
        q = f"Who {_pick(rng, EV_PERSON[mev])} {rel} the {noun} was {apas}?"
        ans, tid = "who", "an_who"
    else:
        q = f"How many people {_pick(rng, EV_PERSON[mev])} {rel} the {noun} was {apas}?"
        ans, tid = "count", "an_count"
    return q, {"answer": ans, "target": "e1", "entities": [{"var": "A", "kind": "person"}, {"var": "B", "kind": "object", "label": noun}],
               "events": [{"var": "e1", "type": mev, "subject": "A"}, {"var": "e2", "type": aev, "subject": "B"}],
               "order": [{"event": "e1", "when": rel, "anchor": "e2"}]}, tid


def f_during(rng):
    canon = _pick(rng, list(OBJECTS))
    noun = _pick(rng, OBJECTS[canon])
    aev = _pick(rng, ["DISAPPEAR", "APPEAR", "ABANDON"])
    apas = _pick(rng, EV_OBJECT_PASSIVE[aev])
    k = rng.randrange(2)
    q = (f"Who was {_pick(rng, ['there', 'around', 'in the scene', 'nearby'])} when the {noun} was {apas}?" if k == 0
         else f"How many people were {_pick(rng, ['there', 'around', 'in the room'])} when the {noun} was {apas}?")
    return q, {"answer": "who" if k == 0 else "count", "target": "A",
               "entities": [{"var": "A", "kind": "person"}, {"var": "B", "kind": "object", "label": noun}],
               "events": [{"var": "e1", "type": "SEEN", "subject": "A"}, {"var": "e2", "type": aev, "subject": "B"}],
               "order": [{"event": "e1", "when": "during", "anchor": "e2"}]}, "du"


def f_relative(rng):
    canon = _pick(rng, list(OBJECTS))
    noun = _pick(rng, OBJECTS[canon])
    aev = _pick(rng, ["APPEAR", "DISAPPEAR"])
    averb = _pick(rng, EV_OBJECT_ACT[aev])
    mev = _pick(rng, ["ENTER", "EXIT"])
    pn = _pick(rng, PERSON)
    k = rng.randrange(2)
    if k == 0:
        q = f"When did the {pn} who {averb} the {noun} {_base(_pick(rng, EV_PERSON[mev]))}?"
        ans = "when"
    else:
        q = f"Did the {pn} who {averb} the {noun} {_base(_pick(rng, EV_PERSON[mev]))}?"
        ans = "yesno"
    return q, {"answer": ans, "target": "e1",
               "entities": [{"var": "A", "kind": "person"}, {"var": "B", "kind": "object", "label": noun}],
               "events": [{"var": "e1", "type": mev, "subject": "A"},
                          {"var": "e2", "type": aev, "subject": "B", "actor": "A"}]}, "rc"


def f_motion(rng):
    pn = _pick(rng, PERSON)
    k = rng.randrange(4)
    if k == 0:
        h = _pick(rng, list(HEADING))
        q = _pick(rng, [f"Show me the {pn} running {_pick(rng, HEADING[h])}", f"Did anyone run {_pick(rng, HEADING[h])}?",
                        f"Who ran {_pick(rng, HEADING[h])}?"])
        ans = "show" if q.startswith("Show") else "yesno" if q.startswith("Did") else "who"
        return q, {"answer": ans, "entities": [{"var": "A", "kind": "person", "motion": {"ran": True, "heading": h}}]}, "mo_run_heading"
    if k == 1:
        q = _pick(rng, ["Did anyone run?", "Was someone running?", f"Show me the {pn} who was running", "How many people ran?"])
        ans = {"D": "yesno", "W": "yesno", "S": "show", "H": "count"}[q[0]]
        return q, {"answer": ans, "entities": [{"var": "A", "kind": "person", "motion": {"ran": True}}]}, "mo_run"
    if k == 2:
        canon = _pick(rng, list(VEHICLES))
        noun = _pick(rng, VEHICLES[canon])
        q = _pick(rng, [f"Show me any {noun} going fast", f"Did {_a(noun)} drive fast?"])
        return q, {"answer": "yesno" if q[0] in "WD" else "show",
                   "entities": [{"var": "A", "kind": "vehicle", "label": noun, "motion": {"ran": True}}]}, "mo_vehicle_fast"
    canon = _pick(rng, list(VEHICLES))
    noun = _pick(rng, VEHICLES[canon])
    if rng.random() < 0.45:   # moving = moved at some point (the opposite of parked the whole time)
        q = _pick(rng, [f"How many moving {_pl(noun)} were there?", f"Show me the moving {_pl(noun)}",
                        f"How many {_pl(noun)} were in motion?", f"Were there any moving {_pl(noun)}?"])
        return q, {"answer": "count" if q.startswith("How") else "yesno" if q.startswith("Were") else "show",
                   "entities": [{"var": "A", "kind": "vehicle", "label": noun, "motion": {"stationary": False}}]}, "mo_moving"
    q = _pick(rng, [f"Which {_pl(noun)} were parked the whole time?", f"Show me parked {_pl(noun)}", f"How many {_pl(noun)} never moved?"])
    return q, {"answer": "count" if q.startswith("How") else "show",
               "entities": [{"var": "A", "kind": "vehicle", "label": noun, "motion": {"stationary": True}}]}, "mo_parked"


def f_relation(rng):
    rel = _pick(rng, list(RELATION))
    phrase = _pick(rng, RELATION[rel])
    look, lf = _look(rng)
    pn = _pick(rng, PERSON)
    k = rng.randrange(3)
    ents = [{"var": "A", "kind": "person"}, {"var": "B", "kind": "person", **lf}]
    if k == 0:
        q = f"Who {phrase} the {pn} {look}?"
        return q, {"answer": "who", "target": "A", "entities": ents, "relations": [{"type": rel, "a": "A", "b": "B"}]}, "re_who"
    if k == 1:
        q = f"Did anyone {_base(phrase)} the {pn} {look}?"
        return q, {"answer": "yesno", "target": "A", "entities": ents, "relations": [{"type": rel, "a": "A", "b": "B"}]}, "re_yesno"
    q = _pick(rng, ["Were there two people running away from each other?", "Did two people run off in different directions?",
                    "Show me people running away from each other"])
    return q, {"answer": "show" if q.startswith("Show") else "yesno", "target": "A",
               "entities": [{"var": "A", "kind": "person", "motion": {"ran": True}}, {"var": "B", "kind": "person", "motion": {"ran": True}}],
               "relations": [{"type": "separated", "a": "A", "b": "B"}]}, "re_run_apart"


def f_mover(rng):
    if rng.random() < 0.6:
        canon = _pick(rng, list(VEHICLES))
        noun = _pick(rng, VEHICLES[canon])
        kind, evs = "vehicle", EV_VEHICLE
    else:
        canon = _pick(rng, list(ANIMALS))
        noun = _pick(rng, ANIMALS[canon])
        kind, evs = "animal", EV_PERSON
    ev = _pick(rng, ["ENTER", "EXIT"])
    verb = _pick(rng, evs[ev])
    col = _pick(rng, COLORS) if kind == "vehicle" and rng.random() < 0.5 else None
    ent = {"var": "A", "kind": kind, "label": noun, **({"colors": [col]} if col else {})}
    tq, tp = _time(rng) if rng.random() < 0.4 else ("", None)
    k = rng.randrange(3)
    if k == 0:
        q, ans = f"When did the {col + ' ' if col else ''}{noun} {_base(verb)}?", "when"
    elif k == 1:
        q, ans = f"How many {_pl(noun)} {verb}{' ' + tq if tq else ''}?", "count"
        ent.pop("colors", None)
    else:
        q, ans = f"Did {_a((col + ' ' if col else '') + noun)} {_base(verb)}{' ' + tq if tq else ''}?", "yesno"
    p = {"answer": ans, "entities": [ent], "events": [{"var": "e1", "type": ev, "subject": "A"}]}
    if tq and k in (1, 2):
        p["time"] = tp
    return q, p, f"mv_{kind}"


def f_unsupported(rng):
    """Questions with one condition the memory cannot check (emotion, speech, names): it goes to 'unsupported'."""
    u = _pick(rng, UNSUPPORTED)
    pn = _pick(rng, PERSON)
    k = rng.randrange(4)
    if k == 0:
        ev = _pick(rng, ["ENTER", "EXIT"])
        q = f"When did the {pn} who {u} {_base(_pick(rng, EV_PERSON[ev]))}?"
        p = {"answer": "when", "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": ev, "subject": "A"}]}
        tid = "un_when"
    elif k == 1:
        canon = _pick(rng, list(OBJECTS))
        noun = _pick(rng, OBJECTS[canon])
        ev = _pick(rng, ["APPEAR", "DISAPPEAR"])
        q = f"Did anyone who {u} {_base(_pick(rng, EV_OBJECT_ACT[ev]))} the {noun}?"
        p = {"answer": "yesno", "entities": [{"var": "A", "kind": "person"}, {"var": "B", "kind": "object", "label": noun}],
             "events": [{"var": "e1", "type": ev, "subject": "B", "actor": "A"}]}
        tid = "un_object_actor"
    elif k == 2:
        look, lf = _look(rng)
        q = f"Show me the {pn} {look} who {u}"
        p = {"answer": "show", "entities": [{"var": "A", "kind": "person", **lf}]}
        tid = "un_show"
    else:   # an object action by someone with an unchecked condition: still an object event, never 'cannot tell'
        canon = _pick(rng, list(OBJECTS))
        noun = _pick(rng, OBJECTS[canon])
        ev = _pick(rng, ["APPEAR", "DISAPPEAR"])
        q = _pick(rng, [f"Did the {pn} who {u} {_base(_pick(rng, EV_OBJECT_ACT[ev]))} the {noun}?",
                        f"Was the {noun} {_pick(rng, EV_OBJECT_PASSIVE[ev])} by someone who {u}?",
                        f"When did the {pn} who {u} {_base(_pick(rng, EV_OBJECT_ACT[ev]))} the {noun}?"])
        p = {"answer": "when" if q.startswith("When") else "yesno",
             "entities": [{"var": "A", "kind": "person"}, {"var": "B", "kind": "object", "label": noun}],
             "events": [{"var": "e1", "type": ev, "subject": "B", "actor": "A"}]}
        tid = "un_object_train"
    p["unsupported"] = [u]
    return q, p, tid


def f_search(rng):
    look, lf = _look(rng)
    pn = _pick(rng, PERSON)
    k = rng.randrange(3)
    if k == 0:
        return f"Show me the {pn} {look}", {"answer": "show", "entities": [{"var": "A", "kind": "person", **lf}]}, "se_show"
    if k == 1:
        tq, tp = _time(rng)
        return f"Was there {_a(pn)} {look} {tq}?", {"answer": "yesno", "entities": [{"var": "A", "kind": "person", **lf}],
                                                   "events": [{"var": "e1", "type": "SEEN", "subject": "A"}], "time": tp}, "se_time"
    return f"Where was the {pn} {look} last seen?", {"answer": "where", "entities": [{"var": "A", "kind": "person", **lf}]}, "se_where"


FILLERS = ["hey ", "can you tell me ", "quick question: ", "i need to know ", "pls ", "so "]


def casual(q: str, rng) -> str:
    """Speech / chat style variants: lower case, no question mark, fillers, 'cam'."""
    if rng.random() < 0.35:
        q = q.lower()
    if rng.random() < 0.3:
        q = q.rstrip("?").rstrip()
    if rng.random() < 0.15:
        q = _pick(rng, FILLERS) + q[0].lower() + q[1:]
    if rng.random() < 0.3:
        q = q.replace("the camera", "the cam")
    return q


def f_ordinal(rng):
    """first / second / last (the phrasing 'When did the <n-th> <person> <verb>?' is held out: pe_ordinal)."""
    n = _pick(rng, [1, 2, -1])
    o = _pick(rng, ORDINAL[n])
    k = rng.randrange(3)
    if k == 0:
        ev = _pick(rng, ["ENTER", "EXIT"])
        q = f"Who was the {o} {_pick(rng, PERSON)} to {_base(_pick(rng, EV_PERSON[ev]))}?"
        return q, {"answer": "who", "entities": [{"var": "A", "kind": "person"}],
                   "events": [{"var": "e1", "type": ev, "subject": "A"}], "ordinal": {"of": "e1", "n": n}}, "or_who"
    if k == 1:
        canon = _pick(rng, list(VEHICLES))
        ev = _pick(rng, ["ENTER", "EXIT"])
        q = f"What time did the {o} {_pick(rng, VEHICLES[canon])} {_base(_pick(rng, EV_VEHICLE[ev]))}?"
        return q, {"answer": "when", "entities": [{"var": "A", "kind": "vehicle", "label": canon}],
                   "events": [{"var": "e1", "type": ev, "subject": "A"}], "ordinal": {"of": "e1", "n": n}}, "or_vehicle"
    canon = _pick(rng, list(OBJECTS))
    ev = _pick(rng, ["APPEAR", "DISAPPEAR"])
    q = f"When was the {o} {_pick(rng, OBJECTS[canon])} {_pick(rng, EV_OBJECT_PASSIVE[ev])}?"
    return q, {"answer": "when", "entities": [{"var": "A", "kind": "object", "label": canon}],
               "events": [{"var": "e1", "type": ev, "subject": "A"}], "ordinal": {"of": "e1", "n": n}}, "or_object"


def f_loiter(rng):
    tq, tp = _time(rng) if rng.random() < 0.5 else ("", None)
    k = rng.randrange(3)
    word = _pick(rng, ["loitering", "hanging around", "hanging about"])
    if k == 0:
        q, ans = f"Was anyone {word}{' ' + tq if tq else ''}?", "yesno"
    elif k == 1:
        q, ans = f"How many people were {word}{' ' + tq if tq else ''}?", "count"
    else:
        q, ans = f"Who was {word}{' ' + tq if tq else ''}?", "who"
    p = {"answer": ans, "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": "LOITER", "subject": "A"}]}
    if tq:
        p["time"] = tp
    return q, p, "lo"


def f_abandon(rng):
    canon = _pick(rng, list(OBJECTS))
    noun = _pick(rng, OBJECTS[canon])
    k = rng.randrange(4)
    ent = {"var": "A", "kind": "object", "label": canon}
    ev = [{"var": "e1", "type": "ABANDON", "subject": "A"}]
    if k == 0:
        return f"Was {_a(noun)} left unattended?", {"answer": "yesno", "entities": [ent], "events": ev}, "ab_yesno"
    if k == 1:
        return f"How many {_pl(noun)} were abandoned?", {"answer": "count", "entities": [ent], "events": ev}, "ab_count"
    if k == 2:
        return f"Did someone leave {_a(noun)} behind and walk away?", {"answer": "yesno", "entities": [ent], "events": ev}, "ab_behind"
    return f"When was the {noun} left unattended?", {"answer": "when", "entities": [ent], "events": ev}, "ab_when"


def f_person_anchor(rng):
    """object event / entry ordered against a described person's entry or exit"""
    look, lf = _look(rng)
    pn = _pick(rng, PERSON)
    aev = _pick(rng, ["ENTER", "EXIT"])
    averb = _pick(rng, EV_PERSON[aev])
    rel = _pick(rng, ["after", "before"])
    canon = _pick(rng, list(OBJECTS))
    noun = _pick(rng, OBJECTS[canon])
    ev = _pick(rng, ["DISAPPEAR", "APPEAR"])
    q = f"Who {_pick(rng, EV_OBJECT_ACT[ev])} the {noun} {rel} the {pn} {look} {averb}?"
    return q, {"answer": "who", "target": "e1",
               "entities": [{"var": "A", "kind": "object", "label": canon}, {"var": "B", "kind": "person", **lf}],
               "events": [{"var": "e1", "type": ev, "subject": "A"}, {"var": "e2", "type": aev, "subject": "B"}],
               "order": [{"event": "e1", "when": rel, "anchor": "e2"}]}, "pa"


def f_where(rng):
    if rng.random() < 0.5:
        look, lf = _look(rng)
        q = _pick(rng, [f"Where did the {_pick(rng, PERSON)} {look} go?", f"Where is the {_pick(rng, PERSON)} {look}?"])
        return q, {"answer": "where", "entities": [{"var": "A", "kind": "person", **lf}]}, "wh_person"
    canon = _pick(rng, list(OBJECTS))
    col = _pick(rng, COLORS)
    q = _pick(rng, [f"Where is the {col} {_pick(rng, OBJECTS[canon])} now?", f"Where did the {col} {_pick(rng, OBJECTS[canon])} end up?"])
    return q, {"answer": "where", "entities": [{"var": "A", "kind": "object", "label": canon, "colors": [col]}]}, "wh_object"


def f_what_did(rng):
    look, lf = _look(rng)
    q = _pick(rng, [f"What did the {_pick(rng, PERSON)} {look} do?", f"What happened with the {_pick(rng, PERSON)} {look}?"])
    return q, {"answer": "list", "entities": [{"var": "A", "kind": "person", **lf}], "events": [{"var": "e1", "type": "ANY", "subject": "A"}]}, "wd"


def f_list_which(rng):
    tq, tp = _time(rng)
    if rng.random() < 0.5:
        ev = _pick(rng, ["ENTER", "EXIT"])
        verb = _pick(rng, EV_PERSON[ev])
        q = _pick(rng, [f"Which people {verb} {tq}?", f"List everyone who {verb} {tq}"])
        ans = "who" if q.startswith("Which") else "list"
        return q, {"answer": ans, "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": ev, "subject": "A"}],
                   "time": tp}, "li_person"
    canon = _pick(rng, list(VEHICLES))
    ev = _pick(rng, ["ENTER", "EXIT"])
    q = f"List the {_pl(_pick(rng, VEHICLES[canon]))} that {_pick(rng, EV_VEHICLE[ev])} {tq}"
    return q, {"answer": "list", "entities": [{"var": "A", "kind": "vehicle", "label": canon}],
               "events": [{"var": "e1", "type": ev, "subject": "A"}], "time": tp}, "li_vehicle"


def f_come_back(rng):
    if rng.random() < 0.5:
        canon = _pick(rng, list(OBJECTS))
        noun = _pick(rng, OBJECTS[canon])
        aev = _pick(rng, ["APPEAR", "DISAPPEAR"])
        q = f"Did the {_pick(rng, PERSON)} who {_pick(rng, EV_OBJECT_ACT[aev])} the {noun} {_pick(rng, ['come back', 'return', 'ever come back'])}?"
        return q, {"answer": "yesno", "target": "e1",
                   "entities": [{"var": "A", "kind": "person"}, {"var": "B", "kind": "object", "label": canon}],
                   "events": [{"var": "e1", "type": "ENTER", "subject": "A"}, {"var": "e2", "type": aev, "subject": "B", "actor": "A"}],
                   "order": [{"event": "e1", "when": "after", "anchor": "e2"}]}, "cb_person"
    canon = _pick(rng, list(ANIMALS) + list(VEHICLES))
    kind = "animal" if canon in ANIMALS else "vehicle"
    noun = _pick(rng, (ANIMALS if kind == "animal" else VEHICLES)[canon])
    q = f"Did the {noun} come back after it left?"
    return q, {"answer": "yesno", "target": "e1", "entities": [{"var": "A", "kind": kind, "label": canon}],
               "events": [{"var": "e1", "type": "ENTER", "subject": "A"}, {"var": "e2", "type": "EXIT", "subject": "A"}],
               "order": [{"event": "e1", "when": "after", "anchor": "e2"}]}, "cb_mover"


def f_motion2(rng):
    """trained phrasings next to the held-out ones (mo_vehicle_fast, re_run_apart)"""
    k = rng.randrange(4)
    if k == 0:
        h = _pick(rng, list(HEADING))
        q = f"Which {_pick(rng, PERSON)} ran {_pick(rng, HEADING[h])}?"
        return q, {"answer": "who", "entities": [{"var": "A", "kind": "person", "motion": {"ran": True, "heading": h}}]}, "m2_which"
    if k == 1:
        h = _pick(rng, ["toward_camera", "away_from_camera", "left", "right"])
        q = f"Show me people walking {_pick(rng, HEADING[h])}"
        return q, {"answer": "show", "entities": [{"var": "A", "kind": "person", "motion": {"heading": h}}]}, "m2_heading"
    if k == 2:
        canon = _pick(rng, list(VEHICLES))
        noun = _pick(rng, VEHICLES[canon])
        q = _pick(rng, [f"Was there {_a(noun)} speeding?", f"Any {_pl(noun)} racing past?", f"Was {_a(noun)} speeding through?"])
        return q, {"answer": "yesno", "entities": [{"var": "A", "kind": "vehicle", "label": canon, "motion": {"ran": True}}]}, "m2_speeding"
    q = _pick(rng, ["Did two people separate while running?", "Were two runners moving apart?"])
    return q, {"answer": "yesno", "target": "A", "entities": [{"var": "A", "kind": "person", "motion": {"ran": True}},
                                                              {"var": "B", "kind": "person", "motion": {"ran": True}}],
               "relations": [{"type": "separated", "a": "A", "b": "B"}]}, "m2_run_sep"


# ------------------------------------------------------------------------------------------- v3 families
def _animal(rng, generic_p: float = 0.25):
    """-> (singular noun, plural noun, entity fields): a species, a fine name (fox, lynx) or 'animal'."""
    if rng.random() < generic_p:
        w = _pick(rng, GENERIC_ANIMAL)
        sing = "animal" if w in ("animal", "animals") else w
        return sing, _pl(sing) if sing != "wildlife" else "wildlife", {"kind": "animal"}
    canon = _pick(rng, list(ANIMALS))
    w = _pick(rng, ANIMALS[canon])
    return w, _pl(w), {"kind": "animal", "label": w}


def f_animal(rng):
    """animals: species, fine names, generic 'animals'; presence, counts, which videos, time, camera"""
    sing, plur, ef = _animal(rng)
    tq, tp = _time(rng) if rng.random() < 0.3 else ("", None)
    cq, cam = _cam(rng, 0.2)
    ent = {"var": "A", **ef}
    k = rng.randrange(8)
    if sing == "wildlife" and k in (0, 3, 5, 6, 7):
        k = 1
    if k == 0:
        q, ans, tid = _pick(rng, [f"How many {plur} were there{cq}{' ' + tq if tq else ''}?",
                                  f"How many {plur} did the camera see{cq}{' ' + tq if tq else ''}?",
                                  f"Count the {plur}{cq}{' ' + tq if tq else ''}"]), "count", "an_count"
    elif k == 1:
        q, ans, tid = _pick(rng, [f"Were there any {plur}{cq}{' ' + tq if tq else ''}?",
                                  f"Any {plur}{cq}{' ' + tq if tq else ''}?",
                                  f"Did you see any {plur}{cq}{' ' + tq if tq else ''}?",
                                  f"Was there {_a(sing)}{cq}{' ' + tq if tq else ''}?"]) if sing != "wildlife" else \
            f"Was there any wildlife{cq}{' ' + tq if tq else ''}?", "yesno", "an_yesno"
    elif k == 2:
        q, ans, tid = _pick(rng, [f"Which videos had {_a(sing) if sing != 'wildlife' else 'wildlife'}{' ' + tq if tq else ''}?",
                                  f"Which cameras saw {plur}{' ' + tq if tq else ''}?",
                                  f"In which videos is there {_a(sing) if sing != 'wildlife' else 'wildlife'}{' ' + tq if tq else ''}?"]), "list", "an_which_videos"
        cam = None
    elif k == 3:
        q, ans, tid = _pick(rng, [f"Show me the {sing}{cq}{' ' + tq if tq else ''}", f"Show me all the {plur}{cq}{' ' + tq if tq else ''}"]), "show", "an_show"
    elif k == 4:
        q, ans, tid = _pick(rng, [f"List the {plur}{cq}{' ' + tq if tq else ''}", f"List all {plur} seen{cq}{' ' + tq if tq else ''}",
                                  f"What animals were there{cq}{' ' + tq if tq else ''}?"]), "list", "an_list"
        if q.startswith("What animals"):
            ent = {"var": "A", "kind": "animal"}
    elif k == 5:
        ev = _pick(rng, ["ENTER", "EXIT"])
        verb = _pick(rng, EV_PERSON[ev])
        q, ans, tid = f"When did the {sing} {_base(verb)}{cq}?", "when", "an_when"
        p = {"answer": ans, "entities": [ent], "events": [{"var": "e1", "type": ev, "subject": "A"}]}
        if cam:
            p["camera"] = cam
        return q, p, tid
    elif k == 6:
        q, ans, tid = _pick(rng, [f"Where did the {sing} go?", f"Where was the {sing} last seen?"]), "where", "an_where"
        cam, tp = None, None
    else:
        n = _pick(rng, [1, -1])
        ev = _pick(rng, ["ENTER", "EXIT"])
        verb = _pick(rng, EV_PERSON[ev])
        q = f"When did the {_pick(rng, ORDINAL[n])} {sing} {_base(verb)}{cq}?"
        p = {"answer": "when", "entities": [ent], "events": [{"var": "e1", "type": ev, "subject": "A"}], "ordinal": {"of": "e1", "n": n}}
        if cam:
            p["camera"] = cam
        return q, p, "an_ordinal"
    p = {"answer": ans, "entities": [ent]}
    if tp:
        p["time"] = tp
    if cam:
        p["camera"] = cam
    return q, p, tid


def f_posture(rng):
    """people sitting / lying / crouching / standing"""
    post = _pick(rng, ["sitting", "sitting", "lying", "lying", "bending", "standing"])
    w = _pick(rng, POSTURE[post])
    look, lf = _look(rng) if rng.random() < 0.3 else ("", {})
    tq, tp = _time(rng) if rng.random() < 0.25 else ("", None)
    cq, cam = _cam(rng)
    ent = {"var": "A", "kind": "person", "posture": post, **lf}
    k = rng.randrange(5)
    pn = _pick(rng, PERSON)
    lk = " " + look if look else ""
    if k == 0:
        q, ans = _pick(rng, [f"Was anyone{lk} {w}{cq}{' ' + tq if tq else ''}?", f"Anyone{lk} {w}{cq}{' ' + tq if tq else ''}?",
                             f"Was there {_a(pn)}{lk} {w}{cq}{' ' + tq if tq else ''}?",
                             f"Was somebody{lk} {w}{cq}{' ' + tq if tq else ''} at some point?"]), "yesno"
    elif k == 1:
        q, ans = f"Who was {w}{cq}{' ' + tq if tq else ''}?", "who"
        ent = {"var": "A", "kind": "person", "posture": post}
    elif k == 2:
        q, ans = _pick(rng, [f"How many people were {w}{cq}{' ' + tq if tq else ''}?",
                             f"Count the people {w}{cq}{' ' + tq if tq else ''}"]), "count"
        ent = {"var": "A", "kind": "person", "posture": post}
    elif k == 3:
        q, ans = _pick(rng, [f"Show me the {pn}{lk} who was {w}{cq}{' ' + tq if tq else ''}", f"Show everyone{lk} {w}{cq}{' ' + tq if tq else ''}"]), "show"
    else:
        q, ans = f"When was the {pn}{lk} {w}{cq}?", "when"
        p = {"answer": "when", "entities": [ent], "events": [{"var": "e1", "type": "SEEN", "subject": "A"}]}
        if cam:
            p["camera"] = cam
        return q, p, "po_when"
    p = {"answer": ans, "entities": [ent]}
    if tp:
        p["time"] = tp
    if cam:
        p["camera"] = cam
    return q, p, f"po_{ans}"


def f_fall(rng):
    """falls: a FALL event of a person"""
    v = _pick(rng, FALL_PAST)
    look, lf = _look(rng) if rng.random() < 0.35 else ("", {})
    tq, tp = _time(rng) if rng.random() < 0.25 else ("", None)
    cq, cam = _cam(rng)
    pn = _pick(rng, PERSON)
    lk = " " + look if look else ""
    ent = {"var": "A", "kind": "person", **lf}
    evs = [{"var": "e1", "type": "FALL", "subject": "A"}]
    k = rng.randrange(6)
    tid = "fa_collapse" if v == "collapsed" else None
    if k == 0:
        q, ans = _pick(rng, [f"Did anyone{lk} {FALL_BASE[v]}{cq}{' ' + tq if tq else ''}?",
                             f"Did somebody{lk} {FALL_BASE[v]}{cq}{' ' + tq if tq else ''}?",
                             f"Was there a fall{cq}{' ' + tq if tq else ''}?"]), "yesno"
        if q.startswith("Was there a fall"):
            ent = {"var": "A", "kind": "person"}
    elif k == 1:
        q, ans = f"Who {v}{cq}{' ' + tq if tq else ''}?", "who"
        ent = {"var": "A", "kind": "person"}
    elif k == 2:
        q, ans = f"How many people {v}{cq}{' ' + tq if tq else ''}?", "count"
        ent = {"var": "A", "kind": "person"}
    elif k == 3:
        q, ans = _pick(rng, [f"When did the {pn}{lk} {FALL_BASE[v]}{cq}?", f"What time did the {pn}{lk} {FALL_BASE[v]}{cq}?"]), "when"
        tp = None
    elif k == 4:
        q, ans = f"Show me the {pn}{lk} who {v}{cq}{' ' + tq if tq else ''}", "show"
    else:   # the fall as an anchor
        mev = _pick(rng, ["ENTER", "EXIT"])
        q = f"Who {_pick(rng, EV_PERSON[mev])} after the {pn}{lk} {v}?"
        return q, {"answer": "who", "target": "e2", "entities": [ent, {"var": "B", "kind": "person"}],
                   "events": [evs[0], {"var": "e2", "type": mev, "subject": "B"}],
                   "order": [{"event": "e2", "when": "after", "anchor": "e1"}]}, tid or "fa_anchor"
    p = {"answer": ans, "entities": [ent], "events": evs}
    if tp:
        p["time"] = tp
    if cam:
        p["camera"] = cam
    return q, p, tid or f"fa_{ans}"


def f_relation2(rng):
    """relations between two people where neither is described"""
    rel = _pick(rng, list(RELATION))
    words = {"walked_together": ["walked together", "walked side by side", "walked in together", "came in together",
                                 "left together", "walked as a pair"],
             "met": ["met", "met up", "stopped to talk", "talked to each other", "greeted each other"],
             "separated": ["split up", "went separate ways", "parted ways", "separated"],
             "approached": ["approached someone", "walked up to someone", "went up to another person"]}[rel]
    w = _pick(rng, words)
    cq, cam = _cam(rng)
    k = rng.randrange(4)
    ents = [{"var": "A", "kind": "person"}, {"var": "B", "kind": "person"}]
    if k == 0:
        q, ans = _pick(rng, [f"Did anyone {_base_rel(w)}{cq}?", f"Did two people {_base_rel(w)}{cq}?",
                             f"Were there people who {w}{cq}?"]), "yesno"
    elif k == 1:
        q, ans = _pick(rng, [f"Show people who {w}{cq}", f"Show me the people that {w}{cq}"]), "show"
    elif k == 2:
        q, ans = _pick(rng, [f"Who {w}{cq}?", f"Which people {w}{cq}?"]), "who"
    else:
        q, ans = f"How many people {w}{cq}?", "count"
    p = {"answer": ans, "target": "A", "entities": ents, "relations": [{"type": rel, "a": "A", "b": "B"}]}
    if cam:
        p["camera"] = cam
    return q, p, "r2"


_REL_BASE = {"walked together": "walk together", "walked side by side": "walk side by side",
             "walked in together": "walk in together", "came in together": "come in together",
             "left together": "leave together", "walked as a pair": "walk as a pair", "met": "meet", "met up": "meet up",
             "stopped to talk": "stop to talk", "talked to each other": "talk to each other",
             "greeted each other": "greet each other", "split up": "split up", "went separate ways": "go separate ways",
             "parted ways": "part ways", "separated": "separate", "approached someone": "approach someone",
             "walked up to someone": "walk up to someone", "went up to another person": "go up to another person"}


def _base_rel(w: str) -> str:
    return _REL_BASE[w]


def f_max_at_once(rng):
    """the most things in view at the same moment (count_mode max_at_once)"""
    r = rng.random()
    if r < 0.55:
        sing, plur, ef = "person", "people", {"kind": "person"}
    elif r < 0.8:
        canon = _pick(rng, list(VEHICLES))
        sing = _pick(rng, VEHICLES[canon])
        plur, ef = _pl(sing), {"kind": "vehicle", "label": sing}
        if rng.random() < 0.2:
            sing, plur, ef = "vehicle", "vehicles", {"kind": "vehicle"}
    else:
        sing, plur, ef = _animal(rng, 0.4)
        if sing == "wildlife":
            sing, plur = "animal", "animals"
    ph = _pick(rng, MAX_PHRASE)
    tq, tp = _time(rng) if rng.random() < 0.2 else ("", None)
    cq, cam = _cam(rng, 0.25)
    extra, ent = "", {"var": "A", **ef}
    if ef["kind"] == "person" and rng.random() < 0.2:
        post = _pick(rng, ["sitting", "standing", "lying"])
        extra, ent = " " + _pick(rng, POSTURE[post]), {**ent, "posture": post}
    elif ef["kind"] == "vehicle" and rng.random() < 0.75:
        if rng.random() < 0.35:
            extra, ent = " parked", {**ent, "motion": {"stationary": True}}
        else:   # 'moving vehicles': ones that moved at some point (not parked the whole time)
            plur = _pick(rng, ["moving ", "driving "]) + plur
            extra, ent = "", {**ent, "motion": {"stationary": False}}
            if rng.random() < 0.3:
                plur, extra = plur.split(" ", 1)[1], " in motion"
    where = _pick(rng, ["", " in the room", " in view", " in the scene", " there", " on screen"])
    tid = "mx_busiest" if ph in ("at the busiest moment", "at the peak") else "mx"
    q = _pick(rng, [f"How many {plur} were{extra}{where} {ph}{cq}{' ' + tq if tq else ''}?",
                    f"What was the most {plur}{extra}{where} at once{cq}{' ' + tq if tq else ''}?",
                    f"Max number of {plur}{extra} {ph}{cq}{' ' + tq if tq else ''}",
                    f"How many {plur}{extra}{where} {ph}{cq}{' ' + tq if tq else ''}?",
                    f"What is the largest number of {plur}{extra} seen {ph}{cq}{' ' + tq if tq else ''}?"])
    p = {"answer": "count", "count_mode": "max_at_once", "entities": [ent]}
    if tp:
        p["time"] = tp
    if cam:
        p["camera"] = cam
    return q, p, tid


def f_fragment(rng):
    """bare noun phrases typed into a search box -> show"""
    k = rng.randrange(4)
    if k <= 1:
        look, lf = _look(rng)
        pn = _pick(rng, PERSON + ["people", "someone"])
        q = _pick(rng, [f"{pn} {look}", f"{_a(pn) if pn not in ('people', 'someone') else pn} {look}"])
        return q, {"answer": "show", "entities": [{"var": "A", "kind": "person", **lf}]}, "fr_person"
    if k == 2:
        c = _pick(rng, COLORS)
        canon = _pick(rng, list(VEHICLES))
        noun = _pick(rng, VEHICLES[canon])
        q = _pick(rng, [f"{c} {noun}", f"the {c} {noun}", f"{c} {_pl(noun)}"])
        return q, {"answer": "show", "entities": [{"var": "A", "kind": "vehicle", "label": noun, "colors": [c]}]}, "fr_vehicle"
    sing, plur, ef = _animal(rng, 0.3)
    q = _pick(rng, [sing, plur, f"{plur} at night"])
    p = {"answer": "show", "entities": [{"var": "A", **ef}]}
    if q.endswith("at night"):
        p["time"] = {"kind": "day_part", "part": "night"}
    return q, p, "fr_animal"


SPATIAL = ["on the bench", "near the door", "by the window", "at the counter", "next to the car", "in the corner",
           "on the stairs", "behind the desk"]


def f_unsupported2(rng):
    """a supported fact plus a place the memory cannot check (no scene map): the place goes to unsupported"""
    place = _pick(rng, SPATIAL)
    k = rng.randrange(3)
    if k == 0:
        post = _pick(rng, ["sitting", "lying", "bending"])
        q = f"Did someone {_pick(rng, {'sitting': ['sit down', 'sit'], 'lying': ['lie down'], 'bending': ['crouch', 'kneel down']}[post])} {place}?"
        return q, {"answer": "yesno", "entities": [{"var": "A", "kind": "person", "posture": post}], "unsupported": [place]}, "u2_posture"
    if k == 1:
        q = f"Who was standing {place}?"
        return q, {"answer": "who", "entities": [{"var": "A", "kind": "person", "posture": "standing"}], "unsupported": [place]}, "u2_who"
    v = _pick(rng, ["fell", "fell down", "collapsed"])
    return f"Did anyone fall {place}?", {"answer": "yesno", "entities": [{"var": "A", "kind": "person"}],
                                         "events": [{"var": "e1", "type": "FALL", "subject": "A"}], "unsupported": [place]}, "u2_fall"


# ------------------------------------------------------------------------------------------- v5 families
CHANGE = {"SIT_DOWN": {"past": ["sat down", "took a seat", "sat", "sat down on a chair"],
                       "base": ["sit down", "take a seat", "sit", "sit down on a chair"]},
          "STAND_UP": {"past": ["stood up", "got up", "got to their feet", "rose from the seat"],
                       "base": ["stand up", "get up", "get to their feet", "rise from the seat"]},
          "LIE_DOWN": {"past": ["lay down", "lay down on the floor", "lay on the ground"],
                       "base": ["lie down", "lie down on the floor", "lie on the ground"]}}
TIMES_Q = ["How many times did someone {b}?", "How often did someone {b}?", "How many times did a person {b}?"]


def f_posture_change(rng):
    """a posture CHANGE is an event (SIT_DOWN / STAND_UP / LIE_DOWN); 'was sitting' stays a state (f_posture)"""
    ev = _pick(rng, list(CHANGE))
    i = rng.randrange(len(CHANGE[ev]["past"]))
    past, base = CHANGE[ev]["past"][i], CHANGE[ev]["base"][i]
    tq, tp = _time(rng) if rng.random() < 0.3 else ("", None)
    cq, cam = _cam(rng)
    look, lf = _look(rng) if rng.random() < 0.25 else ("", {})
    lk = " " + look if look else ""
    ent = {"var": "A", "kind": "person", **lf}
    evs = [{"var": "e1", "type": ev, "subject": "A"}]
    k = rng.randrange(7)
    extra = {}
    if k == 0:
        q, ans = _pick(rng, [f"Did the person{lk} {base}{cq}{' ' + tq if tq else ''}?", f"Did anyone{lk} {base}{cq}{' ' + tq if tq else ''}?",
                             f"Did somebody{lk} {base}{cq}{' ' + tq if tq else ''}?",
                             f"Is there a moment when someone{lk} {_third(base)}{cq}{' ' + tq if tq else ''}?"]), "yesno"
    elif k == 1:
        q, ans = _pick(rng, [f"When did someone first {base}{cq}?", f"At what time did someone {base} for the first time{cq}?",
                             f"What time did the first person {base}{cq}?"]), "when"
        extra, tp = {"ordinal": {"of": "e1", "n": 1}}, None
        ent = {"var": "A", "kind": "person"}
    elif k == 2:
        q, ans = _pick(rng, [f"When did the {_pick(rng, PERSON)}{lk} {base}{cq}?", f"At what moment did the person{lk} {base}{cq}?"]), "when"
        tp = None
    elif k == 3:
        q, ans = _pick(rng, TIMES_Q).format(b=base + cq + (" " + tq if tq else "")), "count"
        ent = {"var": "A", "kind": "person"}
    elif k == 4:
        q, ans = f"Who {past}{cq}{' ' + tq if tq else ''}?", "who"
        ent = {"var": "A", "kind": "person"}
    elif k == 5:
        q, ans = _pick(rng, [f"Show me when someone{lk} {past}{cq}", f"Show me the {_pick(rng, PERSON)}{lk} who {past}{cq}"]), "show"
        tp = None
    else:
        q, ans = f"When did someone last {base}{cq}?", "when"
        extra, tp = {"ordinal": {"of": "e1", "n": -1}}, None
        ent = {"var": "A", "kind": "person"}
    p = {"answer": ans, "entities": [ent], "events": evs, **extra}
    if tp:
        p["time"] = tp
    if cam:
        p["camera"] = cam
    return q, p, f"pc_{ans}"


def _third(base: str) -> str:
    """'sit down' -> 'sits down'"""
    w, _, rest = base.partition(" ")
    w = {"go": "goes", "do": "does", "pass": "passes", "lie": "lies"}.get(w, w + "s")
    return (w + " " + rest).strip()


VSTOP = {"STOP": {"past": ["stopped", "parked", "pulled up", "came to a stop", "halted"],
                  "base": ["stop", "park", "pull up", "come to a stop", "halt"]},
         "START": {"past": ["started moving", "drove off", "pulled away", "pulled out", "set off"],
                   "base": ["start moving", "drive off", "pull away", "pull out", "set off"]}}


def f_vehicle_stop_start(rng):
    """vehicle STOP / START events (turns, U-turns and reversing are not in the memory: unsupported)"""
    ev = _pick(rng, list(VSTOP))
    i = rng.randrange(len(VSTOP[ev]["past"]))
    past, base = VSTOP[ev]["past"][i], VSTOP[ev]["base"][i]
    if rng.random() < 0.5:
        noun, ent = "vehicle", {"var": "A", "kind": "vehicle"}
    else:
        canon = _pick(rng, list(VEHICLES))
        noun = _pick(rng, VEHICLES[canon])
        ent = {"var": "A", "kind": "vehicle", "label": noun}
    tq, tp = _time(rng) if rng.random() < 0.3 else ("", None)
    cq, cam = _cam(rng)
    evs = [{"var": "e1", "type": ev, "subject": "A"}]
    extra = {}
    k = rng.randrange(6)
    if k == 0:
        q, ans = _pick(rng, [f"Did any {noun} {base}{cq}{' ' + tq if tq else ''}?", f"Did {_a(noun)} {base}{cq}{' ' + tq if tq else ''}?",
                             f"Is there a moment when {_a(noun)} {_third(base)}{cq}?"]), "yesno"
        if "moment" in q:
            tp = None
    elif k == 1:
        q, ans = _pick(rng, [f"When did {_a(noun)} first {base}{cq}?", f"At what time did {_a(noun)} {base} for the first time{cq}?",
                             f"When did the first {noun} {base}{cq}?"]), "when"
        extra, tp = {"ordinal": {"of": "e1", "n": 1}}, None
    elif k == 2:
        q, ans = _pick(rng, [f"How many times did {_a(noun)} {base}{cq}{' ' + tq if tq else ''}?",
                             f"How often did {_pl(noun) if rng.random() < 0.5 else _a(noun)} {base}{cq}{' ' + tq if tq else ''}?"]), "count"
    elif k == 3:
        q, ans = f"When did the {noun} {base}{cq}?", "when"
        tp = None
    elif k == 4:
        q, ans = f"Show me the {_pl(noun)} that {past}{cq}{' ' + tq if tq else ''}", "show"
    else:
        q, ans = f"How many {_pl(noun)} {past}{cq}{' ' + tq if tq else ''}?", "count"
    p = {"answer": ans, "entities": [ent], "events": evs, **extra}
    if tp:
        p["time"] = tp
    if cam:
        p["camera"] = cam
    return q, p, f"vs_{ans}"


DOOR_IN = ["come in through a door", "come in through the gate", "come in through a door or gate", "walk in through the entrance",
           "enter through the front door", "walk into the shop", "go into the shop", "come in through the doorway",
           "enter the building"]
DOOR_OUT = ["leave through a door", "leave through the gate", "leave through a door or gate", "go out through the entrance",
            "exit through the front door", "come out of the shop", "walk out of the shop", "go out through the doorway",
            "leave the building"]
DOOR_ACT = {"open a door": "opened a door", "close a door": "closed a door", "open the gate": "opened the gate",
            "close the gate": "closed the gate", "open the front door": "opened the front door",
            "shut the door": "shut the door"}


def _in_past(base: str) -> str:
    w, _, rest = base.partition(" ")
    w = {"come": "came", "walk": "walked", "enter": "entered", "go": "went", "leave": "left", "exit": "exited"}[w]
    return w + " " + rest


def f_door(rng):
    """crossings through a door / gate / entrance / shop door: ENTER / EXIT with via = door. Opening or closing a door
    is not stored: a crossing at a door (ANY, via door) stands in for it."""
    tq, tp = _time(rng) if rng.random() < 0.3 else ("", None)
    cq, cam = _cam(rng)
    r = rng.random()
    if r < 0.8:
        typ = "ENTER" if rng.random() < 0.5 else "EXIT"
        base = _pick(rng, DOOR_IN if typ == "ENTER" else DOOR_OUT)
        past = _in_past(base)
        tid = "do_cross"
    else:
        typ = "ANY"
        base = _pick(rng, list(DOOR_ACT))
        past = DOOR_ACT[base]
        tid = "do_openclose"
    ent = {"var": "A", "kind": "person"}
    evs = [{"var": "e1", "type": typ, "subject": "A", "via": "door"}]
    extra = {}
    k = rng.randrange(5)
    if k == 0:
        q, ans = _pick(rng, [f"Did anyone {base}{cq}{' ' + tq if tq else ''}?", f"Did someone {base}{cq}{' ' + tq if tq else ''}?",
                             f"Is there a moment when someone {_third(base)}{cq}?"]), "yesno"
        if "moment" in q:
            tp = None
    elif k == 1:
        q, ans = _pick(rng, [f"When did someone first {base}{cq}?", f"At what time did someone {base} for the first time{cq}?"]), "when"
        extra, tp = {"ordinal": {"of": "e1", "n": 1}}, None
    elif k == 2:
        q, ans = _pick(rng, TIMES_Q).format(b=base + cq + (" " + tq if tq else "")), "count"
    elif k == 3:
        q, ans = f"Who {past}{cq}{' ' + tq if tq else ''}?", "who"
    else:
        look, lf = _look(rng)
        q, ans = f"When did the {_pick(rng, PERSON)} {look} {base}{cq}?", "when"
        ent, tp = {"var": "A", "kind": "person", **lf}, None
    p = {"answer": ans, "entities": [ent], "events": evs, **extra}
    if tp:
        p["time"] = tp
    if cam:
        p["camera"] = cam
    return q, p, tid


def f_cyclist(rng):
    """cyclists are bicycles (kind vehicle), never running people"""
    tq, tp = _time(rng) if rng.random() < 0.3 else ("", None)
    cq, cam = _cam(rng)
    ent = {"var": "A", "kind": "vehicle", "label": "bicycle"}
    k = rng.randrange(5)
    extra = {}
    if k == 0:
        q, ans = _pick(rng, [f"Did a cyclist ride through{cq}{' ' + tq if tq else ''}?", f"Did anyone ride a bicycle{cq}{' ' + tq if tq else ''}?",
                             f"Was there someone on a bike{cq}{' ' + tq if tq else ''}?", f"Did any bicycle ride through the scene{cq}{' ' + tq if tq else ''}?"]), "yesno"
    elif k == 1:
        q, ans = _pick(rng, [f"How many cyclists rode through{cq}{' ' + tq if tq else ''}?", f"How many bicycles went by{cq}{' ' + tq if tq else ''}?",
                             f"How many people rode bikes through{cq}{' ' + tq if tq else ''}?"]), "count"
    elif k == 2:
        q, ans = _pick(rng, [f"When did the first cyclist ride through{cq}?", f"When did the first bike come by{cq}?"]), "when"
        extra, tp = {"ordinal": {"of": "A", "n": 1}}, None
    elif k == 3:
        q, ans = _pick(rng, [f"Show me the cyclists{cq}{' ' + tq if tq else ''}", f"Show me anyone riding a bicycle{cq}{' ' + tq if tq else ''}"]), "show"
    else:
        q, ans = f"Did a cyclist ride {_pick(rng, ['toward the camera', 'away from the camera', 'to the left', 'to the right'])}{cq}?", "yesno"
        h = {"toward the camera": "toward_camera", "away from the camera": "away_from_camera", "to the left": "left",
             "to the right": "right"}[re.search(r"ride (.*?)(?: on| in|\?|$)", q).group(1)]
        ent, tp = {**ent, "motion": {"heading": h}}, None
    p = {"answer": ans, "entities": [ent], **extra}
    if tp:
        p["time"] = tp
    if cam:
        p["camera"] = cam
    return q, p, "cy"


LINGER = ["linger", "hang around for a while", "loiter"]
PAUSE = ["stand still for a while", "stop walking", "pause", "stay in one spot for a while", "come to a stop"]
PLACES = ["in front of the shop window", "at the counter", "near the door", "by the entrance", "at the bus stop"]


def f_linger(rng):
    """standing still / stopping somewhere = LOITER (the place itself is not stored: unsupported)"""
    cq, cam = _cam(rng)
    place = _pick(rng, PLACES) if rng.random() < 0.5 else None
    pause = place is not None or rng.random() < 0.6       # stop / stand still / pause: a person STOP (a pause)
    base = (_pick(rng, ["stop", "stand", "wait", "pause"]) + " " + place) if place else _pick(rng, PAUSE if pause else LINGER)
    ent = {"var": "A", "kind": "person"}
    evs = [{"var": "e1", "type": "STOP" if pause else "LOITER", "subject": "A"}]
    k = rng.randrange(3)
    extra = {}
    if k == 0:
        q, ans = _pick(rng, [f"Did anyone {base}{cq}?", f"Is there a moment when someone {_third(base)}{cq}?"]), "yesno"
    elif k == 1:
        q, ans = _pick(rng, [f"When did someone first {base}{cq}?", f"At what time did someone {base} for the first time{cq}?"]), "when"
        extra = {"ordinal": {"of": "e1", "n": 1}}
    else:
        q, ans = f"How many people {base.replace('stand ', 'stood ').replace('stop ', 'stopped ').replace('wait ', 'waited ').replace('stay ', 'stayed ').replace('linger', 'lingered').replace('hang ', 'hung ').replace('pause', 'paused').replace('loiter', 'loitered').replace('come to', 'came to')}{cq}?", "count"
    p = {"answer": ans, "entities": [ent], "events": evs, **extra}
    if place:
        p["unsupported"] = [place]
    if cam:
        p["camera"] = cam
    return q, p, "li"


def f_people_count(rng):
    """total vs at most at once vs at one moment"""
    cq, cam = _cam(rng, 0.2)
    k = _pick(rng, [0, 1, 3])      # "was the place ever empty" is not expressible: not taught (it would answer yes)
    if k == 0:
        q = _pick(rng, ["How many people were there in total?", "How many people appear in the video?",
                        "How many different people walked through?", "How many people showed up altogether?",
                        "In total, how many people were seen?"])
        p = {"answer": "count", "entities": [{"var": "A", "kind": "person"}]}
        q = q[:-1] + cq + "?" if cq else q
    elif k == 1:
        h, m, sec = rng.randrange(7, 22), rng.randrange(60), rng.randrange(60)
        clock = f"{h:02d}:{m:02d}:{sec:02d}" if rng.random() < 0.6 else f"{h:02d}:{m:02d}"
        q = _pick(rng, [f"How many people were visible at {clock}{cq}?", f"How many people were in view at {clock}{cq}?",
                        f"At {clock}, how many people could be seen{cq}?"])
        full = clock if clock.count(":") == 2 else clock + ":00"
        p = {"answer": "count", "entities": [{"var": "A", "kind": "person"}], "time": {"kind": "clock", "start": full, "end": full}}
    elif k == 2:
        q = _pick(rng, ["Was there ever a moment with nobody in view?", "Was the place ever empty?", "Was there a time when no one was there?"])
        q = q[:-1] + cq + "?" if cq else q
        p = {"answer": "yesno", "count_mode": "max_at_once", "entities": [{"var": "A", "kind": "person"}],
             "unsupported": ["a moment with nobody in view"]}
    else:
        q = _pick(rng, ["Did any people appear?", "Was anyone in the video?", "Did anybody show up at all?"])
        q = q[:-1] + cq + "?" if cq else q
        p = {"answer": "yesno", "entities": [{"var": "A", "kind": "person"}]}
    if cam:
        p["camera"] = cam
    return q, p, "pp"


NOT_STORED = {  # actions with no event in the memory -> checkable = false (answer: cannot tell)
    "vehicle": [],   # reversing is an event now (REVERSE)
    "person": [("open a vehicle door", "opened a vehicle door"), ("close a car door", "closed a car door"),
               ("open the car trunk", "opened the car trunk"), ("close the trunk", "closed the trunk"),
               ("load something into a vehicle", "loaded something into a vehicle"),
               ("unload something from a car", "unloaded something from a car"),
               ("hand an object to another person", "handed an object to another person"),
               ("pass something to someone", "passed something to someone")]}


def f_not_stored(rng):
    """the memory has no event for the main action: never a stand-in, the answer is 'cannot tell'"""
    kind = "vehicle" if NOT_STORED["vehicle"] and rng.random() < 0.45 else "person"
    base, past = _pick(rng, NOT_STORED[kind])
    if kind == "vehicle":
        noun = _pick(rng, ["vehicle", "car", "truck", "bus", "van"])
        subj, ent = (f"any {noun}", f"{_a(noun)}"), {"var": "A", "kind": "vehicle", **({} if noun == "vehicle" else {"label": noun})}
    else:
        subj, ent = ("anyone", "someone"), {"var": "A", "kind": "person"}
    tq, tp = _time(rng) if rng.random() < 0.25 else ("", None)
    k = rng.randrange(4)
    if k == 0:
        q, ans = _pick(rng, [f"Did {subj[0]} {base}{' ' + tq if tq else ''}?", f"Is there a moment when {subj[1]} {_third(base)}?"]), "yesno"
        tp = None if "moment" in q else tp
    elif k == 1:
        q, ans = _pick(rng, [f"When did {subj[1]} first {base}?", f"At what time did {subj[1]} {base} for the first time?"]), "when"
        tp = None
    elif k == 2:
        q, ans = _pick(rng, [f"How many times did {subj[1]} {base}{' ' + tq if tq else ''}?", f"How often did {subj[1]} {base}?"]), "count"
        tp = None if "often" in q else tp
    else:
        q, ans = f"Who {past}?" if kind == "person" else f"Show me the {noun} that {past}", "who" if kind == "person" else "show"
        tp = None
    p = {"answer": ans, "checkable": False, "entities": [ent], "unsupported": [base]}
    if tp:
        p["time"] = tp
    return q, p, "ns"


TURNS = {"TURN_LEFT": [("turn left", "turned left"), ("take a left", "took a left"), ("make a left turn", "made a left turn")],
         "TURN_RIGHT": [("turn right", "turned right"), ("take a right", "took a right"), ("make a right turn", "made a right turn")],
         "U_TURN": [("make a U-turn", "made a U-turn"), ("do a U-turn", "did a U-turn"), ("turn around", "turned around")],
         "REVERSE": [("reverse", "reversed"), ("back up", "backed up"), ("back out", "backed out"),
                     ("reverse into a space", "reversed into a space")]}


def f_vehicle_turn(rng):
    """vehicle turns (driver's point of view): TURN_LEFT / TURN_RIGHT / U_TURN events"""
    ev = _pick(rng, list(TURNS))
    base, past = _pick(rng, TURNS[ev])
    if rng.random() < 0.55:
        noun, ent = "vehicle", {"var": "A", "kind": "vehicle"}
    else:
        canon = _pick(rng, ["car", "truck", "bus", "motorcycle"])
        noun = _pick(rng, VEHICLES[canon])
        ent = {"var": "A", "kind": "vehicle", "label": noun}
    tq, tp = _time(rng) if rng.random() < 0.3 else ("", None)
    evs = [{"var": "e1", "type": ev, "subject": "A"}]
    extra = {}
    k = rng.randrange(6)
    if k == 0:
        q, ans = _pick(rng, [f"Did any {noun} {base}{' ' + tq if tq else ''}?", f"Did {_a(noun)} {base}{' ' + tq if tq else ''}?",
                             f"Is there a moment when {_a(noun)} {_third(base)}?"]), "yesno"
        tp = None if "moment" in q else tp
    elif k == 1:
        q, ans = _pick(rng, [f"When did {_a(noun)} first {base}?", f"At what time did {_a(noun)} {base} for the first time?"]), "when"
        extra, tp = {"ordinal": {"of": "e1", "n": 1}}, None
    elif k == 2:
        q, ans = _pick(rng, [f"How many times did {_a(noun)} {base}{' ' + tq if tq else ''}?", f"How often did {_pl(noun)} {base}?"]), "count"
        tp = None if "often" in q else tp
    elif k == 3:
        q, ans = f"How many {_pl(noun)} {past}{' ' + tq if tq else ''}?", "count"
    elif k == 4:
        q, ans = f"Show me the {_pl(noun)} that {past}{' ' + tq if tq else ''}", "show"
    else:
        q, ans = f"When did the {noun} {base}?", "when"
        tp = None
    p = {"answer": ans, "entities": [ent], "events": evs, **extra}
    if tp:
        p["time"] = tp
    return q, p, "vt"


GET = {"GET_IN": [("get into a car", "got into a car"), ("get into a vehicle", "got into a vehicle"), ("get in a van", "got in a van"),
                  ("climb into a truck", "climbed into a truck"), ("get on the bus", "got on the bus"), ("board the bus", "boarded the bus")],
       "GET_OUT": [("get out of a vehicle", "got out of a vehicle"), ("get out of the car", "got out of the car"),
                   ("step out of a van", "stepped out of a van"), ("get off the bus", "got off the bus"),
                   ("climb out of a truck", "climbed out of a truck")]}


def f_get_in_out(rng):
    """a person got into / out of a vehicle: GET_IN / GET_OUT events of the person"""
    ev = _pick(rng, list(GET))
    base, past = _pick(rng, GET[ev])
    look, lf = _look(rng) if rng.random() < 0.25 else ("", {})
    lk = " " + look if look else ""
    tq, tp = _time(rng) if rng.random() < 0.3 else ("", None)
    ent = {"var": "A", "kind": "person", **lf}
    evs = [{"var": "e1", "type": ev, "subject": "A"}]
    extra = {}
    k = rng.randrange(5)
    if k == 0:
        q, ans = _pick(rng, [f"Did anyone{lk} {base}{' ' + tq if tq else ''}?", f"Did somebody{lk} {base}{' ' + tq if tq else ''}?",
                             f"Is there a moment when someone{lk} {_third(base)}?"]), "yesno"
        tp = None if "moment" in q else tp
    elif k == 1:
        q, ans = _pick(rng, [f"When did someone first {base}?", f"At what time did someone {base} for the first time?"]), "when"
        extra, tp, ent = {"ordinal": {"of": "e1", "n": 1}}, None, {"var": "A", "kind": "person"}
    elif k == 2:
        q, ans = _pick(rng, [f"How many times did someone {base}{' ' + tq if tq else ''}?", f"How often did someone {base}?",
                             f"How many people {past}{' ' + tq if tq else ''}?"]), "count"
        tp, ent = (None if "often" in q else tp), {"var": "A", "kind": "person"}
    elif k == 3:
        q, ans = f"Who {past}{' ' + tq if tq else ''}?", "who"
        ent = {"var": "A", "kind": "person"}
    else:
        q, ans = f"When did the {_pick(rng, PERSON)}{lk} {base}?", "when"
        tp = None
    p = {"answer": ans, "entities": [ent], "events": evs, **extra}
    if tp:
        p["time"] = tp
    return q, p, "gi"


GENERIC_OBJ = ["an object", "something", "an item", "a thing", "anything"]
OBJ_ACT = {"DISAPPEAR": [("pick up", "picked up"), ("take", "took"), ("grab", "grabbed"), ("pick up", "picked up")],
           "APPEAR": [("put {o} down", "put {o} down"), ("set {o} down", "set {o} down"), ("place", "placed"), ("drop off", "dropped off"),
                      ("leave", "left")],
           "MOVE": [("move", "moved")]}


def f_object_generic(rng):
    """'did anyone pick up an object / put something down': the OBJECT is the subject; a plain 'anyone' is not an
    entity (the memory often has no actor for an object event); a described person is the actor"""
    ev = _pick(rng, ["DISAPPEAR", "DISAPPEAR", "APPEAR", "APPEAR", "MOVE"])
    o = _pick(rng, GENERIC_OBJ)
    base, past = _pick(rng, OBJ_ACT[ev])
    if "{o}" in base:
        base, past = base.format(o=o), past.format(o=o)
    else:
        base, past = f"{base} {o}", f"{past} {o}"
    tq, tp = _time(rng) if rng.random() < 0.3 else ("", None)
    obj = {"var": "A", "kind": "object"}
    evs = [{"var": "e1", "type": ev, "subject": "A"}]
    ents, extra = [obj], {}
    k = rng.randrange(6)
    if k == 0:
        q, ans = _pick(rng, [f"Did anyone {base}{' ' + tq if tq else ''}?", f"Did someone {base}{' ' + tq if tq else ''}?",
                             f"Is there a moment when someone {_third(base)}?"]), "yesno"
        tp = None if "moment" in q else tp
    elif k == 1:
        q, ans = _pick(rng, [f"When did someone first {base}?", f"At what time did someone {base} for the first time?"]), "when"
        extra, tp = {"ordinal": {"of": "e1", "n": 1}}, None
    elif k == 2:
        q, ans = _pick(rng, [f"How many times did someone {base}{' ' + tq if tq else ''}?", f"How often did someone {base}?"]), "count"
        tp = None if "often" in q else tp
    elif k == 3:
        q, ans = f"Who {past}{' ' + tq if tq else ''}?", "who"
        ents, evs = [obj, {"var": "B", "kind": "person"}], [{"var": "e1", "type": ev, "subject": "A", "actor": "B"}]
    elif k == 4:
        look, lf = _look(rng)
        q, ans = f"Did the {_pick(rng, PERSON)} {look} {base}?", "yesno"
        ents, evs, tp = [obj, {"var": "B", "kind": "person", **lf}], [{"var": "e1", "type": ev, "subject": "A", "actor": "B"}], None
    else:
        q, ans = f"When did someone {base}?", "when"
        tp = None
    p = {"answer": ans, "entities": ents, "events": evs, **extra}
    if tp:
        p["time"] = tp
    return q, p, "og"


FAMILIES: Dict[str, Family] = {"person_event": f_person_event, "object_who": f_object_who, "anchor": f_anchor,
                               "during": f_during, "relative": f_relative, "motion": f_motion, "relation": f_relation,
                               "mover": f_mover, "unsupported": f_unsupported, "search": f_search,
                               "ordinal": f_ordinal, "loiter": f_loiter, "abandon": f_abandon,
                               "person_anchor": f_person_anchor, "where": f_where, "what_did": f_what_did,
                               "list_which": f_list_which, "come_back": f_come_back, "motion2": f_motion2,
                               # v3
                               "animal": f_animal, "posture": f_posture, "fall": f_fall, "relation2": f_relation2,
                               "max_at_once": f_max_at_once, "fragment": f_fragment, "unsupported2": f_unsupported2,
                               # v5
                               "posture_change": f_posture_change, "vehicle_stop_start": f_vehicle_stop_start,
                               "door": f_door, "cyclist": f_cyclist, "linger": f_linger, "people_count": f_people_count,
                               "not_stored": f_not_stored,
                               # v6
                               "vehicle_turn": f_vehicle_turn, "get_in_out": f_get_in_out, "object_generic": f_object_generic}
# v3 families are drawn twice as often (new capabilities, more surface variety)
WEIGHTS = {"unsupported": 1.6, "vehicle_turn": 1.5, "get_in_out": 1.5, "object_generic": 2.0, "not_stored": 1.2, "posture_change": 2.5, "vehicle_stop_start": 2.0, "door": 2.5, "cyclist": 1.0, "linger": 1.0, "people_count": 1.2,
           "animal": 2.0, "posture": 1.5, "fall": 1.5, "relation2": 1.5, "max_at_once": 1.5, "fragment": 1.0,
           "unsupported2": 0.7}
TEST_ONLY_TEMPLATES = {"pe_ordinal", "re_run_apart", "un_object_actor", "mo_vehicle_fast", "fa_collapse", "mx_busiest"}


def sample(rng: random.Random) -> Tuple[str, Program, str, str]:
    names = list(FAMILIES)
    fam = rng.choices(names, weights=[WEIGHTS.get(f, 1.0) for f in names])[0]
    q, p, tid = FAMILIES[fam](rng)
    q = casual(q, rng)
    prog = normalise(Program.model_validate(p))
    return q, prog, fam, tid


def _norm_q(q: str) -> str:
    return " ".join(q.lower().replace("?", "").split())


def generate(n: int, seed: int = 0) -> Dict[str, List[dict]]:
    """-> {"train": [...], "val": [...], "test": [...]} with question, program (dict), family, template."""
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    seen = set()
    here = os.path.dirname(os.path.abspath(__file__))
    root = _paths.ROOT
    held = [os.path.join(root, "data", "qlang", h) for h in ("handwritten.jsonl", "handwritten2.jsonl", "handwritten3.jsonl")]
    held += [os.path.join(root, "benchmark", "data", f) for f in ("questions.jsonl", "questions_hard.jsonl", "excluded.jsonl", "paraphrases.jsonl")]
    for fp in held:   # never train on test questions (hand-written sets, the end-to-end benchmark and its rewrites)
        if os.path.exists(fp):
            for l in open(fp):
                d = json.loads(l) if l.strip() else {}
                text = d.get("question") or d.get("paraphrase")      # benchmark rewrites store 'paraphrase'
                if text:
                    seen.add(_norm_q(text))
    tries = 0
    while sum(len(v) for v in out.values()) < n and tries < 50 * n:
        tries += 1
        q, p, fam, tid = sample(rng)
        if _norm_q(q) in seen:
            continue
        seen.add(_norm_q(q))
        rec = {"question": q, "program": p.model_dump(exclude_none=True, exclude_defaults=True), "family": fam,
               "template": tid}
        words = set(q.lower().replace("?", "").split())
        held = any(w in q.lower() for w in HELD_OUT_WORDS if " " in w) or bool(words & HELD_OUT_WORDS)
        if tid in TEST_ONLY_TEMPLATES or held:
            out["test"].append(rec)
        elif rng.random() < 0.1:
            out["val"].append(rec)
        else:
            out["train"].append(rec)
    return out


def to_chat(rec: dict, system: str) -> dict:
    """SFT example in chat format (the assistant turn is the search_memory arguments)."""
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": rec["question"]},
                         {"role": "assistant", "content": json.dumps(rec["program"], separators=(",", ":"))}]}


def main():
    from . import SYSTEM_PROMPT, tool_definition

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(_paths.DATA, "qlang"))
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = generate(args.n, args.seed)
    for split, recs in data.items():
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(args.out, f"{split}_chat.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(to_chat(r, SYSTEM_PROMPT)) + "\n")
    json.dump(tool_definition(), open(os.path.join(args.out, "tool.json"), "w"), indent=1)
    print({k: len(v) for k, v in data.items()}, "->", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
