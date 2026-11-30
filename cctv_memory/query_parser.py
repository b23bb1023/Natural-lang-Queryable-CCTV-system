"""Natural-language question -> structured query.

Deterministic, offline, rule-based semantic parser. It recognises
  * question type      when / who / how many / where / what happened / yes-no / show
  * event type         disappear, appear/placed, enter, exit, move, abandon, loiter, presence
  * subject            person words or object nouns (with synonyms -> canonical label)
  * appearance         colours and free-text attributes ("in a red shirt", "carrying a box")
  * time constraints   clock times ("after 5 PM", "between 17:00 and 17:30", "at 5:15:20 pm"),
                       video-relative times ("in the first 30 seconds", "after 1 minute"),
                       "in the last 10 minutes", parts of the day
  * temporal anchors   "after the laptop disappeared", "when the bag was left", "before X entered"
                       -> a nested query whose result constrains the main one
  * ordinals           first, second, ..., last, latest
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

EVENT_LEXICON = [
    # (regex, event type, subject-dependent?)  order matters: more specific first
    (r"\b(left (it )?behind|unattended|abandon(ed|s)?)\b", "ABANDON"),
    (r"\b(picked up|pick(s|ed)? up|pickup|took|take[ns]?|taking|stole|stolen|steal(s|ing)?|grab(bed|s)?|"
     r"removed?|removing|disappear(ed|s|ing)?|vanish(ed|es)?|go(ne|es)? missing|went missing|missing|gone|lost)\b",
     "DISAPPEAR"),
    (r"\b(mov(ed|es|e|ing)|relocated?|shifted)\b", "MOVE"),
    (r"\b(plac(ed|es|e|ing)|put( down)?|dropp?(ed|s)?|brought|bring(s)?|set down|deposit(ed)?)\b", "APPEAR"),
    (r"\b(enter(ed|s|ing)?|c(a|o)me in(to)?|com(es|ing) in|arriv(ed|es|e|ing)|walk(ed|s)? in(to)?|"
     r"got in|get in|show(ed)? up)\b", "ENTER"),
    (r"\b(exit(ed|s|ing)?|went out|go(es)? out|walk(ed|s)? out|depart(ed|s)?|leav(e|es|ing))\b", "EXIT"),
    (r"\b(loiter(ed|ing|s)?|linger(ed|ing)?|hang(ing)? around|stay(ed)? (for )?(a )?long)\b", "LOITER"),
    (r"\b(appear(ed|s)?|seen|visible)\b", "APPEAR_OR_ENTER"),
    (r"\bleft\b", "LEFT"),   # resolved by subject: person -> EXIT, object -> APPEAR
]

PERSON_WORDS = r"\b(who|whom|whose|person|persons|people|someone|somebody|anyone|anybody|man|men|woman|women|" \
               r"guy|guys|visitor|visitors|intruder|thief|individual|individuals|he|she|they|staff)\b"

OBJECT_SYNONYMS = {
    "laptop": ["laptop", "macbook", "notebook computer", "computer"],
    "bag": ["bag", "backpack", "rucksack", "handbag", "purse", "suitcase", "luggage", "briefcase", "satchel",
            "baggage"],
    "phone": ["phone", "mobile", "cellphone", "cell phone", "smartphone", "iphone"],
    "bottle": ["bottle", "water bottle", "flask"],
    "cup": ["cup", "mug", "glass"],
    "box": ["box", "package", "parcel", "carton"],
    "book": ["book", "notebook"],
    "umbrella": ["umbrella"],
    "keyboard": ["keyboard"],
    "mouse": ["mouse"],
    "chair": ["chair"],
    "jacket": ["jacket", "coat"],
    "object": ["object", "item", "thing", "something", "anything", "objects", "items", "things"],
}
# things that move by themselves (ENTER / EXIT like people). Non-COCO animals map to the COCO class a
# detector reports for them (a fox or wolf is detected as a dog, a lynx as a cat).
MOVER_SYNONYMS = {
    "car": ["car", "sedan", "taxi", "suv", "van", "jeep"],
    "truck": ["truck", "lorry", "pickup truck"],
    "bus": ["bus", "buses", "coach"],
    "motorcycle": ["motorcycle", "motorbike", "scooter", "moped"],
    "bicycle": ["bicycle", "bike", "cyclist", "bicyclist"],
    "vehicle": ["vehicle", "automobile"],
    "dog": ["dog", "puppy", "fox", "foxes", "wolf", "wolves", "coyote"],
    "cat": ["cat", "kitten", "lynx", "bobcat", "cougar"],
    "bird": ["bird", "goose", "geese", "pigeon", "duck", "crow", "seagull"],
    "horse": ["horse", "pony"],
    "sheep": ["sheep"],
    "cow": ["cow", "cattle"],
    "bear": ["bear"],
    "animal": ["animal", "pet", "wildlife", "creature", "deer", "weasel", "raccoon", "squirrel"],
}
CLOTHING = r"(?:t-?shirt|shirt|top|blouse|jacket|coat|hoodie|sweater|jumper|dress|skirt|pants|trousers|jeans|" \
           r"shorts|hat|cap|uniform|vest|scarf|shoes|suit|clothes)"
ARTICLES = r"(?:the|a|an|his|her|their|my|that|this|its)"
COLOR_WORDS = ["black", "white", "gray", "grey", "red", "orange", "yellow", "green", "cyan", "blue", "purple",
               "pink", "brown", "dark", "light"]
ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
            "fifth": 5, "5th": 5, "sixth": 6, "6th": 6, "last": -1, "latest": -1, "most recent": -1,
            "final": -1, "earliest": 1}
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "a": 1, "an": 1,
             "few": 3, "couple": 2}
RELATIONS = r"(after|before|since|until|till|when|while|whilst|during|once|as soon as|right after|just after|" \
            r"right before|just before|at the time)"


@dataclass
class TimeExpr:
    kind: str                     # 'clock' (seconds since midnight) | 'video' (seconds since start) | 'last'
    lo: Optional[float] = None
    hi: Optional[float] = None
    ampm_free: bool = False       # "at 5 o'clock": could be 05:00 or 17:00, the engine picks the one in the video


@dataclass
class ParsedQuery:
    raw: str
    qtype: str = "when"           # when | who | count | where | what | yesno | show | search
    events: List[str] = field(default_factory=list)
    subject: Optional[str] = None  # 'person' | object / vehicle / animal label | None
    colors: List[str] = field(default_factory=list)          # appearance of the person involved
    subject_colors: List[str] = field(default_factory=list)  # colour of the object / vehicle / animal asked about
    attribute: Optional[str] = None
    rel: Optional["ParsedQuery"] = None  # "the person who took the bag": only persons involved in rel's events
    time: Optional[TimeExpr] = None
    anchor: Optional["ParsedQuery"] = None
    relation: Optional[str] = None  # after | before | during
    ordinal: Optional[int] = None
    entity_ref: Optional[int] = None
    presence: bool = False        # "who was in the room", "how many people were there"
    seen: bool = False            # "when was the dog seen": the entity's time in view, not an ENTER event
    last_seen: bool = False
    first_seen: bool = False
    video: Optional[str] = None

    def describe(self) -> str:
        d = {k: v for k, v in self.__dict__.items() if v not in (None, [], False) and k != "raw"}
        if self.anchor is not None:
            d["anchor"] = self.anchor.describe()
        if self.rel is not None:
            d["rel"] = self.rel.describe()
        return str(d)


def subject_kind(subject: Optional[str]) -> Optional[str]:
    """'person' | 'vehicle' | 'animal' | 'object' | None."""
    if subject is None:
        return None
    if subject == "person":
        return "person"
    if subject in MOVER_SYNONYMS:
        return "animal" if subject in ("dog", "cat", "bird", "horse", "sheep", "cow", "bear", "animal") \
            else "vehicle"
    return "object"


def _moves_itself(subject: Optional[str]) -> bool:
    return subject_kind(subject) in (None, "person", "vehicle", "animal")


# ------------------------------------------------------------------------------------------
# time parsing
# ------------------------------------------------------------------------------------------
_CLOCK = r"(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?"


def _clock_to_sec(h, m, s, ampm) -> Optional[float]:
    h = int(h)
    m = int(m) if m else 0
    s = int(s) if s else 0
    if ampm:
        a = ampm.replace(".", "").lower()
        if a == "pm" and h < 12:
            h += 12
        if a == "am" and h == 12:
            h = 0
    if h > 23 or m > 59 or s > 59:
        return None
    return h * 3600 + m * 60 + s


def _num(tok: str) -> Optional[float]:
    tok = tok.lower()
    if tok in NUM_WORDS:
        return float(NUM_WORDS[tok])
    try:
        return float(tok)
    except ValueError:
        return None


_UNIT = {"s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1, "min": 60, "mins": 60, "minute": 60,
         "minutes": 60, "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600}


def parse_time(text: str) -> Tuple[Optional[TimeExpr], str]:
    """Extract one time constraint and return it with the remaining text."""
    t = text
    # durations: "in the last 10 minutes", "in the first 30 seconds", "after 2 minutes (into the video)"
    m = re.search(r"\b(in|during|within|over) the (last|past|first) (?:(\w+) )?(seconds?|secs?|minutes?|mins?|hours?|"
                  r"hrs?)\b", t)
    if m:
        n = (_num(m.group(3)) if m.group(3) else None) or 1   # "the last minute" = 1 minute
        dur = n * _UNIT[m.group(4)]
        kind = "last" if m.group(2) in ("last", "past") else "video"
        te = TimeExpr(kind, lo=dur, hi=None) if kind == "last" else TimeExpr("video", 0.0, dur)
        return te, (t[:m.start()] + t[m.end():]).strip()
    m = re.search(r"\b(after|before|at|around) (\w+(?:\.\d+)?) (seconds?|secs?|minutes?|mins?|hours?|hrs?)"
                  r"( into the (video|recording|clip|footage))?\b", t)
    if m and _num(m.group(2)) is not None:
        v = _num(m.group(2)) * _UNIT[m.group(3)]
        rel = m.group(1)
        te = TimeExpr("video", lo=v if rel == "after" else (v - 2 if rel in ("at", "around") else None),
                      hi=v if rel == "before" else (v + 2 if rel in ("at", "around") else None))
        return te, (t[:m.start()] + t[m.end():]).strip()
    # parts of the day
    parts = {"morning": (6, 12), "afternoon": (12, 17), "evening": (17, 21), "night": (21, 24), "noon": (12, 12.02)}
    m = re.search(r"\b(?:in the|this|at) (morning|afternoon|evening|night|noon)\b", t)
    if m:
        a, b = parts[m.group(1)]
        return TimeExpr("clock", a * 3600, b * 3600), (t[:m.start()] + t[m.end():]).strip()
    # between X and Y / from X to Y
    m = re.search(r"\b(?:between|from) " + _CLOCK + r"\s*(?:and|to|-|until|till) " + _CLOCK, t)
    if m:
        g = m.groups()
        ampm2 = g[7]
        ampm1 = g[3] or ampm2  # "between 5 and 6 pm"
        a = _clock_to_sec(g[0], g[1], g[2], ampm1)
        b = _clock_to_sec(g[4], g[5], g[6], ampm2 or ampm1)
        if a is not None and b is not None and not g[3] and a > b and a >= 12 * 3600:
            a -= 12 * 3600   # "between 11 and 1 pm": the trailing pm belongs to the end only
        if a is not None and b is not None and (g[1] or g[3] or g[5] or g[7]):
            return TimeExpr("clock", a, b, ampm_free=not (g[3] or g[7]) and int(g[0]) <= 12 and int(g[4]) <= 12), \
                (t[:m.start()] + t[m.end():]).strip()
    # after / before / at / around / since / until  X
    m = re.search(r"\b(after|before|since|until|till|by|at|around|about) " + _CLOCK + r"(?!\s*(seconds?|minutes?|"
                  r"hours?|secs?|mins?|people|persons|times))", t)
    if m:
        rel, hh, mm, ss, ampm = m.groups()[:5]
        if mm or ampm or (int(hh) <= 23 and re.search(r"o'?clock", t[m.end():m.end() + 9] or "")):
            v = _clock_to_sec(hh, mm, ss, ampm)
            if v is not None:
                if rel in ("after", "since"):
                    te = TimeExpr("clock", v, None)
                elif rel in ("before", "until", "till", "by"):
                    te = TimeExpr("clock", None, v)
                else:
                    tol = 1 if ss else 60 if mm else 1800
                    te = TimeExpr("clock", v - tol, v + tol)
                te.ampm_free = ampm is None and 1 <= int(hh) <= 12
                return te, (t[:m.start()] + t[m.end():]).strip()
    return None, t


# ------------------------------------------------------------------------------------------
def _noun_at(t: str, start: int = 0) -> Optional[Tuple[str, str, int]]:
    """Earliest object / vehicle / animal noun in t[start:] -> (canonical label, word, position)."""
    best = None
    for table in (OBJECT_SYNONYMS, MOVER_SYNONYMS):
        for label, syns in table.items():
            for s in syns:
                m = re.compile(r"\b" + re.escape(s) + r"s?\b").search(t, start)
                if m and (best is None or m.start() < best[2] or (m.start() == best[2] and len(s) > len(best[1]))):
                    best = (label, s, m.start())
    return best


def _find_subject(t: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (subject, matched word)."""
    # "the man left the bag", "who took the laptop": the object of an object verb is the subject of interest
    vo = re.search(r"\b(leav(?:e|es|ing)|left|drop(?:ped|s)?|put(?:s)?(?: down)?|plac(?:e|ed|es)|abandon(?:ed|s)?|"
                   r"take[ns]?|took|grab(?:bed|s)?|st(?:ole|eal|eals)|pick(?:ed|s)? up|mov(?:e|ed|es)|brought|"
                   r"bring(?:s)?|forg(?:ot|et))\s+" + ARTICLES + r"\s+", t)
    if vo:
        n = _noun_at(t, vo.end())
        if n is not None and n[2] - vo.end() <= 25 and subject_kind(n[0]) == "object":
            return n[0], n[1]
    best = _noun_at(t)
    pm = re.search(PERSON_WORDS, t)
    if best is not None and (pm is None or best[2] < pm.start() or pm.group(0) in ("who", "whom", "whose")
                             or "someone" in pm.group(0) or "anyone" in pm.group(0)):
        # "who took the laptop": the subject of interest is the laptop event, asked about a person
        return best[0], best[1]
    if pm is not None:
        return "person", pm.group(0)
    return (best[0], best[1]) if best else (None, None)


def _find_events(t: str, subject: Optional[str]) -> List[str]:
    found = []
    mover = _moves_itself(subject)   # person / vehicle / animal (or unknown): can enter and leave
    for pat, ev in EVENT_LEXICON:
        if re.search(pat, t):
            if ev == "LEFT":
                ev = "EXIT" if mover else "APPEAR"
            if ev == "EXIT" and not mover and re.search(r"\bleav(e|es|ing) " + ARTICLES + r" ", t):
                ev = "APPEAR"   # "when did the man leave the bag" = the bag was put down
            if ev == "APPEAR_OR_ENTER":
                ev = "ENTER" if mover else "APPEAR"
            if ev in ("ENTER", "EXIT") and not mover:
                continue  # "the bag entered" is not meaningful; ignore
            if ev not in found:
                found.append(ev)
            if ev in ("DISAPPEAR", "APPEAR", "ENTER", "EXIT", "MOVE", "ABANDON"):
                break
    return found


_COLOR_RE = r"(?:" + "|".join(COLOR_WORDS) + r")"


def _norm_color(c: str) -> str:
    return "gray" if c == "grey" else c


def _attribute(t: str, subject: Optional[str] = None) -> Tuple[Optional[str], List[str], List[str]]:
    """-> (free-text person attribute, person colours, subject colours).

    A colour describes the noun it stands before: "the red backpack" is about the bag, "a man in a red shirt"
    about the person. Colours that stand alone go to the subject of the question."""
    m = re.search(r"\b(person|man|woman|guy|someone|somebody|people|individual|anyone|visitor)\s+"
                  r"((?:in|with|wearing|carrying|holding|dressed in)\s+(?:an? |the )?[\w\s-]+?)"
                  r"(?=\s+(?:who|that|enter|entered|left|leave|exit|took|take|came|come|arrive|was|is|do|did|"
                  r"after|before|when|while|at|between|in the|during|walk)\b|\?|$)", t)
    attr = m.group(2).strip() if m else None
    if attr is None:   # "did anyone enter in a blue jacket", "anyone wearing green"
        m2 = re.search(r"\b((?:in|wearing|dressed in)\s+(?:an? |the )?(?:" + _COLOR_RE + r"\s+)*(?:" + CLOTHING +
                       r"|" + _COLOR_RE + r"(?!\s+\w)|" + _COLOR_RE + r"(?=\s+(?:in|at|on|after|before|during)\b)))", t)
        attr = m2.group(1).strip() if m2 else None
    person_cols, subj_cols = [], []
    if attr:
        person_cols += [_norm_color(c) for c in re.findall(r"\b" + _COLOR_RE + r"\b", attr)]
    rest = t.replace(attr, " ") if attr else t
    for cm in re.finditer(r"\b(" + _COLOR_RE + r")\b", rest):
        c = _norm_color(cm.group(1))
        after = rest[cm.end():cm.end() + 30]
        if re.match(r"\s+(?:" + _COLOR_RE + r"\s+)?" + CLOTHING + r"\b", after):
            target = person_cols
        else:
            n = _noun_at(rest, cm.end())
            if n is not None and n[2] - cm.end() <= 12:
                target = subj_cols if subject_kind(n[0]) != "person" else person_cols
            elif re.match(r"\s+(?:" + _COLOR_RE + r"\s+)?(?:person|man|woman|guy|people)\b", after):
                target = person_cols
            else:
                target = person_cols if subject_kind(subject) in (None, "person") else subj_cols
        if c not in target:
            target.append(c)
    return attr, [c for c in COLOR_WORDS if c in person_cols] + [c for c in person_cols if c not in COLOR_WORDS], \
        subj_cols


def parse(question: str, _depth: int = 0) -> ParsedQuery:
    raw = question
    t = " " + question.lower().strip().rstrip("?.! ") + " "
    t = re.sub(r"\s+", " ", t)
    t = t.replace("o'clock", " o'clock")
    q = ParsedQuery(raw=raw)

    # entity references "person 3", "#3", "p3"
    m = re.search(r"(?:person|entity|object|#|\bp)\s?#?(\d+)\b", t)
    if m and not re.search(r"(\d+)\s*(am|pm|:)", t[m.start():m.end() + 3]):
        q.entity_ref = int(m.group(1))

    # temporal anchor: "<main> after/before/when <clause with an event>"
    if _depth == 0:
        # scan every relation word (a regex finditer over "...(.+)$" would only see the first one)
        for m in re.finditer(r"\b" + RELATIONS + r"\b", t):
            if len(t[:m.start()].split()) < 2:
                continue  # a leading "when ..." is the question word, not a relation
            clause = re.sub(r"^\s*(the |a |an |someone |somebody )", " ", t[m.end():])
            if re.match(r"\s*(\d|noon|midnight|the (last|first|past) \d|the (last|first|past) \w+ (seconds?|minutes?|"
                        r"hours?)|\w+ (seconds?|minutes?|hours?)\b)", clause):
                continue  # it's a time, not an event
            sub = parse(clause, _depth=1)
            if not sub.events:
                continue
            q.anchor = sub
            rel = m.group(1)
            q.relation = "after" if rel in ("after", "since", "once", "as soon as", "right after", "just after") \
                else "before" if rel in ("before", "until", "till", "right before", "just before") else "during"
            t = t[:m.start()] + " "
            break

    q.time, t = parse_time(t)
    t = " " + t + " "

    # relative clause on a person: "the person who took the bag", "the man that entered last"
    if _depth == 0:
        rm = re.search(r"\b(?:the |a |an )?(person|man|woman|guy|lady|individual|one|someone|somebody)\s+(?:who|that)\s+"
                       r"(.+?)(?=\s+(?:was|were|is|are|did|does|do|has|had|seen|go|went|goes|leave|leaves|left|"
                       r"enter|enters|entered|come|came|arrive|arrived|exit|exited|look|looked)\b|\s*$)", t)
        if rm and len(t[:rm.start()].split()) >= 1:
            sub = parse("someone " + rm.group(2), _depth=1)
            if sub.events:
                q.rel = sub
                t = t[:rm.start()] + " the person " + t[rm.end():]

    # question type: the leading wh-word wins ("when was the person who took the bag seen" is a 'when')
    lead = re.match(r"\s*(how many|number of|who|whom|where|what time|at what time|when|what)\b", t)
    lead = lead.group(1) if lead else None
    if lead in ("how many", "number of"):
        q.qtype = "count"
    elif lead in ("who", "whom"):
        q.qtype = "who"
    elif lead == "where":
        q.qtype = "where"
    elif lead in ("when", "what time", "at what time"):
        q.qtype = "when"
    elif re.search(r"\bhow many\b|\bnumber of\b|\bcount\b", t):
        q.qtype = "count"
    elif re.search(r"\bwho\b|\bwhich (person|people|one)\b|\bwhom\b", t):
        q.qtype = "who"
    elif re.search(r"\bwhere\b", t):
        q.qtype = "where"
    elif re.search(r"\bwhat time\b|\bat what\b", t):
        q.qtype = "when"
    elif re.search(r"\bwhat (happened|happens|went on|occurred|events?)\b|\b(summary|summarize|summarise|list)\b", t):
        q.qtype = "what"
    elif re.search(r"\bwhat\b.*\b(taken|stolen|removed|missing|left|placed|moved|disappeared|appeared)\b", t):
        q.qtype = "what"
    elif re.search(r"\bwhen\b|\bwhat time\b|\bat what\b", t):
        q.qtype = "when"
    elif re.search(r"^\s*(was|were|did|has|have|is|are|does|do)\b", t):
        q.qtype = "yesno"
    elif re.search(r"\b(show|find|search|look for|display)\b", t):
        q.qtype = "show"
    else:
        q.qtype = "when"

    # clothing after in / wearing describes a person, it is not the thing asked about
    t_subj = re.sub(r"\b(in|wearing|with|dressed in)\s+(?:an? |the )?(?:" + _COLOR_RE + r"\s+)*" + CLOTHING + r"\b",
                    r" \1 clothes_ ", t)
    q.subject, _ = _find_subject(t_subj)
    q.events = _find_events(t, q.subject)
    q.attribute, q.colors, q.subject_colors = _attribute(t, q.subject)
    if re.search(r"\blast seen\b|\bseen last\b|\blast (time|appearance)\b", t):
        q.last_seen, q.events = True, [e for e in q.events if e not in ("ENTER", "APPEAR")]
    if re.search(r"\bfirst seen\b|\bfirst (time|appearance)\b", t):
        q.first_seen = True
    if re.search(r"\b(in the (room|scene|lobby|hall|area|frame|building|office)|present|there|inside|around|"
                 r"visible|in view|on camera)\b", t) and not q.events:
        q.presence = True
    if q.qtype in ("who", "count") and not q.events and q.subject in (None, "person"):
        q.presence = True
    if q.events in ([], ["ENTER"]) and _moves_itself(q.subject) and not re.search(EVENT_LEXICON[4][0], t) and \
            re.search(r"\b(seen|were there|was there|are there|visible|on camera|in view)\b", t):
        # "how many dogs were seen" counts dogs, "when was the man seen" asks for his time in view
        q.events = []
        if q.qtype in ("count", "yesno"):
            q.presence = True
        elif q.qtype in ("when", "where"):
            q.seen = True
    if q.qtype == "who" and q.subject is None:
        q.subject = "person"

    for w, k in sorted(ORDINALS.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"\b" + re.escape(w) + r"\b", t) and not (w == "last" and q.last_seen):
            # "in the last 5 minutes" was already consumed by parse_time
            q.ordinal = k
            break
    if q.last_seen and q.ordinal is None:
        q.ordinal = -1
    return q
