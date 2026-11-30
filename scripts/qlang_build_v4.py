"""Build the v4 training set: generator-v3 pairs + natural rewrites of them (written by Haiku agents).

The rewrites keep the program of the question they rewrite, so their targets stay correct by construction. Every
rewrite is checked against that program before it is used: it must still ask the same kind of question (how
many / when / who / yes-no / show / list / where) and mention every fact the program depends on (colours, the
noun, time numbers and am/pm, ordinals, posture, falls, motion, relations, order words, camera, unsupported
conditions). Anything that fails a check is dropped. Test questions are never used.

  python scripts/qlang_build_v4.py            # reads data/qlang_v4/raw/*.jsonl, writes data/qlang_v4/{train,val,test}.jsonl
"""
import collections
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.qlang.datagen import ANIMALS, HELD_OUT_WORDS, OBJECTS, VEHICLES  # noqa: E402
from cctv_memory.query_parser import MOVER_SYNONYMS, OBJECT_SYNONYMS  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
V4 = os.path.join(ROOT, "data", "qlang_v4")     # rewrites (raw/) and their seeds live here
V3 = os.path.join(V4, "base")      # generator output (audited with check(); see main); --base overrides
OUT = V4                           # --out overrides

# conventions introduced after the rewrites were written (v5): a rewrite whose seed program follows an older
# convention is dropped rather than taught
CHANGE_RE = r"\b(?:sit|sits|sat) down\b|took a seat|take a seat|\bstood up|\bstand(?:s)? up|\bgot up|\bget(?:s)? up|" \
            r"\blay down|\blie(?:s)? down|got to (?:their|his|her) feet"
VSS_RE = r"\bpull(?:ed|s)? up|\bdr(?:o|i)ve off|\bpull(?:ed|s)? (?:away|out)|\bpark(?:ed|s)?\b|\bstopped|\bstart(?:ed|s)? moving|\bset(?:s)? off"
DOOR_RE = r"through (?:a|the) (?:door|gate|entrance|doorway|front door)|(?:into|out of) the (?:shop|store|building)"


def convention(q: str, prog: dict):
    t = q.lower()
    evs = prog.get("events", [])
    types = {e["type"] for e in evs}
    if re.search(CHANGE_RE, t) and any(e.get("posture") for e in prog.get("entities", [])) and \
            not types & {"SIT_DOWN", "STAND_UP", "LIE_DOWN"}:
        return "convention:posture_change"
    if re.search(VSS_RE, t) and any(e.get("kind") == "vehicle" for e in prog.get("entities", [])) and \
            not types & {"STOP", "START"} and not any((e.get("motion") or {}).get("stationary") for e in prog.get("entities", [])):
        return "convention:vehicle_stop_start"
    if prog.get("camera"):
        return "convention:no_camera"   # questions are about one single-camera clip: the translator never sets camera
    if re.search(DOOR_RE, t) and not any(e.get("via") for e in evs):
        return "convention:door"
    if re.search(r"cyclist|on a bike|riding a bi", t) and not any(e.get("label") == "bicycle" for e in prog.get("entities", [])):
        return "convention:cyclist"
    if re.search(r"stand(?:s|ing)? still|\bpause|stop(?:s|ped)? (?:in front|at|by|near)", t) and "LOITER" in types:
        return "convention:person_pause"
    if re.search(r"(?:get|got|climb|step)(?:s|ped|ed)? (?:in|into|out of|on|off)\b.*(?:car|vehicle|van|truck|bus)|turn(?:s|ed)? (?:left|right|around)|u-?turn|revers|back(?:ed|s)? (?:up|out)", t) \
            and not types & {"GET_IN", "GET_OUT", "TURN_LEFT", "TURN_RIGHT", "U_TURN", "REVERSE"}:
        return "convention:vehicle_event"
    return None

ANSWER_CUES = {
    "count": r"how many|how often|number of|\bcount|how much|total|tally|\bhow (?:many|much)",
    "when": r"\bwhen\b|what time|\btime\b|at what point|what hour|moment",
    "who": r"\bwho\b|\bwhom\b|\bwhich\b|identify|\bperson\b|\bpeople\b",
    "where": r"\bwhere\b|location|whereabouts|end up|ended up|go\b|went\b",
    "show": r"show|find|pull up|display|bring up|let me see|get me|play|view|footage|clip|search|look for|see\b|locate|"
            r"any\b|give me|grab",
    "list": r"\blist|\bwhich\b|\bwhat\b|all (?:the )?|every|name the|give me|enumerate|show",
    "yesno": r"\b(?:did|was|were|is|are|has|have|had|does|do|can|could)\b|\bany(?:one|body|thing)?\b|check (?:if|whether)|"
             r"tell me if|whether|see if|\bever\b|\bif\b|\?$",
}
# a question word that opens the question (a relative 'who' / 'when' inside a yes/no question is fine)
NOT_YESNO = r"^(?:\W*(?:hey|so|pls|please|ok|okay|quick question|can you tell me|i need to know|tell me)\W+)*" \
            r"(?:how many|when|who|where|what time)\b"
ORD = {1: r"\bfirst\b|\b1st\b|earliest|\bstart", 2: r"\bsecond\b|\b2nd\b", 3: r"\bthird\b|\b3rd\b",
       -1: r"\blast\b|latest|\bfinal\b|most recent|\bend\b"}
POSTURE = {"sitting": r"\bsit|\bsat\b|seated|sitting", "lying": r"\bly|\blie|\blay|\blain|on the (?:ground|floor)",
           "bending": r"crouch|\bbend|\bbent|kneel|squat|stoop|hunch", "standing": r"stand|stood|upright|on (?:their|his|her) feet"}
FALL = r"\bfall|\bfell|fallen|collaps|trip|tumbl|went down|go down|hit the (?:ground|floor)|keel"
RAN = r"\brun|\bran\b|running|sprint|\brac|rush|fast|speed|dash|hurr|jog|fle[ed]|bolt|quick|zoom|tear"
HEADING = {"toward_camera": r"toward|towards|to(?:wards)? (?:the )?(?:cam|me|us)|approach|closer|at the cam",
           "away_from_camera": r"away", "left": r"\bleft\b", "right": r"\bright\b", "stayed": r"stay|still|same place"}
STATIONARY = r"park|stationary|never mov|didn'?t mov|did not mov|not mov|stay|still|whole time|all day|entire|idle|"\
             r"sat there|static|motionless|unmoved"
RELATION = {"met": r"\bmet\b|\bmeet|talk|spoke|speak|chat|greet|stopp?(?:ed)? (?:to|and)|convers|interact",
            "walked_together": r"together|\bwith\b|alongside|side by side|pair|accompan|as a group|in tandem",
            "approached": r"approach|walk(?:ed)? up|went up|go(?:es)? up|came up|come up|toward|towards|over to|near",
            "separated": r"split|separat|apart|parted|part ways|different (?:direction|way)|separate ways|away from each other|"
                         r"diverg|went (?:off )?(?:their )?own way|away from"}
ORDER = {"after": r"\bafter|since|once|following|later than|\bthen\b|subsequent|post-|\bback\b|return|again|re-?enter",
         "before": r"\bbefore|prior|earlier than|until|till|ahead of|\bpre-",
         "during": r"\bwhen|while|during|\bas\b|at the time|around|at the moment|at the same time"}
MAX = r"\bmost\b|\bmax|at once|same time|simultaneous|\bpeak|busiest|at a time|at one time|largest|highest|biggest|"\
      r"at any (?:one )?(?:time|moment|point)|\bat most\b|maximum"
GENERIC_ANIMAL = r"animal|wildlife|creature|critter|beast"
NUM_WORDS = {1: "one|a|an", 2: "two", 5: "five", 10: "ten", 15: "fifteen", 30: "thirty|half", 60: "sixty|an hour|one hour|hour"}
CLOTH_SYN = {"t-shirt": "t-shirt|tee|t shirt|tshirt|shirt", "shirt": "shirt|tee|top", "sweater": "sweater|jumper|pullover|sweatshirt",
             "trousers": "trousers|pants|slacks|jeans", "hoodie": "hoodie|hoody|hooded", "cap": "cap|hat", "hat": "hat|cap|beanie",
             "coat": "coat|jacket|overcoat", "jacket": "jacket|coat", "stroller": "stroller|pram|pushchair|buggy",
             "phone": "phone|mobile|cell", "glasses": "glasses|specs|spectacles", "backpack": "backpack|rucksack|bag",
             "beard": "beard|bearded", "box": "box|parcel|package|carton", "uniform": "uniform", "suit": "suit",
             "hair": "hair", "dress": "dress|gown"}
APPEAR_STOP = {"a", "an", "in", "with", "the", "wearing", "carrying", "holding", "long", "dark", "light"}
STOP = {"the", "a", "an", "was", "were", "is", "to", "of", "on", "in", "at", "by", "who", "that", "named"}


def _syn_for(label: str):
    """all words that name the same class as `label` in the generator / parser vocabularies"""
    words = {label}
    for table in (OBJECTS, VEHICLES, ANIMALS):
        for canon, ws in table.items():
            if label == canon or label in ws:
                words |= {canon, *ws}
    for table in (OBJECT_SYNONYMS, MOVER_SYNONYMS):
        for canon, ws in table.items():
            if label == canon or label in ws:
                words |= {canon, *ws}
    return words


def _stem_re(word: str) -> str:
    if word.endswith("y") and word[-2:-1] not in "aeiou":          # lorry / lorries, puppy / puppies
        return rf"\b(?:{re.escape(word)}|{re.escape(word[:-1])}ies)\b"
    w = re.escape(word.rstrip("s"))
    return rf"\b{w}"


def check(para: str, orig_q: str, prog: dict, allow_copy: bool = False):
    """-> None if the rewrite keeps the program's meaning, else the name of the failed check. With allow_copy it
    audits a generated (question, program) pair itself."""
    t = para.lower().strip()
    o = orig_q.lower()
    if "\n" in para or not 1 <= len(t.split()) <= 45:
        return "length"
    if not allow_copy and re.sub(r"\W+", " ", t).strip() == re.sub(r"\W+", " ", o).strip():
        return "copy"
    tm0 = prog.get("time") or {}
    if tm0.get("kind") == "clock" and tm0.get("start") and tm0.get("end") and tm0["start"] > tm0["end"] \
            and not tm0["start"] >= "18" > tm0["end"]:
        return "time:inverted"
    ans = prog["answer"]
    if prog.get("count_mode") == "max_at_once":
        if not re.search(MAX, t):
            return "max_at_once"
    elif ans == "count" and not re.search(ANSWER_CUES["count"], t):
        return "answer:count"
    if ans in ("when", "who", "where") and not re.search(ANSWER_CUES[ans], t):
        return f"answer:{ans}"
    if ans == "yesno" and (re.search(NOT_YESNO, t) or not re.search(ANSWER_CUES["yesno"], t)):
        return "answer:yesno"
    if ans in ("show", "list") and re.search(r"^(?:how many|when|who|where)\b", t):
        return f"answer:{ans}"
    if ans != "count" and re.search(r"\bhow many\b", t):
        return "answer:not_count"
    for e in prog.get("entities", []):
        for c in e.get("colors", []):
            alts = {"gray": "gray|grey"}.get(c, c)
            if not re.search(rf"\b(?:{alts})", t):
                return "color"
        if e.get("appearance"):
            keys = [w for w in re.findall(r"[a-z-]+", e["appearance"].lower()) if w not in APPEAR_STOP and w not in e.get("colors", [])]
            if keys and not all(re.search(rf"\b(?:{CLOTH_SYN.get(k, re.escape(k[:5]))})", t) for k in keys):
                return "appearance"
        if e.get("name"):
            if not re.search(_stem_re(e["name"]) + "|" + "|".join(_stem_re(w) for w in _syn_for(e["name"]) if w == e["name"]), t) \
                    and not (e["name"] in ("goose",) and "geese" in t) and not (e["name"] == "wolf" and "wolves" in t):
                return "noun:name"
        elif e.get("label"):
            syns = _syn_for(e["label"])
            pool = syns                # any word for the same class keeps the program right
            if not any(re.search(_stem_re(w), t) or (w == "bus" and "buses" in t) or (w == "box" and "boxes" in t)
                       for w in pool):
                return "noun:label"
        elif e.get("kind") == "animal" and re.search(GENERIC_ANIMAL, o) and not re.search(GENERIC_ANIMAL, t):
            return "noun:animal"
        elif e.get("kind") == "vehicle" and re.search(r"vehicle", o) and not re.search(r"vehicle|car|traffic", t):
            return "noun:vehicle"
        if e.get("posture") and not re.search(POSTURE[e["posture"]], t):
            return "posture"
        mo = e.get("motion") or {}
        if mo.get("ran") and not re.search(RAN, t):
            return "motion:ran"
        if mo.get("heading") and not re.search(HEADING[mo["heading"]], t):
            return "motion:heading"
        if mo.get("stationary") and not re.search(STATIONARY, t):
            return "motion:stationary"
        if mo.get("stationary") is False and not re.search(r"moving|in motion|on the move|driving|drove|moved|travel", t):
            return "motion:moving"
    for ev in prog.get("events", []):
        need = {"SIT_DOWN": r"\bsit|\bsat\b|seat|chair|plonk|plop|perch",
                "STAND_UP": r"stand|stood|get up|got up|gets up|feet|\brise|\brose|upright",
                "LIE_DOWN": r"\blie|\blay|lying|laid|lain|flat",
                "STOP": r"stop|park|pull(?:ed|s)? up|halt|standstill|brake|still|pause|wait|stay|stand",
                "GET_IN": r"get(?:s)? in|got in|into|climb|board|hop in|get(?:s)? on|got on",
                "GET_OUT": r"get(?:s)? out|got out|out of|step|climb out|exit|hop out|get(?:s)? off|got off",
                "TURN_LEFT": r"\bleft\b", "TURN_RIGHT": r"\bright\b", "U_TURN": r"u-?turn|turn(?:ed|s)? around|turn back|180", "REVERSE": r"revers|back(?:ed|s|ing)? (?:up|out)",
                "START": r"start|drives? off|drove off|pull(?:ed|s)? (?:away|out)|set(?:s)? off|moving|get going|got going|move off|moved off|take off|took off"}.get(ev["type"])
        if need and not re.search(need, t):
            return f"event:{ev['type'].lower()}"
        if ev.get("via") == "door" and not re.search(r"door|gate|entrance|doorway|shop|store|building|way (?:in|out)", t):
            return "event:via_door"
        if ev["type"] == "FALL" and not re.search(FALL, t):
            return "event:fall"
        if ev["type"] == "LOITER" and not re.search(r"loiter|hang|hung|linger|hover|idl|stick around|stuck around|"
                                                     r"wait|mill|lurk|stay|around|still|stood|stand|stop|spot", t):
            return "event:loiter"
        if ev["type"] == "ABANDON" and not re.search(r"unattended|abandon|behind|left|leave|alone|ditch|forgot|without", t):
            return "event:abandon"
    for r in prog.get("relations", []):
        if not re.search(RELATION[r["type"]], t):
            return "relation"
    for od in prog.get("order", []):
        if not re.search(ORDER[od["when"]], t):
            return "order"
    if prog.get("ordinal") and not re.search(ORD.get(prog["ordinal"]["n"], r"$^"), t):
        return "ordinal"
    tm = prog.get("time")
    if tm:
        if tm["kind"] == "last":
            mins = int(round(tm["seconds"] / 60))
            alts = rf"\b{mins}\b" + (f"|{NUM_WORDS[mins]}" if mins in NUM_WORDS else "")
            if not re.search(alts, t) or not re.search(r"last|past|previous|recent|within|ago", t):
                return "time:last"
        elif tm["kind"] == "clock":
            for f in ("start", "end"):
                if tm.get(f):
                    h = int(tm[f][:2])
                    h12 = h % 12 or 12
                    if not re.search(rf"\b(?:{h12}|{h:02d}|{h})(?:\b|:|(?=\s*[ap]\.?m))", t):
                        return "time:clock"
            for ap in ("am", "pm"):
                if re.search(rf"\d\s*{ap}\b|\b{ap[0]}\.{ap[1]}\.", o) and not re.search(rf"\d\s*{ap}\b|\b{ap[0]}\.{ap[1]}\.|"
                                                                                       + ("morning" if ap == "am" else "afternoon|evening|night"), t):
                    return "time:ampm"
            if "start" in tm and "end" not in tm and not re.search(r"after|since|from|later than|past|beyond|onward", t):
                return "time:after"
            if "end" in tm and "start" not in tm and not re.search(r"before|until|till|prior|earlier than|up to|by\b", t):
                return "time:before"
        elif tm["kind"] == "day_part":
            part = {"night": r"night|overnight|dark", "morning": r"morning|\bam\b", "afternoon": r"afternoon",
                    "evening": r"evening|tonight", "noon": r"noon|midday"}[tm["part"]]
            if not re.search(part, t):
                return "time:day_part"
    if prog.get("camera"):
        toks = [w for w in re.findall(r"[a-z0-9]+", prog["camera"].lower()) if w not in STOP]
        if not all(re.search(rf"\b{re.escape(w)}", t) for w in toks):
            return "camera"
    for u in prog.get("unsupported", []):
        keys = [w for w in re.findall(r"[a-z]+", u.lower()) if w not in STOP and len(w) > 2]
        if keys and not any(re.search(rf"\b{re.escape(k[:5])}", t) for k in keys):
            return "unsupported"
    return None


def _norm(q: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", q.lower()).split())


def main():
    global V3, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=V3, help="generator output folder (train / val / test.jsonl)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    V3, OUT = a.base, a.out
    seeds = json.load(open(os.path.join(V4, "seed_index.json")))
    banned = set()
    for f in [os.path.join(V3, "test.jsonl"), os.path.join(V3, "val.jsonl"), os.path.join(ROOT, "data", "qlang_v3", "test.jsonl")] + \
             glob.glob(os.path.join(ROOT, "data", "qlang", "handwritten*.jsonl")) + [os.path.join(ROOT, "data", "qlang_v2", "test.jsonl")] + \
             [f for f in (os.path.join(ROOT, "benchmark", "data", "questions.jsonl"),          # end-to-end benchmark:
                          os.path.join(ROOT, "benchmark", "data", "excluded.jsonl"),           # (excluded ones may return)
                          os.path.join(ROOT, "benchmark", "data", "questions_hard.jsonl"),
                          os.path.join(ROOT, "benchmark", "data", "paraphrases.jsonl")) if os.path.exists(f)]:   # never trained on
        for l in open(f):
            d = json.loads(l) if l.strip() else {}
            text = d.get("question") or d.get("paraphrase")          # benchmark rewrites store 'paraphrase'
            if text:
                banned.add(_norm(text))
    stats, kept, rejected, seen = collections.Counter(), [], [], set()
    covered = set()
    for fp in sorted(glob.glob(os.path.join(V4, "raw", "*.jsonl"))):
        for line in open(fp):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                stats["bad_json_line"] += 1
                continue
            seed = seeds.get(d.get("id"))
            if seed is None or not isinstance(d.get("paraphrases"), list):
                stats["unknown_id"] += 1
                continue
            covered.add(d["id"])
            for para in d["paraphrases"]:
                if not isinstance(para, str):
                    continue
                stats["total"] += 1
                why = check(para, seed["question"], seed["program"])
                n = _norm(para)
                if why is None and n in banned:
                    why = "in_a_test_set"
                if why is None:
                    why = convention(para, seed["program"])
                words = set(n.split())
                if why is None and (bool(words & HELD_OUT_WORDS) or any(w in n for w in HELD_OUT_WORDS if " " in w)):
                    why = "held_out_word"          # words the test keeps unseen must stay unseen
                if why is None and n in seen:
                    why = "duplicate"
                if why:
                    stats["rej:" + why] += 1
                    rejected.append((why, seed["question"], para))
                    continue
                seen.add(n)
                kept.append({"question": para.strip(), "program": seed["program"], "family": seed["family"],
                             "template": seed["template"] + "_para"})
    stats["kept"] = len(kept)
    stats["seeds_covered"] = len(covered)
    train = [r for r in map(json.loads, open(os.path.join(V3, "train.jsonl")))
             if check(r["question"], r["question"], r["program"], allow_copy=True) is None]
    rng = random.Random(4)
    out = train + kept
    rng.shuffle(out)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "train.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    for split in ("val", "test"):
        with open(os.path.join(OUT, f"{split}.jsonl"), "w") as f:
            f.write(open(os.path.join(V3, f"{split}.jsonl")).read())
    with open(os.path.join(OUT, "rejected.jsonl"), "w") as f:
        for why, q, p in rejected:
            f.write(json.dumps({"why": why, "original": q, "rewrite": p}) + "\n")
    stats["train_total"] = len(out)
    json.dump(dict(stats), open(os.path.join(OUT, "build_stats.json"), "w"), indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))
    for r in rng.sample(kept, min(25, len(kept))):
        print("KEPT  ", r["question"], "  <-", json.dumps(r["program"])[:150])
    for why, q, p in rng.sample(rejected, min(15, len(rejected))):
        print("REJECT", why, "|", p, "|  orig:", q)


if __name__ == "__main__":
    main()
