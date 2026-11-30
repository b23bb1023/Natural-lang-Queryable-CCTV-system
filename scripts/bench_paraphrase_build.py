"""Natural and vague rewrites of the end-to-end benchmark questions -> benchmark/data/paraphrases.jsonl.

Rewrites were written per distinct question text by Haiku agents (data/bench_para_work/raw/*.jsonl) from the
question and its meaning fields only (answer_type, task, capability, clock time, provenance label; never the
answer). Each rewrite is checked here against the original question: same answer type (event counts stay event
counts), every clock time digit for digit, 'after', 'first', 'at the same time' / 'largest', 'in total' /
'different', the subject kind and the specific vehicle, the action and its object, and no new numbers. A rewrite
that fails any check is dropped. Then every qid gets one natural rewrite and about a third get a vague one; qids that
share a question text get different rewrites where there are enough.

  python scripts/bench_paraphrase_build.py           # never reads answers; never runs the system
"""
import collections
import glob
import json
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
WORK = os.path.join(ROOT, "data", "bench_para_work")
QUESTIONS = os.path.join(ROOT, "benchmark", "data", "questions.jsonl")
OUT = os.path.join(ROOT, "benchmark", "data", "paraphrases.jsonl")

ANSWER = {
    "count": r"how many|how often|how frequent|number of|\bcount|\btally|\btotal|how much|\bmost\b|\bmax|largest|biggest|highest|peak",
    "timestamp": r"\bwhen\b|what time|at what (?:time|moment|point)|time ?stamp|what moment|which moment|what point|the time|\btime\b|\bmoment\b|\bpoint\b",
    "label": r"what (?:kind|type|sort|species)|which (?:kind|type|sort|species|animal)|what animal|identify|what (?:was|is) (?:the|that) "
             r"(?:animal|creature)|what (?:creature|critter)",
}
YESNO_FORM = r"\b(?:did|was|were|is|are|has|have|had|does|do|can|could|any(?:one|body|thing)?|ever|whether|check if|see if)\b|\?\s*$"
OPENER = r"^(?:\W*(?:hey|so|ok|okay|quick question|tell me|can you tell me|i need to know)\W+)*"
NOT_YESNO = OPENER + r"(?:how many|how often|when|what time|who|where|what kind|which)\b"
PERSON = r"\b(?:any(?:one|body)|some(?:one|body)|persons?|people|guys?|m[ae]n|wom[ae]n|individuals?|folks?|they|them|he|she|customers?|" \
         r"visitors?|pedestrians?|nobody|no one|no-one|humans?|staff|employees?|shoppers?|workers?|passers?|cyclists?|riders?|drivers?|" \
         r"everyone|anybody|souls?|figures?|subjects?)\b"
OTHER_PERSON = r"another|other|each other|one another|someone else|somebody else|anyone else|anybody else|second|two\b|couple|pair|" \
               r"with (?:a |another |some|any|people|a person|someone|somebody|anybody|anyone)|\bto (?:a |some|any|people|a person)|" \
               r"together|between|a person|people|someone|somebody|anyone|anybody"
VEHICLE_NOUNS = {"bus": r"\bbus", "truck": r"\btruck|\blorr", "motorcycle": r"motorcycl|motorbike|motor bike|\bmoto",
                 "bicycle": r"bicycl|\bbike|cyclist|cycling|\bcycl|pedal", "cyclist": r"bicycl|\bbike|cyclist|cycling|\bcycl",
                 "car": r"\bcars?\b|automobile"}
GENERIC_VEHICLE = r"vehicle|traffic|anything (?:on wheels|driv|motor)|something (?:on wheels|driv)|motor|wheels"
# action in the original (regex) -> what the rewrite must contain (all keys found in the original must be satisfied)
ACTION = [
    (r"\bfall", r"\bfall|\bfell|fallen|collaps|trip|tumbl|go down|went down|gone down|hit the (?:ground|floor|deck)|on the (?:ground|floor)|keel|wipe ?out|take a spill|took a spill|spill|topple|header|cropper"),
    (r"sit down|sits down", r"\bsit|\bsat\b|seat|take a seat|took a seat|plop|plonk|plunk|flop|perch|grab a chair|chair|park (?:them|him|her)sel"),
    (r"stand up|stands up", r"stand|stood|get up|got up|gets up|getting up|\brise|\brose|on (?:their|his|her) feet|upright|get to (?:their|his|her) feet"),
    (r"stand still|stands still", r"still|motionless|not moving|didn'?t move|did not move|stationary|stay|stood|pause|linger|wait|idle|in place|frozen|hang|hung|loiter|stop"),
    (r"lie down", r"\blie|\blay|lying|laid|lain|lies|flat|stretch(?:ed)? out|horizontal"),
    (r"talk to another person|talks to another person|meet and talk", r"talk|chat|speak|spoke|convers|word|discuss|natter|gab|\bsay|\bsaid|exchange"),
    (r"\bmeet\b", r"meet|met|together|bump into|run into|ran into|encounter|get together|come together|link up|catch up"),
    (r"text on a phone|texts on a phone", r"text|messag|typing|type|tap"),
    (r"talk on a phone|talks on a phone", r"call|phone|ring|on the line"),
    (r"laptop", r"laptop|computer|notebook|macbook"),
    (r"read a document|reads a document", r"read|document|paper|paperwork|file|letter|sheet"),
    (r"buy something|buys something", r"buy|bought|purchas|pay|paid|checkout|check out|transaction|shopping|ring up|spend|spent|money"),
    (r"\bclose|\bcloses", r"clos|shut|slam"),
    (r"\bopen\b|\bopens\b", r"open"),
    (r"carry a heavy object|carries a heavy object", r"carr|lug|haul|heav|lift|hump|cart"),
    (r"heavy", r"heav|bulky|weight|big|large|hefty"),
    (r"pick up|picks up", r"pick|grab|take|took|lift|collect|snatch|scoop|nab|get hold|got hold|hoist|snag"),
    (r"put an object down|puts an object down|put down", r"\bput|place|set|drop|leave|left|lay|laid|rest|dump|plonk|deposit"),
    (r"\bsteal", r"steal|stole|nick|swip|pinch|shoplift|thie|theft|take|took|lift|pocket|run off with|walk off with|nab|snatch|rob|make off|made off|rip"),
    (r"leave a package behind", r"leave|left|abandon|unattended|ditch|behind|forgot|dump|walk away|walked away|drop"),
    (r"package", r"package|parcel|box|bag|item|something|anything|stuff"),
    (r"hand an object|hands an object", r"hand|pass|give|gave|transfer|handover|slip"),
    (r"\bhug\b", r"hug|embrac|cuddl|arms around|squeeze"),
    (r"shake hands with or touch", r"shake|shook|handshake|touch|contact|pat"),
    (r"ride a bicycle|ride through|cyclist|bicycle", r"bike|bicycl|cycl|ride|rode|pedal"),
    (r"get into a vehicle", r"get in|got in|getting in|climb in|hop in|hopped in|jump in|enter|board|into"),
    (r"get out of a vehicle", r"get out|got out|step out|stepped out|climb out|hop out|hopped out|jump out|exit|leave|left|out of"),
    (r"load something into", r"\bload|put|pack|stow|into|in the"),
    (r"unload", r"unload|take out|took out|remov|empt|out of|offload"),
    (r"come in through|comes in through", r"enter|come in|came in|coming in|walk in|walked in|arriv|go in|went in|through|in via|step in|stepped in|way in|entry|entrance"),
    (r"leave through|leaves through", r"leav|left|exit|walk out|walked out|go out|went out|head out|headed out|out through|out via|depart|step out|stepped out|way out"),
    (r"door or gate", r"door|gate|entrance|doorway|exit|entry|way (?:in|out)|opening"),
    (r"vehicle door", r"(?:vehicle|car|van|truck|auto)(?:'s)? door|door of (?:a|the) (?:vehicle|car)|door on (?:a|the) (?:vehicle|car)"),
    (r"car trunk", r"trunk|boot|tailgate|hatch|back of (?:a|the) car"),
    (r"come out of the shop|comes out of the shop", r"out|exit|leav|left|emerg"),
    (r"walk into the shop", r"\binto\b|\bin\b|enter|inside"),
    (r"shop", r"shop|store|boutique|premises"),
    (r"shop window", r"window"),
    (r"look at the shop window|looks at the shop window", r"look|brows|gaz|peer|check out|checked out|eye|glance|window ?shop|view"),
    (r"drop someone off", r"drop|let .{0,15}(?:out|off)|leave|left|set .{0,12}down"),
    (r"pick someone up", r"pick|collect|grab|get|lift|ride"),
    (r"u-turn", r"u-?turn|turn(?:ed)? around|turn back|180|flip"),
    (r"\breverse", r"revers|back(?:ed|ing)? up|back(?:ed|ing)? out|backward"),
    (r"start moving|starts moving", r"start|pull away|pulled away|pull off|drive off|drove off|move off|moved off|set off|begin|began|get going|got going|take off|took off|get moving|got moving|move|moving|going|roll"),
    (r"\bstop\b|\bstops\b", r"stop|halt|pull up|pulled up|come to a|came to a|brake|park|standstill|paus"),
    (r"turn left|turns left", r"\bleft"),
    (r"turn right|turns right", r"\bright"),
    (r"drive through", r"driv|drove|pass|past|go by|went by|come through|came through|through|cross|roll|zoom|cruise"),
    (r"walked through", r"walk|pass|through|cross|go by|went by|stroll"),
    (r"\bappear", r"appear|show|see|seen|spot|visible|in view|into view|turn|present|there|any|pop up|come by|pass|in the (?:clip|video|footage)|\bis in\b"),
    (r"\bvisible\b", r"visible|in view|see|seen|on screen|in frame|in shot|show|present|there|count|could see|spot"),
    (r"nobody in view", r"nobody|no one|no-one|empty|no people|deserted|vacant|unoccupied|zero people|clear|no person|not a soul|unattended"),
    (r"\banimal", r"animal|creature|critter|wildlife|beast|living thing"),
]
QUANT = [
    (r"\bfirst\b", r"first|earliest|1st|initial|start|begin|the very first"),
    (r"how many times|how often", r"times|often|occasions|instances|frequen|number of times|count|how many"),
    (r"at the same time", r"same time|at once|simultaneous|at one time|at a time|together|at any (?:one )?(?:moment|time|point)|single moment|one moment"),
    (r"largest number", r"most|max|largest|biggest|highest|peak|greatest"),
    (r"in total", r"total|altogether|in all|overall|all together|all told|whole"),
    (r"different people", r"different|unique|distinct|individual|separate|how many people"),
    (r"moving vehicles", r"moving|in motion|on the move|driving|in transit|travel"),
    (r"for a while", r"while|time|long|bit|some time|period|minute|moment|stretch|spell"),
]
THINGS_COUNT = r"how many (?:people|persons|cars|bicycles|bikes|vehicles|different)|largest number|number of (?:people|cars|bicycles|vehicles)"


def _times(s: str):
    return re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", s)


def _same_time(t: str, text: str) -> bool:
    alts = {t, t.lstrip("0") if t[0] == "0" else "0" + t}
    return any(re.search(rf"(?<![\d:]){re.escape(a)}(?![\d:])", text) for a in alts)


def check(rw: str, q: dict):
    """-> (None, list of checks passed) if the rewrite keeps the meaning, else (failed check, passed so far)"""
    t, o = rw.lower().strip(), q["question"].lower()
    ok = []
    if "\n" in rw or not 2 <= len(t.split()) <= 40:
        return "length", ok
    if re.sub(r"\W+", " ", t).strip() == re.sub(r"\W+", " ", o).strip():
        return "copy", ok
    at = q["answer_type"]
    if at == "yesno":
        if re.search(NOT_YESNO, t) or not re.search(YESNO_FORM, t):
            return "answer_type", ok
    elif not re.search(ANSWER[at], t):
        return "answer_type", ok
    if at == "count":
        events = bool(re.search(r"how many times|how often", o))
        if events and re.search(THINGS_COUNT, t) and not re.search(r"times|often", t):
            return "count:events_vs_things", ok
        if not events and re.search(r"how many times|how often|number of times", t):
            return "count:things_vs_events", ok
    ok.append(f"answer_type={at}")
    for tm in _times(q["question"]):
        if not _same_time(tm, rw):
            return "clock_time", ok
        ok.append(f"clock {tm}")
    if re.search(r"\bafter \d", o):
        if not re.search(r"\b(?:after|since|later than|past|passed|beyond|following|from|once)\b", t):
            return "after", ok
        ok.append("after")
    if re.search(r"\bat \d", o) and not re.search(r"\b(?:at|exactly|precisely|right at|@)\b", t):
        return "at_time", ok
    nums_o = set(re.findall(r"\d+", o))
    if not set(re.findall(r"\d+", t)) <= nums_o | {"1"} and not (set(re.findall(r"\d+", t)) - nums_o <= {"180"} and "u-turn" in o):
        return "new_number", ok
    for pat, need in QUANT:
        if re.search(pat, o):
            if not re.search(need, t):
                return f"quantifier:{pat.strip(chr(92) + 'b')}", ok
            ok.append(f"kept '{re.sub(r'[^a-z ]', '', pat)}'")
    # subject kind
    veh = [v for v in VEHICLE_NOUNS if re.search(rf"\b{v}s?\b", o) and not (v == "car" and re.search(r"car trunk", o))]
    if veh:
        for v in veh:
            if not re.search(VEHICLE_NOUNS[v], t):
                return f"vehicle:{v}", ok
        ok.append("vehicle=" + "/".join(veh))
    elif re.search(r"\bvehicle", o):
        if not re.search(GENERIC_VEHICLE, t):
            return "vehicle", ok
        if re.search(r"\b(?:car|bus|truck|van|lorry|motorbike|motorcycle)s?\b", t) and not re.search(r"vehicle|car door|car trunk", t) \
                and "vehicle door" not in o:
            return "vehicle:narrowed", ok
        ok.append("vehicle")
    if re.search(r"\b(?:anyone|someone|person|people|nobody)\b", o) and not re.search(r"\banimal|vehicle", o):
        if not re.search(PERSON, t) and not re.search(r"\bnobody in view", o):
            return "subject:person", ok
        if re.search(r"the person\b", o) and re.search(r"\b(?:people|two people|everyone|anyone|anybody|someone|somebody)\b", t) \
                and not re.search(r"the person|\bthey\b|\bhe\b|\bshe\b|the guy|this person|that person|the individual", t):
            return "subject:the_person", ok
        ok.append("subject=person")
    if re.search(r"another person|two people", o):
        if not re.search(OTHER_PERSON, t):
            return "other_person", ok
        ok.append("second person")
    acts = [(p, need) for p, need in ACTION if re.search(p, o)]
    for p, need in acts:
        if not re.search(need, t):
            return f"action:{re.sub(r'[^a-z ]', '', p.split('|')[0]).strip()}", ok
    if acts:
        ok.append("action/object kept")
    # opposites the rewrite must not introduce
    for a, b_ in (("open", r"\bclos|\bshut"), ("clos", r"\bopen"), ("pick up", r"\bput (?:down|it down)|drop"),
                  ("come in", r"\bleav|\bexit"), ("leave", r"\benter|come in"), ("turn left", r"\bright\b"),
                  ("turn right", r"\bleft\b"), ("start moving", r"\bstop|halt"), ("text on", r"\bcall\b|\bring\b"),
                  ("talk on a phone", r"\btext"), ("sit down", r"stand|get up|lie"), ("stand up", r"\bsit\b|lie down"),
                  ("lie down", r"\bsit\b|stand"), ("get into", r"get out|exit"), ("get out", r"get in\b|into"),
                  ("unload", r"\bload\b|put .{0,10} in"), ("load something", r"unload|take out"),
                  ("come out of the shop", r"\binto\b|enter"), ("walk into the shop", r"come out|leav|exit")):
        if a in o and re.search(b_, t):
            return f"opposite:{a}", ok
    ok.append("no new numbers")
    return None, ok


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--force", action="store_true", help="overwrite an existing output (the benchmark's own file)")
    a = ap.parse_args()
    out_path = a.out
    if os.path.exists(out_path) and not a.force:
        sys.exit(f"{out_path} exists: it is the benchmark's reference rewrite file (rebuilding changes which qids get "
                 f"a vague rewrite once the question set has changed). Use --out elsewhere, or --force.")
    qs = [json.loads(l) for l in open(QUESTIONS)]
    qmap = {}
    for f in ("questions_hard.jsonl", "excluded.jsonl"):   # the set changes between releases: look up every qid ever
        fp = os.path.join(os.path.dirname(QUESTIONS), f)  # rewritten, but write rewrites for the current set only
        if os.path.exists(fp):
            qmap.update({q["qid"]: q for q in map(json.loads, open(fp))})
    qmap.update({q["qid"]: q for q in qs})
    current = {q["qid"] for q in qs}
    index = json.load(open(os.path.join(WORK, "text_index.json")))
    raw = {}
    bad_lines = 0
    for fp in sorted(glob.glob(os.path.join(WORK, "raw", "*.jsonl"))):
        for line in open(fp):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                cur = raw.setdefault(d["tid"], {"natural": [], "vague": []})
                for style in ("natural", "vague"):      # several files may add rewrites for one text
                    cur[style] += [x for x in d.get(style) or [] if isinstance(x, str)]
            except (json.JSONDecodeError, KeyError, TypeError):
                bad_lines += 1
    stats = collections.Counter()
    reasons = {"natural": collections.Counter(), "vague": collections.Counter()}
    accepted = {}
    rejected = []
    for tid, info in index.items():
        q0 = qmap[info["qids"][0]]
        acc = {"natural": [], "vague": []}
        for style in ("natural", "vague"):
            seen = set()
            for rw in (raw.get(tid) or {}).get(style, []) or []:
                if not isinstance(rw, str):
                    continue
                stats[f"{style}_written"] += 1
                why, ok = check(rw, q0)
                key = re.sub(r"\W+", " ", rw.lower()).strip()
                if why is None and key in seen:
                    why = "duplicate"
                if why:
                    reasons[style][why] += 1
                    rejected.append({"tid": tid, "style": style, "question": q0["question"], "rewrite": rw, "why": why})
                    continue
                seen.add(key)
                acc[style].append((rw.strip(), "; ".join(ok)))
        accepted[tid] = acc
    out = []
    singles = 0
    for tid, info in index.items():
        qids = info["qids"]
        nat, vag = accepted[tid]["natural"], accepted[tid]["vague"]
        n_vague = round(len(qids) / 3)
        if n_vague == 0:                       # one-question texts: every third one gets a vague rewrite
            singles += 1
            n_vague = 1 if singles % 3 == 1 else 0
        for i, qid in enumerate(qids):
            if qid not in current:
                continue
            if nat:
                rw, ck = nat[i % len(nat)]
                out.append({"qid": qid, "style": "natural", "paraphrase": rw, "checked": True, "check": ck})
            else:
                stats["qid_without_natural"] += 1
            if i < n_vague:
                if vag:
                    rw, ck = vag[i % len(vag)]
                    out.append({"qid": qid, "style": "vague", "paraphrase": rw, "checked": True, "check": ck})
                else:
                    stats["vague_wanted_but_none_passed"] += 1
    with open(out_path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(WORK, "rejected.jsonl"), "w") as f:
        for r in rejected:
            f.write(json.dumps(r) + "\n")
    c = collections.Counter(r["style"] for r in out)
    summary = {"questions": len(qs), "texts": len(index), "texts_with_output": len(raw), "bad_lines": bad_lines,
               "written": {s: stats[f"{s}_written"] for s in ("natural", "vague")},
               "rejected": {s: sum(reasons[s].values()) for s in ("natural", "vague")},
               "rejection_rate": {s: round(sum(reasons[s].values()) / max(stats[f"{s}_written"], 1), 3) for s in ("natural", "vague")},
               "reasons": {s: dict(reasons[s].most_common()) for s in ("natural", "vague")},
               "output_lines": dict(c), "qids_with_natural": len({r["qid"] for r in out if r["style"] == "natural"}),
               "qids_with_vague": len({r["qid"] for r in out if r["style"] == "vague"}),
               "qid_without_natural": stats["qid_without_natural"],
               "vague_wanted_but_none_passed": stats["vague_wanted_but_none_passed"]}
    json.dump(summary, open(os.path.join(WORK, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
