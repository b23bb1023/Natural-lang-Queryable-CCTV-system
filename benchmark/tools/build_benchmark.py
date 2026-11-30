"""Build the benchmark (questions + video registry) from human annotations.

Every answer comes from a dataset's own human labels (or, for the animal clips, from the clip title); nothing is
taken from a model. Generation is deterministic (fixed seed), so the same inputs give the same files.

    python benchmark/tools/build_benchmark.py            # writes benchmark/data/{videos,questions}.jsonl + stats

Sources (see benchmark/SOURCES.md for licences): MEVA (activities), UrbanTracker (road-user tracks), CAVIAR
(behaviour contexts), PIROPO and Mall (people counts), GMDCSA-24 (falls), animal camera clips (Wikimedia Commons).
"""
import csv
import glob
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
ROOT = os.path.normpath(os.path.join(BENCH, ".."))
EXT = os.path.join(ROOT, "data", "external")
sys.path.insert(0, ROOT)

from cctv_memory.external_datasets import _kpf, load_mall, load_piropo  # noqa: E402

NAME, VERSION = "CCTV-MemQA", "1.0.0-rc2"   # working title; rename here
SEED = 20261130
RESEARCH_SOURCES = {"UrbanTracker", "CAVIAR", "PIROPO", "Mall"}   # research-use terms (see SOURCES.md)
TIME_TOL_S = 2.0           # a timestamp is right if it falls in an evidence window widened by this much
rng = random.Random(SEED)


# ----------------------------------------------------------------------------------------------------- helpers
def count_tol(n: int) -> int:
    """Allowed absolute error for a count answer (reported next to exact accuracy)."""
    return 0 if n <= 2 else 1 if n <= 10 else max(1, round(0.1 * n))


def clock(start: datetime, t: float) -> str:
    return (start + timedelta(seconds=t)).strftime("%H:%M")


def pick(*templates):
    return rng.choice(templates)


class Builder:
    def __init__(self):
        self.videos, self.questions = [], []
        self._n = Counter()

    def video(self, **v):
        v.setdefault("segment", None)
        self.videos.append(v)
        return v

    def q(self, v, task, capability, question, answer_type, answer, evidence=(), template="", provenance=None,
          tolerance=None, time_filter=None):
        vid = v["video_id"]
        self._n[vid] += 1
        item = {"qid": f"{vid.replace('/', '-')}-{self._n[vid]:03d}", "video_id": vid, "question": question,
                "task": task, "capability": capability, "answer_type": answer_type, "answer": answer,
                "evidence": [[round(a, 2), round(b, 2)] for a, b in evidence], "template": template,
                "provenance": provenance or {}, "conditions": v["conditions"]}
        if tolerance is not None:
            item["tolerance"] = tolerance
        if time_filter is not None:
            item["time_filter"] = time_filter
        lic = (provenance or {}).get("license", "")
        item["tier"] = "research" if v["source"] in RESEARCH_SOURCES or "NC" in lic else "open"
        self.questions.append(item)


def sha256(path, cache={}):
    if path not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        cache[path] = h.hexdigest()
    return cache[path]


def probe(path):
    """fps, frame count, width, height. FrameSource counts frames by decoding for containers whose headers
    are unreliable (MPEG-1, WebM, Ogg), which OpenCV's reported count gets wrong."""
    from cctv_memory.video_io import FrameSource
    src = FrameSource(path)
    return src.fps, len(src), src.width, src.height


def rel(path):
    return os.path.relpath(path, EXT)


# ------------------------------------------------------------------------------------- events from instances
def event_questions(b, v, cap, any_subj, some_subj, vp, inst, prov, start, allow_count=True, n_filter=1, clear=None):
    """Yes/no, first-time and how-many questions for one kind of event with instances [(t_lo, t_hi), ...].
    clear: per instance, whether its actors are clearly visible (see VISIBILITY); stored in the provenance and
    used by the scope filter."""
    order = sorted(range(len(inst)), key=lambda i: inst[i])
    flags = [bool(clear[i]) for i in order] if clear is not None else None
    inst = [inst[i] for i in order]

    def pv(idx):   # provenance with the visibility of this question's evidence, in evidence order
        return prov if flags is None else {**prov, "visible": [flags[i] for i in idx]}
    yes_tpl = pick("Did {a} {vp}?", "Did {a} {vp} at any point?", "Is there a moment when {s} {vps}?")
    vps = third_person(vp)
    b.q(v, "event_occurrence", cap, yes_tpl.format(a=any_subj, s=some_subj, vp=vp, vps=vps), "yesno", True,
        inst, "evt_yes", pv(range(len(inst))))
    first = inst[0]
    win = [w for w in inst if w[0] <= first[0] + 3.0]   # near-simultaneous starts are all acceptable
    b.q(v, "temporal_localization", cap,
        pick("When did {s} first {vp}?", "At what time did {s} {vp} for the first time?").format(s=some_subj, vp=vp),
        "timestamp", {"windows": [[round(a, 2), round(c, 2)] for a, c in win]}, win, "evt_first", pv(range(len(win))))
    if allow_count and len(inst) <= 15:
        b.q(v, "event_counting", cap,
            pick("How many times did {s} {vp}?", "How often did {s} {vp}?").format(s=some_subj, vp=vp),
            "count", len(inst), inst, "evt_count", pv(range(len(inst))), tolerance=count_tol(len(inst)))
    dur = v["duration_s"]
    for _ in range(n_filter):     # "after HH:MM" with no instance within 10 s of the cut
        cuts = [m * 60.0 - start.second - start.microsecond / 1e6 for m in range(1, int(dur // 60) + 1)]
        cuts = [c for c in cuts if 20 < c < dur - 20 and all(abs(c - a) > 10 and abs(c - z) > 10 for a, z in inst)]
        if not cuts:
            return
        c = rng.choice(cuts)
        idx = [i for i, w in enumerate(inst) if w[0] > c]
        after = [inst[i] for i in idx]
        b.q(v, "event_occurrence", cap, f"Did {any_subj} {vp} after {clock(start, c)}?", "yesno", bool(after),
            after, "evt_after", pv(idx), time_filter={"after_s": round(c, 2), "clock": clock(start, c)})


def third_person(vp):
    w = vp.split(" ", 1)
    head = w[0]
    irregular = {"have": "has", "do": "does", "go": "goes"}
    if head in irregular:
        h = irregular[head]
    elif head.endswith(("s", "sh", "ch", "x")):
        h = head + "es"
    elif head.endswith("y") and head[-2:-1] not in "aeiou":
        h = head[:-1] + "ies"
    else:
        h = head + "s"
    return h + (" " + w[1] if len(w) > 1 else "")


# ------------------------------------------------------------------------------------------------------- MEVA
MEVA_ACT = {   # activity -> (capability, subject, verb phrase)
    "person_enters_scene_through_structure": ("entry_exit", "person", "come in through a door or gate"),
    "person_exits_scene_through_structure": ("entry_exit", "person", "leave through a door or gate"),
    "person_picks_up_object": ("object_interaction", "person", "pick up an object"),
    "person_puts_down_object": ("object_interaction", "person", "put an object down"),
    "person_abandons_package": ("object_interaction", "person", "leave a package behind"),
    "person_transfers_object": ("object_interaction", "person", "hand an object to another person"),
    "person_carries_heavy_object": ("object_interaction", "person", "carry a heavy object"),
    "person_steals_object": ("object_interaction", "person", "steal an object"),
    "person_sits_down": ("posture", "person", "sit down"),
    "person_stands_up": ("posture", "person", "stand up"),
    "person_talks_to_person": ("social_interaction", "person", "talk to another person"),
    "hand_interacts_with_person": ("social_interaction", "person", "shake hands with or touch another person"),
    "person_embraces_person": ("social_interaction", "person", "hug another person"),
    "person_texts_on_phone": ("fine_grained_action", "person", "text on a phone"),
    "person_talks_on_phone": ("fine_grained_action", "person", "talk on a phone"),
    "person_reads_document": ("fine_grained_action", "person", "read a document"),
    "person_purchases": ("fine_grained_action", "person", "buy something"),
    "person_interacts_with_laptop": ("fine_grained_action", "person", "use a laptop"),
    "person_opens_facility_door": ("entry_exit", "person", "open a door"),
    "person_closes_facility_door": ("entry_exit", "person", "close a door"),
    "person_rides_bicycle": ("vehicle_motion", "person", "ride a bicycle"),
    "person_enters_vehicle": ("person_vehicle", "person", "get into a vehicle"),
    "person_exits_vehicle": ("person_vehicle", "person", "get out of a vehicle"),
    "person_opens_vehicle_door": ("person_vehicle", "person", "open a vehicle door"),
    "person_closes_vehicle_door": ("person_vehicle", "person", "close a vehicle door"),
    "person_opens_trunk": ("person_vehicle", "person", "open a car trunk"),
    "person_closes_trunk": ("person_vehicle", "person", "close a car trunk"),
    "person_loads_vehicle": ("person_vehicle", "person", "load something into a vehicle"),
    "person_unloads_vehicle": ("person_vehicle", "person", "unload something from a vehicle"),
    "vehicle_picks_up_person": ("person_vehicle", "vehicle", "pick someone up"),
    "vehicle_drops_off_person": ("person_vehicle", "vehicle", "drop someone off"),
    "vehicle_starts": ("vehicle_motion", "vehicle", "start moving"),
    "vehicle_stops": ("vehicle_motion", "vehicle", "stop"),
    "vehicle_turns_left": ("vehicle_motion", "vehicle", "turn left"),
    "vehicle_turns_right": ("vehicle_motion", "vehicle", "turn right"),
    "vehicle_makes_u_turn": ("vehicle_motion", "vehicle", "make a U-turn"),
    "vehicle_reverses": ("vehicle_motion", "vehicle", "reverse"),
}
SUBJ = {"person": ("anyone", "someone"), "vehicle": ("any vehicle", "a vehicle")}


# an activity is clearly visible when every actor is big enough during it (median box over the activity span, in
# pixels of the 1080p MEVA frames): people >= 110 px tall, carried objects >= 32 px on the short side, vehicles and
# bicycles >= 80 / 60 px wide. Actors without geometry are not visible. (MEVA medians: people 132 px tall, objects
# ~47 px, vehicles 115 px wide.)
VISIBILITY = {"person": ("h", 110), "vehicle": ("w", 80), "bicycle": ("w", 60), "object": ("min", 32)}


def meva_visibility(base):
    import statistics
    types = {}
    for r in _kpf(base + ".types.yml"):
        t = r.get("types")
        if t:
            types[t["id1"]] = max(t["cset3"].items(), key=lambda kv: kv[1])[0]
    boxes = defaultdict(dict)
    for r in _kpf(base + ".geom.yml"):
        g = r.get("geom")
        if g:
            x1, y1, x2, y2 = (float(x) for x in g["g0"].split())
            boxes[g["id1"]][int(g["ts0"])] = (x2 - x1, y2 - y1)

    def visible(act, lo, hi):
        for ac in act.get("actors", []):
            i = ac["id1"]
            typ = types.get(i, "other")
            kind = typ if typ in VISIBILITY else "object"
            bs = [wh for f, wh in boxes[i].items() if lo <= f <= hi]
            if not bs:
                return False
            w, h = statistics.median(x[0] for x in bs), statistics.median(x[1] for x in bs)
            dim, thr = VISIBILITY[kind]
            val = {"h": h, "w": w, "min": min(w, h)}[dim]
            if val < thr:
                return False
        return True
    return visible


def meva_quality():
    """'audited' for clips in MEVA's kitware set, 'training' for kitware-meva-training (from the repo listing)."""
    p = os.path.join(BENCH, "tools", "meva_annotation_index.json")
    if not os.path.exists(p):
        return {}
    return {path.split("/")[-1].replace(".activities.yml", ""): ("audited" if sub == "kitware" else "training")
            for sub, path in json.load(open(p))}


def meva(b):
    cams = {}
    with open(os.path.join(EXT, "meva_kf1", "metadata", "meva-kf1-metadata", "meva-kf1-cameras.csv")) as f:
        for r in csv.DictReader(f):
            cams["G" + r["Camera ID"]] = r
    quality = meva_quality()
    for root in ("meva_kf1", "meva_kf1_r3"):
        for path in sorted(glob.glob(os.path.join(EXT, root, "videos", "*.avi"))):
            clip = os.path.basename(path).replace(".r13.avi", "")
            ann = os.path.join(EXT, root, "annotations", clip + ".activities.yml")
            if not os.path.exists(ann):
                continue
            date, t0, _, site, cam = clip.split(".")
            start = datetime.strptime(f"{date} {t0}", "%Y-%m-%d %H-%M-%S")
            fps, n, w, h = probe(path)
            fps = fps or 30.0
            c = cams.get(cam, {})
            cond = {"source": "MEVA", "scene": f"{site} campus", "setting": "indoor" if c.get("interior / exterior") == "int"
                    else "outdoor", "sensor": "infrared" if c.get("EO/IR") == "IR" else "visible",
                    "resolution": f"{w}x{h}", "camera_motion": "ptz_patrol" if "patrol" in (c.get("notes") or "") else "static",
                    "viewpoint": "elevated"}
            v = b.video(video_id=f"meva/{clip}", source="MEVA", file=rel(path), license="CC BY 4.0",
                        url=f"https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/{date}/{t0[:2]}/{clip}.r13.avi",
                        fps=round(fps, 3), frames=n, duration_s=round(n / fps, 2), width=w, height=h,
                        start_time=start.isoformat(), start_time_synthetic=False, sha256=sha256(path),
                        conditions=cond, label_quality=quality.get(clip, "unknown"))
            inst = defaultdict(list)
            vis = meva_visibility(ann[:-len(".activities.yml")])
            for r in _kpf(ann):
                a = r.get("act")
                if not a:
                    continue
                name = max(a["act2"].items(), key=lambda kv: kv[1])[0]
                lo, hi = a["timespan"][0]["tsr0"]
                inst[name].append((lo / fps, hi / fps, a.get("id2"), vis(a, lo, hi)))
            has_vehicles = any(k.startswith("vehicle_") or "vehicle" in k or "trunk" in k for k in inst) or \
                cond["setting"] == "outdoor"
            prov = lambda name: {"source": "MEVA", "label": name, "label_quality": v["label_quality"],  # noqa: E731
                                 "activity_ids": [x[2] for x in inst[name]][:50]}
            present = sorted((k for k in inst if k in MEVA_ACT), key=lambda k: -len(inst[k]))
            n0 = len(b.questions)
            for k in present[:7]:
                cap, who, vp = MEVA_ACT[k]
                a, s = SUBJ[who]
                event_questions(b, v, cap, a, s, vp, [(x[0], x[1]) for x in inst[k]], prov(k), start,
                                clear=[x[3] for x in inst[k]])
            yn = [q["answer"] for q in b.questions[n0:] if q["answer_type"] == "yesno"]
            n_yes = 2 * max(3, sum(yn) - (len(yn) - sum(yn)))     # negatives balance this clip's yes answers
            # negatives: activity types MEVA annotates exhaustively that this clip does not contain
            pool = [k for k in MEVA_ACT if k not in inst and (has_vehicles or MEVA_ACT[k][1] == "person" and
                                                                "vehicle" not in k and "trunk" not in k)]
            for k in rng.sample(pool, min(len(pool), n_yes // 2)):
                cap, who, vp = MEVA_ACT[k]
                b.q(v, "event_occurrence", cap, pick("Did {a} {vp}?", "Did {a} {vp} at any point?").format(
                    a=SUBJ[who][0], vp=vp), "yesno", False, [], "evt_no",
                    {"source": "MEVA", "label": k, "label_quality": v["label_quality"], "negative": "exhaustive activity labels"})


# ------------------------------------------------------------------------------------------------ UrbanTracker
UT = {"rouen": ("street intersection", "2026-03-04 08:10:00"), "stmarc": ("street intersection", "2026-03-04 17:42:00"),
      "sherbrooke": ("street intersection", "2026-03-05 12:05:00"), "atrium": ("university atrium", "2026-03-05 10:31:00")}
UT_NOUN = {"pedestrians": ("person", "people", "pedestrian"), "car": ("car", "cars", "car"),
           "bicycle": ("bicycle", "bicycles", "cyclist"), "motorcycle": ("motorcycle", "motorcycles", "motorcycle"),
           "bus": ("bus", "buses", "bus"), "truck": ("truck", "trucks", "truck")}


def urbantracker(b):
    for scene, (desc, st) in UT.items():
        d = os.path.join(EXT, "urbantracker", scene)
        video = os.path.join(d, f"{scene}_video.avi")
        db = glob.glob(os.path.join(d, "annotations", "*", f"{scene}_gt.sqlite"))[0]
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        tnames = {r[0]: (r[1] or "").lower() for r in con.execute("SELECT road_user_type, type_string FROM objects_type")}
        otype = {oid: tnames.get(rt, "unknown") for oid, rt in con.execute("SELECT object_id, road_user_type FROM objects")}
        span = defaultdict(lambda: [10 ** 9, -1])
        per_frame = defaultdict(Counter)
        for oid, fr in con.execute("SELECT object_id, frame_number FROM bounding_boxes"):
            s = span[oid]
            s[0], s[1] = min(s[0], fr), max(s[1], fr)
            per_frame[fr][otype.get(oid, "unknown")] += 1
        lo, hi = con.execute("SELECT MIN(frame_number), MAX(frame_number) FROM bounding_boxes").fetchone()
        con.close()
        fps, n, w, h = probe(video)
        fps = fps or 25.0
        start = datetime.fromisoformat(st)
        seg = [int(lo), int(hi)]
        dur = (hi - lo + 1) / fps
        cond = {"source": "UrbanTracker", "scene": desc, "setting": "indoor" if scene == "atrium" else "outdoor",
                "sensor": "visible", "resolution": f"{w}x{h}", "camera_motion": "static",
                "viewpoint": "high" if scene in ("atrium", "sherbrooke") else "elevated"}
        v = b.video(video_id=f"urbantracker/{scene}", source="UrbanTracker", file=rel(video),
                    license="see SOURCES.md", url="https://www.jpjodoin.com/urbantracker/dataset.html", fps=round(fps, 3),
                    frames=n, duration_s=round(dur, 2), width=w, height=h, segment=seg, start_time=start.isoformat(),
                    start_time_synthetic=True, sha256=sha256(video), conditions=cond, label_quality="audited")
        prov = {"source": "UrbanTracker", "label": "road-user tracks", "label_quality": "audited"}
        tt = lambda fr: (fr - lo) / fps   # noqa: E731  seconds from the segment start
        by_type = defaultdict(list)
        for oid, (a, z) in span.items():
            if (z - a + 1) / fps >= 0.5:
                by_type[otype.get(oid, "unknown")].append((tt(a), tt(z)))
        for typ, (sing, plur, agent) in UT_NOUN.items():
            # UrbanTracker labels road users that move through the scene (parked cars are not labelled), so
            # vehicle questions ask about vehicles that drove through
            occ = sorted(by_type.get(typ, []))
            ped = typ == "pedestrians"
            cap = "people" if ped else "vehicles"
            moved = "appear" if ped else "ride through" if typ == "bicycle" else "drive through"
            if not occ:
                if typ in ("bus", "truck", "motorcycle", "bicycle"):
                    b.q(v, "existence", cap, pick(f"Did a {sing} {moved}?", f"Did any {sing} {moved} the scene?"),
                        "yesno", False, [], "exist_no", {**prov, "negative": "exhaustive road-user labels"})
                continue
            b.q(v, "existence", cap, f"Did any {plur} appear?" if ped else pick(f"Did a {agent if typ == 'bicycle' else sing} {moved}?",
                f"Did any {plur} {moved} the scene?"), "yesno", True, occ, "exist_yes", prov)
            b.q(v, "counting", cap, pick(f"How many {plur} appear in the video?", f"How many {plur} were there in total?")
                if ped else pick(f"How many {plur} {moved} the scene?", f"How many {plur} {moved}?"),
                "count", len(occ), occ, "count_total", prov, tolerance=count_tol(len(occ)))
            if occ[0][0] > TIME_TOL_S + 1:
                win = [x for x in occ if x[0] <= occ[0][0] + 3]
                b.q(v, "temporal_localization", cap, f"When did the first {agent} appear?" if ped else
                    f"When did the first {agent} {moved}?", "timestamp",
                    {"windows": [[round(a, 2), round(a + 2, 2)] for a, _ in win]}, [(a, a + 2) for a, _ in win],
                    "first_appear", prov)
        for cap, keys, noun in (("people", ("pedestrians",), "people"), ("vehicles", ("car", "bus", "truck", "motorcycle"), "moving vehicles")):
            series = [(fr, sum(c[k] for k in keys)) for fr, c in per_frame.items()]
            if not series:
                continue
            mx = max(x for _, x in series)
            if mx >= 2:
                peak = [tt(fr) for fr, x in series if x == mx]
                b.q(v, "counting", cap, f"What was the largest number of {noun} visible at the same time?", "count", mx,
                    [(min(peak), max(peak))], "count_max", prov, tolerance=count_tol(mx))


# ------------------------------------------------------------------------------------------------------ CAVIAR
CAV = {"shop enter": ("entry_exit", "anyone", "someone", "walk into the shop"),
       "shop exit": ("entry_exit", "anyone", "someone", "come out of the shop"),
       "windowshop": ("people", "anyone", "someone", "stop in front of the shop window"),
       "immobile": ("people", "anyone", "someone", "stand still for a while"),
       "meeting": ("social_interaction", "two people", "two people", "meet and talk")}
CAV_START = {"OneLeaveShop1": "2026-02-11 14:22:00", "OneStopMoveEnter1": "2026-02-11 15:06:00"}


def caviar(b):
    root = os.path.join(EXT, "caviar_set2_lisbon")
    labels_by_scenario = defaultdict(set)
    parsed = {}
    for seq in sorted(os.listdir(root)):
        xml = glob.glob(os.path.join(root, seq, "*.xml"))
        vid = glob.glob(os.path.join(root, seq, "*.mpg"))
        if not xml or not vid:
            continue
        ctx = defaultdict(list)       # context -> [(frame, object id)]
        people = {}                   # object id -> [first, last] (individuals only, groups excluded)
        n_frames = 0
        for fr in ET.parse(xml[0]).getroot().iter("frame"):
            f = int(fr.get("number"))
            n_frames = max(n_frames, f + 1)
            for ob in fr.iter("object"):
                oid = int(ob.get("id"))
                role = (ob.findtext(".//role") or "").strip()
                c = (ob.findtext(".//context") or "").strip()
                if not role.endswith("s"):
                    s = people.setdefault(oid, [f, f])
                    s[1] = f
                if c in CAV:
                    ctx[c].append((f, oid))
        parsed[seq] = (xml[0], vid[0], ctx, people, n_frames)
        labels_by_scenario[re.sub(r"(cor|front)$", "", seq)] |= set(ctx)
    for seq, (xml, video, ctx, people, n_frames) in parsed.items():
        scen = re.sub(r"(cor|front)$", "", seq)
        fps = 25.0
        start = datetime.fromisoformat(CAV_START.get(scen, "2026-02-11 12:00:00"))
        _, n, w, h = probe(video)
        cond = {"source": "CAVIAR", "scene": "shopping-centre corridor", "setting": "indoor", "sensor": "visible",
                "resolution": f"{w}x{h}", "camera_motion": "static",
                "viewpoint": "elevated" if seq.endswith("cor") else "frontal"}
        v = b.video(video_id=f"caviar/{seq}", source="CAVIAR", file=rel(video), license="see SOURCES.md",
                    url="https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2/", fps=fps, frames=n, duration_s=round(n / fps, 2),
                    width=w, height=h, start_time=start.isoformat(), start_time_synthetic=True, sha256=sha256(video),
                    conditions=cond, label_quality="audited")
        prov = lambda lab: {"source": "CAVIAR", "label": lab, "label_quality": "audited"}  # noqa: E731
        occ = [((a) / fps, (z) / fps) for a, z in people.values() if (z - a) / fps >= 1.0]
        if occ:
            b.q(v, "counting", "people", pick("How many people appear in the video?", "How many different people walked through?"),
                "count", len(occ), sorted(occ), "count_total", prov("tracks"), tolerance=count_tol(len(occ)))
        for c, (cap, a, s, vp) in CAV.items():
            if c in ctx:
                inst = defaultdict(list)
                for f, oid in ctx[c]:
                    inst[oid].append(f)
                spans = sorted((min(fs) / fps, max(fs) / fps) for fs in inst.values() if (max(fs) - min(fs)) / fps >= 0.4)
                if spans:
                    event_questions(b, v, cap, a, s, vp, spans, prov(c), start, allow_count=len(spans) > 1, n_filter=0)
            elif c not in labels_by_scenario[scen]:      # absent from both views of the scenario: a safe "no"
                b.q(v, "event_occurrence", cap, f"Did {a} {vp}?", "yesno", False, [], "evt_no",
                    {**prov(c), "negative": "absent from both camera views"})


# --------------------------------------------------------------------------------------------- PIROPO and Mall
def counts_source(b, gt, video_id, source, desc, cond, st, url, licence, file, sample_times=4, rel_tol=0.0):
    frames = sorted(gt.counts)
    if not frames:
        return
    fps = gt.fps
    start = datetime.fromisoformat(st)
    t = {f: (f - frames[0]) / fps for f in frames}
    v = b.video(video_id=video_id, source=source, file=file, license=licence, url=url, fps=fps, frames=gt.n_frames,
                duration_s=round((frames[-1] - frames[0] + 1) / fps, 2), width=gt.width, height=gt.height,
                segment=[frames[0], frames[-1]], start_time=start.isoformat(), start_time_synthetic=True,
                sha256=None, conditions=cond, label_quality="audited")
    prov = {"source": source, "label": "per-frame people counts", "label_quality": "audited"}
    mx = max(gt.counts.values())
    tol = lambda n: max(count_tol(n), round(rel_tol * n))  # noqa: E731
    peak = [t[f] for f in frames if gt.counts[f] == mx]
    b.q(v, "counting", "people", pick("What was the largest number of people visible at the same time?",
                                      "At most, how many people were in view at once?"), "count", mx,
        [(min(peak), max(peak))], "count_max", prov, tolerance=tol(mx))
    empty = [t[f] for f in frames if gt.counts[f] == 0]
    b.q(v, "existence", "people", "Was there ever a moment with nobody in view?", "yesno", bool(empty),
        [(min(empty), max(empty))] if empty else [], "empty_ever", prov)
    dur = t[frames[-1]]
    gap = max(3.0, dur / (sample_times + 1))
    chosen = []
    for f in rng.sample(frames[len(frames) // 10: -len(frames) // 10 or None], len(frames) // 5 or 1):
        if len(chosen) < sample_times and all(abs(t[f] - t[g]) >= gap for g in chosen):
            chosen.append(f)
    for f in sorted(chosen):
        c = gt.counts[f]
        # the count must be stable for +-1 s around the asked time, otherwise "at 12:03:15" is ambiguous
        near = [gt.counts[g] for g in frames if abs(t[g] - t[f]) <= 1.0]
        if max(near) - min(near) > tol(c):
            continue
        hhmmss = (start + timedelta(seconds=t[f])).strftime("%H:%M:%S")
        b.q(v, "counting", "people", f"How many people were visible at {hhmmss}?", "count", c, [(t[f] - 1, t[f] + 1)],
            "count_at", prov, tolerance=tol(c), time_filter={"at_s": round(t[f], 2), "clock": hhmmss})


def piropo_mall(b):
    gt = load_piropo()
    src = gt.source if isinstance(gt.source, str) else os.path.dirname(gt.source[0])
    counts_source(b, gt, "piropo/omni1B_test2", "PIROPO", "office room (ceiling fisheye)",
                  {"source": "PIROPO", "scene": "office room", "setting": "indoor", "sensor": "visible",
                   "resolution": f"{gt.width}x{gt.height}", "camera_motion": "static", "viewpoint": "overhead_fisheye"},
                  "2026-01-20 09:15:00", "https://www.gti.ssr.upm.es/data/piropo", "see SOURCES.md", rel(src))
    gt = load_mall()
    src = gt.source if isinstance(gt.source, str) else os.path.dirname(gt.source[0])
    counts_source(b, gt, "mall/mall", "Mall", "shopping mall (crowd)",
                  {"source": "Mall", "scene": "shopping mall", "setting": "indoor", "sensor": "visible",
                   "resolution": f"{gt.width}x{gt.height}", "camera_motion": "static", "viewpoint": "elevated",
                   "crowd": "dense"}, "2026-01-24 13:40:00", "https://personal.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html",
                  "see SOURCES.md", rel(src), sample_times=6, rel_tol=0.15)


# ----------------------------------------------------------------------------------------------------- animals
ANIMALS = {   # clip -> (accepted names, scene, from the Commons title)
    "wolf_trail_camera": ({"wolf", "coyote", "dog", "canid"}, "forest trail"),
    "canada_lynx_trail_camera": ({"lynx", "bobcat", "cat", "wildcat"}, "forest trail"),
    "canada_geese_trail_camera": ({"goose", "geese", "duck", "bird"}, "forest trail"),
    "fox_family_cam": ({"fox", "foxes"}, "den entrance"),
    "cat_meowing_into_camera": ({"cat", "kitten"}, "garden"),
    "black_bear_trail_camera": ({"bear", "black bear"}, "forest trail"),
    "weasel_trail_camera": ({"weasel", "stoat", "ermine", "mink"}, "forest floor"),
    "jaguarundi_camera_trap": ({"jaguarundi", "cougar", "cat", "wildcat"}, "forest trail"),
    "small_mammals_camera_trap": (None, "forest floor, infrared night camera"),   # species not in the title
}


def animals(b):
    man = os.path.join(EXT, "animals_commons")
    for clip, (names, scene) in ANIMALS.items():
        p = glob.glob(os.path.join(man, clip + ".*"))
        if not p:
            continue
        fps, n, w, h = probe(p[0])
        fps = fps or 30.0
        cond = {"source": "Wikimedia Commons", "scene": scene, "setting": "outdoor",
                "sensor": "infrared" if "infrared" in scene else "visible",
                "resolution": f"{w}x{h}", "camera_motion": "static", "viewpoint": "ground_trail_camera"}
        v = b.video(video_id=f"animals/{clip}", source="Wikimedia Commons", file=rel(p[0]), license="see SOURCES.md",
                    url="https://commons.wikimedia.org/", fps=round(fps, 3), frames=n, duration_s=round(n / fps, 2),
                    width=w, height=h, start_time="2026-04-02T06:12:00", start_time_synthetic=True, sha256=sha256(p[0]),
                    conditions=cond, label_quality="title")
        prov = {"source": "Wikimedia Commons", "label": "clip title", "label_quality": "title"}
        b.q(v, "existence", "animals", pick("Is there an animal in this video?", "Did any animal appear?"), "yesno", True,
            [], "animal_yes", prov)
        if names:
            b.q(v, "recognition", "animals", "What kind of animal appears in the video?", "label", sorted(names), [],
                "animal_kind", prov)


# --------------------------------------------------------------------------------------------------- GMDCSA-24
OMNI = {"1": "fall", "2": "fallen", "3": "sit_down", "5": "lie_down", "7": "stand_up", "0": "walk"}
POSTURE_Q = {"sit_down": "sit down", "lie_down": "lie down", "stand_up": "stand up"}


def load_gmdcsa(root):
    """Clips with their fall / ADL folder label, description and lighting (from the per-subject CSVs), plus
    OmniFall's timed segments (labels/GMDCSA24.csv, CC BY-NC 4.0) where available."""
    timed = defaultdict(list)
    op = os.path.join(EXT, "omnifall_labels", "GMDCSA24.csv")
    if os.path.exists(op):
        for r in csv.DictReader(open(op)):
            timed[r["path"]].append((OMNI.get(r["label"]), float(r["start"]), float(r["end"])))
    clips = []
    for subj in sorted(glob.glob(os.path.join(root, "Subject *"))):
        sn = subj.rsplit(" ", 1)[-1]
        for kind in ("Fall", "ADL"):
            path = os.path.join(subj, kind + ".csv")
            if not os.path.exists(path):
                continue
            rows = list(csv.reader(open(path, encoding="utf-8-sig")))
            head = [h.strip().lower() for h in rows[0]]
            li = next((i for i, h in enumerate(head) if h.startswith("time of recording")), None)
            for r in rows[1:]:
                if not r or not r[0].strip().lower().endswith(".mp4"):
                    continue
                f = os.path.join(subj, kind, r[0].strip())
                if not os.path.exists(f):
                    continue
                light = (r[li].strip() if li is not None and len(r) > li else "Day")
                key = f"Subject_{sn}/{kind}/{r[0].strip()[:-4]}"
                clips.append({"id": f"s{sn}-{kind.lower()}-{r[0].strip()[:-4]}", "path": f, "fall": kind == "Fall",
                              "description": r[-1].strip(), "lighting": "night" if "night" in light.lower() else
                              "lights_off" if "off" in light.lower() else "day", "timed": timed.get(key, [])})
    return clips


def gmdcsa(b, max_per_class=30):
    root = os.path.join(EXT, "gmdcsa24")
    if not os.path.isdir(root):
        print("GMDCSA-24 not found; skipped")
        return
    clips = load_gmdcsa(root)
    falls = [c for c in clips if c["fall"]]
    adl = [c for c in clips if not c["fall"]]
    chosen = rng.sample(falls, min(max_per_class, len(falls))) + rng.sample(adl, min(max_per_class, len(adl)))
    for c in sorted(chosen, key=lambda c: c["id"]):
        fps, n, w, h = probe(c["path"])
        fps = fps or 30.0
        cond = {"source": "GMDCSA-24", "scene": "home room", "setting": "indoor", "sensor": "visible",
                "resolution": f"{w}x{h}", "camera_motion": "static", "viewpoint": "eye_level", "lighting": c["lighting"]}
        v = b.video(video_id=f"gmdcsa24/{c['id']}", source="GMDCSA-24", file=rel(c["path"]), license="CC BY 4.0",
                    url="https://doi.org/10.5281/zenodo.12921216", fps=round(fps, 3), frames=n,
                    duration_s=round(n / fps, 2), width=w, height=h, start_time="2026-05-09T19:30:00",
                    start_time_synthetic=True, sha256=sha256(c["path"]), conditions=cond, label_quality="audited")
        prov = {"source": "GMDCSA-24", "label": "fall" if c["fall"] else "activity of daily living",
                "description": c["description"], "label_quality": "audited"}
        segs = [(lab, a, z) for lab, a, z in c["timed"] if lab]
        falls_t = [(a, z) for lab, a, z in segs if lab == "fall"]
        b.q(v, "event_occurrence", "falls", pick("Did the person fall?", "Did anyone fall down?"), "yesno", c["fall"],
            falls_t if c["fall"] else [], "fall_yes" if c["fall"] else "fall_no", prov)
        if not c["timed"]:
            continue
        oprov = {"source": "OmniFall labels for GMDCSA-24", "label": "timed segments", "label_quality": "audited",
                 "license": "CC BY-NC 4.0"}
        if falls_t:
            b.q(v, "temporal_localization", "falls", pick("When did the person fall?", "At what moment did the person fall?"),
                "timestamp", {"windows": [[round(a, 2), round(z, 2)] for a, z in falls_t]}, falls_t, "fall_when", oprov)
        # posture changes: OmniFall segments cover the whole clip, so a missing label is a safe "no"
        for lab, phrase in POSTURE_Q.items():
            inst = [(a, z) for l2, a, z in segs if l2 == lab]
            if inst or rng.random() < 0.35:
                b.q(v, "event_occurrence", "posture", f"Did the person {phrase}?", "yesno", bool(inst), inst,
                    "posture_yes" if inst else "posture_no", {**oprov, "label": lab})


# ------------------------------------------------------------------------------------------------------- scope
# The benchmark asks what a fixed camera can show through people's and things' positions, boxes and their changes:
# presence, counts, arrivals and departures, objects put down / picked up / handed over / left, getting in and out of
# vehicles, doors and trunks, vehicle manoeuvres, sitting down / standing up / lying down, falls, animals.
# Left out: actions that need hand, face or gaze detail (phone use, reading, buying, using a laptop), conversations
# and touch (talking, meeting, hugging, shaking hands: people standing side by side look the same), and judgements
# about effort or intent (carrying something heavy, stealing).
OUT_OF_SCOPE = {"person_texts_on_phone", "person_talks_on_phone", "person_reads_document", "person_purchases",
                "person_interacts_with_laptop", "person_talks_to_person", "hand_interacts_with_person",
                "person_embraces_person", "person_carries_heavy_object", "person_steals_object", "meeting"}


def scope(q, v):
    """None to keep the question, else the reason it is left out of the benchmark."""
    lab = q["provenance"].get("label")
    if lab in NOT_ANSWERED_BY_DESIGN or q["capability"] == "person_vehicle":
        return "answered 'cannot tell' by design"
    if lab in CROSSINGS:
        return "doorway crossing"
    if lab in OUT_OF_SCOPE:
        return "action needs body / hand / gaze detail or intent (out of scope)"
    if q["task"] == "event_counting" and q["capability"] == "posture":
        return "counting posture changes (how many times someone sat / stood) is out of scope"
    if q["conditions"]["source"] != "MEVA":
        return None
    w, h = (int(x) for x in q["conditions"]["resolution"].split("x"))
    if h < 720 or q["conditions"]["camera_motion"] != "static":
        return "activity question on a low-resolution or moving camera"
    vis = q["provenance"].get("visible")
    if vis is None or q["answer_type"] == "yesno" and q["answer"] is False:
        return None
    t = q["template"]
    if t == "evt_count" and not (all(vis) and q["answer"] <= 10):
        return "count includes an instance that is not clearly visible (or more than 10)"
    if t == "evt_first" and not all(vis):
        return "the first instance is not clearly visible"
    if t in ("evt_yes", "evt_after") and q["answer"] is True and not any(vis):
        return "no instance is clearly visible"
    return None


# the four reported categories
CATEGORY = {"object_interaction": "objects", "animals": "animals", "vehicles": "vehicles",
            "vehicle_motion": "vehicles", "people": "people", "falls": "people"}
NOT_ANSWERED_BY_DESIGN = {"person_transfers_object"}   # the system answers these with "cannot tell"
CROSSINGS = {"person_enters_scene_through_structure", "person_exits_scene_through_structure",
             "person_opens_facility_door", "person_closes_facility_door", "shop enter", "shop exit"}


def pick_timing(timing, per_category=6):
    """A small, balanced set of "when" questions, reported separately from the main score."""
    r = random.Random(SEED + 2)
    out = []
    for cat in sorted({q["category"] for q in timing}):
        pool = sorted((q for q in timing if q["category"] == cat), key=lambda q: q["qid"])
        out += r.sample(pool, min(per_category, len(pool)))
    return sorted(out, key=lambda q: q["qid"])


# ------------------------------------------------------------------------------------------------------- split
def assign_splits(b, dev_frac=0.25):
    by_src = defaultdict(list)
    for v in b.videos:
        by_src[v["source"]].append(v)
    for src, vs in by_src.items():
        vs.sort(key=lambda v: hashlib.sha1(f"{SEED}:{v['video_id']}".encode()).hexdigest())
        k = max(1, round(dev_frac * len(vs))) if len(vs) > 1 else 0
        for i, v in enumerate(vs):
            v["split"] = "dev" if i < k else "test"
    split = {v["video_id"]: v["split"] for v in b.videos}
    for q in b.questions:
        q["split"] = split[q["video_id"]]


def main():
    b = Builder()
    for fn in (meva, urbantracker, caviar, piropo_mall, animals, gmdcsa):
        n0 = len(b.questions)
        fn(b)
        print(f"{fn.__name__:14s} {len(b.questions) - n0:4d} questions")
    assign_splits(b)
    kept, left = [], []
    vids = {v["video_id"]: v for v in b.videos}
    for q in b.questions:
        why = scope(q, vids[q["video_id"]])
        if why is None and q["capability"] not in CATEGORY:
            why = "outside the four categories"
        (kept.append(q) if why is None else left.append({**q, "left_out": why}))
    for q in kept:
        q["category"] = CATEGORY[q["capability"]]
    timing = pick_timing([q for q in kept if q["answer_type"] == "timestamp"])
    main_set = [q for q in kept if q["answer_type"] != "timestamp"]
    used = {q["video_id"] for q in main_set + timing}
    print(f"main {len(main_set)}, timing {len(timing)}, not used {len(left) + len(kept) - len(main_set) - len(timing)}")
    b.questions = main_set
    b.videos = [v for v in b.videos if v["video_id"] in used]
    out = os.path.join(BENCH, "data")
    os.makedirs(out, exist_ok=True)
    # questions outside the benchmark are kept for the record outside the release
    rec = os.path.join(ROOT, "outputs", "benchmark_build")
    os.makedirs(rec, exist_ok=True)
    with open(os.path.join(rec, "not_used.jsonl"), "w") as f:
        for q in left:
            f.write(json.dumps(q) + "\n")
    for name in ("questions_hard.jsonl", "excluded.jsonl"):
        if os.path.exists(os.path.join(out, name)):
            os.remove(os.path.join(out, name))
    with open(os.path.join(out, "videos.jsonl"), "w") as f:
        for v in b.videos:
            f.write(json.dumps(v) + "\n")
    with open(os.path.join(out, "questions.jsonl"), "w") as f:
        for q in b.questions:
            f.write(json.dumps(q) + "\n")
    with open(os.path.join(out, "questions_timing.jsonl"), "w") as f:
        for q in timing:
            f.write(json.dumps(q) + "\n")
    stats = {"name": NAME, "version": VERSION, "seed": SEED, "videos": len(b.videos), "questions": len(b.questions),
             "hours": round(sum(v["duration_s"] for v in b.videos) / 3600, 2),
             "by_split": Counter(q["split"] for q in b.questions), "by_task": Counter(q["task"] for q in b.questions),
             "by_capability": Counter(q["capability"] for q in b.questions),
             "by_source": Counter(q["conditions"]["source"] for q in b.questions),
             "by_answer_type": Counter(q["answer_type"] for q in b.questions),
             "yesno_balance": Counter(str(q["answer"]) for q in b.questions if q["answer_type"] == "yesno"),
             "by_tier": Counter(q["tier"] for q in b.questions),
             "by_category": Counter(q["category"] for q in b.questions),
             "timing_questions": len(timing), "timing_by_category": Counter(q["category"] for q in timing)}
    json.dump(stats, open(os.path.join(out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
