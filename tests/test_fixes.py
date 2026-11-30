"""Regression tests for fixed bugs (H1-H8, M1-M7, L-items) and for vehicle / animal
support. No detector, no CLIP, no dataset needed:  python -m pytest tests -q"""
import os
import sys
import tempfile
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.change_detector import StaticChangeDetector  # noqa: E402
from cctv_memory.config import EntityConfig, ObjectMemoryConfig  # noqa: E402
from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.query_engine import QueryEngine  # noqa: E402
from cctv_memory.query_parser import parse  # noqa: E402
from cctv_memory.scene_memory import Entity, Event, EntityManager, EventLog, IdAllocator, ObjectMemory, Slot  # noqa: E402
from cctv_memory.video_io import FrameSource, export_clip  # noqa: E402


class T:  # minimal stand-in for a confirmed tracker Track
    def __init__(self, tid, start, cls=0):
        self.id, self.start_frame, self.score, self.cls = tid, start, 0.9, cls


def _run_people(tracks, n=260, kind="person", names=None):
    """tracks: list of (start, end, x_of_frame(f) -> x, width). Returns (entity ids, events)."""
    ev = EventLog()
    em = EntityManager(EntityConfig(), 25.0, 384, 288, ev, IdAllocator(), stitching=False, kind=kind, names=names)
    frame = np.full((288, 384, 3), 120, np.uint8)
    objs = [T(k + 1, a, cls=c) for k, (a, b, _, _, c) in enumerate(tracks)]
    for f in range(n):
        cur, removed = [], []
        for k, (a, b, xf, w, _) in enumerate(tracks):
            if a <= f <= b:
                x = xf(f)
                objs[k].det_box = np.array([x, 120, x + w, 190], np.float32)
                cur.append(objs[k])
            elif f == b + 1:
                removed.append(objs[k])
        em.update(f, frame, cur, removed)
    em.finalize(n)
    return em, ev


# ---------------------------------------------------------------------------------------------- H1
def test_h1_two_people_walking_together_are_kept():
    em, ev = _run_people([(50, 200, lambda f: 10 + f, 30, 0), (50, 200, lambda f: 18 + f, 30, 0)])
    assert sorted(em.entities) == [1, 2]
    assert sorted(e.type for e in ev.events) == ["ENTER", "ENTER", "EXIT", "EXIT"]


def test_h1_short_duplicate_box_is_still_removed():
    # a second, smaller box on the same person for a short while (e.g. an upper-body detection)
    em, ev = _run_people([(50, 200, lambda f: 10 + f, 30, 0), (90, 130, lambda f: 12 + f, 20, 0)])
    assert sorted(em.entities) == [1]
    assert all(e.entity_id == 1 for e in ev.events)


# ---------------------------------------------------------------------------------------------- H6
def test_h6_background_does_not_wrap_when_scene_darkens():
    W, H = 320, 240
    cd = StaticChangeDetector(W, H, 25.0)
    base = np.full((H, W, 3), 100, np.uint8)
    base[40:80, 40:120] = 250                      # a bright window
    for i in range(80):
        cd.update(i, base, [])
    dark = (base.astype(np.float32) * 0.7).astype(np.uint8)
    for i in range(80, 200):
        cd.update(i, dark, [])
    bg = cd.background()
    assert bg[50:70, 50:110].min() >= 200, bg[50:70, 50:110].min()   # was 41 with the wrap-around


# ---------------------------------------------------------------------------------------------- H7
def test_h7_disappear_interval_is_ordered():
    ev = EventLog()
    persons = EntityManager(EntityConfig(), 25.0, 384, 288, ev, IdAllocator())
    om = ObjectMemory(ObjectMemoryConfig(), 25.0, 384, 288, ev, IdAllocator(), persons, {})
    ent = Entity(1, "object", "bag", 0, 100, (10, 10, 30, 30), (10, 10, 30, 30))
    s = Slot(ent, "bag", "detector", np.array([10, 10, 30, 30], np.float32), None, 0, last_present=100)
    s.first_absent = 95                            # a change-region onset before the last 'present' verdict
    om._disappear(s, 120)
    e = ev.events[-1]
    assert e.frame_lo <= e.frame <= e.frame_hi, (e.frame_lo, e.frame, e.frame_hi)


# ------------------------------------------------------------------------ object taken and put back
def _taken_and_back(gap_frames):
    ev = EventLog()
    ids = IdAllocator()
    persons = EntityManager(EntityConfig(), 25.0, 384, 288, ev, ids)
    om = ObjectMemory(ObjectMemoryConfig(), 25.0, 384, 288, ev, ids, persons, {})
    frame = np.full((288, 384, 3), 90, np.uint8)
    frame[100:140, 100:130] = (30, 30, 200)          # a red bag
    box = np.array([100, 100, 130, 140], np.float32)
    s = om._register(10, frame, box, "backpack", "detector", placed_frame=10)
    s.abandoned = True
    s.last_present = 100
    s.first_absent = 101
    om._disappear(s, 150)
    s2 = om._register(150 + gap_frames, frame, box, "backpack", "detector", placed_frame=150 + gap_frames)
    # after a dropout the object is still the same abandoned object; after take-and-put-back it starts afresh
    assert s2.abandoned == (gap_frames < 125)
    return [e.type for e in ev.events], [e.meta.get("returned") for e in ev.events]


def test_quick_return_is_a_dropout_long_absence_is_take_and_put_back():
    types, _ = _taken_and_back(10)              # back 0.4 s after the DISAPPEAR was confirmed
    assert types == [], types                   # the DISAPPEAR is retracted
    types, ret = _taken_and_back(300)           # back 12 s later
    assert types == ["DISAPPEAR", "APPEAR"] and ret[-1] is True, types


# ---------------------------------------------------------------------------------------------- H8
def test_h8_attribution_skips_entities_that_are_not_people():
    ev = EventLog()
    persons = EntityManager(EntityConfig(), 25.0, 384, 288, ev, IdAllocator())
    persons.entities[7] = Entity(7, "object", "object", 0, 50, (0, 0, 10, 10), (0, 0, 10, 10))   # reclassified bag
    dup = Entity(8, "person", "person", 0, 50, (0, 0, 10, 10), (0, 0, 10, 10))
    dup.attrs["duplicate"] = True
    persons.entities[8] = dup
    persons.entities[9] = Entity(9, "person", "person", 0, 50, (0, 0, 10, 10), (0, 0, 10, 10))
    persons.history.append((10, [(7, np.array([0, 0, 10, 10])), (8, np.array([0, 0, 10, 10])),
                                 (9, np.array([30, 0, 40, 10]))]))
    near = persons.persons_near(0, 20, (0, 0, 10, 10), max_dist=100)
    assert list(near) == [9]


# ------------------------------------------------------------------------------------- movers (new)
def test_vehicle_gets_enter_exit_and_majority_label():
    names = {2: "car", 7: "truck"}
    em, ev = _run_people([(50, 200, lambda f: f, 60, 2)], kind="vehicle", names=names)
    assert [e.type for e in ev.events] == ["ENTER", "EXIT"]
    assert all(e.label == "car" for e in ev.events) and em.entities[1].kind == "vehicle"


def test_parked_car_detected_late_is_not_an_arrival():
    names = {2: "car"}
    em, ev = _run_people([(60, 250, lambda f: 150, 60, 2)], kind="vehicle", names=names)
    assert ev.events == [] and em.entities[1].attrs.get("stationary")


# ------------------------------------------------------------------------------------------- parser
def test_parser_fixes():
    q = parse("Who took the red backpack?")
    assert q.subject == "bag" and q.subject_colors == ["red"] and q.colors == []                  # H5
    q = parse("Was anything taken in the last minute?")
    assert q.time.kind == "last" and q.time.lo == 60 and q.ordinal is None                           # M1
    q = parse("Who entered at 5 o'clock?")
    assert q.time is not None and q.time.ampm_free                                                   # M2
    q = parse("What happened between 11 and 1 pm?")
    assert q.time.lo == 11 * 3600 and q.time.hi == 13 * 3600                                         # M3
    q = parse("When was the person who took the bag seen?")
    assert q.qtype == "when" and q.rel is not None and q.rel.events == ["DISAPPEAR"]                 # M4
    q = parse("When did the man leave the bag?")
    assert q.events == ["APPEAR"] and q.subject == "bag"                                             # M5
    q = parse("Did anyone enter in a blue jacket?")
    assert q.events == ["ENTER"] and q.subject == "person" and q.colors == ["blue"]                  # M5
    q = parse("When did the white truck leave?")
    assert q.events == ["EXIT"] and q.subject == "truck" and q.subject_colors == ["white"]
    q = parse("How many dogs were seen?")
    assert q.qtype == "count" and q.presence and q.subject == "dog"


# ------------------------------------------------------------------------------------------- engine
def _store_with_two_videos(root):
    st = MemoryStore(root)
    for name, start, people, bag_col, taker in (
            ("camA", datetime(2026, 11, 5, 17, 0, 0), [("blue",), ("red",)], ["red"], 1),
            ("camB", datetime(2026, 11, 5, 18, 0, 0), [("gray",), ("white",)], ["blue"], 2)):
        vid = st.add_video(name, "/nonexistent.mp4", 25.0, 2500, 384, 288, start)
        ents, evs = [], []
        for k, (col,) in enumerate(people, start=1):
            e = Entity(k, "person", "person", 100 * k, 100 * k + 500, (0, 0, 10, 20), (0, 0, 10, 20))
            e.colors = [col]
            ents.append(e)
            evs.append(Event(len(evs) + 1, "ENTER", 100 * k, 100 * k, 100 * k, k, "person", (0, 0, 10, 20)))
            evs.append(Event(len(evs) + 1, "EXIT", 100 * k + 500, 100 * k + 500, 100 * k + 500, k, "person",
                             (0, 0, 10, 20)))
        bag = Entity(10, "object", "backpack", 150, 900, (50, 50, 70, 70), (50, 50, 70, 70))
        bag.colors = bag_col
        ents.append(bag)
        evs.append(Event(len(evs) + 1, "DISAPPEAR", 900, 890, 910, 10, "backpack", (50, 50, 70, 70), actor_id=taker))
        car = Entity(20, "vehicle", "car", 1000, 1500, (100, 100, 200, 160), (100, 100, 200, 160))
        car.colors = ["white"] if name == "camA" else ["black"]
        ents.append(car)
        evs.append(Event(len(evs) + 1, "ENTER", 1000, 1000, 1000, 20, "car", (100, 100, 200, 160)))
        evs.append(Event(len(evs) + 1, "EXIT", 1500, 1500, 1500, 20, "car", (100, 100, 200, 160)))
        st.add_entities(vid, 25.0, ents, {})
        st.add_events(vid, 25.0, evs, {})
    return st


def test_engine_fixes():
    with tempfile.TemporaryDirectory() as root:
        qe = QueryEngine(_store_with_two_videos(root), clip=None)
        a = qe.ask("When did the last person leave?")                                    # H2: one answer
        assert len(a.hits) == 1 and a.hits[0].video_id == 2
        a = qe.ask("When did the second person enter?")
        assert len(a.hits) == 1 and a.hits[0].video_id == 1 and a.hits[0].entity_id == 2
        assert qe.ask("Was anyone wearing green in the room?").yes is False               # H3
        a = qe.ask("How many bags are in the room?")                                      # H4
        assert a.count == 2 and "bags" in a.text and "events" not in a.text
        a = qe.ask("Who took the red backpack?")                                          # H5
        assert len(a.hits) == 1 and a.hits[0].video_id == 1 and a.hits[0].entity_id == 1
        a = qe.ask("When did the white car leave?")                                       # vehicles
        assert len(a.hits) == 1 and a.hits[0].video_id == 1
        a = qe.ask("How many people entered?")                                            # cars are not people
        assert a.count == 4
        a = qe.ask("What time did the person who took the backpack leave?")              # M4
        assert {(h.video_id, h.entity_id) for h in a.hits} == {(1, 1), (2, 2)}


def test_m6_clock_window_across_midnight():
    with tempfile.TemporaryDirectory() as root:
        st = MemoryStore(root)
        vid = st.add_video("night", "/x.mp4", 25.0, 25 * 120, 384, 288, datetime(2026, 11, 5, 23, 59, 30))
        evs = [Event(1, "ENTER", 125, 125, 125, 1, "person", (0, 0, 1, 1)),        # 23:59:35
               Event(2, "ENTER", 25 * 60, 25 * 60, 25 * 60, 2, "person", (0, 0, 1, 1))]   # 00:00:30
        st.add_entities(vid, 25.0, [Entity(1, "person", "person", 125, 200, (0, 0, 1, 1), (0, 0, 1, 1)),
                                    Entity(2, "person", "person", 1500, 1600, (0, 0, 1, 1), (0, 0, 1, 1))], {})
        st.add_events(vid, 25.0, evs, {})
        qe = QueryEngine(st, clip=None)
        assert [h.entity_id for h in qe.ask("Who entered after 12:00:10 am?").hits] == [2]
        assert [h.entity_id for h in qe.ask("Who entered before 12:00:10 am?").hits] == [1]


# ----------------------------------------------------------------------------------- video I/O (L)
def test_l11_empty_folder_gives_a_clear_error():
    with tempfile.TemporaryDirectory() as d:
        try:
            FrameSource(d)
        except IOError as e:
            assert "no images" in str(e)
        else:
            raise AssertionError("expected IOError")


def test_l18_mpeg1_frame_count_and_l10_clip_export():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.mpg")
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"PIM1"), 25.0, (64, 48))
        if not w.isOpened():
            return  # no MPEG-1 encoder in this OpenCV build
        for i in range(60):
            w.write(np.full((48, 64, 3), i * 4, np.uint8))
        w.release()
        src = FrameSource(path)
        assert len(src) == 60, len(src)
        out = export_clip(src, 10, 20, os.path.join(d, "clip.mp4"))
        assert os.path.getsize(out) > 0
        try:
            export_clip(src, 70, 80, os.path.join(d, "empty.mp4"))
        except ValueError:
            pass
        else:
            raise AssertionError("empty range must raise")


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
