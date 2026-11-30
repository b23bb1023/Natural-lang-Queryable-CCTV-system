"""Tests for the physically grounded layer: scene calibration from people, size plausibility, speeds,
heading, running, pairwise relations, agent causality of object events.  python -m pytest tests -q"""
import os
import sys
import tempfile
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.config import EntityConfig, ObjectMemoryConfig  # noqa: E402
from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.motion import analyse  # noqa: E402
from cctv_memory.scene_geometry import SceneCalibration, SceneCalibrator  # noqa: E402
from cctv_memory.scene_memory import Entity, EntityManager, EventLog, IdAllocator, ObjectMemory  # noqa: E402

W, H, FPS = 1280, 720, 25.0
A, V0 = 0.4, -40.0            # ground truth: h = 0.4 (v + 40) -> camera height 1.7 / 0.4 = 4.25 m
CAL = SceneCalibration(W, H, A, -A * V0, "perspective", hfov_deg=75.0)


def person_box(X, Z, cal=CAL):
    """Image box of a 1.7 m person standing at ground point (X right, Z away), the inverse of cal.ground."""
    yc = cal.camera_height_m
    v = cal.v0 + cal.focal_px * yc / Z
    u = W / 2 + X * (v - cal.v0) / yc
    h = cal.a * (v - cal.v0)
    return (u - h / 6, v - h, u + h / 6, v)


def test_calibration_recovers_camera_height_and_horizon():
    rng = np.random.default_rng(0)
    c = SceneCalibrator(W, H)
    for k in range(400):
        X, Z = rng.uniform(-4, 4), rng.uniform(5, 25)
        b = np.array(person_box(X, Z)) * (1 + rng.normal(0, 0.03))   # 3 % box noise
        c.add(b, 0.9, k % 12)
    cal = c.fit()
    assert cal is not None and cal.mode == "perspective"
    assert abs(cal.camera_height_m - 4.25) < 0.4, cal.camera_height_m
    assert abs(cal.v0 - V0) < 40, cal.v0


def test_size_plausibility():
    near = person_box(0, 6)                       # a person close to the camera
    assert CAL.plausible(near, "person")
    tiny = (near[0], near[3] - 15, near[0] + 6, near[3])   # 15 px tall at that row: ~0.1 m
    assert not CAL.plausible(tiny, "person")
    speck = (near[0], near[3] - 2, near[0] + 3, near[3])   # 2 px tall near the camera: ~1.5 cm
    assert not CAL.plausible(speck, "laptop")     # lower bound applies to objects too
    assert CAL.plausible(tiny, "laptop")          # ~11 cm: a laptop seen flat is fine
    huge = (0, near[3] - 1500, 400, near[3])          # ~11 m tall: not a car
    assert not CAL.plausible(huge, "car")
    assert CAL.plausible((10, 10, 20, 20), "bird")


def _walker(eid, path, kind="person"):
    """path: list of (frame, X, Z)."""
    e = Entity(eid, kind, kind, path[0][0], path[-1][0], person_box(*path[0][1:]), person_box(*path[-1][1:]))
    e.obs = [(f, person_box(X, Z)) for f, X, Z in path]
    return e


def test_speed_heading_running_and_relations():
    fr = range(0, 250, 5)
    walk = _walker(1, [(f, -3 + 1.4 * f / FPS, 10.0) for f in fr])              # 1.4 m/s to the right
    run = _walker(2, [(f, 2.0, 6 + 4.0 * f / FPS) for f in fr])                  # 4 m/s away from the camera
    # 3 and 4 walk toward each other, meet, then walk apart
    a = _walker(3, [(f, -6 + 1.2 * f / FPS if f <= 125 else 0.0 - 1.2 * (f - 125) / FPS, 15.0) for f in fr])
    b = _walker(4, [(f, 6 - 1.2 * f / FPS if f <= 125 else 0.5 + 1.2 * (f - 125) / FPS, 15.0) for f in fr])
    cal = SceneCalibration(W, H, A, -A * V0, "perspective", hfov_deg=75.0)
    scene, rels = analyse([walk, run, a, b], cal, FPS, H)
    mw, mr = walk.attrs["motion"], run.attrs["motion"]
    assert abs(mw["speed_median_mps"] - 1.4) < 0.2 and not mw["ran"] and mw["heading"] == "to the right"
    assert mr["ran"] and mr["heading"] == "away from the camera", mr
    types = {r["type"] for r in rels if {r["a"], r["b"]} == {3, 4}}
    assert {"approached", "separated"} <= types and ("met" in types or "walked together" in types), types
    assert walk.obs_motion and all(len(v) == 3 for v in walk.obs_motion.values())


def test_low_frame_rate_and_jitter():
    """7.5 fps with an observation every 5 frames (0.67 s apart), plus foot jitter: walking stays walking."""
    rng = np.random.default_rng(1)
    fps = 7.5
    path = [(f, -3 + 1.3 * f / fps, 14.0) for f in range(0, 150, 5)]
    e = _walker(7, path)
    e.obs = [(f, (b[0], b[1], b[2], b[3] + rng.normal(0, 3))) for f, b in e.obs]   # +-3 px foot jitter far away
    cal = SceneCalibration(W, H, A, -A * V0, "perspective", hfov_deg=75.0)
    analyse([e], cal, fps, H)
    m = e.attrs["motion"]
    assert 0.9 < m["speed_median_mps"] < 1.8 and not m["ran"], m


def test_object_vanishing_with_nobody_near_is_flagged_unexplained():
    for with_person in (False, True):
        ev = EventLog()
        ids = IdAllocator()
        persons = EntityManager(EntityConfig(), FPS, W, H, ev, ids)
        if with_person:
            persons.entities[50] = Entity(50, "person", "person", 0, 300, (0, 0, 1, 1), (0, 0, 1, 1))
            for f in range(80, 130):
                persons.history.append((f, [(50, np.array([300, 200, 340, 330]))]))
        om = ObjectMemory(ObjectMemoryConfig(), FPS, W, H, ev, ids, persons, {})
        frame = np.full((H, W, 3), 90, np.uint8)
        frame[300:330, 350:380] = (30, 30, 200)
        s = om._register(10, frame, np.array([350, 300, 380, 330], np.float32), "backpack", "detector", placed_frame=10)
        s.last_present, s.first_absent = 100, 101
        om._disappear(s, 150)
        e = ev.events[-1]
        assert e.type == "DISAPPEAR" and bool(e.meta.get("unexplained")) == (not with_person), (with_person, e.meta)


def test_store_keeps_scene_relations_and_trajectories():
    with tempfile.TemporaryDirectory() as root:
        st = MemoryStore(root)
        vid = st.add_video("v", "/x.mp4", FPS, 250, W, H, datetime(2026, 11, 5, 12))
        e = _walker(1, [(f, -3 + 1.4 * f / FPS, 10.0) for f in range(0, 250, 5)])
        scene, rels = analyse([e], SceneCalibration(W, H, A, -A * V0, "perspective"), FPS, H)
        st.add_entities(vid, FPS, [e], {})
        st.add_scene(vid, scene)
        st.add_relations(vid, FPS, [{"a": 1, "b": 2, "type": "met", "t_lo": 1.0, "t_hi": 3.0, "d_min_m": 0.8}])
        tr = st.trajectory(vid, 1)
        assert len(tr) == 50 and tr[10][5] is not None and tr[10][7] is not None
        assert st.scene(vid)["mode"] == "perspective" and st.relations(vid)[0]["frame_hi"] == 75


def _kp(points):
    k = np.zeros((17, 3), np.float32)
    for i, (x, y) in points.items():
        k[i] = (x, y, 0.9)
    return k


def test_posture_classification():
    from cctv_memory.pose import classify, falls, segments
    stand = _kp({0: (50, 10), 5: (40, 30), 6: (60, 30), 11: (42, 80), 12: (58, 80), 13: (42, 120), 14: (58, 120),
                 15: (42, 160), 16: (58, 160)})
    assert classify(stand, (30, 5, 70, 165)) == "standing"
    sit = _kp({5: (40, 30), 6: (60, 30), 11: (42, 80), 12: (58, 80), 13: (85, 85), 14: (95, 85), 15: (85, 130),
               16: (95, 130)})
    assert classify(sit, (30, 5, 100, 135)) == "sitting"
    lie = _kp({5: (20, 100), 6: (20, 110), 11: (80, 102), 12: (80, 112), 13: (120, 104), 14: (120, 114)})
    assert classify(lie, (10, 95, 160, 120)) == "lying"
    bend = _kp({5: (80, 60), 6: (90, 62), 11: (42, 80), 12: (58, 80), 13: (42, 120), 14: (58, 120), 15: (42, 160),
                16: (58, 160)})
    assert classify(bend, (30, 55, 95, 165)) == "bending"
    segs = segments([(f, "standing") for f in range(0, 30, 5)] + [(f, "lying") for f in range(30, 60, 5)], 10.0)
    assert [s[2] for s in segs] == ["standing", "lying"] and falls(segs) == [3.0]
    flicker = segments([(f, "standing") for f in range(0, 60, 5) if f != 30] + [(30, "lying")], 10.0)
    assert [s[2] for s in flicker] == ["standing"] and falls(flicker) == []   # one misread sample
    top = _kp({5: (20, 100), 6: (20, 110), 11: (80, 102), 12: (80, 112)})
    assert classify(top, (10, 60, 60, 160)) is None   # 'horizontal' skeleton in a tall box: seen from above


def test_bending_person_gets_the_object_event():
    ev = EventLog()
    ids = IdAllocator()
    persons = EntityManager(EntityConfig(), FPS, W, H, ev, ids)
    for pid in (1, 2):
        persons.entities[pid] = Entity(pid, "person", "person", 0, 300, (0, 0, 1, 1), (0, 0, 1, 1))
    for f in range(80, 130):   # person 1 stands right next to the bag, person 2 a bit further but bends down
        persons.history.append((f, [(1, np.array([380, 280, 420, 400])), (2, np.array([300, 260, 340, 380]))]))
    persons.postures[2] = [(100, "bending")]
    om = ObjectMemory(ObjectMemoryConfig(), FPS, W, H, ev, ids, persons, {})
    assert om._attribute(90, 110, np.array([350, 300, 380, 330], np.float32)) == 2


if __name__ == "__main__":
    for k, fn in list(globals().items()):
        if k.startswith("test_"):
            fn()
            print("ok", k)
