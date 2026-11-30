"""Tests for query programs (cctv_memory.qlang): schema, normalisation, rules adapter, executor (multi-entity,
relations, motion, order, ordinals across cameras, unsupported conditions) and parity with the classic engine.
No models or videos needed:  python -m pytest tests -q"""
import json
import os
import sys
import tempfile
from datetime import datetime

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.memory_store import MemoryStore  # noqa: E402
from cctv_memory.qlang import ProgramEngine, json_schema, parse_program, rules_translate, tool_definition  # noqa: E402
from cctv_memory.query_engine import QueryEngine  # noqa: E402
from cctv_memory.scene_memory import Entity, Event  # noqa: E402

FPS = 25.0


def _ent(eid, kind, label, f0, f1, colors=(), motion=None, **attrs):
    e = Entity(eid, kind, label, f0, f1, (0, 0, 10, 20), (0, 0, 10, 20))
    e.colors = list(colors)
    if motion:
        e.attrs["motion"] = motion
    e.attrs.update(attrs)
    return e


def _ev(i, typ, f, eid, label, actor=None, lo=None, hi=None):
    return Event(i, typ, f, f if lo is None else lo, f if hi is None else hi, eid, label, (0, 0, 10, 20), actor_id=actor)


@pytest.fixture()
def store():
    with tempfile.TemporaryDirectory() as root:
        st = MemoryStore(root)
        # camera A 17:00: a man in blue enters, puts a red backpack down, a man in black enters and leaves, the man
        # in blue takes the bag; a runner heads away from the camera and separates from the man in blue
        va = st.add_video("camA", "/x.mp4", FPS, 3000, 640, 480, datetime(2026, 11, 5, 17, 0, 0))
        ents = [_ent(1, "person", "person", 100, 2000, ["blue"], {"ran": False, "heading": "to the left", "speed_max_mps": 1.4}),
                _ent(2, "person", "person", 300, 900, ["black"], {"ran": False, "heading": "to the right", "speed_max_mps": 1.2}),
                _ent(3, "person", "person", 1200, 1700, ["white"], {"ran": True, "heading": "away from the camera",
                                                                   "speed_max_mps": 4.1}),
                _ent(10, "object", "backpack", 200, 1500, ["red"]),
                _ent(20, "vehicle", "car", 50, 2500, ["white"], {"ran": False, "speed_max_mps": 0.1}, stationary=True)]
        evs = [_ev(1, "ENTER", 100, 1, "person"), _ev(2, "APPEAR", 200, 10, "backpack", actor=1),
               _ev(3, "ENTER", 300, 2, "person"), _ev(4, "EXIT", 900, 2, "person"), _ev(5, "ENTER", 1200, 3, "person"),
               _ev(6, "DISAPPEAR", 1500, 10, "backpack", actor=1, lo=1480, hi=1520), _ev(7, "EXIT", 1700, 3, "person"),
               _ev(8, "EXIT", 2000, 1, "person")]
        st.add_entities(va, FPS, ents, {})
        st.add_events(va, FPS, evs, {})
        st.add_relations(va, FPS, [{"a": 1, "b": 3, "type": "separated", "t_lo": 60.0, "t_hi": 64.0, "d_min_m": 1.0},
                                   {"a": 1, "b": 2, "type": "walked together", "t_lo": 14.0, "t_hi": 30.0, "d_min_m": 0.6}])
        # camera B 18:00: one person enters and leaves (the last person to leave over both cameras)
        vb = st.add_video("camB", "/y.mp4", FPS, 3000, 640, 480, datetime(2026, 11, 5, 18, 0, 0))
        st.add_entities(vb, FPS, [_ent(1, "person", "person", 100, 600, ["green"])], {})
        st.add_events(vb, FPS, [_ev(1, "ENTER", 100, 1, "person"), _ev(2, "EXIT", 600, 1, "person")], {})
        yield st
        st.con.close()


# ------------------------------------------------------------------------------------------------ schema
def test_schema_validation_and_normalisation():
    p = parse_program('Sure! {"name": "search_memory", "arguments": {"answer": "show", "entities": [{"var": "A", '
                      '"label": "rucksack", "colors": ["Grey"]}, {"var": "B", "label": "guy", "motion": '
                      '{"heading": "away from me"}}]}} hope this helps')
    a, b = p.entities
    assert (a.kind, a.label, a.colors) == ("object", "bag", ["gray"])
    assert (b.kind, b.label, b.motion.heading) == ("person", None, "away_from_camera")
    for bad in ({"answer": "who", "entities": []},                                                    # no entity
                {"answer": "who", "entities": [{"var": "A"}], "events": [{"var": "e1", "type": "EXIT", "subject": "Z"}]},
                {"answer": "who", "entities": [{"var": "A"}], "target": "q"},
                {"answer": "who", "entities": [{"var": "A", "colour": "red"}]},                       # unknown field
                {"answer": "maybe", "entities": [{"var": "A"}]}):
        with pytest.raises(ValueError):
            parse_program(bad, repair_output=False)
    with pytest.raises(ValueError):
        parse_program({"answer": "who", "entities": []})        # nothing to repair
    assert parse_program({"answer": "who", "entities": [{"var": "A"}], "target": "q"}).target is None   # dropped
    assert tool_definition()["function"]["name"] == "search_memory"
    assert "entities" in json_schema()["properties"]


def test_rules_adapter_builds_multi_entity_programs():
    p = rules_translate("Who took the red backpack?")
    obj = p.entity(p.event(p.target_var()).subject)
    assert p.answer == "who" and p.event(p.target_var()).type == "DISAPPEAR" and obj.colors == ["red"]
    p = rules_translate("Who took the bag after the man in black left?")
    (o,) = p.order
    assert o.when == "after" and p.event(o.anchor).type == "EXIT"
    assert p.entity(p.event(o.anchor).subject).colors == ["black"]
    p = rules_translate("What time did the person who took the laptop leave?")
    assert {e.type for e in p.events} == {"DISAPPEAR", "EXIT"}
    take = next(e for e in p.events if e.type == "DISAPPEAR")
    leave = next(e for e in p.events if e.type == "EXIT")
    assert take.actor == leave.subject        # the same person did both


# ------------------------------------------------------------------------------------------------ executor
def test_old_and_new_engines_agree_on_rule_questions(store):
    old, new = QueryEngine(store), ProgramEngine(store)
    for q in ["When did the last person leave?", "When did the second person enter?", "Who took the backpack?",
              "Who left the bag?", "How many people entered after 17:00:10?", "Was anyone wearing green in the room?",
              "How many bags are in the room?", "Who entered after the bag was left?", "Was the bag picked up?",
              "Who was in the scene when the bag was picked up?", "When did the white car leave?"]:
        a, b = old.ask(q), new.ask(q)
        assert (a.count, a.yes) == (b.count, b.yes), q
        assert [(h.video_id, round(h.t, 1)) for h in a.hits] == [(h.video_id, round(h.t, 1)) for h in b.hits], q


def _run(store, prog, q="q"):
    return ProgramEngine(store).executor.answer(q, parse_program(prog))


def test_motion_relations_order_ordinal_unsupported(store):
    # the person who ran away from the camera
    a = _run(store, {"answer": "show", "entities": [{"var": "A", "kind": "person",
                                                     "motion": {"ran": True, "heading": "away_from_camera"}}]})
    assert [h.entity_id for h in a.hits] == [3]
    # two people who separated, one of them running
    a = _run(store, {"answer": "show", "target": "B", "entities": [{"var": "A", "kind": "person", "motion": {"ran": True}},
                                                                   {"var": "B", "kind": "person"}],
                     "relations": [{"type": "separated", "a": "A", "b": "B"}]})
    assert [h.entity_id for h in a.hits] == [1]
    # who walked together with the man in black
    a = _run(store, {"answer": "who", "target": "A", "entities": [{"var": "A", "kind": "person"},
                                                                  {"var": "B", "kind": "person", "colors": ["black"]}],
                     "relations": [{"type": "walked_together", "a": "A", "b": "B"}]})
    assert [h.entity_id for h in a.hits] == [1]
    # who took the red bag after the man in black left -> the man in blue
    a = _run(store, {"answer": "who", "target": "e1",
                     "entities": [{"var": "A", "kind": "person"}, {"var": "B", "label": "bag", "colors": ["red"]},
                                  {"var": "C", "kind": "person", "colors": ["black"]}],
                     "events": [{"var": "e1", "type": "DISAPPEAR", "subject": "B", "actor": "A"},
                                {"var": "e2", "type": "EXIT", "subject": "C"}],
                     "order": [{"event": "e1", "when": "after", "anchor": "e2"}]})
    assert [h.entity_id for h in a.hits] == [1] and "person #1" in a.text
    # ... and nothing was taken before he left
    a = _run(store, {"answer": "yesno", "entities": [{"var": "B", "label": "bag"}, {"var": "C", "kind": "person",
                                                                                     "colors": ["black"]}],
                     "events": [{"var": "e1", "type": "DISAPPEAR", "subject": "B"}, {"var": "e2", "type": "EXIT", "subject": "C"}],
                     "order": [{"event": "e1", "when": "before", "anchor": "e2"}]})
    assert a.yes is False
    # the last person to leave, over both cameras (ordinal is global, in wall-clock order)
    a = _run(store, {"answer": "when", "entities": [{"var": "A", "kind": "person"}],
                     "events": [{"var": "e1", "type": "EXIT", "subject": "A"}], "ordinal": {"of": "e1", "n": -1}})
    assert len(a.hits) == 1 and a.hits[0].video_id == 2
    # parked car: stationary, never an arrival
    a = _run(store, {"answer": "show", "entities": [{"var": "A", "kind": "vehicle", "motion": {"stationary": True}}]})
    assert [h.entity_id for h in a.hits] == [20]
    # last 30 s of camera A only: the exit at 80 s
    a = _run(store, {"answer": "list", "camera": "camA", "time": {"kind": "last", "seconds": 45},
                     "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": "EXIT", "subject": "A"}]})
    assert [round(h.t) for h in a.hits] == [80]
    # conditions the memory cannot check are reported, not ignored
    a = _run(store, {"answer": "who", "entities": [{"var": "A", "kind": "person"}],
                     "events": [{"var": "e1", "type": "ENTER", "subject": "A"}], "unsupported": ["looked angry"]})
    assert "looked angry" in a.text


def test_engine_falls_back_to_rules_when_the_model_output_is_invalid(store):
    eng = ProgramEngine(store, translator="slm+rules", slm=lambda q: "not json at all")
    a = eng.ask("When did the last person leave?")
    assert eng.last_source == "rules" and eng.last_error and len(a.hits) == 1
    good = json.dumps({"answer": "count", "entities": [{"var": "A", "kind": "person"}],
                       "events": [{"var": "e1", "type": "ENTER", "subject": "A"}]})
    eng = ProgramEngine(store, translator="slm+rules", slm=lambda q: good)
    a = eng.ask("how many people came in?")
    assert eng.last_source == "slm" and a.count == 4


def test_generator_targets_are_valid_and_split_by_template():
    from cctv_memory.qlang.datagen import TEST_ONLY_TEMPLATES, generate
    from cctv_memory.qlang.compare import compare
    data = generate(600, seed=1)
    assert all(len(v) for v in data.values())
    train_t = {r["template"] for r in data["train"] + data["val"]}
    assert not (train_t & TEST_ONLY_TEMPLATES)
    for r in data["train"][:200]:
        p = parse_program(r["program"])          # every target validates and survives normalisation unchanged
        assert compare(p, parse_program(p.model_dump()))[0]


def test_compare_ignores_variable_names_and_equivalent_spellings():
    from cctv_memory.qlang.compare import compare
    a = parse_program({"answer": "yesno", "entities": [{"var": "A", "kind": "person", "colors": ["red"]}],
                       "events": [{"var": "e1", "type": "SEEN", "subject": "A"}], "time": {"kind": "clock", "start": "5:00"}})
    b = parse_program({"answer": "yesno", "target": "X", "entities": [{"var": "X", "label": "guy", "colors": ["red"]}],
                       "time": {"kind": "clock", "start": "05:00:00"}})
    assert compare(a, b)[0]
    c = parse_program({"answer": "yesno", "entities": [{"var": "A", "kind": "person", "colors": ["blue"]}]})
    ok, per = compare(a, c)
    assert not ok and not per["entities"]


def test_detection_facts_rejected_posture_falls_names():
    """Facts added by the detection side: verifier rejections, postures, falls, fine-grained names."""
    with tempfile.TemporaryDirectory() as root:
        st = MemoryStore(root)
        v = st.add_video("cam", "/x.mp4", FPS, 3000, 640, 480, datetime(2026, 11, 5, 9, 0, 0))
        ents = [_ent(1, "person", "person", 0, 2000, postures=[[10.0, 40.0, "sitting"]], posture_s={"sitting": 30.0}),
                _ent(2, "person", "person", 0, 2000, fell_at_s=[52.5], posture_s={"standing": 50.0, "lying": 8.0}),
                _ent(3, "animal", "dog", 100, 900, name="fox"),
                _ent(4, "animal", "dog", 1000, 1900),                      # a dog the verifier did not rename
                _ent(5, "object", "umbrella", 100, 3000, rejected_as="foliage")]
        evs = [_ev(1, "ENTER", 100, 3, "dog"), _ev(2, "ENTER", 1000, 4, "dog")]
        st.add_entities(v, FPS, ents, {})
        st.add_events(v, FPS, evs, {})
        ex = ProgramEngine(st).executor
        run = lambda prog: ex.answer("q", parse_program(prog))
        a = run({"answer": "who", "entities": [{"var": "A", "kind": "person", "posture": "sitting"}]})
        assert [h.entity_id for h in a.hits] == [1] and a.hits[0].t == 10.0     # when he sat, not when he came
        a = run({"answer": "count", "count_mode": "max_at_once", "entities": [{"var": "A", "kind": "person", "posture": "sitting"}]})
        assert a.count == 1 and a.hits[0].t == 10.0
        a = run({"answer": "when", "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": "FALL", "subject": "A"}]})
        assert [(h.entity_id, h.t) for h in a.hits] == [(2, 52.5)] and "fell" in a.text
        a = run({"answer": "when", "entities": [{"var": "A", "label": "fox"}], "events": [{"var": "e1", "type": "ENTER", "subject": "A"}]})
        assert [h.entity_id for h in a.hits] == [3]                       # not the plain dog
        a = run({"answer": "count", "entities": [{"var": "A", "label": "dog"}], "events": [{"var": "e1", "type": "ENTER", "subject": "A"}]})
        assert a.count == 2                                               # 'dog' still covers both
        a = run({"answer": "show", "entities": [{"var": "A", "kind": "object"}]})
        assert a.hits == []                                               # foliage is not an object
        st.con.close()


def test_repair_of_small_model_mistakes():
    """Broken JSON and out-of-schema values seen from the 4-bit MLX model are repaired, not guessed."""
    notes = []
    p = parse_program('{"answer":"yesno","entities":[{"var":"A","kind":"person","motion":{"ran":true,"heading":"A"},'
                      '{"var":"B","kind":"person","motion":{"ran":true}}],"relations":[{"type":"split up","a":"A","b":"B"}]}',
                      notes=notes)
    assert [e.var for e in p.entities] == ["A", "B"] and p.entities[0].motion.heading is None
    assert p.relations[0].type == "separated" and "repaired JSON syntax" in notes
    p = parse_program('{"answer":"yesno","entities":[{"var":"A","kind":"person"}{"var":"B","kind":"person"}],'
                      '"relations":[{"type":"ran","a":"A","b":"B"}]')        # missing comma, unclosed, unknown relation
    assert not p.relations and p.unsupported == ["relation 'ran'"]
    p = parse_program({"answer": "who", "target": "e1", "entities": [{"var": "A", "kind": "object", "label": "box"},
                                                                     {"var": "B", "kind": "person"}],
                       "events": [{"var": "e1", "type": "PLACED", "subject": "e1"},
                                  {"var": "e2", "type": "ENTER", "subject": "e2"}]})
    assert [(e.type, e.subject) for e in p.events] == [("APPEAR", "A"), ("ENTER", "B")]
    p = parse_program({"answer": "how many", "count_mode": "max_at_once",
                       "entities": [{"var": "A", "kind": "person", "colour": "red", "posture": "sat"}]})
    assert (p.answer, p.count_mode, p.entities[0].colors, p.entities[0].posture) == ("count", "max_at_once", ["red"], "sitting")


def test_max_at_once_count(tmp_path):
    st = MemoryStore(str(tmp_path))
    v = st.add_video("cam", "/x.mp4", FPS, 3000, 640, 480, datetime(2026, 11, 5, 9, 0, 0))
    spans = [(0, 10), (2, 6), (5, 9), (12, 14)]                        # seconds; 3 people overlap at t=5..6
    st.add_entities(v, FPS, [_ent(i + 1, "person", "person", int(a * FPS), int(b * FPS)) for i, (a, b) in enumerate(spans)], {})
    ex = ProgramEngine(st).executor
    a = ex.answer("how many people at most?", parse_program(
        {"answer": "count", "count_mode": "max_at_once", "entities": [{"var": "A", "kind": "person"}]}))
    assert a.count == 3 and a.text.startswith("At most 3 people at the same time") and len(a.hits) == 3
    a = ex.answer("how many people?", parse_program({"answer": "count", "entities": [{"var": "A", "kind": "person"}]}))
    assert a.count == 4
    p = rules_translate("how many people were in the room at most?")
    assert (p.answer, p.count_mode) == ("count", "max_at_once")
    st.con.close()


def test_derived_events_via_door_and_camera_hygiene(tmp_path):
    """Enriched memories: posture-change and vehicle STOP / START events, ENTER / EXIT with meta.via, door boxes."""
    st = MemoryStore(str(tmp_path))
    v = st.add_video("cam", "/x.mp4", FPS, 3000, 640, 480, datetime(2026, 11, 5, 9, 0, 0))
    st.add_entities(v, FPS, [_ent(1, "person", "person", 0, 2000), _ent(2, "person", "person", 100, 900),
                             _ent(3, "vehicle", "car", 0, 2500)], {})
    evs = [_ev(1, "ENTER", 100, 2, "person"), _ev(2, "EXIT", 900, 2, "person"), _ev(3, "SIT_DOWN", 500, 1, "person"),
           _ev(4, "STAND_UP", 1500, 1, "person"), _ev(5, "STOP", 700, 3, "car"), _ev(6, "ENTER", 50, 1, "person")]
    evs[0].meta, evs[1].meta, evs[5].meta = {"via": "door"}, {"via": "edge"}, {"via": "inside"}
    st.add_events(v, FPS, evs, {})
    st.add_scene(v, {"doors": [[10, 10, 50, 120]]})
    ex = ProgramEngine(st).executor
    run = lambda prog: ex.answer("q", parse_program(prog))
    a = run({"answer": "when", "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": "SIT_DOWN", "subject": "A"}],
             "ordinal": {"of": "e1", "n": 1}})
    assert [h.t for h in a.hits] == [20.0] and "sat down" in a.text
    a = run({"answer": "yesno", "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": "ENTER", "subject": "A", "via": "door"}]})
    assert a.yes and [h.entity_id for h in a.hits] == [2]                   # not the person who appeared mid-frame
    a = run({"answer": "yesno", "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": "EXIT", "subject": "A", "via": "door"}]})
    assert not a.yes                                                         # left at the image edge, the scene has a door
    a = run({"answer": "count", "entities": [{"var": "A", "kind": "vehicle"}], "events": [{"var": "e1", "type": "STOP", "subject": "A"}]})
    assert a.count == 1
    p = parse_program({"answer": "yesno", "camera": "gate", "entities": [{"var": "A", "kind": "person"}],
                       "events": [{"var": "e1", "type": "ENTER", "subject": "A", "via": "gate"}]})
    assert p.camera is None and p.events[0].via == "door"                   # a place, not a camera; gate = door
    a = run({"answer": "yesno", "camera": "lobby cam", "entities": [{"var": "A", "kind": "person"}]})
    assert a.yes and "all were searched" in a.text                           # unknown camera: searched everywhere
    st.con.close()


def test_uncheckable_main_action_is_cannot_tell(store):
    """No stand-ins: an action the memory does not record is answered 'cannot tell', not with a look-alike event."""
    p = parse_program({"answer": "yesno", "checkable": False, "entities": [{"var": "A", "kind": "vehicle"}],
                       "unsupported": ["make a U-turn"]})
    a = ProgramEngine(store).executor.answer("did any vehicle make a U-turn?", p)
    assert a.yes is None and a.hits == [] and a.text.startswith("Cannot tell")
    p = rules_translate("how many people were visible at 17:00:30?")   # instant: start == end
    assert p.time is None or p.time.kind == "clock"


def test_object_event_roles_are_repaired():
    """'did anyone pick up an object' must be about the object (person-subject DISAPPEAR never matches)."""
    p = parse_program({"answer": "yesno", "entities": [{"var": "A", "kind": "person"}],
                       "events": [{"var": "e1", "type": "DISAPPEAR", "subject": "A"}]})
    assert [(e.var, e.kind) for e in p.entities] == [("B", "object")]
    assert (p.events[0].subject, p.events[0].actor) == ("B", None)          # plain 'anyone' dropped
    p = parse_program({"answer": "who", "entities": [{"var": "A", "kind": "person", "colors": ["red"]},
                                                     {"var": "B", "kind": "object", "label": "bag"}],
                       "events": [{"var": "e1", "type": "APPEAR", "subject": "A"}]})
    assert (p.events[0].subject, p.events[0].actor) == ("B", "A")           # described person -> actor
    p = parse_program({"answer": "yesno", "entities": [{"var": "A", "kind": "object", "label": "bag"}],
                       "events": [{"var": "e1", "type": "DISAPPEAR", "subject": "A"}]})
    assert (p.events[0].subject, p.events[0].actor) == ("A", None)          # already right: unchanged


def test_vehicle_and_pause_events(tmp_path):
    """GET_IN / GET_OUT (person), TURN_LEFT / TURN_RIGHT / U_TURN (vehicle), person STOP (a pause)."""
    st = MemoryStore(str(tmp_path))
    v = st.add_video("cam", "/x.mp4", FPS, 3000, 640, 480, datetime(2026, 11, 5, 9, 0, 0))
    st.add_entities(v, FPS, [_ent(1, "person", "person", 0, 1000), _ent(2, "vehicle", "car", 0, 2500)], {})
    st.add_events(v, FPS, [_ev(1, "GET_IN", 900, 1, "person"), _ev(2, "TURN_LEFT", 1500, 2, "car"),
                           _ev(3, "STOP", 300, 1, "person"), _ev(4, "STOP", 2000, 2, "car")], {})
    ex = ProgramEngine(st).executor
    run = lambda prog: ex.answer("q", parse_program(prog))
    a = run({"answer": "when", "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": "GET_IN", "subject": "A"}]})
    assert [h.t for h in a.hits] == [36.0] and "got into a vehicle" in a.text
    a = run({"answer": "yesno", "entities": [{"var": "A", "kind": "vehicle"}], "events": [{"var": "e1", "type": "TURN_RIGHT", "subject": "A"}]})
    assert not a.yes
    a = run({"answer": "count", "entities": [{"var": "A", "kind": "person"}], "events": [{"var": "e1", "type": "STOP", "subject": "A"}]})
    assert a.count == 1                                                    # the person's pause, not the car's stop
    p = parse_program({"answer": "yesno", "entities": [{"var": "A", "kind": "vehicle"}], "events": [{"var": "e1", "type": "LEFT_TURN", "subject": "A"}]})
    assert p.events[0].type == "TURN_LEFT"                                 # repaired spelling
    st.con.close()


def test_reverse_is_an_event():
    p = parse_program({"answer": "yesno", "entities": [{"var": "A", "kind": "vehicle"}], "events": [{"var": "e1", "type": "BACKED_UP", "subject": "A"}]})
    assert p.events[0].type == "REVERSE" and p.checkable
