"""Unit tests for the natural-language query parser:  python -m pytest tests -q"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cctv_memory.query_parser import parse  # noqa: E402

CASES = [
    # question, qtype, events, subject, extra checks
    ("When did the laptop disappear?", "when", ["DISAPPEAR"], "laptop", {}),
    ("Who entered the room after 5 PM?", "who", ["ENTER"], "person", {"time_lo": 17 * 3600}),
    ("Who took the laptop?", "who", ["DISAPPEAR"], "laptop", {}),
    ("Who entered after the laptop disappeared?", "who", ["ENTER"], "person",
     {"anchor_events": ["DISAPPEAR"], "relation": "after"}),
    ("Who was in the room when the bag was picked up?", "who", [], "person",
     {"anchor_events": ["DISAPPEAR"], "relation": "during", "presence": True}),
    ("How many people entered between 5 and 6 pm?", "count", ["ENTER"], "person",
     {"time_lo": 17 * 3600, "time_hi": 18 * 3600}),
    ("When did the second person enter?", "when", ["ENTER"], "person", {"ordinal": 2}),
    ("When did the last person leave?", "when", ["EXIT"], "person", {"ordinal": -1}),
    ("Where is the bag?", "where", [], "bag", {}),
    ("When was the bag left?", "when", ["APPEAR"], "bag", {}),
    ("Who left the bag?", "who", ["APPEAR"], "bag", {}),
    ("Who left the room?", "who", ["EXIT"], "person", {}),
    ("Was the bag left unattended?", "yesno", ["ABANDON"], "bag", {}),
    ("At what time was the suitcase stolen?", "when", ["DISAPPEAR"], "bag", {}),
    ("How many people were in the scene at 17:00:20?", "count", [], "person", {"presence": True}),
    ("Did anyone come in during the last 10 minutes?", "yesno", ["ENTER"], "person", {}),
    ("When did the man in a blue jacket leave?", "when", ["EXIT"], "person", {"colors": ["blue"]}),
    ("How many people left before the box was moved?", "count", ["EXIT"], "person",
     {"anchor_events": ["MOVE"], "relation": "before"}),
    ("What happened after 17:00:30?", "what", [], None, {"time_lo": 17 * 3600 + 30}),
]


def test_parser_cases():
    for text, qtype, events, subject, extra in CASES:
        q = parse(text)
        assert q.qtype == qtype, (text, q.describe())
        assert q.events == events, (text, q.describe())
        assert q.subject == subject, (text, q.describe())
        if "time_lo" in extra:
            assert q.time is not None and abs(q.time.lo - extra["time_lo"]) < 1, (text, q.describe())
        if "time_hi" in extra:
            assert abs(q.time.hi - extra["time_hi"]) < 1, (text, q.describe())
        if "anchor_events" in extra:
            assert q.anchor is not None and q.anchor.events == extra["anchor_events"], (text, q.describe())
        if "relation" in extra:
            assert q.relation == extra["relation"], (text, q.describe())
        if "presence" in extra:
            assert q.presence == extra["presence"], (text, q.describe())
        if "ordinal" in extra:
            assert q.ordinal == extra["ordinal"], (text, q.describe())
        if "colors" in extra:
            assert q.colors == extra["colors"], (text, q.describe())


if __name__ == "__main__":
    test_parser_cases()
    print(f"all {len(CASES)} parser tests passed")
