"""Derived events: posture changes, falls, vehicle stops / starts, where people came in."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cctv_memory.enrich import (learned_doors, lying_on, posture_events, turn_events, vehicle_contact,  # noqa: E402
                                 vehicle_events, via)


def test_fall_through_a_brief_bend_is_a_fall_and_not_a_sit_down():
    segs = [[0.3, 4.0, "standing"], [4.3, 4.7, "bending"], [5.0, 5.0, "sitting"], [5.4, 10.0, "lying"]]
    evs, falls = posture_events(segs)
    assert len(falls) == 1 and 4.0 <= falls[0] <= 5.4
    assert not any(e[0] in ("SIT_DOWN", "LIE_DOWN") for e in evs)


def test_lying_down_on_a_bed_is_not_a_fall():
    segs = [[0.3, 0.7, "sitting"], [1.0, 1.0, "bending"], [1.4, 6.4, "lying"]]
    evs, falls = posture_events(segs, on_furniture=lambda t: True)
    assert falls == [] and [e[0] for e in evs] == ["LIE_DOWN"]


def test_sit_down_and_stand_up():
    segs = [[0.3, 2.0, "standing"], [2.3, 5.0, "sitting"], [5.3, 8.0, "standing"]]
    evs, falls = posture_events(segs)
    assert [e[0] for e in evs] == ["SIT_DOWN", "STAND_UP"] and falls == []
    assert abs(evs[0][2] - 2.3) < 1e-6


def test_lying_on_furniture_geometry():
    bed = (120, 360, 1100, 690)
    assert lying_on((390, 260, 1000, 423), bed)          # body above the bed's floor line
    assert not lying_on((204, 482, 750, 682), (203, 384, 748, 577))   # on the floor beside it


def test_vehicle_stop_then_start():
    fps = 10.0
    t = np.arange(0, 12, 0.1)
    x = np.where(t < 4, 100 + 60 * t, np.where(t < 8, 340, 340 + 60 * (t - 8)))
    boxes = np.stack([x, np.full_like(x, 200), x + 80, np.full_like(x, 260)], 1)
    types = [e[0] for e in vehicle_events(t * fps, boxes, fps)]
    assert types == ["STOP", "START"]


def test_entry_location():
    doors = [(800, 100, 900, 400)]
    assert via((810, 150, 880, 380), doors, 1920, 1080) == "door"
    assert via((0, 500, 60, 700), [], 1920, 1080) == "edge"
    assert via((900, 500, 960, 700), [], 1920, 1080) == "inside"


def test_turn_direction_follows_the_driver():
    fps = 10.0
    t = np.arange(0, 10, 0.1)
    # driving up the image (away from the camera), then turning to screen-right: a right turn for the driver
    x = np.where(t < 5, 500.0, 500 + 80 * (t - 5))
    y = np.where(t < 5, 900 - 80 * t, 500.0)
    boxes = np.stack([x - 40, y - 30, x + 40, y], 1)
    assert [e[0] for e in turn_events(t * fps, boxes, fps)] == ["TURN_RIGHT"]
    boxes_l = np.stack([1000 - x - 40, y - 30, 1000 - x + 40, y], 1)   # mirrored path: a left turn
    assert [e[0] for e in turn_events(t * fps, boxes_l, fps)] == ["TURN_LEFT"]


def test_person_touching_a_vehicle_and_learned_doors():
    car = (400, 300, 700, 450)
    assert vehicle_contact((690, 250, 740, 440), [car]) == 0
    assert vehicle_contact((1200, 250, 1250, 440), [car]) is None
    pts = [(500, 400), (505, 398), (498, 402), (1500, 900)]
    assert len(learned_doors(pts, 1920, 1080)) == 1


def test_backing_out_is_reverse_not_u_turn():
    fps = 10.0
    t = np.arange(0, 10, 0.1)
    x = np.where(t < 5, 300 + 80 * t, 700 - 80 * (t - 5))     # forward, then straight back along the same line
    boxes = np.stack([x - 40, np.full_like(x, 470), x + 40, np.full_like(x, 500)], 1)
    assert [e[0] for e in turn_events(t * fps, boxes, fps)] == ["REVERSE"]
