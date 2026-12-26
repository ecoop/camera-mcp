# Copyright (c) 2026 Eric Cooper.
"""An unnamed box far from any open visit is something else, and gets its own visit; an alert links
the visit its box was filed in; a visit that set off an alert stays shown. (A cat on a tree, caught
for one faint frame while a songbird was at the feeder, was folded into the songbird's visit: the
alert had no visit to link, and nothing in the app showed a cat.)"""

from __future__ import annotations

import threading
import time
from datetime import timezone
from types import SimpleNamespace

import numpy as np

from camera_mcp.config import Camera, MonitorSettings
from camera_mcp.taxa import Label
from camera_mcp.visits import Box, Detection, VisitTracker, near

FEEDER = (0.77, 0.48, 0.08, 0.05)  # the songbird at the feeder (fractions of the analysis frame)
TRUNK = (0.04, 0.28, 0.07, 0.15)  # the cat on the tree, far away


def det(where, key, name=None, conf=0.7):
    return Detection(Box(*where, conf), Label(name or key, "", 0.8), key)


def test_near_is_by_centre_and_reaches_further_for_big_boxes():
    assert near(Box(*FEEDER, 1), Box(0.80, 0.50, 0.08, 0.05, 1))
    assert not near(Box(*FEEDER, 1), Box(*TRUNK, 1))
    big = Box(0.1, 0.1, 0.3, 0.3, 1)  # a dog close to the camera: 1.5 sides reach 0.45
    assert near(big, Box(0.6, 0.3, 0.05, 0.05, 1)) and not near(Box(0.1, 0.1, 0.05, 0.05, 1), Box(0.6, 0.3, 0.05, 0.05, 1))


def test_an_unnamed_animal_far_from_the_open_visit_gets_its_own():
    tr = VisitTracker("west_alley")
    tr.feed(0.0, [det(FEEDER, "songbirds")])
    cat, bird = det(TRUNK, "animal", conf=0.2), det(FEEDER, "songbirds")
    tr.feed(1.0, [bird, cat])
    assert set(tr.open) == {"songbirds", "animal"}
    assert tr.placed == {id(bird): "songbirds", id(cat): "animal"}
    # the same bird named only "animal" for a frame, where the songbird is: still the songbird
    vague = det((0.78, 0.49, 0.08, 0.05), "animal")
    tr.feed(2.0, [vague])
    assert tr.placed == {id(vague): "songbirds"} and tr.open["songbirds"].frames == 3


def test_a_name_in_the_same_frame_claims_only_a_nearby_animal():
    tr = VisitTracker("west_alley")
    bird, vague, cat = det(FEEDER, "songbirds"), det((0.79, 0.47, 0.07, 0.05), "animal"), det(TRUNK, "animal")
    tr.feed(0.0, [bird, vague, cat])
    assert tr.placed == {id(bird): "songbirds", id(vague): "songbirds", id(cat): "animal"}


def test_an_unsorted_bird_joins_only_a_bird_visit_near_it():
    tr = VisitTracker("west_alley")
    tr.feed(0.0, [det(FEEDER, "songbirds")])
    far, close = det(TRUNK, "bird"), det((0.75, 0.5, 0.08, 0.05), "bird")
    tr.feed(1.0, [far, close])
    assert tr.placed == {id(far): "bird", id(close): "songbirds"}


def test_a_name_takes_over_the_unnamed_visit_only_where_it_was():
    tr = VisitTracker("west_alley")
    tr.feed(0.0, [det(TRUNK, "animal")])
    tr.feed(1.0, [det(FEEDER, "songbirds")])  # a bird elsewhere: the animal on the tree stays itself
    assert set(tr.open) == {"animal", "songbirds"}
    tr.feed(2.0, [det((0.05, 0.29, 0.07, 0.15), "cat", "domestic cat")])  # named where it was: it was the cat
    assert set(tr.open) == {"cat", "songbirds"} and tr.open["cat"].frames == 2


def test_an_alert_links_and_marks_the_visit_its_box_was_filed_in():
    from camera_mcp.monitor import Analyzer
    from camera_mcp.zones import AlertArea
    calls = []

    class Fake:
        def maybe_area_alert(self, camera, area, label, t, photo=None, visit=None):
            calls.append((area, label, visit))
            return True

        def maybe_alert(self, camera, species, t, photo=None, visit=None):
            return False

    tr = VisitTracker("west_alley")
    tr.feed(0.0, [det(FEEDER, "songbirds")])
    cat = det(TRUNK, "animal", conf=0.2)
    tr.feed(1.0, [det(FEEDER, "songbirds"), cat])
    tr.open["songbirds"].db_id, tr.open["animal"].db_id = 37982, 37983
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.alerter = Fake()
    cam = Camera("west_alley", "rtsp://x", alert=(AlertArea((0.0, 0.2, 0.2, 0.4), "cat on the fence", 0.0),))
    analyzer._alert(cam, 1.0, np.zeros((36, 64, 3), np.uint8), [cat], dict(tr.open), None, dict(tr.placed))
    assert calls == [("cat on the fence", "animal", 37983)]
    assert tr.open["animal"].alerted and not tr.open["songbirds"].alerted


def test_a_visit_that_set_off_an_alert_is_not_hidden_by_the_gate_or_the_tag_model():
    from camera_mcp.monitor import CameraWorker
    cam = Camera("west_alley", "x", monitor=MonitorSettings(unnamed_min_conf=0.5, unnamed_min_travel=0.5))
    judged = []
    heads = SimpleNamespace(judge=lambda log: judged.append(1) or "tagmodel_false")
    worker = SimpleNamespace(camera=cam, tz=timezone.utc, lock=threading.Lock(), pending_visits=[],
                             analyzer=SimpleNamespace(detector=SimpleNamespace(heads=heads)))
    now = time.time()

    def faint():
        tr = VisitTracker("west_alley")
        tr.feed(now, [det(TRUNK, "animal", conf=0.2)])
        return tr.close_all()[0]
    quiet, alerted = faint(), faint()
    alerted.alerted = True
    for v in (quiet, alerted):
        CameraWorker._visit_closed(worker, v)
    assert quiet.suppressed == "low_conf" and alerted.suppressed is None and judged == []


def test_a_sent_alert_is_recorded_and_an_area_switched_off_sends_nothing(tmp_path):
    from camera_mcp.monitor import Analyzer
    from camera_mcp.store import Store
    from camera_mcp.zones import AlertArea

    class Fake:
        def maybe_area_alert(self, camera, area, label, t, photo=None, visit=None):
            return True

        def maybe_alert(self, camera, species, t, photo=None, visit=None):
            return species == "cat"

    store = Store(tmp_path / "monitor.db")
    tr = VisitTracker("west_alley")
    cat = det(TRUNK, "cat", "domestic cat")
    tr.feed(1.0, [cat])
    tr.open["cat"].db_id = 7
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.alerter = Fake()
    area = AlertArea((0.0, 0.2, 0.2, 0.4), "cat on the fence", 0.0)
    cam = Camera("west_alley", "rtsp://x", alert=(area, AlertArea((0.0, 0.2, 0.2, 0.4), "rat on the roof", off=True)))
    analyzer._alert(cam, 1.0, np.zeros((36, 64, 3), np.uint8), [cat], dict(tr.open), None, dict(tr.placed), store)
    rows = store._db.execute("SELECT camera, kind, name, label, visit_id FROM alerts_sent ORDER BY kind").fetchall()
    assert rows == [("west_alley", "area", "cat on the fence", "domestic cat", 7),
                    ("west_alley", "species", "cat", "domestic cat", 7)]  # nothing from the area that's off
