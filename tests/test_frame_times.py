# Copyright (c) 2026 Eric Cooper.
"""A visit's still and the boxes shown on it come from the same frame, even when two frames fall on
the same second (segments are named to the second and run a little over)."""

import threading
from types import SimpleNamespace

import numpy as np

from camera_mcp.boxtags import best_frame
from camera_mcp.config import Camera
from camera_mcp.history import History
from camera_mcp.monitor import CameraWorker
from camera_mcp.store import Store
from camera_mcp.taxa import Label
from camera_mcp.visits import Box, Detection, VisitTracker

T = 1_798_762_959.0  # a whole second, as segments' names are
SONGBIRD = Label("songbirds", "aves;passeriformes;;;", 0.9)


def bird(x, conf):
    return [Detection(Box(x, 0.4, 0.03, 0.05, conf), SONGBIRD, "songbirds")]


def stored(tmp_path, frames):
    """Feed (time, x, conf) frames through a visit as the monitor does, storing each as it comes; the
    time of the still, and what the web app then reads."""
    store, tracker = Store(tmp_path / "monitor.db"), VisitTracker("cam")
    for t, x, conf in frames:
        tracker.feed(t, bird(x, conf), np.zeros((10, 10, 3), np.uint8))
        visit = tracker.open["songbirds"]
        if visit.db_id is None:
            visit.db_id = store.open_visit(visit, model="m")
        else:
            store.update_open_visit(visit)
    (visit,) = tracker.close_all()
    store.add_visit(visit, model="m", thumbnail=None, clip=None)
    store.close()
    d = History(tmp_path / "monitor.db", {"cam": Camera("cam", "x")}).visit_boxes(visit.db_id)
    return visit, d["frames"], d["best"]


def test_each_frame_gets_its_own_time(tmp_path):
    w = CameraWorker(Camera("cam", "x"), tmp_path, SimpleNamespace(), threading.Event())
    given = [T, T + 1, T + 2, T + 2, T + 3, T + 4, T + 4, T + 4]  # a segment's last frame, the next's first
    times = [w.frame_time(t) for t in given]
    assert len({round(t, 3) for t in times}) == len(times) and times == sorted(times)
    assert all(abs(t - g) < 0.01 for t, g in zip(times, given))
    assert w.frame_time(T - 60) == T - 60  # older footage, analysed late, keeps its time


def test_two_frames_in_the_same_second_are_both_stored(tmp_path):
    """The second used to be skipped as already stored; when it was the best one, the still showed it
    and the boxes came from another moment."""
    visit, frames, best = stored(tmp_path, [(T, 0.1, 0.5), (T + 1, 0.2, 0.6), (T + 1, 0.3, 0.9), (T + 2, 0.4, 0.78)])
    assert len(frames) == visit.frames == 4
    assert visit.best_t == T + 1
    assert frames[best]["boxes"][0]["conf"] == 0.9


def test_a_tie_picks_the_same_frame_for_the_still_and_the_boxes(tmp_path):
    """Confidences are stored to three decimals: 0.8771 then 0.8774 is a tie to the viewer."""
    visit, frames, best = stored(tmp_path, [(T, 0.1, 0.8771), (T + 1, 0.2, 0.8774), (T + 2, 0.3, 0.5)])
    assert visit.best_t == T and best == best_frame(frames) == 0
