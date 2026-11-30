# Copyright (c) 2026 Eric Cooper.
"""Sustained overload: every camera keeps being analysed, and a visit nothing has looked at lately
neither feeds the backlog nor spans the footage that was dropped."""

from __future__ import annotations

import threading
import time as real_time
from pathlib import Path
from types import SimpleNamespace

from camera_mcp import monitor
from camera_mcp.config import Camera
from camera_mcp.monitor import Analyzer, CameraWorker
from camera_mcp.ringbuffer import Segment, list_segments
from camera_mcp.taxa import Label
from camera_mcp.visits import Box, Detection, VisitTracker

SEG = 2.0  # seconds per segment


class Worker:
    """What the analyzer needs of a CameraWorker."""

    def __init__(self, name: str, max_defer: float = 1800.0, priority: int = 0):
        self.camera = SimpleNamespace(name=name)
        self.s = SimpleNamespace(max_defer_seconds=max_defer)
        self.lock, self.queued, self.skipped = threading.Lock(), {}, []
        self.store = SimpleNamespace(add_skipped=lambda cam, start, end: self.skipped.append((start, end)))
        self.priority_now = lambda: priority


def simulate(monkeypatch, workers, backlog, seconds, cost):
    """Run the analyzer on a simulated clock. Every camera queues all its footage (as with a visit open
    on each), `backlog[name]` seconds of it already waiting; analysing a segment takes `cost` seconds
    and dropping one takes none. Returns {camera: [(when analysed, segment)]} and the start time."""
    t0 = 1_000_000.0
    now = [t0]
    monkeypatch.setattr(monitor, "time", SimpleNamespace(
        time=lambda: now[0], perf_counter=lambda: now[0], monotonic=real_time.monotonic))
    stop = threading.Event()
    a = Analyzer(SimpleNamespace(model=""), stop)
    upto = {w.camera.name: t0 - backlog.get(w.camera.name, 0.0) for w in workers}
    done = {w.camera.name: [] for w in workers}

    def arrive():
        for w in workers:
            name = w.camera.name
            while upto[name] + SEG <= now[0]:
                seg = Segment(Path(f"{name}-{upto[name]:.0f}.ts"), upto[name], upto[name] + SEG)
                upto[name] += SEG
                w.queued[seg.path] = seg.start
                a.submit(w, seg)

    def analyze(worker, seg):
        done[worker.camera.name].append((now[0], seg))
        now[0] += cost
        return 1

    take = a.sched.get

    def get(timeout):
        arrive()
        if now[0] - t0 >= seconds:
            stop.set()
        return take(timeout=0)
    monkeypatch.setattr(a.sched, "get", get)
    monkeypatch.setattr(a, "_analyze", analyze)
    a._run()
    return done, t0


def test_a_camera_past_the_deferral_limit_is_still_analysed_under_sustained_overload(monkeypatch):
    workers = [Worker("backyard"), Worker("west_deck"), Worker("east_deck")]
    done, t0 = simulate(monkeypatch, workers, {"backyard": 3600, "west_deck": 3600}, seconds=3 * 3600, cost=3.0)
    for w in workers:
        at = [t for t, _ in done[w.camera.name]]
        longest = max(b - a for a, b in zip([t0, *at], [*at, t0 + 3 * 3600]))
        assert longest < 120, f"{w.camera.name} went {longest:.0f}s without being analysed"
        assert all(t - seg.end <= w.s.max_defer_seconds for t, seg in done[w.camera.name])
        starts = [seg.start for _, seg in done[w.camera.name]]
        assert starts == sorted(starts)  # a camera's footage is never analysed out of order
        assert not w.queued  # dropped or analysed, nothing is left holding footage on disk


def test_dropped_footage_is_one_gap_and_what_follows_is_analysed_unbroken(monkeypatch):
    w = Worker("backyard")
    done, t0 = simulate(monkeypatch, [w], {"backyard": 3600}, seconds=600, cost=1.0)
    kept_from = t0 - 900 - SEG  # back to half the limit: the segment that ends right on it is kept
    assert w.skipped == [(t0 - 3600, kept_from)]  # recorded once, as one gap
    starts = [seg.start for _, seg in done["backyard"]]
    assert starts[0] == kept_from and all(b - a == SEG for a, b in zip(starts, starts[1:]))


def det(key: str) -> Detection:
    return Detection(Box(0.4, 0.4, 0.1, 0.1, 0.9), Label(key, "", 0.9), key)


def test_a_visit_doesnt_span_footage_that_was_never_analysed():
    tracker = VisitTracker("backyard", close_after=30)
    tracker.feed(1000.0, [det("cat")])
    closed = tracker.feed(1900.0, [det("cat")])  # the same kind of animal, 15 unseen minutes later
    assert [(v.start, v.last_seen) for v in closed] == [(1000.0, 1000.0)]
    assert [(v.start, v.last_seen) for v in tracker.open.values()] == [(1900.0, 1900.0)]
    assert tracker.feed(1920.0, [det("cat")]) == []  # a short break is still one visit


def test_an_open_visit_stops_queuing_still_footage_once_analysis_is_far_behind(tmp_path):
    w = CameraWorker(Camera("backyard", "x"), tmp_path, SimpleNamespace(), threading.Event())
    w.tracker.feed(1000.0, [det("cat")])

    def seg(t):
        return Segment(tmp_path / f"{t}.ts", t, t + SEG)
    assert w._needs_analysis(seg(1010.0))  # keeping up: look at everything while the animal's here
    w.queued[tmp_path / "old.ts"] = 1002.0
    assert w._needs_analysis(seg(1100.0))  # a little behind: the same
    assert not w._needs_analysis(seg(2000.0))  # far behind: only motion
    w.recent_windows.append((1998.0, 2005.0))
    assert w._needs_analysis(seg(2000.0))
    w.recent_windows.clear()
    w.queued.clear()  # caught up with the visit still open: back to looking at everything
    assert w._needs_analysis(seg(3000.0))


def test_listing_only_new_segments_leaves_the_rest_unread(tmp_path, monkeypatch):
    for name in ("20261130T080000Z", "20261130T080002Z", "20261130T080004Z"):
        (tmp_path / f"{name}.ts").touch()
    every = list_segments(tmp_path)
    assert len(every) == 3
    assert list_segments(tmp_path, after=every[0].start) == every[1:]
    assert list_segments(tmp_path, after=0.0) == every
