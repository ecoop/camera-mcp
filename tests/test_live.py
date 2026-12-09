# Copyright (c) 2026 Eric Cooper.
"""The LIVE tiles' video: shared per-camera feeds that run only while watched and give way to detection."""

import sqlite3
import subprocess
import time

import starlette.testclient as starlette_testclient

from camera_mcp.config import Camera
from camera_mcp.web import build_app, live


def _clip(tmp_path):
    clip = tmp_path / "f.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=640x360:rate=15:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True)
    return clip


def _until(cond, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def _stats(db, at, depth):
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE IF NOT EXISTS analysis_stats (at TEXT PRIMARY KEY, queue_depth INTEGER NOT NULL,"
                  " max_lag REAL NOT NULL, analyzed INTEGER NOT NULL, dropped INTEGER NOT NULL, infer_seconds REAL NOT NULL)")
        c.execute("INSERT INTO analysis_stats VALUES (?,?,0,0,0,0)", (at, depth))


def test_split_jpegs_takes_whole_pictures_and_keeps_a_partial_one():
    buf = bytearray(b"junk\xff\xd8one\xff\xd9\xff\xd8two\xff\xd9\xff\xd8thr")
    assert live.split_jpegs(buf) == [b"\xff\xd8one\xff\xd9", b"\xff\xd8two\xff\xd9"]
    assert bytes(buf) == b"\xff\xd8thr"


def test_live_gives_way_only_while_detection_is_behind_now(tmp_path):
    db = tmp_path / "monitor.db"
    assert live.Analysis(db).behind() is False  # no log: nothing to give way to
    now = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
    _stats(db, "2020-01-01T00:00:00.000Z", 50)
    assert live.Analysis(db).behind() is False  # an old sample says nothing about now
    _stats(db, now, live.BEHIND + 1)
    assert live.Analysis(db).behind() is True


def test_a_feed_runs_while_watched_and_stops_after_the_last_viewer(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "GRACE", 0.5)
    feed = live.Feed(Camera("fence", str(_clip(tmp_path))), live.Analysis(tmp_path / "none.db"))
    assert "nice" not in feed.args()[0] and "/stream1" not in " ".join(feed.args())
    feed.join()
    assert _until(lambda: feed.jpeg is not None and feed.jpeg.startswith(b"\xff\xd8"))
    first = feed.at
    assert _until(lambda: feed.at > first)  # it keeps coming
    feed.leave()
    assert _until(lambda: feed._thread is None)  # nobody watching: the ffmpeg is stopped
    assert feed._proc is None and feed.jpeg  # and the last picture is kept for the tile


def test_a_feed_behind_detection_takes_a_single_frame_now_and_then(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "GRACE", 0.2)
    analysis = live.Analysis(tmp_path / "none.db")
    monkeypatch.setattr(analysis, "behind", lambda: True)
    feed = live.Feed(Camera("fence", str(_clip(tmp_path))), analysis)
    feed.join()
    assert _until(lambda: feed.jpeg is not None)
    assert feed.slow and feed._proc is None  # no running decoder while detection is behind
    feed.leave()
    assert _until(lambda: feed._thread is None)


def test_the_tiles_never_read_the_main_stream():
    cam = Camera("fence", "rtsp://cam.local/stream1")
    feed = live.Feed(cam, live.Analysis("none.db"))
    assert feed.source.source.endswith("/stream2")


def test_live_routes(tmp_path):
    c = starlette_testclient.TestClient(build_app({"fence": Camera("fence", str(_clip(tmp_path)))}, tmp_path, None))
    assert c.get("/api/live/nope").status_code == 404
    assert c.get("/api/live/fence/last").status_code == 404  # nobody has watched it yet
    d = c.get("/api/live-status").json()
    assert d == {"behind": False, "slow_every": live.SLOW_EVERY, "feeds": {}}


def test_a_tile_fetching_frames_keeps_the_feed_running_only_while_it_fetches(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LEASE", 0.6)
    monkeypatch.setattr(live, "GRACE", 0.2)
    c = starlette_testclient.TestClient(build_app({"fence": Camera("fence", str(_clip(tmp_path)))}, tmp_path, None))
    assert c.get("/api/live/nope/frame").status_code == 404
    got = None
    end = time.time() + 15
    while time.time() < end:  # answered at once: nothing yet (204), then the newest picture
        r = c.get("/api/live/fence/frame")
        assert r.status_code in (200, 204) and r.elapsed.total_seconds() < 1
        if r.status_code == 200:
            got = r
            break
        time.sleep(0.1)
    assert got is not None and got.content.startswith(b"\xff\xd8") and got.headers["x-live-slow"] == "0"
    assert c.get("/api/live-status").json()["feeds"]["fence"]["watching"] == 1
    assert _until(lambda: c.get("/api/live-status").json()["feeds"]["fence"]["watching"] == 0, 5)  # fetching stopped
    assert c.get("/api/live/fence/last").status_code == 200  # the last picture is kept
