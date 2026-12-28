# Copyright (c) 2026 Eric Cooper.
"""A visit cut short (the monitor restarted or crashed mid-visit) keeps its pictures and stays listed:
pictures are saved while the visit is open, the web app restarts the monitor gracefully, and the
viewer falls back to the frame an alert kept."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
from starlette import testclient as starlette_testclient

from camera_mcp.config import Camera
from camera_mcp.store import Store
from camera_mcp.taxa import Label
from camera_mcp.visits import Box, Detection, Visit


def _cat_visit(t: float) -> Visit:
    v = Visit("west_alley", "cat", start=t, last_seen=t, frames=1)
    v.votes[("cat", "mammalia;carnivora;felidae;felis;catus")] = 1.0
    v.thumbnail = np.full((20, 30, 3), 120, np.uint8)
    v.still_jpeg = b"\xff\xd8 full frame"
    v.log = [(t, [Detection(Box(0.5, 0.5, 0.1, 0.1, 0.9), Label("cat", "", 0.9), "cat")])]
    return v


def test_an_open_visit_keeps_its_pictures_when_the_monitor_is_killed(tmp_path):
    from camera_mcp.monitor import CameraWorker

    store = Store(tmp_path / "monitor.db")
    w = CameraWorker(Camera("west_alley", "x"), tmp_path, store, threading.Event())
    v = _cat_visit(time.time())
    v.db_id = store.open_visit(v, model="m")
    w.save_open_media(v)
    name = v.media_name
    assert (tmp_path / "media" / "west_alley" / name).exists()
    assert (tmp_path / "stills" / "west_alley" / name).read_bytes() == v.still_jpeg
    # killed here: the next monitor closes the row, and it still points at both pictures
    assert store.close_stale_visits("west_alley") == 1
    row = store._db.execute("SELECT thumbnail, still, open FROM visits WHERE id = ?", (v.db_id,)).fetchone()
    assert row == (f"media/west_alley/{name}", f"stills/west_alley/{name}", 0)


def test_the_pictures_saved_while_open_and_at_close_are_the_same_files(tmp_path):
    from camera_mcp.monitor import CameraWorker

    v = _cat_visit(time.time())
    first = CameraWorker._media_name(v)
    v.key = "songbirds"  # an unsorted visit gaining a group keeps its files
    assert CameraWorker._media_name(v) == first and first.endswith("-cat.jpg")


def test_people_pictures_are_not_saved_early_when_turned_off(tmp_path):
    from dataclasses import replace

    from camera_mcp.config import MonitorSettings
    from camera_mcp.monitor import CameraWorker

    store = Store(tmp_path / "monitor.db")
    cam = Camera("west_alley", "x", monitor=replace(MonitorSettings(), save_people_images=False))
    w = CameraWorker(cam, tmp_path, store, threading.Event())
    v = _cat_visit(time.time())
    v.key = "person"
    v.db_id = store.open_visit(v, model="m")
    w.save_open_media(v)
    assert not (tmp_path / "media").exists() and not (tmp_path / "stills").exists()


def test_the_monitor_is_asked_to_stop_then_started_again(monkeypatch):
    """Not `kickstart -k` (an instant kill that left the visit in progress with no pictures or clip):
    SIGTERM, wait for that pid to go, then kickstart, which a clean exit needs (KeepAlive restarts
    only after a crash)."""
    import subprocess

    import camera_mcp.web.zones as web
    calls, pids = [], iter([456, 456, 456, None, None])

    def run(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["launchctl", "print"]:
            pid = next(pids)
            return SimpleNamespace(returncode=0, stdout=f"\tstate = running\n\tpid = {pid}\n" if pid else "", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setenv("CAMERA_MCP_LABEL", "example.camera-mcp")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(web.time, "sleep", lambda s: None)
    ok, detail = web._reload_monitor(background=False)
    assert ok and "restarting example.camera-mcp" in detail
    acts = [c[1:3] if c[1] == "kill" else c[1:2] + (["-k"] if "-k" in c else []) for c in calls if c[1] != "print"]
    assert acts == [["kill", "SIGTERM"], ["kickstart"]]
    assert calls[-1][-1].endswith("/example.camera-mcp")


def test_a_monitor_that_wont_stop_is_killed_at_the_deadline(monkeypatch):
    import subprocess

    import camera_mcp.web.zones as web
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="\tpid = 456\n" if cmd[1] == "print" else "", stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    web._start_after_stop("gui/501/x.camera-mcp", 456, wait=0.0)
    assert calls[-1] == ["launchctl", "kickstart", "-k", "gui/501/x.camera-mcp"]


def test_a_stopped_monitor_is_just_started(monkeypatch):
    import subprocess

    import camera_mcp.web.zones as web
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setenv("CAMERA_MCP_LABEL", "example.camera-mcp")
    monkeypatch.setattr(subprocess, "run", run)
    ok, detail = web._reload_monitor()
    assert ok and detail == "started example.camera-mcp"
    assert [c[1] for c in calls] == ["print", "kickstart"] and "-k" not in calls[-1]


def test_a_cut_short_visit_shows_the_frame_its_alert_kept(tmp_path):
    """Visit 44407 in real life: the alert went out, the monitor restarted, and the visit was left with
    no thumbnail, still, clip or frames, so its tile was dropped and "open the visit" showed nothing."""
    from camera_mcp.web import build_app

    store = Store(tmp_path / "monitor.db")
    v = _cat_visit(time.time())
    v.db_id = store.open_visit(v, model="m")
    store.close_stale_visits("west_alley")
    (tmp_path / "alerts").mkdir()
    (tmp_path / "alerts" / f"{v.db_id}-2026-12-28T001651.000Z.jpg").write_bytes(b"\xff\xd8 alert frame")
    c = starlette_testclient.TestClient(build_app({"west_alley": Camera("west_alley", "x")}, tmp_path, None))
    assert c.get(f"/media/visit/{v.db_id}/thumb").content == b"\xff\xd8 alert frame"
    assert c.get(f"/media/visit/{v.db_id}/frame").content == b"\xff\xd8 alert frame"
    assert c.get(f"/media/visit/{v.db_id}/frame?at=2026-12-28T00:16:51.000Z").content == b"\xff\xd8 alert frame"
    listed = c.get("/api/visits?since=1d").json()["visits"]
    assert [x["id"] for x in listed] == [v.db_id] and listed[0]["has_thumbnail"] is False


def _frame(v: Visit, t: float, conf: float) -> None:
    v.log.append((t, [Detection(Box(0.2, 0.2, 0.1, 0.1, conf), Label("cat", "", 0.9), "cat")]))
    v.last_seen, v.frames = t, v.frames + 1


def test_an_open_visit_has_its_boxes_and_closing_it_stores_none_twice(tmp_path):
    """They were stored only at close, so a visit opened in the viewer mid-visit said "no boxes stored"."""
    from camera_mcp.web import build_app

    store = Store(tmp_path / "monitor.db")
    t = time.time()
    v = _cat_visit(t)
    v.db_id = store.open_visit(v, model="m")
    c = starlette_testclient.TestClient(build_app({"west_alley": Camera("west_alley", "x")}, tmp_path, None))

    def confs():
        return [f["boxes"][0]["conf"] for f in c.get(f"/api/visit/{v.db_id}/boxes").json()["frames"]]
    assert confs() == [0.9]
    _frame(v, t + 1, 0.7)
    store.update_open_visit(v)
    assert confs() == [0.9, 0.7]
    store.set_box_label(v.db_id, c.get(f"/api/visit/{v.db_id}/boxes").json()["frames"][1]["ts"], 0, "real")
    _frame(v, t + 2, 0.8)  # one that was never stored while open: the close adds it
    store.add_visit(v, model="m", thumbnail=None, clip=None)
    assert confs() == [0.9, 0.7, 0.8]
    assert c.get(f"/api/visit/{v.db_id}/boxes").json()["frames"][1]["boxes"][0]["tag"]["verdict"] == "real"


def test_an_open_visits_pictures_are_not_cached(tmp_path):
    """A better frame may replace them, and a boxed picture kept mid-visit would stay wrong for good."""
    import cv2

    from camera_mcp.web import build_app

    store = Store(tmp_path / "monitor.db")
    v = _cat_visit(time.time())
    v.db_id = store.open_visit(v, model="m")
    rel = "stills/west_alley/a.jpg"
    (tmp_path / "stills" / "west_alley").mkdir(parents=True)
    (tmp_path / rel).write_bytes(cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1].tobytes())
    store.set_open_media(v.db_id, rel, rel)
    c = starlette_testclient.TestClient(build_app({"west_alley": Camera("west_alley", "x")}, tmp_path, None))
    urls = [f"/media/visit/{v.db_id}/{u}" for u in ("thumb", "frame", "frame/boxed")]
    kept = tmp_path / "frames" / f"{v.db_id}-boxed.jpg"
    for u in urls:
        assert (r := c.get(u)).status_code == 200 and r.headers["cache-control"] == "no-store"
    assert not kept.exists()
    store.close_stale_visits("west_alley")
    for u in urls:
        assert (r := c.get(u)).status_code == 200 and r.headers["cache-control"] == "max-age=86400"
    assert kept.exists()
