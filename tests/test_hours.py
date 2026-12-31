# Copyright (c) 2026 Eric Cooper.
"""Recording times set on the dashboard: stored, served, and followed by the monitor without a restart."""

import json
from datetime import datetime, timezone

import pytest

from camera_mcp import monitor, watchdog
from camera_mcp.config import Camera
from camera_mcp.errors import ConfigError
from camera_mcp.hours import apply_hours, load_hours, save_hours, tidy

starlette_testclient = pytest.importorskip("starlette.testclient")
from camera_mcp.web.app import build_app  # noqa: E402


def _cams():
    return {"deck": Camera("deck", "deck.mp4", active="19:00-08:00"), "yard": Camera("yard", "yard.mp4")}


def test_saved_times_win_over_the_yaml_and_the_rest_stand(tmp_path):
    assert apply_hours(_cams(), tmp_path) == _cams()  # nothing saved yet
    assert save_hours(tmp_path, "yard", "6:30-20:00", now=1000) == "06:30-20:00"
    save_hours(tmp_path, "gone", "01:00-02:00")  # a camera since removed is ignored
    cams = apply_hours(_cams(), tmp_path)
    assert (cams["yard"].active, cams["deck"].active) == ("06:30-20:00", "19:00-08:00")
    save_hours(tmp_path, "deck", "")  # all day is a choice too, not "no choice"
    assert apply_hours(_cams(), tmp_path)["deck"].active == ""
    assert load_hours(tmp_path)["yard"].set_at == 1000


def test_bad_times_and_a_bad_file_are_refused(tmp_path):
    for bad in ("9-5", "25:00-01:00", "07:00-07:00", None, 7):
        with pytest.raises(ConfigError):
            tidy(bad)
    for text in ("nope", "[]", '{"cameras": {"deck": "19:00-08:00"}}', '{"cameras": {"deck": {"active": "x"}}}'):
        (tmp_path / "hours.json").write_text(text)
        with pytest.raises(ConfigError, match="hours.json"):
            load_hours(tmp_path)
        with pytest.raises(ConfigError):  # and a save never writes over it
            save_hours(tmp_path, "yard", "")
        assert (tmp_path / "hours.json").read_text() == text


def test_the_page_reads_and_saves_them(tmp_path):
    cams = _cams()
    c = starlette_testclient.TestClient(build_app(cams, tmp_path, None))
    d = c.get("/api/hours").json()
    assert d["editable"] and [(h["name"], h["start"], h["end"]) for h in d["cameras"]] == [
        ("deck", "19:00", "08:00"), ("yard", None, None)]
    assert d["cameras"][1]["on"] is True
    r = c.post("/api/hours/yard", json={"active": "06:00-07:00"})
    assert r.status_code == 200 and r.json()["hours"]["start"] == "06:00"
    assert cams["yard"].active == "06:00-07:00"  # what the page reads next
    assert json.loads((tmp_path / "hours.json").read_text())["cameras"].keys() == {"yard"}
    assert c.post("/api/hours/yard", json={"active": ""}).json()["hours"]["start"] is None
    for body in ({"active": "7-8"}, {"active": None}, {}, []):
        assert c.post("/api/hours/yard", json=body).status_code == 400
    assert c.post("/api/hours/yard", content=b"{").status_code == 400
    assert c.post("/api/hours/nope", json={"active": ""}).status_code == 404


def test_read_only_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMERA_MCP_WEB_READONLY", "1")
    c = starlette_testclient.TestClient(build_app(_cams(), tmp_path, None))
    assert c.get("/api/hours").json()["editable"] is False
    assert c.post("/api/hours/yard", json={"active": ""}).status_code == 403 and not (tmp_path / "hours.json").exists()


def test_the_monitor_follows_a_change_without_a_restart(tmp_path):
    m = monitor.Monitor(list(_cams().values()), tmp_path, tz=timezone.utc)
    deck, yard = m.workers
    hour = datetime.now(timezone.utc).hour
    away = f"{(hour + 5) % 24:02d}:00-{(hour + 6) % 24:02d}:00"
    try:
        m.refresh_hours()
        assert deck.camera.active == "19:00-08:00"
        save_hours(tmp_path, "deck", "")
        save_hours(tmp_path, "yard", away)
        m.refresh_hours()
        assert deck._active_now() and not yard._active_now()
        (tmp_path / "hours.json").write_text("half a fi")  # unreadable: keep going as we are
        m.refresh_hours()
        assert deck.camera.active == "" and yard.camera.active == away
        (tmp_path / "hours.json").unlink()
        m.refresh_hours()
        assert deck.camera.active == ""
    finally:
        m.store.close()


def test_no_offline_alert_for_a_camera_just_told_to_record():
    cams, now = {"deck": Camera("deck", "x")}, 1_000_000.0
    status = {"deck": {"state": "paused", "error": None, "last_frame": now - 50_000}}
    assert watchdog.offline_changes(cams, status, now, timezone.utc, {}, {"deck": now - 60})[0] == {}
    late = now - watchdog.OFFLINE_AFTER - 1  # it had its time, and still sends nothing
    assert "deck" in watchdog.offline_changes(cams, status, now, timezone.utc, {}, {"deck": late})[0]
