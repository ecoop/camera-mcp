# Copyright (c) 2026 Eric Cooper.
"""The morning brief summarises the recent visit log into a short, phone-sized message."""

from __future__ import annotations

import time

from camera_mcp.brief import build_brief
from camera_mcp.config import Camera, Site
from camera_mcp.history import History
from camera_mcp.store import Store
from camera_mcp.visits import Visit

NOW = time.time()
H = 3600.0
RACCOON = ("northern raccoon", "mammalia;carnivora;procyonidae;procyon;lotor")
CAT = ("domestic cat", "mammalia;carnivora;felidae;felis;catus")
FINCH = ("house finch", "aves;passeriformes;fringillidae;haemorhous;mexicanus")


def _visit(store, camera, key, label, hours_ago):
    v = Visit(camera, key, start=NOW - hours_ago * H, last_seen=NOW - hours_ago * H + 120, frames=12, max_count=1)
    v.votes[label] = 1.0
    store.add_visit(v, model="m", thumbnail=None, clip=None)


def _history(tmp_path, with_critters=True):
    store = Store(tmp_path / "data" / "monitor.db")
    if with_critters:
        _visit(store, "east_deck", "raccoon", RACCOON, 6)
        _visit(store, "east_deck", "raccoon", RACCOON, 5)
    _visit(store, "backyard", "cat", CAT, 4)
    _visit(store, "west_alley", "songbirds", FINCH, 1)
    for cam in ("east_deck", "backyard", "west_alley"):
        store.extend_uptime(cam, NOW - 14 * H, NOW)
        store.set_status(cam, "watching", now=NOW, last_frame=NOW)
    store.close()
    cams = {
        "backyard": Camera("backyard", "rtsp://h/stream1", tags=("feeder", "dog_yard")),
        "west_alley": Camera("west_alley", "rtsp://h/stream1", tags=("feeder",)),
        "east_deck": Camera("east_deck", "rtsp://h/stream1", tags=("under_deck", "dog_yard")),
        "clip": Camera("clip", "/tmp/x.mp4"),  # a file stand-in: excluded from the gaps note
    }
    return History(tmp_path / "data" / "monitor.db", cams, Site(timezone="America/Los_Angeles"))


def test_brief_leads_with_dog_yard_and_cats(tmp_path):
    brief = build_brief(_history(tmp_path), since="14h")
    assert "Wildlife brief" in brief
    assert "Backyard:" in brief and "2 visits" in brief  # the two raccoons under the deck
    assert "Cats at feeders:" in brief
    assert "raccoon 2" in brief and "songbirds 1" in brief
    assert "clip" not in brief  # the file stand-in isn't in the note


def test_brief_says_clear_when_no_night_critters(tmp_path):
    brief = build_brief(_history(tmp_path, with_critters=False), since="14h")
    assert "clear of raccoons/skunks/opossums" in brief


def test_write_montage_builds_an_image_of_notable_visitors(tmp_path):
    import cv2
    import numpy as np
    from camera_mcp.brief import write_montage

    data = tmp_path / "data"
    store = Store(data / "monitor.db")
    thumb_rel = "media/east_deck/raccoon.jpg"
    thumb = data / thumb_rel
    thumb.parent.mkdir(parents=True)
    cv2.imwrite(str(thumb), np.full((180, 320, 3), 90, np.uint8))
    v = Visit("east_deck", "raccoon", start=NOW - 5 * H, last_seen=NOW - 5 * H + 60, frames=6, max_count=1)
    v.votes[RACCOON] = 1.0
    store.add_visit(v, model="m", thumbnail=thumb_rel, clip=None)
    store.close()
    cams = {"east_deck": Camera("east_deck", "rtsp://h/stream1", tags=("under_deck", "dog_yard"))}
    history = History(data / "monitor.db", cams, Site())

    out = tmp_path / "montage.jpg"
    assert write_montage(history, "14h", data, out) is True
    img = cv2.imread(str(out))
    assert img is not None and img.shape[0] >= 180 and img.shape[1] >= 320


def test_write_montage_returns_false_when_nothing_notable(tmp_path):
    from camera_mcp.brief import write_montage

    store = Store(tmp_path / "data" / "monitor.db")
    store.close()
    cams = {"a": Camera("a", "rtsp://h/stream1")}
    out = tmp_path / "m.jpg"
    assert write_montage(History(tmp_path / "data" / "monitor.db", cams, Site()), "14h", tmp_path / "data", out) is False
    assert not out.exists()


def test_main_email_path_sends_and_writes_file(tmp_path, monkeypatch):
    from camera_mcp import brief, mailer

    history = _history(tmp_path)  # builds the log + a cameras.yaml-free History
    data = tmp_path / "data"
    cfg = tmp_path / "cams.yaml"
    cfg.write_text("site: {timezone: America/Los_Angeles}\ncameras:\n  - {name: east_deck, host: 10.0.0.1, tags: [dog_yard]}\n")
    monkeypatch.setenv("CAMERA_USER", "u"); monkeypatch.setenv("CAMERA_PASS", "p")
    monkeypatch.setattr(mailer, "email_settings", lambda: {"SMTP_HOST": "h", "SMTP_FROM": "f", "SMTP_TO": "t"})
    sent = {}
    monkeypatch.setattr("camera_mcp.brief.send_email", lambda subj, body, s, image=None: sent.update(
        subject=subj, body=body, image=image), raising=False)
    # send_email is imported inside main(); patch mailer.send_email too
    monkeypatch.setattr(mailer, "send_email", lambda subj, body, s, image=None: sent.update(
        subject=subj, body=body, image=image))

    brief.main(["--email", "--config", str(cfg), "--data-dir", str(data), "--since", "14h"])
    assert "Recent visitors" in sent["subject"]
    assert (data / "briefs").glob("*.txt")  # dated file written


def test_brief_handles_a_site_with_no_tagged_cameras(tmp_path):
    from camera_mcp.store import Store
    Store(tmp_path / "data" / "monitor.db").close()
    cams = {"a": Camera("a", "rtsp://h/stream1")}  # no feeder/dog_yard tags
    brief = build_brief(History(tmp_path / "data" / "monitor.db", cams, Site()), "14h")
    assert "Wildlife brief" in brief and "Backyard" not in brief  # no dog_yard camera -> no line


def test_build_subject_leads_with_species(tmp_path):
    from camera_mcp.brief import build_subject
    subject = build_subject(_history(tmp_path), "14h")
    assert subject.startswith("Recent visitors")
    assert "raccoon" in subject or "northern raccoon" in subject  # an identified species, not "animal"
    assert "animal" not in subject and "mammal" not in subject


def test_brief_points_at_swoops_but_does_not_count_them_as_visits(tmp_path):
    history = _history(tmp_path, with_critters=False)
    assert "Swoops" not in build_brief(history, since="14h")
    store = Store(tmp_path / "data" / "monitor.db")
    store.add_swoop("backyard", NOW - 2 * H, NOW - 2 * H + 0.8, 4, clip="clips/backyard/s.mp4")
    store.close()
    brief = build_brief(history, since="14h")
    assert "Swoops to look at: 1 on backyard" in brief and "species menu: swoop" in brief
    assert "swoop 1" not in brief and "Total: 2 visits" in brief  # hidden: not in the tally


def test_brief_says_what_the_nightly_retrain_did(tmp_path):
    import json
    history = _history(tmp_path, with_critters=False)
    assert "Tag model" not in build_brief(history, since="14h")  # no model, no nightly: nothing to say
    d = tmp_path / "data" / "tagmodel"
    d.mkdir()
    at = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() - 3600))
    at = at[:-2] + ":" + at[-2:]
    (d / "nightly.jsonl").write_text(json.dumps({"at": at, "in_use": "20261216-0330", "candidate": "20261217-0330",
                                                 "test_boxes": 1753, "kept": "20261217-0330",
                                                 "why": "at least as good"}) + "\n")
    assert "\U0001f9e0 Tag model: switched to Dec 17 (as good or better; 1,753 test boxes)" in build_brief(history, since="14h")
