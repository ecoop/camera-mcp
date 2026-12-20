# Copyright (c) 2026 Eric Cooper.
"""A box tag can say the box holds several animals (#205): stored with the tag, counted in the
visit's most at once, listed for later box-splitting, and settable from the viewer's API."""

from __future__ import annotations

import sqlite3
import time

import pytest

from camera_mcp.config import Camera, Site
from camera_mcp.history import History
from camera_mcp.store import Store, box_count

NOW = time.time()
CAMS = {"backyard": Camera("backyard", "x")}


def _visit(store, boxes_per_frame, start=NOW - 600):
    from camera_mcp.taxa import Label
    from camera_mcp.visits import Box, Detection, Visit
    v = Visit("backyard", "songbirds", start=start, last_seen=start + len(boxes_per_frame), frames=len(boxes_per_frame))
    v.votes[("songbirds", "aves;passeriformes;;;")] = 1.0
    v.log = [(start + i, [Detection(Box(*b), Label("songbirds", "aves;passeriformes;;;", 0.8), "songbirds")
                          for b in boxes]) for i, boxes in enumerate(boxes_per_frame)]
    v.max_count = max(len(b) for b in boxes_per_frame)
    return store.add_visit(v, model="m", thumbnail=None, clip=None)


ONE = (0.4, 0.4, 0.1, 0.1, 0.9)
TWO = (0.7, 0.7, 0.05, 0.05, 0.5)


def test_box_count_accepts_two_or_more_and_never_on_false():
    assert box_count("real", None) is None and box_count("real", 1) is None and box_count("real", 0) is None
    assert box_count("real", 3) == 3 and box_count("wrong_species", 99) == 99
    for bad in (100, 2.5, "3", True):
        with pytest.raises(ValueError):
            box_count("real", bad)
    with pytest.raises(ValueError, match="false"):
        box_count("false", 2)


def test_a_box_holding_several_raises_the_visits_most_at_once(tmp_path):
    """The frame's boxes plus the extra animals: two boxes, one of them three birds, is four."""
    store = Store(tmp_path / "monitor.db")
    vid = _visit(store, [[ONE], [ONE, TWO]])
    h = History(tmp_path / "monitor.db", CAMS, Site(timezone="UTC"))
    frames = h.visit_boxes(vid)["frames"]
    assert h.visits_by_id([vid])[0]["max_at_once"] == 2

    store.set_box_label(vid, frames[1]["ts"], 0, "real", "songbirds", count=3)
    assert h.visits_by_id([vid])[0]["max_at_once"] == 4
    assert h.visit_boxes(vid)["frames"][1]["tags"][0] == \
        {"verdict": "real", "species": "songbirds", "source": "box", "via": None, "count": 3}
    assert h.activity_summary(since="1d", group_by="group")["rows"][0]["max_at_once"] == 4
    store.set_visit_label(vid, "real")  # a tagged visit is counted through _as_tagged: same answer
    assert h.activity_summary(since="1d", group_by="group")["rows"][0]["max_at_once"] == 4

    # re-tagging without a count keeps it; a count of one or 'false' clears it
    store.set_box_label(vid, frames[1]["ts"], 0, "real", "house finch")
    assert h.visits_by_id([vid])[0]["max_at_once"] == 4
    store.set_box_label(vid, frames[1]["ts"], 0, "real", "house finch", count=1)
    assert h.visits_by_id([vid])[0]["max_at_once"] == 2
    store.set_box_label(vid, frames[1]["ts"], 0, "real", count=5)
    store.set_box_label(vid, frames[1]["ts"], 0, "false")
    assert h.visits_by_id([vid])[0]["max_at_once"] == 2
    with pytest.raises(ValueError, match="false"):
        store.set_box_label(vid, frames[1]["ts"], 0, "false", count=2)

    # a lone box on a one-box frame: the count is the visit's most at once; clearing the tag undoes it
    store.set_box_label(vid, frames[0]["ts"], 0, "real", count=3)
    assert h.visits_by_id([vid])[0]["max_at_once"] == 3
    store.set_box_label(vid, frames[0]["ts"], 0, None)
    assert h.visits_by_id([vid])[0]["max_at_once"] == 2
    store.close()


def test_flagged_boxes_are_listed(tmp_path):
    store = Store(tmp_path / "monitor.db")
    vid = _visit(store, [[ONE, TWO]])
    h = History(tmp_path / "monitor.db", CAMS, Site(timezone="UTC"))
    ts = h.visit_boxes(vid)["frames"][0]["ts"]
    assert h.several_boxes() == []
    store.set_box_label(vid, ts, 1, "real", "songbirds", count=2)
    store.set_box_label(vid, ts, 0, "real", "songbirds")
    got = h.several_boxes()
    assert [(b["visit"], b["box"], b["count"], b["species"], b["bbox"]) for b in got] == \
        [(vid, 1, 2, "songbirds", [0.7, 0.7, 0.05, 0.05])]
    assert h.several_boxes("backyard") == got
    store.close()


def test_an_old_log_gains_the_columns_and_reads_before_it(tmp_path):
    """A log from before #205: History reads it unchanged; opening the Store adds the columns."""
    store = Store(tmp_path / "monitor.db")
    vid = _visit(store, [[ONE]])
    store.close()
    db = sqlite3.connect(tmp_path / "monitor.db")
    db.execute("ALTER TABLE box_labels DROP COLUMN count")
    db.execute("ALTER TABLE visits DROP COLUMN counted")
    db.commit()
    db.close()
    h = History(tmp_path / "monitor.db", CAMS, Site(timezone="UTC"))
    assert h.visits_by_id([vid])[0]["max_at_once"] == 1 and h.several_boxes() == []
    assert h.visit_boxes(vid)["frames"][0]["tags"] == [None]
    store = Store(tmp_path / "monitor.db")
    ts = h.visit_boxes(vid)["frames"][0]["ts"]
    store.set_box_label(vid, ts, 0, "real", count=4)
    assert h.visits_by_id([vid])[0]["max_at_once"] == 4
    store.close()


def test_the_api_sets_and_keeps_a_count(tmp_path):
    import starlette.testclient as starlette_testclient

    from camera_mcp.web import build_app
    store = Store(tmp_path / "monitor.db")
    vid = _visit(store, [[ONE, TWO]])
    store.close()
    c = starlette_testclient.TestClient(build_app(CAMS, tmp_path, None))
    ts = c.get(f"/api/visit/{vid}/boxes").json()["frames"][0]["ts"]
    r = c.post(f"/api/visit/{vid}/box-label", json={"ts": ts, "box": 0, "verdict": "real", "species": "songbirds",
                                                    "count": 3})
    assert r.status_code == 200 and r.json()["box"]["count"] == 3
    r = c.post(f"/api/visit/{vid}/box-label", json={"ts": ts, "box": 0, "verdict": "real", "species": "songbirds"})
    assert r.json()["box"]["count"] == 3  # left out: kept
    assert c.get(f"/api/visit/{vid}/boxes").json()["frames"][0]["boxes"][0]["tag"]["count"] == 3
    assert c.get("/api/labels/several").json()["count"] == 1
    for bad in ({"verdict": "false", "count": 2}, {"verdict": "real", "count": "lots"}, {"verdict": "real", "count": 500}):
        assert c.post(f"/api/visit/{vid}/box-label", json={"ts": ts, "box": 0, **bad}).status_code == 400
    r = c.post(f"/api/visit/{vid}/box-label", json={"ts": ts, "box": 0, "verdict": "real", "count": None})
    assert r.json()["box"]["count"] is None and c.get("/api/labels/several").json()["count"] == 0
    page = c.get("/").text
    assert 'id="several"' in page and "count:ARMED.n" in page
