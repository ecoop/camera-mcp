# Copyright (c) 2026 Eric Cooper.
"""The monitor's SQLite store: motion windows and per-camera status.

The monitor is the only writer. Readers (the MCP server, from phase 2c) open the file
read-only; WAL mode lets them read while the monitor writes. Times are stored as UTC
ISO 8601 strings, so they sort and compare as text.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

from camera_mcp.times import iso

VERDICTS = ("real", "false", "wrong_species")  # a human's correctness label on a visit
# How a tag was made: from the most-useful queue, by accepting the tag model's suggestion, in the visits
# grid, on the map, from a link (/?visit=), from a looked-up or asked-for visit, walking the boxes left to
# tag, or straight through the API. NULL on tags from before it was recorded.
VIAS = ("queue", "accept", "grid", "map", "link", "ask", "boxes", "api")

SCHEMA = """
CREATE TABLE IF NOT EXISTS motion_windows (
  id          INTEGER PRIMARY KEY,
  camera      TEXT NOT NULL,
  started_at  TEXT NOT NULL,
  ended_at    TEXT NOT NULL,
  peak        REAL NOT NULL,      -- largest fraction of pixels changed
  frames      INTEGER NOT NULL,   -- motion frames in the window
  clip        TEXT                -- path relative to the data directory; NULL if none was saved
);
CREATE INDEX IF NOT EXISTS motion_windows_camera_time ON motion_windows(camera, started_at);

CREATE TABLE IF NOT EXISTS visits (
  id          INTEGER PRIMARY KEY,
  camera      TEXT NOT NULL,
  started_at  TEXT NOT NULL,
  ended_at    TEXT NOT NULL,       -- the last frame the animal was detected in
  label       TEXT NOT NULL,       -- common name: 'domestic cat', 'bird', 'person'
  taxonomy    TEXT NOT NULL,       -- 'class;order;family;genus;species', '' if unknown
  grp         TEXT NOT NULL,       -- what the visit is keyed by: 'songbirds', 'cat', 'mammal'
  score       REAL NOT NULL,       -- the winning label's share of the vote, 0-1
  frames      INTEGER NOT NULL,    -- analysed frames it was detected in
  max_count   INTEGER NOT NULL,    -- most of them in any one frame
  thumbnail   TEXT,                -- paths relative to the data directory; NULL if not kept
  clip        TEXT,
  model       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS visits_camera_time ON visits(camera, started_at);
CREATE INDEX IF NOT EXISTS visits_grp_time ON visits(grp, started_at);
CREATE INDEX IF NOT EXISTS visits_taxonomy ON visits(taxonomy);

CREATE TABLE IF NOT EXISTS visit_frames (
  visit_id  INTEGER NOT NULL REFERENCES visits(id),
  ts        TEXT NOT NULL,
  label     TEXT NOT NULL,
  taxonomy  TEXT NOT NULL,
  score     REAL NOT NULL,
  boxes     TEXT NOT NULL           -- JSON: [{"conf": 0.94, "bbox": [x, y, w, h]}], fractions of the frame
);
CREATE INDEX IF NOT EXISTS visit_frames_visit ON visit_frames(visit_id);

CREATE TABLE IF NOT EXISTS visit_labels (  -- a human's correctness label on a visit (training data for the re-scorer)
  visit_id  INTEGER PRIMARY KEY REFERENCES visits(id),  -- one label per visit; a re-label replaces it
  verdict   TEXT NOT NULL,       -- 'real' | 'false' | 'wrong_species'
  note      TEXT,                -- optional free text; NULL if none
  at        TEXT NOT NULL        -- when the label was set (UTC ISO)
);

CREATE TABLE IF NOT EXISTS box_labels (  -- a human's verdict on one detector box (finer than visit_labels)
  visit_id  INTEGER NOT NULL REFERENCES visits(id),
  frame_ts  TEXT NOT NULL,       -- the box's frame: visit_frames.ts
  box       INTEGER NOT NULL,    -- its index in that frame's stored boxes list
  verdict   TEXT NOT NULL,       -- 'real' | 'false' | 'wrong_species', as for a visit
  species   TEXT,                -- what it actually was, if the human said (not for 'false')
  at        TEXT NOT NULL,       -- when it was set (UTC ISO)
  PRIMARY KEY (visit_id, frame_ts, box)
);

CREATE TABLE IF NOT EXISTS favorites (  -- visits a human starred as keepers (separate from correctness tags).
  -- Their thumbnail, still and clip must survive any future media cleanup.
  visit_id  INTEGER PRIMARY KEY REFERENCES visits(id),
  kind      TEXT NOT NULL,       -- 'still' | 'clip': what the favourite opens on
  clip_at   REAL,                -- for 'clip': seconds into the clip where the moment is
  note      TEXT,                -- the owner's note on what happened (shared by every visit of a moment)
  at        TEXT NOT NULL        -- when it was starred (UTC ISO)
);

CREATE TABLE IF NOT EXISTS camera_uptime (
  camera      TEXT NOT NULL,
  started_at  TEXT NOT NULL,       -- a stretch of time the monitor was receiving this camera's frames
  ended_at    TEXT NOT NULL,
  PRIMARY KEY (camera, started_at)
);

CREATE TABLE IF NOT EXISTS analysis_skipped (
  camera      TEXT NOT NULL,       -- motion the detector never looked at, because it was too far behind
  started_at  TEXT NOT NULL,
  ended_at    TEXT NOT NULL,
  PRIMARY KEY (camera, started_at)
);

CREATE TABLE IF NOT EXISTS camera_status (
  camera          TEXT PRIMARY KEY,
  state           TEXT NOT NULL,  -- 'starting', 'watching', 'retrying', 'stopped'
  last_frame_at   TEXT,
  last_motion_at  TEXT,
  error           TEXT,           -- last error, credentials redacted
  updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_stats (  -- one sample per interval: how the shared analyzer is keeping up
  at             TEXT PRIMARY KEY,  -- sample time
  queue_depth    INTEGER NOT NULL,  -- segments waiting at the sample
  max_lag        REAL NOT NULL,     -- oldest segment age (s) analysed in the interval: how far behind it fell
  analyzed       INTEGER NOT NULL,  -- frames (inferences) run in the interval: throughput / "images processed"
  dropped        INTEGER NOT NULL,  -- segments dropped (deferred past the limit) in the interval
  infer_seconds  REAL NOT NULL      -- total analysis time in the interval (mean per frame = infer_seconds / analyzed)
);

CREATE TABLE IF NOT EXISTS analysis_camera_stats (  -- the same sample, split per camera (which cameras drive the load)
  at             TEXT NOT NULL,     -- sample time (shared with the analysis_stats row for this interval)
  camera         TEXT NOT NULL,
  queue_depth    INTEGER NOT NULL,  -- this camera's segments waiting at the sample
  max_lag        REAL NOT NULL,     -- this camera's oldest segment age (s) analysed in the interval
  analyzed       INTEGER NOT NULL,  -- this camera's frames analysed in the interval
  dropped        INTEGER NOT NULL,  -- this camera's segments dropped in the interval
  infer_seconds  REAL NOT NULL,     -- this camera's analysis time in the interval
  PRIMARY KEY (at, camera)
);

CREATE TABLE IF NOT EXISTS alerts_sent (  -- every real-time alert that went out (alerts.py), for the Alerts page
  at          TEXT NOT NULL,       -- the sighting's time (UTC ISO), as the alert's text gives it
  camera      TEXT NOT NULL,
  kind        TEXT NOT NULL,       -- 'species' or 'area'
  name        TEXT NOT NULL,       -- the species/group alerted on, or the alert area's name
  label       TEXT NOT NULL,       -- what the detector called it then
  visit_id    INTEGER              -- the visit it links to, if any
);
CREATE INDEX IF NOT EXISTS alerts_sent_at ON alerts_sent (at);
"""

# Columns added after the first release, added to an existing database when it's opened.
ADDED_COLUMNS = {
    "visits": {
        "open": "INTEGER NOT NULL DEFAULT 0",  # 1 while the animal is still there (ended_at = last seen so far)
        "still": "TEXT",  # full-res frame aligned to the detection (path); the viewer's default image
        "suppressed": "TEXT",  # why it's hidden: the gate ('low_conf', 'stationary'), the live tag model ('tagmodel_false'); NULL: shown
        "night": "INTEGER",  # 1: seen under the camera's infrared light, 0: in colour (daylight); NULL: unknown
        "roi": "TEXT",  # JSON [x, y, w, h]: the analysis crop its boxes are fractions of ([0,0,1,1]: the whole
        # frame); NULL: not recorded (visits from before this column; readers fall back to the camera's roi)
        "clip_start": "TEXT",  # when the clip's first frame was recorded (UTC ISO): its time zero. Usually just
        # before started_at, later when the clip was placed around the best moment of a long visit; NULL: not
        # recorded (visits from before this column; readers take started_at minus the camera's pre-roll)
        "tagmodel": "TEXT",  # JSON {model, boxes, renamed, real, speciesnet: {label, taxonomy, grp}}: what the
        # tag model's live heads did (liveheads.summary), with SpeciesNet's own answer; NULL: they didn't run
        "counted": "INTEGER",  # most at once as the owner's box tags count it (a box tagged as holding
        # several animals adds the extra ones to its frame); NULL: no box says several. Readers take the
        # larger of this and max_count, so a still-open visit's later frames can still raise it
    },
    "visit_labels": {
        "species": "TEXT",  # what it actually was, if the human said: the right name for 'wrong_species',
        # or a name for an unnamed 'real' visit (an "animal" that was a rat); never for 'false'
        "via": "TEXT",  # how the tag was made (VIAS); NULL: from before it was recorded
        "suggested": "TEXT",  # JSON {model, group, p, real}: the tag model's suggestion when it was tagged;
        # kept through a re-tag that had none to show. NULL: there was none (or from before it was recorded)
    },
    "box_labels": {
        "via": "TEXT",  # how the tag was made (VIAS); NULL: from before it was recorded
        "count": "INTEGER",  # how many animals the box really holds, 2 or more (one box around a few
        # songbirds); NULL: one, or not said. Never on 'false'. The tag model ignores it
    },
    "analysis_stats": {
        "thinned": "INTEGER NOT NULL DEFAULT 0",  # segments analysed at one frame because the queue was behind
    },
    "analysis_camera_stats": {
        "thinned": "INTEGER NOT NULL DEFAULT 0",  # this camera's segments analysed at one frame (behind)
    },
    "favorites": {
        "moment": "INTEGER",  # the visits one note covers (an owl's catch split over several visits) share
        # this id, the lowest of their visit ids; NULL: a star of its own
    },
    "camera_status": {
        "view_score": "REAL",  # last moved-camera check: how well the view matched its reference, 0-1
        "view_moved_since": "TEXT",  # set while the camera looks moved; NULL otherwise
    },
}


NOTE_MAX = 1000  # characters kept of a note on a favourite
COUNT_MAX = 99  # most animals one box tag can say it holds ("5+" in the viewer is 5)
KEEP = object()  # set_box_label: leave the box's count as it is


def box_count(verdict: str | None, count) -> int | None:
    """A box tag's count: an int of 2 to COUNT_MAX, or None for one (None, 0 or 1). Raises ValueError
    for anything else, or for several on a 'false' box (nothing real was there)."""
    if count is None:
        return None
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count must be a whole number")
    if count <= 1:
        return None
    if count > COUNT_MAX:
        raise ValueError(f"count can be at most {COUNT_MAX}")
    if verdict == "false":
        raise ValueError("a 'false' box can't hold several animals: nothing real was there")
    return count


def _via(via: str | None) -> str | None:
    if via is not None and via not in VIAS:
        raise ValueError(f"via must be one of {', '.join(VIAS)}")
    return via


def _species(verdict: str, species: str | None) -> str | None:
    """A checked verdict's species: trimmed, None if blank; not allowed with 'false' (nothing was there)."""
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
    species = (species or "").strip()[:80] or None
    if species and verdict == "false":
        raise ValueError("a 'false' verdict can't name a species: nothing real was there")
    return species


def roi_json(roi) -> str:
    """How a visit records its analysis crop: JSON [x, y, w, h], the whole frame when roi is None."""
    return json.dumps([round(float(v), 4) for v in (roi or (0.0, 0.0, 1.0, 1.0))])


def box_json(d) -> dict:
    """How visit_frames.boxes records one detection: its confidence and box, plus, when the tag model's
    heads ran live, their answer ("tm": [real, group, p]) and SpeciesNet's own label if they renamed it
    ("sn": [name, taxonomy])."""
    out = {"conf": round(d.box.conf, 3), "bbox": [round(v, 4) for v in (d.box.x, d.box.y, d.box.w, d.box.h)]}
    if (h := getattr(d, "heads", None)) is not None:
        out["tm"] = [h.real, h.group, h.p]
    if (o := getattr(d, "original", None)) is not None:
        out["sn"] = [o.name, o.taxonomy]
    return out


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()  # one connection, shared by the camera threads
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA busy_timeout=5000")  # wait out the other writer (web labels vs. monitor)
            self._db.executescript(SCHEMA)
            for table, columns in ADDED_COLUMNS.items():
                have = {row[1] for row in self._db.execute(f"PRAGMA table_info({table})")}
                for name, kind in columns.items():
                    if name not in have:
                        self._db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")

    def backfill_roi(self, camera: str, roi, *, since: str | None = None, until: str | None = None) -> int:
        """Record `roi` (None: the whole frame) on `camera`'s visits that have none, started at or
        after `since` and before `until` (UTC ISO; None: no limit). For visits from before the roi
        column, once it's been checked which crop was in effect when (for example by drawing their
        boxes on their stills). Never overwrites a recorded roi. Returns how many visits it set."""
        where, params = ["camera = ?", "roi IS NULL"], [camera]
        if since:
            where.append("started_at >= ?"); params.append(since)
        if until:
            where.append("started_at < ?"); params.append(until)
        with self._lock:
            cur = self._db.execute(f"UPDATE visits SET roi = ? WHERE {' AND '.join(where)}", (roi_json(roi), *params))
            return cur.rowcount

    def add_window(self, camera: str, start: float, end: float, peak: float, frames: int,
                   clip: str | None) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO motion_windows (camera, started_at, ended_at, peak, frames, clip)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (camera, iso(start), iso(end), peak, frames, clip),
            )
            return int(cur.lastrowid)

    def add_alert(self, t: float, camera: str, kind: str, name: str, label: str, visit_id: int | None) -> None:
        """Record a real-time alert that went out (kind 'species' or 'area'), for the Alerts page."""
        if kind not in ("species", "area"):
            raise ValueError(f"unknown alert kind {kind!r}")
        with self._lock:
            self._db.execute("INSERT INTO alerts_sent (at, camera, kind, name, label, visit_id) VALUES (?, ?, ?, ?, ?, ?)",
                             (iso(t), camera, kind, name, label, visit_id))

    def add_swoop(self, camera: str, start: float, end: float, frames: int, *, clip: str | None,
                  clip_start: float | None = None, thumbnail: str | None = None, still: str | None = None,
                  night: bool | None = None) -> int:
        """Store a swoop (swoop.py) as a visit labelled "swoop", hidden (suppressed "swoop") so it stays
        out of counts and the usual views until someone looks: the species menu's "swoop" shows them.
        It has no detector boxes; tagging it says what it was."""
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO visits (camera, started_at, ended_at, label, taxonomy, grp, score, frames, max_count,"
                " thumbnail, clip, still, model, suppressed, night, roi, clip_start)"
                " VALUES (?, ?, ?, 'swoop', '', 'swoop', 1.0, ?, 1, ?, ?, ?, 'motion', 'swoop', ?, ?, ?)",
                (camera, iso(start), iso(end), frames, thumbnail, clip, still,
                 None if night is None else int(bool(night)), roi_json(None),
                 None if clip_start is None else iso(clip_start)))
            return int(cur.lastrowid)

    def open_visit(self, visit, *, model: str, roi=None) -> int:
        """Record a visit as soon as its animal arrives, so "is anything there now?" sees it. `roi`:
        the analysis crop its boxes are fractions of (None: the whole frame)."""
        label = visit.label
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO visits (camera, started_at, ended_at, label, taxonomy, grp, score, frames,"
                " max_count, model, open, roi) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (visit.camera, iso(visit.start), iso(visit.last_seen), label.name, label.taxonomy, visit.key,
                 round(label.score, 3), visit.frames, visit.max_count, model, roi_json(roi)),
            )
            self._add_frames(int(cur.lastrowid), visit.log)
            return int(cur.lastrowid)

    def update_open_visit(self, visit) -> None:
        label = visit.label
        with self._lock:
            self._db.execute(
                "UPDATE visits SET ended_at = ?, label = ?, taxonomy = ?, grp = ?, score = ?, frames = ?,"
                " max_count = ? WHERE id = ? AND open = 1",
                (iso(visit.last_seen), label.name, label.taxonomy, visit.key, round(label.score, 3),
                 visit.frames, visit.max_count, visit.db_id),
            )
            self._add_frames(visit.db_id, visit.log[-1:])  # called for each new frame

    def set_open_media(self, visit_id: int, thumbnail: str | None, still: str | None) -> None:
        """Point a visit still in progress at the pictures saved so far, so a monitor that stops
        without closing it (killed, crashed) still leaves the visit with a thumbnail and a frame."""
        with self._lock:
            self._db.execute("UPDATE visits SET thumbnail = COALESCE(?, thumbnail), still = COALESCE(?, still)"
                             " WHERE id = ? AND open = 1", (thumbnail, still, visit_id))

    def close_stale_visits(self, camera: str) -> int:
        """Visits left open by a monitor that stopped without closing them."""
        with self._lock:
            return self._db.execute("UPDATE visits SET open = 0 WHERE camera = ? AND open = 1", (camera,)).rowcount

    def extend_uptime(self, camera: str, start: float, end: float) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO camera_uptime VALUES (?, ?, ?) ON CONFLICT(camera, started_at)"
                " DO UPDATE SET ended_at = excluded.ended_at",
                (camera, iso(start), iso(end)),
            )

    def add_skipped(self, camera: str, start: float, end: float) -> None:
        """Record motion that was never analysed; extends the camera's last span if they touch."""
        with self._lock:
            last = self._db.execute("SELECT started_at, ended_at FROM analysis_skipped WHERE camera = ?"
                                    " ORDER BY started_at DESC LIMIT 1", (camera,)).fetchone()
            if last and last[1] >= iso(start - 1.0):
                self._db.execute("UPDATE analysis_skipped SET ended_at = ? WHERE camera = ? AND started_at = ?",
                                 (max(last[1], iso(end)), camera, last[0]))
            else:
                self._db.execute("INSERT INTO analysis_skipped VALUES (?, ?, ?)", (camera, iso(start), iso(end)))

    def add_analysis_stats(self, at: float, queue_depth: int, max_lag: float, analyzed: int,
                           dropped: int, infer_seconds: float, thinned: int = 0) -> None:
        """One sample of how the shared analyzer is keeping up (throughput, backlog, thinning, loss)."""
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO analysis_stats"
                             " (at, queue_depth, max_lag, analyzed, dropped, infer_seconds, thinned)"
                             " VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (iso(at), queue_depth, round(max_lag, 1), analyzed, dropped, round(infer_seconds, 3),
                              thinned))

    def add_camera_stats(self, at: float, rows: list[tuple]) -> None:
        """Per-camera analyzer samples for one interval: rows of
        (camera, queue_depth, max_lag, analyzed, dropped, infer_seconds, thinned). Shares `at` with the
        aggregate analysis_stats row, so the two line up on a chart."""
        if not rows:
            return
        at_iso = iso(at)
        values = [(at_iso, cam, depth, round(lag, 1), an, dr, round(inf, 3), th)
                  for cam, depth, lag, an, dr, inf, th in rows]
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO analysis_camera_stats"
                                 " (at, camera, queue_depth, max_lag, analyzed, dropped, infer_seconds, thinned)"
                                 " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", values)

    def add_visit(self, visit, *, model: str, thumbnail: str | None, clip: str | None,
                  still: str | None = None, suppressed: str | None = None, night: bool | None = None,
                  roi=None, clip_start: float | None = None) -> int:
        """Store a closed visits.Visit and its per-frame detections (completing its open row, if any).
        `suppressed`: the gate's reason for hiding it (see gate.py); None shows it. `night`: whether it
        was seen under infrared (view.is_infrared of its thumbnail); None when unknown. `roi`: the
        analysis crop its boxes are fractions of (None: the whole frame), recorded with the visit so its
        boxes can be placed on the frame after the camera's roi changes. `clip_start`: when the clip's
        first frame was recorded (epoch seconds), so its boxes line up with it."""
        from camera_mcp.liveheads import summary

        label = visit.label
        heads = summary(visit.log)
        values = (visit.camera, iso(visit.start), iso(visit.last_seen), label.name, label.taxonomy, visit.key,
                  round(label.score, 3), visit.frames, visit.max_count, thumbnail, clip, still, model, suppressed,
                  None if night is None else int(bool(night)), roi_json(roi),
                  None if clip_start is None else iso(clip_start), json.dumps(heads) if heads else None)
        with self._lock:
            if getattr(visit, "db_id", None):
                self._db.execute(
                    "UPDATE visits SET camera = ?, started_at = ?, ended_at = ?, label = ?, taxonomy = ?, grp = ?,"
                    " score = ?, frames = ?, max_count = ?, thumbnail = ?, clip = ?, still = ?, model = ?,"
                    " suppressed = ?, night = ?, roi = ?, clip_start = ?, tagmodel = ?, open = 0 WHERE id = ?",
                    (*values, visit.db_id))
                visit_id = visit.db_id
            else:
                cur = self._db.execute(
                    "INSERT INTO visits (camera, started_at, ended_at, label, taxonomy, grp, score, frames,"
                    " max_count, thumbnail, clip, still, model, suppressed, night, roi, clip_start, tagmodel)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values)
                visit_id = int(cur.lastrowid)
            self._add_frames(visit_id, visit.log)
            return visit_id

    def _add_frames(self, visit_id: int, log) -> None:
        """Store the frames of a visits.Visit.log (their boxes) that aren't stored yet. They are written
        as they come while the visit is open, so its boxes can be shown and survive a monitor that is
        killed; at close this adds any that are missing. The caller holds the lock."""
        have = Counter(ts for (ts,) in self._db.execute("SELECT ts FROM visit_frames WHERE visit_id = ?", (visit_id,)))
        rows = []
        for t, dets in log:
            if have[ts := iso(t)] > 0:  # counted: two frames can share a time, and both are kept
                have[ts] -= 1
                continue
            best = max(dets, key=lambda d: d.box.conf)
            rows.append((visit_id, ts, best.label.name, best.label.taxonomy, round(best.label.score, 3),
                         json.dumps([box_json(d) for d in dets])))
        self._db.executemany("INSERT INTO visit_frames VALUES (?, ?, ?, ?, ?, ?)", rows)

    def set_visit_label(self, visit_id: int, verdict: str, note: str | None = None,
                        species: str | None = None, *, via: str | None = None,
                        suggested: dict | None = None) -> None:
        """Record a human's correctness verdict on a visit, upserting on visit_id so a re-label
        replaces the old one; `species` is what it actually was, if they said; `via` how it was made
        (VIAS); `suggested` the tag model's suggestion on show then, kept if a re-tag has none. Raises
        ValueError for an unknown verdict or via, a species on a 'false' verdict, or a visit that isn't there."""
        species, via = _species(verdict, species), _via(via)
        with self._lock:
            if self._db.execute("SELECT 1 FROM visits WHERE id = ?", (visit_id,)).fetchone() is None:
                raise ValueError(f"no visit {visit_id}")
            self._db.execute(
                "INSERT INTO visit_labels (visit_id, verdict, note, at, species, via, suggested)"
                " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(visit_id) DO UPDATE SET"
                " verdict = excluded.verdict, note = excluded.note, at = excluded.at, species = excluded.species,"
                " via = excluded.via, suggested = COALESCE(excluded.suggested, visit_labels.suggested)",
                (visit_id, verdict, note, iso(time.time()), species, via,
                 json.dumps(suggested) if suggested else None),
            )

    def set_box_label(self, visit_id: int, frame_ts: str, box: int, verdict: str | None,
                      species: str | None = None, *, via: str | None = None, count=KEEP) -> None:
        """Record a human's verdict on one box: the `box`-th of the visit's frame at `frame_ts`
        (visit_frames.ts), replacing any earlier one, and `via` how it was made (VIAS); verdict None
        removes it. `count`: how many animals the box holds (2+; None or 1: one), or KEEP to leave
        what the box said before (a 'false' verdict always clears it). The visit's `counted` follows.
        Raises ValueError for an unknown verdict or via, a species or several on 'false', a bad count,
        or a frame or box the visit doesn't have."""
        species = _species(verdict, species) if verdict is not None else None
        via = _via(via)
        if count is not KEEP:
            count = box_count(verdict, count)
        with self._lock:
            row = self._db.execute("SELECT boxes FROM visit_frames WHERE visit_id = ? AND ts = ?",
                                   (visit_id, frame_ts)).fetchone()
            if row is None:
                raise ValueError(f"visit {visit_id} has no frame at {frame_ts}")
            if not 0 <= box < len(json.loads(row[0])):
                raise ValueError(f"that frame of visit {visit_id} has no box {box}")
            if verdict is None:
                self._db.execute("DELETE FROM box_labels WHERE visit_id = ? AND frame_ts = ? AND box = ?",
                                 (visit_id, frame_ts, box))
                self._recount(visit_id)
                return
            if count is KEEP:
                old = self._db.execute("SELECT count FROM box_labels WHERE visit_id = ? AND frame_ts = ? AND box = ?",
                                       (visit_id, frame_ts, box)).fetchone()
                count = old[0] if old and verdict != "false" else None
            self._db.execute(
                "INSERT INTO box_labels (visit_id, frame_ts, box, verdict, species, at, via, count)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(visit_id, frame_ts, box) DO UPDATE SET"
                " verdict = excluded.verdict, species = excluded.species, at = excluded.at, via = excluded.via,"
                " count = excluded.count",
                (visit_id, frame_ts, box, verdict, species, iso(time.time()), via, count),
            )
            self._recount(visit_id)

    def _recount(self, visit_id: int) -> None:
        """Set the visit's `counted` from its box tags: over the frames with a box tagged as several,
        the most of (that frame's boxes + the extra animals), or NULL when no box says several. Call
        with the lock held."""
        best = None
        for ts, extra in self._db.execute(
                "SELECT frame_ts, SUM(count - 1) FROM box_labels WHERE visit_id = ? AND count > 1"
                " GROUP BY frame_ts", (visit_id,)).fetchall():
            row = self._db.execute("SELECT boxes FROM visit_frames WHERE visit_id = ? AND ts = ?",
                                   (visit_id, ts)).fetchone()
            n = len(json.loads(row[0] or "[]")) + extra if row else extra + 1
            best = max(best or 0, n)
        self._db.execute("UPDATE visits SET counted = ? WHERE id = ?", (best, visit_id))

    def set_favorite(self, visit_id: int, on: bool, kind: str = "still", clip_at: float | None = None,
                     note: str | None = None) -> None:
        """Star a visit as a favourite (on), opening on its still or on its clip at `clip_at` seconds,
        replacing an earlier star but keeping its note (unless `note` is given) and moment; or unstar
        it, note and all. Raises ValueError for an unknown kind or visit."""
        if on and kind not in ("still", "clip"):
            raise ValueError("kind must be 'still' or 'clip'")
        with self._lock:
            if self._db.execute("SELECT 1 FROM visits WHERE id = ?", (visit_id,)).fetchone() is None:
                raise ValueError(f"no visit {visit_id}")
            if not on:
                self._db.execute("DELETE FROM favorites WHERE visit_id = ?", (visit_id,))
                return
            at = round(max(0.0, float(clip_at)), 2) if kind == "clip" and clip_at is not None else None
            self._db.execute(
                "INSERT INTO favorites (visit_id, kind, clip_at, note, at) VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT(visit_id) DO UPDATE SET kind = excluded.kind, clip_at = excluded.clip_at,"
                " note = COALESCE(excluded.note, favorites.note), at = excluded.at",
                (visit_id, kind, at, (note or "").strip()[:NOTE_MAX] or None, iso(time.time())))

    def _moment(self, visit_id: int) -> list[int]:
        """The starred visits sharing visit_id's note, in time order (just it, if it has no moment).
        The caller holds the lock."""
        return [r[0] for r in self._db.execute(
            "SELECT f.visit_id FROM favorites f JOIN visits v ON v.id = f.visit_id WHERE f.visit_id = ?"
            " OR f.moment = (SELECT moment FROM favorites WHERE visit_id = ?) ORDER BY v.started_at, v.id",
            (visit_id, visit_id))]

    def _star(self, visit_id: int) -> None:
        """Star a visit (on its still) unless it is already. The caller holds the lock."""
        if self._db.execute("SELECT 1 FROM visits WHERE id = ?", (visit_id,)).fetchone() is None:
            raise ValueError(f"no visit {visit_id}")
        self._db.execute("INSERT OR IGNORE INTO favorites (visit_id, kind, at) VALUES (?, 'still', ?)",
                         (visit_id, iso(time.time())))

    def set_note(self, visit_id: int, note: str | None) -> list[int]:
        """Write the note on a visit, starring it if it isn't (a note is worth keeping), and on every
        visit of its moment; a blank note clears it (the stars stay). Returns the moment's visits.
        Raises ValueError for an unknown visit."""
        note = (note or "").strip()[:NOTE_MAX] or None
        with self._lock:
            self._star(visit_id)
            moment = self._moment(visit_id)
            self._db.execute(f"UPDATE favorites SET note = ? WHERE visit_id IN ({','.join('?' * len(moment))})",
                             (note, *moment))
            return moment

    def extend_moment(self, visit_id: int, side: str) -> int | None:
        """Add the camera's next visit before (side "before") or after ("after") visit_id's moment to
        it: both starred (if they aren't), sharing the note. A visit in another moment brings that
        moment along. Returns the visit added, or None if there's none on that side. Raises ValueError
        for an unknown visit or side, or when the neighbour already has a different note of its own
        (merge them by hand)."""
        if side not in ("before", "after"):
            raise ValueError("side must be before or after")
        with self._lock:
            got = self._db.execute("SELECT camera FROM visits WHERE id = ?", (visit_id,)).fetchone()
            if got is None:
                raise ValueError(f"no visit {visit_id}")
            camera, moment = got[0], self._moment(visit_id) or [visit_id]  # not starred yet: just it
            first, last = moment[0], moment[-1]
            if side == "before":
                row = self._db.execute(
                    "SELECT id FROM visits WHERE camera = ? AND (started_at, id) < (SELECT started_at, id FROM"
                    " visits WHERE id = ?) ORDER BY started_at DESC, id DESC LIMIT 1", (camera, first)).fetchone()
            else:
                row = self._db.execute(
                    "SELECT id FROM visits WHERE camera = ? AND (started_at, id) > (SELECT started_at, id FROM"
                    " visits WHERE id = ?) ORDER BY started_at, id LIMIT 1", (camera, last)).fetchone()
            if row is None:
                return None
            other = row[0]
            notes = {r[0] for r in self._db.execute(
                f"SELECT note FROM favorites WHERE visit_id IN ({','.join('?' * len(moment))})", moment)}
            theirs = self._db.execute("SELECT note FROM favorites WHERE visit_id = ?", (other,)).fetchone()
            note = next((n for n in notes if n), None)
            if theirs and theirs[0] and note and theirs[0] != note:
                raise ValueError(f"visit {other} has a note of its own: merge the two notes by hand first")
            self._star(visit_id)
            self._star(other)
            joined = moment + [i for i in self._moment(other) if i not in moment]
            note = note or (theirs[0] if theirs else None)
            self._db.execute(f"UPDATE favorites SET moment = ?, note = ? WHERE visit_id IN ({','.join('?' * len(joined))})",
                             (min(joined), note, *joined))
            return other

    def visits_without_night(self, limit: int = 500) -> list[tuple[int, str]]:
        """(id, thumbnail) of saved visits whose day/night isn't recorded yet (logged before it was)."""
        with self._lock:
            return self._db.execute("SELECT id, thumbnail FROM visits WHERE night IS NULL AND thumbnail IS NOT NULL"
                                    " AND open = 0 ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    def set_night(self, flags: list[tuple[int, bool | None]]) -> None:
        """Record day (False) / night (True) for visits; None marks one that can't be told (e.g. its
        thumbnail is gone) as -1, so it isn't looked at again."""
        with self._lock:
            self._db.executemany("UPDATE visits SET night = ? WHERE id = ?",
                                 [(-1 if n is None else int(bool(n)), vid) for vid, n in flags])

    def set_visit_suppressed(self, visit_id: int, reason: str | None) -> None:
        """A human's override of whether a visit is hidden: a reason ("manual") hides it, None shows
        it, whatever the gate or an exclusion zone decided. Raises ValueError for an unknown visit."""
        with self._lock:
            if self._db.execute("UPDATE visits SET suppressed = ? WHERE id = ?", (reason, visit_id)).rowcount == 0:
                raise ValueError(f"no visit {visit_id}")

    def visits(self, camera: str | None = None) -> list[sqlite3.Row]:
        with self._lock:
            self._db.row_factory = sqlite3.Row
            sql = "SELECT * FROM visits" + (" WHERE camera = ?" if camera else "") + " ORDER BY started_at"
            return self._db.execute(sql, (camera,) if camera else ()).fetchall()

    def set_status(self, camera: str, state: str, *, now: float, last_frame: float | None = None,
                   last_motion: float | None = None, error: str | None = None) -> None:
        """Upsert a camera's status. Times left as None keep their stored value."""
        with self._lock:
            self._db.execute(
                """INSERT INTO camera_status (camera, state, last_frame_at, last_motion_at, error, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(camera) DO UPDATE SET
                     state = excluded.state,
                     last_frame_at = COALESCE(excluded.last_frame_at, last_frame_at),
                     last_motion_at = COALESCE(excluded.last_motion_at, last_motion_at),
                     error = excluded.error,
                     updated_at = excluded.updated_at""",
                (camera, state, last_frame and iso(last_frame), last_motion and iso(last_motion),
                 error, iso(now)),
            )

    def set_view(self, camera: str, score: float | None, moved: bool, *, now: float) -> None:
        """Record a moved-camera check. `view_moved_since` keeps the time it first looked moved."""
        with self._lock:
            self._db.execute(
                """UPDATE camera_status SET
                     view_score = COALESCE(?, view_score),
                     view_moved_since = CASE WHEN ? THEN COALESCE(view_moved_since, ?) ELSE NULL END,
                     updated_at = ?
                   WHERE camera = ?""",
                (score, moved, iso(now), iso(now), camera),
            )

    def windows(self, camera: str | None = None) -> list[sqlite3.Row]:
        with self._lock:
            self._db.row_factory = sqlite3.Row
            sql = "SELECT * FROM motion_windows" + (" WHERE camera = ?" if camera else "") + " ORDER BY started_at"
            return self._db.execute(sql, (camera,) if camera else ()).fetchall()

    def status(self) -> dict[str, sqlite3.Row]:
        with self._lock:
            self._db.row_factory = sqlite3.Row
            return {r["camera"]: r for r in self._db.execute("SELECT * FROM camera_status")}

    def close(self) -> None:
        with self._lock:
            self._db.close()


def main(argv: list[str] | None = None) -> None:
    """python -m camera_mcp.store backfill-roi --camera C [--roi x,y,w,h] [--since T] [--until T]:
    record the analysis crop on a camera's older visits that have none (see Store.backfill_roi).
    Without --roi, the whole frame. Prints how many visits it set."""
    import argparse
    from pathlib import Path

    from camera_mcp.config import default_data_dir

    parser = argparse.ArgumentParser(prog="python -m camera_mcp.store")
    parser.add_argument("step", choices=["backfill-roi"])
    parser.add_argument("--camera", required=True)
    parser.add_argument("--roi", default=None, help="x,y,w,h fractions of the frame (default: the whole frame)")
    parser.add_argument("--since", default=None, help="UTC ISO, inclusive")
    parser.add_argument("--until", default=None, help="UTC ISO, exclusive")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    roi = tuple(float(v) for v in args.roi.split(",")) if args.roi else None
    if roi is not None and len(roi) != 4:
        parser.error("--roi takes four numbers: x,y,w,h")
    n = Store((args.data_dir or default_data_dir()) / "monitor.db").backfill_roi(
        args.camera, roi, since=args.since, until=args.until)
    print(f"{args.camera}: roi {roi_json(roi)} set on {n} visits")


if __name__ == "__main__":
    main()
