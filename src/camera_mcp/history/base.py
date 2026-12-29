# Copyright (c) 2026 Eric Cooper.
"""The plumbing every history query shares: opening the visit log read-only, filters (cameras,
tags, taxa, time), hidden-visit handling, schema checks for older logs, local times, and coverage
(how much of a stretch each camera was actually watched). LogReader is the base of History."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from camera_mcp import times
from camera_mcp.config import Camera, Site, find_camera
from camera_mcp.taxa import CLASS_NAMES, GROUPS, SINGULAR, UNIONS, expand_taxon, group_of
from camera_mcp.times import iso

GROUP_NAMES = {g for g, _ in GROUPS} | {"bird", "mammal", "animal", "person", "vehicle"}
GROUP_BY = ("species", "group", "camera", "hour", "day")
WATCHING_LAG = 60.0  # a camera whose last frame is older than this isn't being watched now


class HistoryError(ValueError):
    pass


def parse_when(text: str | None, now: float, tz) -> float:
    """times.parse_when, raising HistoryError (what every history answer's caller handles)."""
    try:
        return times.parse_when(text, now, tz)
    except times.TimeError as e:
        raise HistoryError(str(e)) from None


def visit_roi(stored: str | None, cam: Camera | None) -> tuple[float, float, float, float] | None:
    """The analysis crop a visit's stored boxes are fractions of: the one recorded with the visit
    (visits.roi), else, for visits from before that was recorded, the camera's roi now. None: the
    whole frame."""
    if stored:
        import json
        try:
            x, y, w, h = (float(v) for v in json.loads(stored))
        except (ValueError, TypeError):
            pass
        else:
            return None if (x, y, w, h) == (0.0, 0.0, 1.0, 1.0) else (x, y, w, h)
    return tuple(cam.roi) if cam and cam.roi else None


def _get(row: sqlite3.Row | None, key: str, default=None):
    """A column that an older monitor's log may not have yet (the server never alters the log)."""
    return row[key] if row is not None and key in row.keys() else default


def at_once(row: sqlite3.Row) -> int:
    """A visit row's most at once: the detector's count, or more where the owner tagged a box as
    holding several animals (visits.counted)."""
    return max(row["max_count"] or 0, _get(row, "counted") or 0)


def _tables(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _has_column(db: sqlite3.Connection, name: str) -> bool:
    return name in {r[1] for r in db.execute("PRAGMA table_info(visits)")}


def _fav_cols(db: sqlite3.Connection) -> str:
    """SQL for a visit row's favourite: kind, clip moment, note, and the other visits its note covers
    (comma-separated ids); NULL when the log has no favorites table (or, for the last, no moments)."""
    if "favorites" not in _tables(db):
        return "NULL AS fav_kind, NULL AS fav_at, NULL AS fav_note, NULL AS fav_with"
    moments = "moment" in {r[1] for r in db.execute("PRAGMA table_info(favorites)")}
    with_ = ("(SELECT group_concat(g.visit_id) FROM favorites f JOIN favorites g ON g.moment = f.moment"
             " AND g.visit_id != f.visit_id WHERE f.visit_id = v.id)") if moments else "NULL"
    return ("(SELECT kind FROM favorites f WHERE f.visit_id = v.id) AS fav_kind,"
            " (SELECT clip_at FROM favorites f WHERE f.visit_id = v.id) AS fav_at,"
            " (SELECT note FROM favorites f WHERE f.visit_id = v.id) AS fav_note,"
            f" {with_} AS fav_with")


def _tag_cols(db: sqlite3.Connection) -> str:
    """SQL for a visit row's tag: its verdict, and the name the owner gave it (`tagged`), if any."""
    if "visit_labels" not in _tables(db):
        return "NULL AS verdict, NULL AS tagged"
    named = "species" in {r[1] for r in db.execute("PRAGMA table_info(visit_labels)")}
    return ("(SELECT verdict FROM visit_labels l WHERE l.visit_id = v.id) AS verdict, "
            + ("(SELECT species FROM visit_labels l WHERE l.visit_id = v.id)" if named else "NULL") + " AS tagged")


def _note_words(text: str) -> list[str]:
    """LIKE patterns for each word of a note search (all must appear, in any order or case)."""
    def esc(w: str) -> str:
        return w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return [f"%{esc(w)}%" for w in text.split()][:10]


def _gated(db: sqlite3.Connection) -> bool:
    """Whether the log records the unnamed-visit gate's verdicts (an older monitor's doesn't)."""
    return "suppressed" in {r[1] for r in db.execute("PRAGMA table_info(visits)")}


def _named_as(db: sqlite3.Connection, name: str) -> tuple[str, str]:
    """The group and taxonomy a name the owner gave stands for: a group ("rat", or "owl" for owls) or
    a class ("bird") as itself, else what the log files a visit of that name under (its group worked
    out again from the taxonomy, so a name logged before a group existed lands in it: a house finch
    logged as songbirds is a finch now), else just the name (no taxonomy)."""
    q = name.strip().lower()
    q = SINGULAR.get(q, q)
    for group, prefixes in GROUPS:
        if q == group or q + "s" == group:
            return group, prefixes[0]
    for cls, class_name in CLASS_NAMES.items():
        if q == class_name:
            return class_name, f"{cls};;;;"
    r = db.execute("SELECT grp, taxonomy FROM visits WHERE lower(label) = ? GROUP BY grp, taxonomy"
                   " ORDER BY COUNT(*) DESC LIMIT 1", (q,)).fetchone()
    if not r:
        return name, ""
    return group_of(r["taxonomy"]) or r["grp"], r["taxonomy"]


class LogReader:
    """The shared plumbing; History adds the query mixins on top."""

    def __init__(self, db_path: Path, cameras: dict[str, Camera], site: Site | None = None):
        self.db_path = Path(db_path)
        self.cameras = cameras
        self.tz = (site or Site()).tz()

    def _db(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise HistoryError(f"there's no visit log yet: the monitor hasn't run ({self.db_path} doesn't exist)")
        db = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        if "visits" not in _tables(db):
            raise HistoryError("the visit log has no visits yet: it was written by a monitor without animal "
                               "identification; run the current monitor (with SpeciesNet) to start logging visits")
        return db

    def _local(self, iso: str | None) -> str | None:
        return times.local(iso, self.tz)

    @staticmethod
    def _iso(t: float) -> str:
        return iso(t)

    def _camera_names(self, cameras: list[str] | None, tag: str | None) -> list[str]:
        names = list(self.cameras)
        if cameras:
            names = []
            for query in cameras:
                cam = find_camera(self.cameras, query)
                if cam is None:
                    raise HistoryError(f"unknown camera {query!r}; known: {', '.join(sorted(self.cameras))}")
                names.append(cam.name)
        if tag:
            tagged = [c.name for c in self.cameras.values() if tag in c.tags]
            if not tagged:
                tags = sorted({t for c in self.cameras.values() for t in c.tags})
                raise HistoryError(f"no camera has the tag {tag!r}; tags in use: {', '.join(tags) or 'none'}")
            names = [n for n in names if n in tagged]
        return names

    @staticmethod
    def _taxon(taxon: str, col: str = "") -> tuple[str, list]:
        """SQL matching a taxon: a group ("songbirds"), a union ("night-critters"), a class
        ("bird"), a common name ("striped skunk") or a taxonomy prefix ("mammalia;rodentia")."""
        q = taxon.strip().lower()
        if q in UNIONS:
            groups = list(UNIONS[q])
            return f"{col}grp IN ({', '.join('?' * len(groups))})", groups
        if q in GROUP_NAMES - {"bird", "mammal"}:
            return f"{col}grp = ?", [q]  # groups are already decided per visit, in order (jays aren't songbirds)
        clauses, params = [f"lower({col}label) = ?"], [q]
        for prefix in expand_taxon(q):
            if ";" in prefix or prefix in CLASS_NAMES:
                clauses.append(f"{col}taxonomy LIKE ?")
                params.append(prefix + "%")
        return "(" + " OR ".join(clauses) + ")", params

    def _tagged_taxon(self, db: sqlite3.Connection, taxon: str, col: str, keep_false: bool = False) -> tuple[str, list]:
        """SQL matching a taxon in the visits table by what the owner tagged each visit as, for listing
        (counts use _as_tagged, the same rules): one the owner named matches by that name, not the
        logged one; one tagged 'false' matches nothing, or its logged name if `keep_false`; any other
        as logged. "swoop" says how a visit was caught, not what it was, so it always goes by the log."""
        logged, params = self._taxon(taxon, col)
        if "visit_labels" not in _tables(db) or taxon.strip().lower() == "swoop":
            return logged, params
        named = "species" in {r[1] for r in db.execute("PRAGMA table_info(visit_labels)")}
        clause, name_params = self._taxon(taxon)
        names = [r[0] for r in db.execute("SELECT DISTINCT species FROM visit_labels WHERE species IS NOT NULL")
                 ] if named else []
        meant = [n for n in names  # the owner's names that are of this taxon
                 if db.execute(f"SELECT 1 FROM (SELECT ? AS label, ? AS grp, ? AS taxonomy) WHERE {clause}",
                               (n, *_named_as(db, n), *name_params)).fetchone()]
        other = [c for c in ("species IS NOT NULL" if named else "", "" if keep_false else "verdict = 'false'") if c]
        sql = f"({logged}" + (f" AND {col}id NOT IN (SELECT visit_id FROM visit_labels WHERE {' OR '.join(other)})"
                              if other else "") + ")"
        if meant:
            sql += (f" OR {col}id IN (SELECT visit_id FROM visit_labels WHERE verdict != 'false'"
                    f" AND species IN ({', '.join('?' * len(meant))}))")
        return f"({sql})", [*params, *meant]

    def _where(self, t0: float, t1: float, names: list[str], taxon: str | None, min_score: float,
               col: str = "") -> tuple[str, list]:
        """Visits overlapping [t0, t1] on these cameras, optionally of a taxon (as the rows name it: see
        _tagged_taxon to follow the owner's tags) / above a score. Shown and hidden (suppressed) visits
        alike: callers add `_shown`."""
        sql = [f"{col}started_at <= ?", f"{col}ended_at >= ?", f"{col}camera IN ({', '.join('?' * len(names))})"]
        params: list = [self._iso(t1), self._iso(t0), *names]
        if taxon:
            clause, p = self._taxon(taxon, col)
            sql.append(clause)
            params += p
        if min_score:
            sql.append(f"{col}score >= ?")
            params.append(min_score)
        return " AND ".join(sql), params

    @staticmethod
    def _shown(db: sqlite3.Connection, where: str, col: str = "") -> str:
        """`where` narrowed to the visits the gate didn't hide."""
        return f"{where} AND {col}suppressed IS NULL" if _gated(db) else where

    @staticmethod
    def _hidden(db: sqlite3.Connection, where: str, params: list, col: str = "") -> int:
        """How many visits matching `where` were hidden as likely junk (0 for an older log). Swoops are
        hidden too but aren't junk, so they aren't counted here (find_visits(taxon="swoop") lists them)."""
        if not _gated(db):
            return 0
        alias = f" {col.rstrip('.')}" if col else ""
        return db.execute(f"SELECT COUNT(*) FROM visits{alias} WHERE {where} AND {col}suppressed IS NOT NULL"
                          f" AND {col}suppressed != 'swoop'", params).fetchone()[0]

    @staticmethod
    def _as_tagged(db: sqlite3.Connection) -> tuple[str, list]:
        """The visits as the owner tagged them, for counting (`FROM {sql}`, its params first): visits
        tagged 'false' are left out, and one the owner named (the right name for a 'wrong_species'
        visit, or a name for an unnamed 'real' one) carries that name, with the name's group and
        taxonomy, so counts and the taxon filter follow the owner. Untagged visits are as logged."""
        if "visit_labels" not in _tables(db):
            return "visits", []
        sup = (", v.suppressed" if _gated(db) else "") + (", v.counted" if _has_column(db, "counted") else "")
        names = ([r[0] for r in db.execute("SELECT DISTINCT species FROM visit_labels WHERE species IS NOT NULL")]
                 if "species" in {r[1] for r in db.execute("PRAGMA table_info(visit_labels)")} else [])
        cols, join, params = "v.label, v.grp, v.taxonomy", "", []
        if names:
            named = [(n, *_named_as(db, n)) for n in names]
            join = f" LEFT JOIN (VALUES {', '.join(['(?, ?, ?)'] * len(named))}) n ON n.column1 = l.species"
            params = [x for row in named for x in row]
            cols = ("COALESCE(l.species, v.label) AS label, COALESCE(n.column2, v.grp) AS grp,"
                    " COALESCE(n.column3, v.taxonomy) AS taxonomy")
        return (f"(SELECT v.id, v.camera, v.started_at, v.ended_at, v.score, v.max_count{sup}, {cols}"
                f" FROM visits v LEFT JOIN visit_labels l ON l.visit_id = v.id{join}"
                " WHERE l.verdict IS NOT 'false') AS visits", params)

    @staticmethod
    def _tagged_false(db: sqlite3.Connection, where: str, params: list) -> int:
        """How many visits matching `where` the owner tagged 'false' (0 for a log with no tags)."""
        if "visit_labels" not in _tables(db):
            return 0
        return db.execute(f"SELECT COUNT(*) FROM visits WHERE {where} AND id IN"
                          " (SELECT visit_id FROM visit_labels WHERE verdict = 'false')", params).fetchone()[0]

    def coverage(self, names: list[str], t0: float, t1: float, db: sqlite3.Connection | None = None) -> list[dict]:
        """For each camera: the share of [t0, t1] the monitor was receiving its frames."""
        if db is None:  # standalone call: open our own connection and close it when done
            with closing(self._db()) as own:
                return self.coverage(names, t0, t1, own)
        span = max(t1 - t0, 1e-9)
        watched: dict[str, float] = defaultdict(float)
        marks = ", ".join("?" * len(names))
        known = "camera_uptime" in _tables(db)  # an older monitor didn't record when it was watching
        if known:
            for row in db.execute(f"SELECT camera, started_at, ended_at FROM camera_uptime WHERE camera IN ({marks})"
                                  " AND started_at <= ? AND ended_at >= ?", (*names, self._iso(t1), self._iso(t0))):
                watched[row["camera"]] += max(0.0, min(times.epoch(row["ended_at"]), t1) - max(times.epoch(row["started_at"]), t0))
        skipped: dict[str, float] = defaultdict(float)
        if "analysis_skipped" in _tables(db):
            for row in db.execute(f"SELECT camera, started_at, ended_at FROM analysis_skipped WHERE camera IN ({marks})"
                                  " AND started_at <= ? AND ended_at >= ?", (*names, self._iso(t1), self._iso(t0))):
                skipped[row["camera"]] += max(0.0, min(times.epoch(row["ended_at"]), t1) - max(times.epoch(row["started_at"]), t0))
        status = {r["camera"]: r for r in db.execute(f"SELECT * FROM camera_status WHERE camera IN ({marks})", names)}
        out = []
        for name in names:
            st = status.get(name)
            out.append({
                "camera": name,
                "watched": round(min(watched[name] / span, 1.0), 3) if known else None,  # None: unknown
                "unanalyzed_motion_seconds": round(skipped[name]),  # motion the detector was too far behind to see
                "last_frame": self._local(_get(st, "last_frame_at")),
                "looks_moved_since": self._local(_get(st, "view_moved_since")),
            })
        return out
