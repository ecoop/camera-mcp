# Copyright (c) 2026 Eric Cooper.
"""What people recorded: visit and box tags with species, the labels map, and the visits whose
boxes still need tags."""

from __future__ import annotations

import json

import time
from contextlib import closing

from camera_mcp.boxtags import best_frame, box_tags
from camera_mcp.config import find_camera
from camera_mcp.history.base import (
    HistoryError, _gated, _has_column, _named_as, _tables, at_once, parse_when, visit_roi,
)
from camera_mcp.taxa import judge_name



def _placed(r, rx: float, ry: float, rw: float, rh: float) -> dict:
    """A label-map row's best box placed on the full frame, from the crop it was analysed in."""
    return {"x": round(rx + r["cx"] * rw, 4), "y": round(ry + r["cy"] * rh, 4),
            "size": round(max(r["bw"] * rw, r["bh"] * rh), 4),
            "spread": round(max(r["sx"] * rw, r["sy"] * rh), 4)}

class TagQueries:
    """History's tags queries (a mixin over LogReader)."""

    def alerts_sent(self, since: str) -> list[dict]:
        """The real-time alerts sent since `since` (UTC ISO), newest first, each with what its visit
        was tagged as: `verdict` (real, false, wrong_species or None) and `tagged` (the species the
        tag gave, else the visit's group when tagged real). [] before the monitor recorded any."""
        with closing(self._db()) as db:
            if "alerts_sent" not in _tables(db):
                return []
            labels = "visit_labels" in _tables(db)
            rows = db.execute(
                "SELECT a.at, a.camera, a.kind, a.name, a.label, a.visit_id, v.grp"
                + (", l.verdict, l.species" if labels else ", NULL verdict, NULL species")
                + " FROM alerts_sent a LEFT JOIN visits v ON v.id = a.visit_id"
                + (" LEFT JOIN visit_labels l ON l.visit_id = a.visit_id" if labels else "")
                + " WHERE a.at >= ? ORDER BY a.at DESC", (since,)).fetchall()
        return [{"at": r["at"], "camera": r["camera"], "kind": r["kind"], "name": r["name"], "label": r["label"],
                 "visit": r["visit_id"], "verdict": r["verdict"],
                 "tagged": r["species"] or (r["grp"] if r["verdict"] == "real" else None)} for r in rows]

    def tagged_species(self, camera: str | None = None, min_count: int = 1) -> list[str]:
        """Species named in tags so far (visit or box), most used first: the picker's first suggestions.
        With `camera`, only tags on that camera's visits (its quick picks); `min_count` drops names
        used fewer times than that."""
        with closing(self._db()) as db:
            tables = _tables(db)
            parts = []
            if "visit_labels" in tables and "species" in {r[1] for r in db.execute("PRAGMA table_info(visit_labels)")}:
                parts.append("SELECT visit_id, species FROM visit_labels WHERE species IS NOT NULL")
            if "box_labels" in tables:
                parts.append("SELECT visit_id, species FROM box_labels WHERE species IS NOT NULL")
            if not parts:
                return []
            where, args = ("", [])
            if camera is not None:
                where, args = " WHERE t.visit_id IN (SELECT id FROM visits WHERE camera = ?)", [camera]
            rows = db.execute(f"SELECT species, COUNT(*) n FROM ({' UNION ALL '.join(parts)}) t{where}"
                              " GROUP BY species HAVING n >= ? ORDER BY n DESC, species", [*args, min_count]).fetchall()
        return [r["species"] for r in rows]

    def label_map(self, camera: str, since: str = "30d", until: str | None = None, taxon: str | None = None,
                  unlabelled: bool = False, limit: int = 3000) -> dict:
        """One entry per visit on a camera, placed at its most confident box (the box the visit viewer
        and thumbnail show), as fractions of the FULL frame (boxes are stored as fractions of the
        crop in effect when the visit was analysed, and mapped back here with it: base.visit_roi). An unnamed visit can collect
        boxes on different things, so `spread` says how far its box centres ranged; averaging them
        would place the dot where nothing was. With each visit's label, time and human verdict, so
        the dashboard can plot past labels over the camera's picture and open any one of them; `night`
        says whether it was seen under infrared (None: unknown), for showing day or night apart.
        Labelled visits only, unless `unlabelled`. Raises HistoryError for an unknown camera."""
        now = time.time()
        t0, t1 = parse_when(since, now, self.tz), parse_when(until, now, self.tz)
        cam = find_camera(self.cameras, camera)
        if cam is None:
            raise HistoryError(f"unknown camera {camera!r}; known: {', '.join(sorted(self.cameras))}")
        with closing(self._db()) as db:
            has_labels = "visit_labels" in _tables(db)
            if not has_labels and not unlabelled:
                return {"camera": cam.name, "from": self._local(self._iso(t0)), "to": self._local(self._iso(t1)), "visits": []}
            where, params = self._where(t0, t1, [cam.name], None, 0.0, col="v.")
            if taxon:  # by the owner's tags; false ones stay, under their logged name: the map has a switch for them
                clause, p = self._tagged_taxon(db, taxon, "v.", keep_false=True)
                where, params = f"{where} AND {clause}", [*params, *p]
            verdict = "l.verdict" if has_labels else "NULL"
            named = has_labels and "species" in {r[1] for r in db.execute("PRAGMA table_info(visit_labels)")}
            join = "LEFT JOIN visit_labels l ON l.visit_id = v.id" if has_labels else ""
            if not unlabelled:
                where += " AND l.verdict IS NOT NULL"
            sup = "v.suppressed" if _gated(db) else "NULL"
            night = "v.night" if _has_column(db, "night") else "NULL"
            roi = "v.roi" if _has_column(db, "roi") else "NULL"
            counted = "v.counted" if _has_column(db, "counted") else "NULL"
            rows = db.execute(f"""
                WITH vs AS (SELECT v.id FROM visits v {join} WHERE {where} ORDER BY v.started_at DESC LIMIT ?),
                b AS (SELECT f.visit_id AS vid, json_extract(je.value, '$.conf') AS c,
                             json_extract(je.value, '$.bbox[0]') AS x, json_extract(je.value, '$.bbox[1]') AS y,
                             json_extract(je.value, '$.bbox[2]') AS w, json_extract(je.value, '$.bbox[3]') AS h
                      FROM visit_frames f JOIN vs ON vs.id = f.visit_id, json_each(f.boxes) je),
                best AS (SELECT vid, x, y, w, h, max(c) AS c FROM b GROUP BY vid),  -- bare columns: the max(c) row
                spread AS (SELECT vid, max(x + w / 2) - min(x + w / 2) AS sx, max(y + h / 2) - min(y + h / 2) AS sy
                           FROM b GROUP BY vid)
                SELECT v.id, v.label, v.grp, v.started_at, v.frames, v.max_count, {counted} AS counted, v.clip, v.thumbnail,
                       {sup} AS suppressed, {verdict} AS verdict,
                       {"l.species" if named else "NULL"} AS tagged, {night} AS night, {roi} AS roi,
                       best.x + best.w / 2 AS cx, best.y + best.h / 2 AS cy, best.w AS bw, best.h AS bh,
                       spread.sx, spread.sy
                FROM vs JOIN visits v ON v.id = vs.id {join} JOIN best ON best.vid = v.id JOIN spread ON spread.vid = v.id
                ORDER BY v.started_at DESC""", (*params, max(1, min(limit, 5000)))).fetchall()
        crops = {r["id"]: visit_roi(r["roi"], cam) or (0.0, 0.0, 1.0, 1.0) for r in rows}
        return {
            "camera": cam.name, "from": self._local(self._iso(t0)), "to": self._local(self._iso(t1)),
            "visits": [{
                "id": r["id"], "camera": cam.name, "label": r["label"], "group": r["grp"],
                "started": self._local(r["started_at"]), "frames": r["frames"], "max_at_once": at_once(r),
                "clip": r["clip"], "has_thumbnail": r["thumbnail"] is not None,
                "suppressed": r["suppressed"], "verdict": r["verdict"], "tagged": r["tagged"],
                "night": None if r["night"] in (None, -1) else bool(r["night"]),  # under infrared; None: unknown
                **_placed(r, *crops[r["id"]]),
            } for r in rows if r["cx"] is not None],
        }

    def _label(self, db, visit_id: int) -> dict | None:
        if "visit_labels" not in _tables(db):
            return None
        have = {r[1] for r in db.execute("PRAGMA table_info(visit_labels)")}
        cols = ", ".join(c if c in have else f"NULL AS {c}" for c in ("species", "via", "suggested"))
        r = db.execute(f"SELECT verdict, note, at, {cols} FROM visit_labels WHERE visit_id = ?",
                       (visit_id,)).fetchone()
        if r is None:
            return None
        return {"verdict": r["verdict"], "species": r["species"], "note": r["note"], "at": self._local(r["at"]),
                "via": r["via"], "suggested": json.loads(r["suggested"]) if r["suggested"] else None}

    def visit_label(self, visit_id: int) -> dict | None:
        """The human correctness label on a visit (with the species they gave, if any), or None if it
        hasn't been labelled (or the log is from an older monitor with no visit_labels table)."""
        with closing(self._db()) as db:
            return self._label(db, visit_id)

    def judge(self, visit_id: int, name: str) -> dict:
        """The tag that corrects a visit's logged name with `name`, what it really was (taxa.judge_name):
        {"verdict", "species", "logged"}, `logged` being the name it was judged against (the visit's
        group, as the viewer shows it). HistoryError if the visit isn't there."""
        with closing(self._db()) as db:
            r = db.execute("SELECT grp, taxonomy FROM visits WHERE id = ?", (visit_id,)).fetchone()
            if r is None:
                raise HistoryError(f"no visit {visit_id}")
            group, taxonomy = _named_as(db, name)
        verdict, species = judge_name(r["grp"], r["taxonomy"], name, group, taxonomy)
        return {"verdict": verdict, "species": species, "logged": r["grp"]}

    def untagged(self, ids: list[int], camera: str | None = None) -> list[int]:
        """Those of `ids` that have no visit tag now (and are on `camera`, if given), in the same order."""
        if not ids:
            return []
        with closing(self._db()) as db:
            tagged = ({r[0] for r in db.execute("SELECT visit_id FROM visit_labels")}
                      if "visit_labels" in _tables(db) else set())
            if camera:
                cam = find_camera(self.cameras, camera)
                if cam is None:
                    raise HistoryError(f"unknown camera {camera!r}; known: {', '.join(sorted(self.cameras))}")
                on = {r[0] for r in db.execute(f"SELECT id FROM visits WHERE camera = ? AND id IN ({','.join('?' * len(ids))})",
                                               (cam.name, *ids))}
            else:
                on = set(ids)
        return [i for i in ids if i in on and i not in tagged]

    def several_boxes(self, camera: str | None = None, limit: int = 1000) -> list[dict]:
        """Boxes the owner tagged as holding several animals, newest first: each with its visit, camera,
        frame, box index and box (fractions of the analysis frame, as visit_boxes gives them), species
        and count. For splitting such boxes later, and for counting how often the detector does this."""
        with closing(self._db()) as db:
            if "box_labels" not in _tables(db) or "count" not in {r[1] for r in db.execute("PRAGMA table_info(box_labels)")}:
                return []
            q = ("SELECT b.visit_id, b.frame_ts, b.box, b.verdict, b.species, b.count, v.camera, v.started_at, f.boxes"
                 " FROM box_labels b JOIN visits v ON v.id = b.visit_id"
                 " LEFT JOIN visit_frames f ON f.visit_id = b.visit_id AND f.ts = b.frame_ts WHERE b.count > 1")
            params: list = []
            if camera:
                cam = find_camera(self.cameras, camera)
                if cam is None:
                    raise HistoryError(f"unknown camera {camera!r}; known: {', '.join(sorted(self.cameras))}")
                q += " AND v.camera = ?"
                params.append(cam.name)
            rows = db.execute(q + " ORDER BY v.started_at DESC, b.frame_ts, b.box LIMIT ?",
                              (*params, max(1, min(limit, 10000)))).fetchall()
        out = []
        for r in rows:
            try:
                bbox = json.loads(r["boxes"] or "[]")[r["box"]].get("bbox")
            except (ValueError, IndexError, AttributeError):
                bbox = None
            out.append({"visit": r["visit_id"], "camera": r["camera"], "started": self._local(r["started_at"]),
                        "frame_ts": r["frame_ts"], "box": r["box"], "bbox": bbox, "verdict": r["verdict"],
                        "species": r["species"], "count": r["count"]})
        return out

    def needs_box_tags(self, camera: str | None = None, limit: int = 500) -> list[int]:
        """Visits tagged real whose still (best frame) shows a box with no tag of its own or
        inherited (see box_tags): the ones to revisit so every box on a training still is known.
        Newest first."""
        import json
        with closing(self._db()) as db:
            if "visit_labels" not in _tables(db):
                return []
            q = "SELECT v.id FROM visits v JOIN visit_labels l ON l.visit_id = v.id WHERE l.verdict = 'real'"
            params: list = []
            if camera:
                cam = find_camera(self.cameras, camera)
                if cam is None:
                    raise HistoryError(f"unknown camera {camera!r}; known: {', '.join(sorted(self.cameras))}")
                q += " AND v.camera = ?"
                params.append(cam.name)
            ids = [r["id"] for r in db.execute(q + " ORDER BY v.started_at DESC", params)]
            has_box = "box_labels" in _tables(db)
            out = []
            for vid in ids:
                frames = [{"ts": r["ts"], "boxes": json.loads(r["boxes"] or "[]")}
                          for r in db.execute("SELECT ts, boxes FROM visit_frames WHERE visit_id = ? ORDER BY ts", (vid,))]
                if not frames:
                    continue
                explicit = {(r["frame_ts"], r["box"]): {"verdict": r["verdict"], "species": r["species"]}
                            for r in db.execute("SELECT frame_ts, box, verdict, species FROM box_labels WHERE visit_id = ?",
                                                (vid,))} if has_box else {}
                tags = box_tags(frames, self._label(db, vid), explicit)[best_frame(frames)]
                if any(t is None for t in tags):
                    out.append(vid)
                    if len(out) >= limit:
                        break
        return out

    def label_counts(self) -> dict:
        """How many visits carry each verdict, and the total labelled. Zeros (and an empty
        by_verdict) when nothing's been labelled or the log predates the visit_labels table."""
        with closing(self._db()) as db:
            if "visit_labels" not in _tables(db):
                return {"total": 0, "by_verdict": {}}
            rows = db.execute("SELECT verdict, COUNT(*) AS n FROM visit_labels GROUP BY verdict").fetchall()
        by_verdict = {r["verdict"]: r["n"] for r in rows}
        return {"total": sum(by_verdict.values()), "by_verdict": by_verdict}
