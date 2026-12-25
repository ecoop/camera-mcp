# Copyright (c) 2026 Eric Cooper.
"""What a person records about visits: correctness tags on a visit or a single box (with the
species, if they say), favourites and their notes (one note can cover several visits: a moment),
and hiding or showing a visit by hand. Every write is refused
when editing is off (CAMERA_MCP_WEB_READONLY)."""

from __future__ import annotations

import json

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from camera_mcp.boxtags import visit_from_boxes
from camera_mcp.history import HistoryError
from camera_mcp.store import VERDICTS, VIAS, Store, box_count
from camera_mcp.web.context import Context

FROM_BOXES = "from boxes"  # the note on a visit tag its boxes set
QUICK = 6  # one-click name buttons in the visit viewer: a camera's most tagged


def _via(body: dict) -> str:
    """How the tag was made (store.VIAS), from the request; "api" if it doesn't say."""
    via = str(body.get("via") or "api")
    if via not in VIAS:
        raise ValueError(f"via must be one of {', '.join(VIAS)}")
    return via


def routes(ctx: Context) -> list[Route]:
    history = ctx.history

    def suggestions() -> dict:
        """The tag model's suggestions (data/tagmodel/suggestions.json, see tagmodel.suggest)."""
        from camera_mcp.tagmodel import read_suggestions
        return read_suggestions(ctx.data_dir)

    def suggested(vid: int) -> dict | None:
        """The suggestion on show for a visit now, as a tag records it (so agreement can be measured)."""
        s = suggestions()
        got = s["visits"].get(str(vid))
        return {"model": s.get("model"), "group": got["group"], "p": got["p"], "real": got.get("real")} if got else None

    def api_visit_label_get(request: Request):
        vid = int(request.path_params["vid"])
        r = ctx.query(history.visit_label, vid)
        if isinstance(r, Response):
            return r
        got = history.visits_by_id([vid])  # the name a tag is judged against, shown by the buttons
        return JSONResponse({"label": r, "editable": ctx.editable, "logged": got[0]["group"] if got else None})

    async def api_visit_label_set(request: Request):
        if not ctx.editable:
            return JSONResponse({"error": "labeling is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        vid = int(request.path_params["vid"])
        try:
            body = await request.json()
        except (ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        verdict = (body.get("verdict") or "").strip()
        named = str(body.get("name") or "").strip()  # "correct…": what it was; the verdict follows
        if named and not verdict:
            try:
                got = history.judge(vid, named)
            except HistoryError as e:
                return JSONResponse({"error": str(e)}, status_code=404)
            verdict, body = got["verdict"], {**body, "species": got["species"]}
        if verdict not in VERDICTS:
            return JSONResponse({"error": f"verdict must be one of {', '.join(VERDICTS)}"}, status_code=400)
        note = body.get("note")
        note = str(note).strip() or None if note is not None else None
        species = (str(body.get("species") or "").strip() or None)
        if species and verdict == "false":
            return JSONResponse({"error": "a 'false' verdict can't name a species"}, status_code=400)
        try:
            via = _via(body)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        if not ctx.db_path.exists():
            return JSONResponse({"error": "there's no visit log yet: the monitor hasn't run"}, status_code=503)
        store = Store(ctx.db_path)
        try:
            store.set_visit_label(vid, verdict, note, species, via=via, suggested=suggested(vid))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        finally:
            store.close()
        return JSONResponse({"ok": True, "label": {"verdict": verdict, "note": note, "species": species, "via": via}})

    async def api_box_label_set(request: Request):
        """Tag one box: {"ts": its frame's time, "box": its index (both from /api/visit/{id}/boxes),
        "verdict": real | false | wrong_species | null to clear, "species": optional, "via": how (store.VIAS;
        default "api"), "count": optional, how many animals the box holds (2+; null or 1: one; left out:
        as the box said before)}. Once every box on
        the still has its own tag, they tag the visit (boxtags.visit_from_boxes, noted "from boxes"):
        the reply's `complete` says so, and `label` is the visit's tag now."""
        if not ctx.editable:
            return JSONResponse({"error": "labeling is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        vid = int(request.path_params["vid"])
        try:
            body = await request.json()
            ts, box = str(body["ts"]), int(body["box"])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return JSONResponse({"error": "send {ts, box, verdict}"}, status_code=400)
        try:
            via = _via(body)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        verdict = body.get("verdict") or None
        species = (str(body.get("species") or "").strip() or None)
        named = str(body.get("name") or "").strip()  # "correct…" on a box: judged against the visit's name
        if named and verdict is None:
            try:
                got = history.judge(vid, named)
            except HistoryError as e:
                return JSONResponse({"error": str(e)}, status_code=404)
            verdict, species = got["verdict"], got["species"] or None
        if verdict is not None and verdict not in VERDICTS:
            return JSONResponse({"error": f"verdict must be one of {', '.join(VERDICTS)}, or null"}, status_code=400)
        if species and verdict in (None, "false"):
            return JSONResponse({"error": "only a real or wrong_species box can name a species"}, status_code=400)
        if "count" in body:
            try:
                box_count(verdict, body["count"])
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
        if not ctx.db_path.exists():
            return JSONResponse({"error": "there's no visit log yet: the monitor hasn't run"}, status_code=503)
        store = Store(ctx.db_path)
        try:
            store.set_box_label(vid, ts, box, verdict, species, via=via,
                                **({"count": body["count"]} if "count" in body else {}))
            d = history.visit_boxes(vid)
            still = d["frames"][d["best"]] if d["frames"] else None
            derived = visit_from_boxes(still["tags"]) if still and still["ts"] == ts else None
            label = d["visit_tag"]
            if derived and (not label or (label["verdict"], label.get("species")) != (derived["verdict"], derived["species"])):
                store.set_visit_label(vid, derived["verdict"], FROM_BOXES, derived["species"], via=via,
                                      suggested=suggested(vid))
                label = {**derived, "note": FROM_BOXES}
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        finally:
            store.close()
        tag = next((t for f in d["frames"] if f["ts"] == ts for i, t in enumerate(f["tags"]) if i == box), None)
        count = (tag or {}).get("count") if (tag or {}).get("source") == "box" else None
        return JSONResponse({"ok": True, "box": {"ts": ts, "i": box, "verdict": verdict, "species": species,
                                                 "count": count},
                             "complete": derived is not None, "label": label})

    def api_several(request: Request):
        """Boxes tagged as holding several animals (history.several_boxes), newest first; ?camera= for one."""
        boxes = ctx.query(history.several_boxes, request.query_params.get("camera") or None)
        if isinstance(boxes, Response):
            return boxes
        return JSONResponse({"boxes": boxes, "count": len(boxes)})

    def api_needs_box_tags(request: Request):
        """Visits tagged real whose still has a box with no tag yet (history.needs_box_tags), newest
        first, as /api/visits returns them, so the viewer can open them in turn."""
        ids = ctx.query(history.needs_box_tags, request.query_params.get("camera") or None)
        if isinstance(ids, Response):
            return ids
        return JSONResponse({"visits": history.visits_by_id(ids), "count": len(ids)})

    def api_visit_suggestion(request: Request) -> JSONResponse:
        """The tag model's suggestion for a visit, and the tag accepting it records; null if none."""
        from camera_mcp.tagmodel import accept_label
        s = suggestions()
        got = s["visits"].get(str(request.path_params["vid"]))
        accept = dict(zip(("verdict", "species"), accept_label(got))) if got else None
        return JSONResponse({"suggestion": got, "accept": accept, "model": s.get("model")})

    def api_suggested(request: Request):
        """The untagged visits with a suggestion, most useful to tag first (see tagmodel.suggest),
        as /api/visits returns them, each with its `suggestion`: the "most useful next" queue."""
        s = suggestions()
        order = sorted(s["visits"], key=lambda k: -s["visits"][k]["useful"])
        ids = ctx.query(history.untagged, [int(k) for k in order], request.query_params.get("camera") or None)
        if isinstance(ids, Response):
            return ids
        visits = history.visits_by_id(ids[:200])
        for v in visits:
            v["suggestion"] = s["visits"][str(v["id"])]
        return JSONResponse({"visits": visits, "count": len(ids), "model": s.get("model")})

    async def api_favorite_set(request: Request):
        """Star or unstar a visit: {"on": true|false, "kind": "still"|"clip", "clip_at": seconds}."""
        if not ctx.editable:
            return JSONResponse({"error": "labeling is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        vid = int(request.path_params["vid"])
        try:
            body = await request.json()
            on, kind = bool(body.get("on", True)), str(body.get("kind") or "still")
            clip_at = float(body["clip_at"]) if body.get("clip_at") is not None else None
        except (ValueError, TypeError, json.JSONDecodeError):
            return JSONResponse({"error": "send {on, kind: still|clip, clip_at}"}, status_code=400)
        if on and kind not in ("still", "clip"):
            return JSONResponse({"error": "kind must be still or clip"}, status_code=400)
        if not ctx.db_path.exists():
            return JSONResponse({"error": "there's no visit log yet: the monitor hasn't run"}, status_code=503)
        store = Store(ctx.db_path)
        try:
            store.set_favorite(vid, on, kind, clip_at, body.get("note"))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        finally:
            store.close()
        return JSONResponse({"ok": True, "favorite": favorite_of(vid) if on else None})

    def favorite_of(vid: int):
        """The visit's favourite as the visit list shows it (note, and the other visits it covers)."""
        got = history.visits_by_id([vid])
        return got[0]["favorite"] if got else None

    async def note_body(request: Request) -> dict | JSONResponse:
        """The JSON body of a note write, or the error to send instead."""
        if not ctx.editable:
            return JSONResponse({"error": "editing is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        if not ctx.db_path.exists():
            return JSONResponse({"error": "there's no visit log yet: the monitor hasn't run"}, status_code=503)
        try:
            body = await request.json()
        except (ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        return body if isinstance(body, dict) else JSONResponse({"error": "send a JSON object"}, status_code=400)

    async def api_note_set(request: Request):
        """Write a visit's note ({"note": "owl grabs a rat #predation"}), starring it if it isn't; the
        note goes on every visit of its moment. A blank note clears it and keeps the stars."""
        body = await note_body(request)
        if isinstance(body, Response):
            return body
        vid, note = int(request.path_params["vid"]), body.get("note")
        if note is not None and not isinstance(note, str):
            return JSONResponse({"error": "note must be text"}, status_code=400)
        store = Store(ctx.db_path)
        try:
            store.set_note(vid, note)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        finally:
            store.close()
        return JSONResponse({"ok": True, "favorite": favorite_of(vid)})

    async def api_moment_extend(request: Request):
        """Add the camera's visit just before or after this visit's moment to it ({"add": "before"|
        "after"}): one note for something split over several visits. `added` is null if there's none."""
        body = await note_body(request)
        if isinstance(body, Response):
            return body
        vid, side = int(request.path_params["vid"]), body.get("add")
        if side not in ("before", "after"):
            return JSONResponse({"error": "add must be before or after"}, status_code=400)
        store = Store(ctx.db_path)
        try:
            added = store.extend_moment(vid, side)
        except ValueError as e:
            unknown = str(e).startswith("no visit")
            return JSONResponse({"error": str(e)}, status_code=404 if unknown else 409)
        finally:
            store.close()
        return JSONResponse({"ok": True, "added": added, "favorite": favorite_of(vid)})

    def api_tag_species(request: Request):
        """Suggestions for the tag species picker: names used in tags so far (most used first), then
        the groups seen on this site (rat, raccoon, songbirds, ...). Any other name can be typed.
        With ?camera=, also `quick`: the QUICK names most often tagged on that camera (used at least
        twice), the viewer's one-click buttons; the site's most used where the camera has none yet.
        The site's `quick_species` follow them on every camera, and are in the picker too. A pinned
        name never takes one of the QUICK learned slots, so pinning one you tag a lot doesn't push
        another off the row."""
        used = ctx.query(history.tagged_species)
        used = [] if isinstance(used, Response) else used
        pinned = list(ctx.site.quick_species) if ctx.site else []
        seen = [t for t in [*history.observed_taxa(), *pinned] if t not in used]
        out = {"species": list(dict.fromkeys(used + seen))}
        cam = request.query_params.get("camera")
        if cam:
            here = ctx.query(history.tagged_species, camera=cam, min_count=2)
            here = [] if isinstance(here, Response) else here
            low = {n.lower() for n in pinned}
            learned = [n for n in (here or used) if n.lower() not in low][:QUICK]
            out["quick"] = learned + pinned
        return JSONResponse(out)

    async def api_visit_hidden_set(request: Request):
        """Show or hide one visit by hand ({"hidden": true|false}), overriding the gate or an exclusion
        zone: the case-by-case undo. Hiding records the reason "manual"."""
        if not ctx.editable:
            return JSONResponse({"error": "editing is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        vid = int(request.path_params["vid"])
        try:
            hidden = (await request.json()).get("hidden")
        except (ValueError, json.JSONDecodeError, AttributeError):
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(hidden, bool):
            return JSONResponse({"error": "hidden must be true or false"}, status_code=400)
        if not ctx.db_path.exists():
            return JSONResponse({"error": "there's no visit log yet: the monitor hasn't run"}, status_code=503)
        reason = "manual" if hidden else None
        store = Store(ctx.db_path)
        try:
            store.set_visit_suppressed(vid, reason)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=404)
        finally:
            store.close()
        return JSONResponse({"ok": True, "suppressed": reason})

    def api_tagmodel_nightly(request: Request):
        """The nightly retrains of the last ?days= (default 30): each night's candidate, its scores and
        the in-use model's on the same test week, which was kept and why (tagmodel.nightly_runs)."""
        from camera_mcp.tagmodel import nightly_runs
        try:
            days = max(1, min(365, int(request.query_params.get("days", 30))))
        except ValueError:
            return JSONResponse({"error": "days must be a whole number"}, status_code=400)
        return JSONResponse(nightly_runs(ctx.data_dir, days))

    return [
        Route("/api/tagmodel/nightly", api_tagmodel_nightly),
        Route("/api/visit/{vid:int}/label", api_visit_label_get, methods=["GET"]),
        Route("/api/visit/{vid:int}/label", api_visit_label_set, methods=["POST"]),
        Route("/api/visit/{vid:int}/hidden", api_visit_hidden_set, methods=["POST"]),
        Route("/api/visit/{vid:int}/box-label", api_box_label_set, methods=["POST"]),
        Route("/api/visit/{vid:int}/favorite", api_favorite_set, methods=["POST"]),
        Route("/api/visit/{vid:int}/note", api_note_set, methods=["POST"]),
        Route("/api/visit/{vid:int}/moment", api_moment_extend, methods=["POST"]),
        Route("/api/labels/needs-box-tags", api_needs_box_tags),
        Route("/api/labels/several", api_several),
        Route("/api/visit/{vid:int}/suggestion", api_visit_suggestion),
        Route("/api/labels/suggested", api_suggested),
        Route("/api/labels/species", api_tag_species),
    ]
