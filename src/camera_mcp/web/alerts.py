# Copyright (c) 2026 Eric Cooper.
"""The Alerts page's API: every real-time alert (the site's alert species and each camera's alert
areas), what each sent over the last DAYS and what those visits were tagged as, and an on/off switch
for alert areas that keeps the area as drawn (zones.AlertArea.off)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from camera_mcp.config import find_camera
from camera_mcp.times import iso
from camera_mcp.web.context import Context
from camera_mcp.zones import alert_json, load_zone_overlay, save_zone_overlay

DAYS = 14  # the window each alert's counts cover
RECENT = 8  # the latest alerts listed under each


def summarize(sent: list[dict]) -> dict:
    """Counts for one alert's sent list (history.alerts_sent rows, newest first): how many went out,
    on how many visits, how many of those visits are tagged, and what they were tagged as."""
    visits: dict = {}
    for a in sent:
        visits.setdefault(a["visit"] if a["visit"] is not None else ("no visit", a["at"]), a)
    tagged = [a for a in visits.values() if a["verdict"]]
    as_ = Counter("false" if a["verdict"] == "false" else (a["tagged"] or "?") for a in tagged)
    return {"sent": len(sent), "visits": len(visits), "tagged": len(tagged),
            "tagged_as": as_.most_common(),
            "recent": [{k: a[k] for k in ("at", "camera", "label", "visit", "verdict", "tagged")} for a in sent[:RECENT]]}


def routes(ctx: Context) -> list[Route]:
    def api_alerts(request: Request) -> JSONResponse:
        since = iso((datetime.now(timezone.utc) - timedelta(days=DAYS)).timestamp())
        sent = ctx.query(ctx.history.alerts_sent, since)
        sent = [] if isinstance(sent, Response) else sent
        out = []
        for species in (ctx.site.alert_species if ctx.site else ()):
            mine = [a for a in sent if a["kind"] == "species" and a["name"] == species]
            out.append({"kind": "species", "name": species, "camera": None, "off": False, "editable": False,
                        "where": "every camera", **summarize(mine)})
        for cam in ctx.cameras.values():
            for area in cam.alert:
                mine = [a for a in sent if a["kind"] == "area" and a["camera"] == cam.name and a["name"] == area.name]
                out.append({"kind": "area", "name": area.name, "camera": cam.name, "off": area.off,
                            "editable": ctx.editable, "where": f"an area on {cam.name}",
                            "min_size": area.min_size, "skip": list(area.skip), **summarize(mine)})
        return JSONResponse({"days": DAYS, "editable": ctx.editable, "alerts": out})

    async def api_alert_area_set(request: Request) -> JSONResponse:
        """Switch one alert area on or off ({"off": true|false}), keeping its shape and settings, then
        restart the monitor so it takes effect (as a zones save does)."""
        from camera_mcp.web.zones import _reload_monitor, zone_state
        if not ctx.editable:
            return JSONResponse({"error": "editing is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        cam = find_camera(ctx.cameras, request.path_params["camera"])
        if cam is None:
            return JSONResponse({"error": "unknown camera"}, status_code=404)
        name = request.path_params["name"]
        try:
            body = await request.json()
        except (ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("off"), bool):
            return JSONResponse({"error": 'send {"off": true|false}'}, status_code=400)
        if not any(a.name == name for a in cam.alert):
            return JSONResponse({"error": f"{cam.name} has no alert area named {name!r}"}, status_code=404)
        alert = tuple(replace(a, off=body["off"]) if a.name == name else a for a in cam.alert)
        raw = {"cameras": {}}
        if ctx.zones_path.exists():
            try:
                raw = json.loads(ctx.zones_path.read_text())
                raw.setdefault("cameras", {})
            except (ValueError, OSError) as e:
                return JSONResponse({"error": f"could not read the zones file: {e}"}, status_code=500)
        entry = raw["cameras"].setdefault(cam.name, {})
        entry["alert"] = [alert_json(a) for a in alert]  # only this camera's alert list changes
        try:
            save_zone_overlay(ctx.zones_path, raw)
            load_zone_overlay(ctx.zones_path)  # re-validate the file as written
        except Exception as e:
            return JSONResponse({"error": f"could not save: {e}"}, status_code=500)
        ctx.cameras[cam.name] = replace(cam, alert=alert)
        reloaded, detail = _reload_monitor()
        return JSONResponse({"ok": True, "reloaded": reloaded, "reload_detail": detail,
                             "alert": zone_state(ctx.cameras[cam.name])["alert"]})

    return [
        Route("/api/alerts", api_alerts),
        Route("/api/alerts/area/{camera}/{name}", api_alert_area_set, methods=["POST"]),
    ]
