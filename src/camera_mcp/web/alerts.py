# Copyright (c) 2026 Eric Cooper.
"""The Alerts page's API: every real-time alert (the species alerts and each camera's alert areas),
what each sent over the last DAYS and what those visits were tagged as; an on/off switch for alert
areas that keeps the area as drawn (zones.AlertArea.off); and the species alerts' editor: add one,
switch it off, pick its cameras, remove it (alertrules, data/alerts.json)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from camera_mcp.alertrules import (
    SpeciesAlert, alert_names, load_species_alerts, parse_species_alerts, save_species_alerts,
)
from camera_mcp.config import find_camera
from camera_mcp.errors import ConfigError
from camera_mcp.times import iso
from camera_mcp.web.context import Context, to_thread
from camera_mcp.zones import alert_json, load_zone_overlay, save_zone_overlay, shape_contains

DAYS = 14  # the window each alert's counts cover
RECENT = 8  # the latest alerts listed under each
SIZE_DAYS = 30  # the window the zones page's size dots cover


def alert_box_size(boxes: dict, at: str, shape) -> float | None:
    """The size an area alert was judged by: the larger side (a fraction of the full frame) of the
    biggest box with its centre in the area, in the visit's frame nearest the alert's time. `boxes`
    is a visit's frames with boxes already mapped to the full frame (web.media's mapped_boxes shape);
    `shape` the area as drawn now. None if the visit kept no frames or none of its boxes is in the
    area (it was redrawn since)."""
    frames = [f for f in boxes.get("frames") or [] if f.get("ts")]
    if not frames:
        return None
    try:
        when = datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp()
        f = min(frames, key=lambda f: abs(datetime.fromisoformat(f["ts"].replace("Z", "+00:00")).timestamp() - when))
    except ValueError:
        return None
    inside = [max(b["w"], b["h"]) for b in f["boxes"] if shape_contains(shape, b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)]
    return round(max(inside), 4) if inside else None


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
        try:
            rules = species_alerts()
        except ConfigError as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        for rule in rules:
            mine = [a for a in sent if a["kind"] == "species" and a["name"] == rule.name]
            out.append({"kind": "species", "name": rule.name, "camera": None, "off": rule.off,
                        "editable": ctx.editable, "cameras": list(rule.cameras),
                        "where": ", ".join(rule.cameras) if rule.cameras else "every camera", **summarize(mine)})
        for cam in ctx.cameras.values():
            for area in cam.alert:
                mine = [a for a in sent if a["kind"] == "area" and a["camera"] == cam.name and a["name"] == area.name]
                out.append({"kind": "area", "name": area.name, "camera": cam.name, "off": area.off,
                            "editable": ctx.editable, "where": f"an area on {cam.name}",
                            "min_size": area.min_size, "skip": list(area.skip), **summarize(mine)})
        return JSONResponse({"days": DAYS, "editable": ctx.editable, "alerts": out,
                             "choices": list(alert_names()),
                             "camera_names": [c.name for c in ctx.cameras.values() if c.enabled]})

    def species_alerts() -> tuple[SpeciesAlert, ...]:
        return load_species_alerts(ctx.data_dir, ctx.site.alert_species if ctx.site else ())

    def save_and_reload(rules) -> JSONResponse:
        from camera_mcp.web.zones import _reload_monitor
        try:
            save_species_alerts(ctx.data_dir, rules)
            load_species_alerts(ctx.data_dir)  # re-validate the file as written
        except (OSError, ConfigError) as e:
            return JSONResponse({"error": f"could not save: {e}"}, status_code=500)
        reloaded, detail = _reload_monitor()
        return JSONResponse({"ok": True, "reloaded": reloaded, "reload_detail": detail,
                             "species": [r.name for r in rules]})

    async def api_species_alerts_put(request: Request) -> JSONResponse:
        """Replace every species alert at once ({"species": [{"name", "off", "cameras"}, ...]}): the
        page's Save, so a batch of changes restarts the monitor once. A list naming every camera is
        stored as none (every camera, including any added later); an alert must watch at least one."""
        if not ctx.editable:
            return JSONResponse({"error": "editing is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        try:
            body = await request.json()
        except (ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("species"), list):
            return JSONResponse({"error": 'send {"species": [{"name", "off", "cameras"}, ...]}'}, status_code=400)
        everyone = {c.name for c in ctx.cameras.values() if c.enabled}
        items = []
        for a in body["species"]:
            if not isinstance(a, dict):
                return JSONResponse({"error": "each species alert must be an object"}, status_code=400)
            cams = a.get("cameras") or []
            if not isinstance(cams, list) or not all(isinstance(c, str) for c in cams):
                return JSONResponse({"error": f"{a.get('name')}: cameras must be a list of camera names"}, status_code=400)
            found = [find_camera(ctx.cameras, c) for c in cams]
            if None in found:
                return JSONResponse({"error": f"{a.get('name')}: unknown camera in {cams!r}"}, status_code=400)
            names = list(dict.fromkeys(c.name for c in found))
            if "cameras" in a and not names:
                return JSONResponse({"error": f"{a.get('name')}: pick at least one camera, or switch it off"},
                                    status_code=400)
            items.append({**a, "cameras": [] if set(names) >= everyone else names})
        try:
            rules = parse_species_alerts(items, "species alerts")
        except ConfigError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return await to_thread(save_and_reload, list(rules))

    async def api_species_alert_set(request: Request) -> JSONResponse:
        """Add or change one species alert ({"name", "off"?, "cameras"?: [...]}, empty cameras: every
        camera); fields left out keep their value. Saves data/alerts.json (the first save copies the
        YAML's alerts into it) and restarts the monitor so it takes effect."""
        if not ctx.editable:
            return JSONResponse({"error": "editing is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        try:
            body = await request.json()
        except (ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": 'send {"name", "off", "cameras"}'}, status_code=400)
        name = str(body.get("name") or "").strip().lower()
        if name not in alert_names():
            return JSONResponse({"error": f"{name!r} isn't a group a species alert can be for"}, status_code=400)
        if "off" in body and not isinstance(body["off"], bool):
            return JSONResponse({"error": "off must be true or false"}, status_code=400)
        cameras = body.get("cameras")
        if cameras is not None:
            if not isinstance(cameras, list) or not all(isinstance(c, str) for c in cameras):
                return JSONResponse({"error": "cameras must be a list of camera names"}, status_code=400)
            found = [find_camera(ctx.cameras, c) for c in cameras]
            if None in found:
                return JSONResponse({"error": f"unknown camera in {cameras!r}"}, status_code=400)
            cameras = tuple(dict.fromkeys(c.name for c in found))
        try:
            rules = list(species_alerts())
        except ConfigError as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        old = next((r for r in rules if r.name == name), None)
        new = SpeciesAlert(name, body.get("off", old.off if old else False),
                           cameras if cameras is not None else (old.cameras if old else ()))
        rules = [new if r.name == name else r for r in rules] if old else [*rules, new]
        return await to_thread(save_and_reload, rules)  # the monitor restart waits on launchctl

    def api_species_alert_delete(request: Request) -> JSONResponse:
        if not ctx.editable:
            return JSONResponse({"error": "editing is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        name = request.path_params["name"].strip().lower()
        try:
            rules = list(species_alerts())
        except ConfigError as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        if not any(r.name == name for r in rules):
            return JSONResponse({"error": f"there's no species alert for {name!r}"}, status_code=404)
        return save_and_reload([r for r in rules if r.name != name])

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

    def area_sizes(cam) -> dict:
        """For each of the camera's alert areas: one dot per visit it alerted on in the last SIZE_DAYS,
        at the size of the box that set it off and with what the visit was tagged as, so the zones page
        can show where the min size falls between, say, the cats and the doves."""
        from camera_mcp.history import HistoryError
        since = iso((datetime.now(timezone.utc) - timedelta(days=SIZE_DAYS)).timestamp())
        sent = ctx.history.alerts_sent(since)
        out = {}
        for area in cam.alert:
            dots, seen = [], set()
            for a in sent:
                if a["kind"] != "area" or a["camera"] != cam.name or a["name"] != area.name or a["visit"] in seen:
                    continue
                seen.add(a["visit"])
                try:
                    d = ctx.history.visit_boxes(a["visit"])
                except HistoryError:
                    continue
                roi = d.get("roi")  # boxes are fractions of the crop in effect then
                frames = []
                for f in d["frames"]:
                    bs = []
                    for b in f["boxes"]:
                        try:
                            x, y, w, h = b["bbox"]
                        except (KeyError, ValueError, TypeError):
                            continue
                        if roi:
                            rx, ry, rw, rh = roi
                            x, y, w, h = rx + x * rw, ry + y * rh, w * rw, h * rh
                        bs.append({"x": x, "y": y, "w": w, "h": h})
                    frames.append({"ts": f["ts"], "boxes": bs})
                size = alert_box_size({"frames": frames}, a["at"], area.shape)
                if size is not None:
                    tag = "false" if a["verdict"] == "false" else (a["tagged"] if a["verdict"] else None)
                    dots.append({"visit": a["visit"], "at": a["at"], "size": size, "tag": tag})
            out[area.name] = dots
        return out

    async def api_area_sizes(request: Request) -> JSONResponse:
        cam = find_camera(ctx.cameras, request.path_params["camera"])
        if cam is None:
            return JSONResponse({"error": "unknown camera"}, status_code=404)
        try:
            areas = await to_thread(area_sizes, cam)
        except Exception as e:  # no database yet, or an old one: the page just shows no dots
            return JSONResponse({"days": SIZE_DAYS, "areas": {}, "error": str(e)})
        return JSONResponse({"days": SIZE_DAYS, "areas": areas})

    return [
        Route("/api/alerts", api_alerts),
        Route("/api/alerts/sizes/{camera}", api_area_sizes),
        Route("/api/alerts/area/{camera}/{name}", api_alert_area_set, methods=["POST"]),
        Route("/api/alerts/species", api_species_alert_set, methods=["POST"]),
        Route("/api/alerts/species", api_species_alerts_put, methods=["PUT"]),
        Route("/api/alerts/species/{name:path}", api_species_alert_delete, methods=["DELETE"]),
    ]
