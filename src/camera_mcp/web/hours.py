# Copyright (c) 2026 Eric Cooper.
"""When each camera records: the times for the dashboard's Live tiles, and saving them
(data/hours.json). The monitor picks a change up by itself within seconds; nothing restarts."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from camera_mcp.config import Camera, ConfigError, find_camera
from camera_mcp.hours import save_hours
from camera_mcp.web.context import Context, to_thread


def hours_state(cam: Camera, now: datetime) -> dict:
    """`start` and `end` are "HH:MM" local, null for all day; `on` is whether it records at `now`."""
    start, end = cam.active.split("-") if cam.active else (None, None)
    return {"name": cam.name, "start": start and start.strip(), "end": end and end.strip(), "on": cam.is_active(now)}


def routes(ctx: Context) -> list[Route]:
    def now() -> datetime:
        return datetime.now(ctx.site.tz() if ctx.site else None)

    def api_hours(request: Request) -> JSONResponse:
        return JSONResponse({"editable": ctx.editable,
                             "cameras": [hours_state(c, now()) for c in ctx.cameras.values() if c.enabled]})

    async def api_hours_save(request: Request) -> JSONResponse:
        if not ctx.editable:
            return JSONResponse({"error": "editing is disabled (CAMERA_MCP_WEB_READONLY)"}, status_code=403)
        cam = find_camera(ctx.cameras, request.path_params["camera"])
        if cam is None:
            return JSONResponse({"error": "unknown camera"}, status_code=404)
        try:
            body = await request.json()
            spec = body["active"]
        except (ValueError, KeyError, TypeError):
            return JSONResponse({"error": 'send {"active": "HH:MM-HH:MM"}, or "" for all day'}, status_code=400)
        try:
            active = await to_thread(save_hours, ctx.data_dir, cam.name, spec)
        except ConfigError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except OSError as e:
            return JSONResponse({"error": f"could not save: {e}"}, status_code=500)
        ctx.cameras[cam.name] = replace(ctx.cameras[cam.name], active=active)
        return JSONResponse({"ok": True, "hours": hours_state(ctx.cameras[cam.name], now())})

    return [
        Route("/api/hours", api_hours),
        Route("/api/hours/{camera}", api_hours_save, methods=["POST"]),
    ]
