# Copyright (c) 2026 Eric Cooper.
"""When each camera records, as the dashboard sets it. The times live in the app-owned
data/hours.json, written only by the web app; a camera that isn't in it keeps its `active:` window
from the camera YAML. The monitor rereads the file when it changes (Monitor.refresh_hours), so new
times need no restart."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from camera_mcp.config import Camera, parse_active_window
from camera_mcp.errors import ConfigError

HOURS_FILE = "hours.json"
_write = threading.Lock()  # a save reads the file, then writes it back


@dataclass(frozen=True)
class Hours:
    active: str  # "HH:MM-HH:MM" local time, or "" for all day and night
    set_at: float = 0.0  # epoch seconds: when it was saved


def tidy(spec) -> str:
    """A window as it's stored ("7:00-19:30" -> "07:00-19:30"; "" for always). ConfigError if bad."""
    if not isinstance(spec, str):
        raise ConfigError("the times must be text: HH:MM-HH:MM, or empty for all day")
    window = parse_active_window(spec)
    return "" if window is None else "-".join(f"{m // 60:02d}:{m % 60:02d}" for m in window)


def load_hours(data_dir: Path) -> dict[str, Hours]:
    """The saved times by camera name; {} until the first save. A malformed file fails loudly."""
    path = Path(data_dir) / HOURS_FILE
    try:
        raw = json.loads(path.read_text())
        return {str(name): Hours(tidy(h["active"]), float(h.get("set_at", 0))) for name, h in raw["cameras"].items()}
    except FileNotFoundError:
        return {}
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ConfigError(f"{path}: unreadable camera times ({type(e).__name__}: {e})") from None


def apply_hours(cameras: dict[str, Camera], data_dir: Path) -> dict[str, Camera]:
    """Put the saved times on `cameras`, in place. Names matching no camera are ignored."""
    for name, h in load_hours(data_dir).items():
        if name in cameras:
            cameras[name] = replace(cameras[name], active=h.active)
    return cameras


def save_hours(data_dir: Path, camera: str, spec: str, now: float | None = None) -> str:
    """Save one camera's times, atomically; returns them as stored."""
    active = tidy(spec)
    path = Path(data_dir) / HOURS_FILE
    with _write:
        hours = load_hours(data_dir) | {camera: Hours(active, time.time() if now is None else now)}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"cameras": {n: {"active": h.active, "set_at": round(h.set_at)}
                                               for n, h in hours.items()}}, indent=2))
        tmp.replace(path)
    return active
