# Copyright (c) 2026 Eric Cooper.
"""Species alerts as the Alerts page edits them: which groups send a real-time alert (alerts.py),
on which cameras, and whether each is switched off. They live in the app-owned data/alerts.json,
written only by the web app; until that file exists, the YAML's `site.alert_species` are the alerts,
on every camera, so a setup that never opens the page behaves as before."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from camera_mcp.errors import ConfigError
from camera_mcp.taxa import GROUPS

ALERTS_FILE = "alerts.json"


@dataclass(frozen=True)
class SpeciesAlert:
    """A real-time alert the first time a visit of group `name` opens, on `cameras` (empty: every
    camera), unless it's switched `off` (kept, but sends nothing)."""
    name: str
    off: bool = False
    cameras: tuple[str, ...] = ()

    def applies(self, camera: str) -> bool:
        return not self.off and (not self.cameras or camera in self.cameras)


def alert_names() -> tuple[str, ...]:
    """The groups a species alert can be for: a visit's own group, which is what an alert matches."""
    return tuple(dict.fromkeys(name for name, _ in GROUPS))


def parse_species_alerts(value, where: str) -> tuple[SpeciesAlert, ...]:
    """A list of {"name", "off", "cameras": [...]}, each name once and one of alert_names()."""
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(a, dict) for a in value):
        raise ConfigError(f"{where}: species must be a list of {{name, off, cameras}}")
    names, out = set(alert_names()), []
    for a in value:
        name = str(a.get("name") or "").strip().lower()
        if name not in names:
            raise ConfigError(f"{where}: {name!r} isn't a group a species alert can be for")
        if name in {x.name for x in out}:
            raise ConfigError(f"{where}: {name!r} is listed twice")
        off, cameras = a.get("off", False), a.get("cameras") or []
        if not isinstance(off, bool):
            raise ConfigError(f"{where}: {name}: off must be true or false")
        if not isinstance(cameras, list) or not all(isinstance(c, str) and c.strip() for c in cameras):
            raise ConfigError(f"{where}: {name}: cameras must be a list of camera names")
        out.append(SpeciesAlert(name, off, tuple(dict.fromkeys(c.strip() for c in cameras))))
    return tuple(out)


def species_json(a: SpeciesAlert) -> dict:
    out: dict = {"name": a.name}
    if a.off:
        out["off"] = True
    if a.cameras:
        out["cameras"] = list(a.cameras)
    return out


def load_species_alerts(data_dir: Path, fallback=()) -> tuple[SpeciesAlert, ...]:
    """The species alerts: data/alerts.json's once the Alerts page has saved one, else `fallback`
    (the YAML's alert_species), each on every camera. A malformed file fails loudly."""
    path = Path(data_dir) / ALERTS_FILE
    if not path.exists():
        return tuple(SpeciesAlert(str(n)) for n in dict.fromkeys(fallback))
    try:
        raw = json.loads(path.read_text())
    except (ValueError, OSError) as e:
        raise ConfigError(f"{path}: unreadable alerts file ({e})") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: the alerts file needs an object with 'species'")
    return parse_species_alerts(raw.get("species", []), str(path))


def save_species_alerts(data_dir: Path, alerts) -> None:
    """Write the species alerts atomically, keeping any other keys in the file."""
    path = Path(data_dir) / ALERTS_FILE
    raw: dict = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text())
        except (ValueError, OSError):
            raw = {}
    raw = raw if isinstance(raw, dict) else {}
    raw["species"] = [species_json(a) for a in alerts]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2))
    tmp.replace(path)
