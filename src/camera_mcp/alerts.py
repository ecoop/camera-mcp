# Copyright (c) 2026 Eric Cooper.
"""Real-time alerts: a short email and/or a push notification (ntfy, see push.py) the first time a
high-priority species is seen, or anything turns up in a camera's alert area, then quiet for a while.
Each carries a close-up of what set it off and a link to the visit; an email also attaches the
full-resolution frame."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from camera_mcp.times import iso

log = logging.getLogger(__name__)

# Called only when an alert is actually sent (encoding a full frame isn't free): returns
# (close-up JPEG, full-resolution JPEG), either of which may be None.
Photo = Callable[[], tuple["bytes | None", "bytes | None"]]


def alert_frame(data_dir: Path, visit: int, ts: str) -> Path:
    """Where the monitor keeps the full frame an alert was sent for (no boxes drawn): the visit and
    the frame's time (visit_frames.ts, which the alert's link carries), so the viewer can open the
    moment the email showed rather than the visit's best frame, which may be minutes away."""
    return Path(data_dir) / "alerts" / f"{visit}-{ts.replace(':', '')}.jpg"


def any_alert_frame(data_dir: Path, visit: int) -> Path | None:
    """The earliest frame kept for an alert on this visit, whatever its time, or None. The fallback
    picture for a visit that was cut short before its own were saved (a monitor killed mid-visit)."""
    kept = sorted((Path(data_dir) / "alerts").glob(f"{visit}-*.jpg"))
    return kept[0] if kept else None


class Alerter:
    """Sends a short alert (an email to `recipient`, a push through ntfy, or both) the first time a
    high-priority species is seen, then stays quiet for COOLDOWN per species so a lingering or
    returning animal does not spam. Alert areas (zones.AlertArea) work the same way, quiet for
    COOLDOWN per camera and area, whatever the species. Inactive (a no-op) unless mail settings and a
    recipient, or push settings, are set; then it alerts for the alert species and any alert areas, whichever are
    configured. The message is its own subject; given a photo it shows the close-up inline and
    attaches the full frame, and given the dashboard's address (web_url) and the visit, it links to it.

    The alert fires when the sighting is *analysed*, which under a backlog can trail wall-clock;
    the message carries the actual sighting time. Give the cameras that matter for alerts a higher
    `priority` so their backlog is analysed before quieter cameras' — within one camera, segments
    are still analysed in time order, so a fresh sighting waits behind that camera's own backlog."""

    COOLDOWN = 300.0  # seconds between alerts for the same species, or the same alert area

    def __init__(self, species, settings, recipient, tz, web_url: str | None = None,
                 push: dict[str, str] | None = None):
        # species alerts: names (every camera) or alertrules.SpeciesAlert (on/off, which cameras)
        from camera_mcp.alertrules import SpeciesAlert
        self.rules = {r.name: r for r in (s if isinstance(s, SpeciesAlert) else SpeciesAlert(str(s)) for s in species)}
        self.species = {n for n, r in self.rules.items() if not r.off}
        self.push = push  # ntfy settings (push.push_settings), or None: no push
        self.settings = settings
        self.recipient = recipient
        self.tz = tz
        self.web_url = web_url  # the dashboard's address, for a link to the visit (None: no link)
        self._last: dict = {}  # species, or ("area", camera, area name) -> when it last alerted

    @property
    def active(self) -> bool:
        return self.emails or bool(self.push)

    @property
    def emails(self) -> bool:
        return bool(self.settings and self.recipient)

    def maybe_alert(self, camera: str, species: str, t: float, photo: Photo | None = None,
                    visit: int | None = None) -> bool:
        """Alert on a high-priority species; whether it went out (not off, nor in its cooldown)."""
        rule = self.rules.get(species)
        if rule is not None and rule.applies(camera):
            return self._send(species, f"{species} at {camera}, {self._when(t)}", camera, t, photo, visit)
        return False

    def maybe_area_alert(self, camera: str, area: str, label: str, t: float, photo: Photo | None = None,
                         visit: int | None = None) -> bool:
        """Something labelled `label` in the camera's alert area `area` (the label may well be wrong;
        it's in the text so the reader can judge). Whether it went out (not off, nor in its cooldown)."""
        return self._send(("area", camera, area), f"{area}: {label} at {camera}, {self._when(t)}", camera, t, photo, visit)

    def _local(self, t: float) -> datetime:
        return datetime.fromtimestamp(t, timezone.utc).astimezone(self.tz)

    def _when(self, t: float) -> str:
        return self._local(t).strftime("%-I:%M%p").lower()

    def _send(self, key, body: str, camera: str, t: float, photo: Photo | None, visit: int | None) -> bool:
        """Send it unless alerts are off or this key is in its cooldown; True if it was attempted."""
        if not self.active:
            return False
        now = time.time()
        if now - self._last.get(key, 0.0) < self.COOLDOWN:
            return False
        self._last[key] = now
        try:
            close = full = None
            if photo is not None:
                try:
                    close, full = photo()
                except Exception:  # an alert without a picture beats no alert
                    log.exception("alert photo failed for %s", body)
            link = (f"{self.web_url}/?visit={visit}&at={quote(iso(t))}"  # opens it to tag, at this frame
                    if self.web_url and visit is not None else None)
            name = f"{camera}-{self._local(t):%Y-%m-%d-%H%M%S}.jpg"
            text = body + (f" (visit {visit})" if visit is not None else "")
            if self.push:  # first: it's the fast one
                from camera_mcp.push import PushError, send_push
                try:
                    send_push(body, text, self.push, close or full, filename=name, link=link)
                    log.info("alert pushed: %s", body)
                except PushError as e:  # the email may still get through
                    log.warning("alert push failed (%s): %s", body, e)
            if self.emails:
                from camera_mcp.mailer import MailError, send_email
                try:
                    send_email(body, text, {**self.settings, "SMTP_TO": self.recipient}, close,
                               link=link, attachments=((name, full),) if full else ())
                    log.info("alert sent: %s", body)
                except MailError as e:
                    log.warning("alert send failed (%s): %s", body, e)
        except Exception:  # never let an alert crash analysis
            log.exception("alert error for %s", body)
        return True
