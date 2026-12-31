# Copyright (c) 2026 Eric Cooper.
"""Find a camera by its hardware (MAC) address when the router has given it a new IP address.

A home router may hand out new addresses after a power cut. The MAC address never changes, so a
camera with `mac:` in the config is asked who it is each time it's about to be opened, and if it
isn't at the address we have, the local network is asked for it. The check also matters when
cameras swap addresses: they share a login, so opening the wrong one would work, and its visits
would be logged under the other's name.

The question is ONVIF's WS-Discovery "Probe", a UDP message that Tapo cameras answer, without a
login, with an id that ends in their MAC address. Sent to one address it asks that device; sent to
the discovery multicast address it asks every camera on the network. (The system's own table of
MAC addresses won't do: macOS 27 shows it empty to a background program.)
"""

from __future__ import annotations

import logging
import re
import socket
import threading
import time
import uuid
from dataclasses import replace
from urllib.parse import urlsplit

from camera_mcp.config import Camera, normalize_mac

log = logging.getLogger(__name__)

EVERYONE, PORT = "239.255.255.250", 3702  # WS-Discovery
ASK_SECONDS = 0.7  # how long to wait for an answer (they take about 0.03) before asking again
ASKS = 3  # UDP can be lost, on Wi-Fi above all
SEARCH_EVERY = 30.0  # after a search that didn't find a camera, the soonest to try another

_known: dict[str, str] = {}  # MAC -> the address it was last found at
_lock = threading.Lock()  # one search at a time: the others wait, then use what it found
_searched = -SEARCH_EVERY  # time.monotonic() of the last search that came up short
_seen: dict[str, str] = {}  # and every camera that did answer it, MAC -> address

_PROBE = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
 xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
 xmlns:dn="http://www.onvif.org/ver10/network/wsdl"><e:Header>
<w:MessageID>uuid:{id}</w:MessageID>
<w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
<w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
</e:Header><e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>"""


class CameraNotFound(OSError):
    """Another camera has this one's address, and this one isn't on the network."""


def answer_mac(answer: str) -> str | None:
    """The MAC address in a ProbeMatches message: the end of the device's id
    ("uuid:3fa1fe68-b915-4053-a3e1-00005e00530a"). The message also names the question's id, which
    is random, so only the EndpointReference counts."""
    m = re.search(r"EndpointReference\b.*?Address>\s*[^<]*-([0-9a-fA-F]{12})\s*<", answer, re.S)
    return normalize_mac(":".join(re.findall("..", m[1]))) if m else None


def ask(to: str, want: str | None = None) -> dict[str, str]:
    """Ask the camera at `to` (or EVERYONE) who it is: MAC -> address of each that answered.
    Returns as soon as `want` has answered, or, asking one camera, as soon as it has."""
    found: dict[str, str] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for _ in range(ASKS):
            try:
                s.sendto(_PROBE.format(id=uuid.uuid4()).encode(), (to, PORT))
            except OSError:
                pass  # nobody at that address, or no network yet: ask again
            end = time.monotonic() + ASK_SECONDS
            while (left := end - time.monotonic()) > 0:
                s.settimeout(left)
                try:
                    data, (ip, _port) = s.recvfrom(65535)
                except TimeoutError:
                    break
                except OSError:
                    continue  # "unreachable" for the question just sent
                if mac := answer_mac(data.decode(errors="replace")):
                    found[mac] = ip
                    if mac == want or to != EVERYONE:
                        return found
    return found


def _search(mac: str) -> str | None:
    global _searched, _seen
    asked = time.monotonic()
    with _lock:
        if _searched > asked - SEARCH_EVERY:  # one camera being off mustn't hold up finding another
            ip = _seen.get(mac)
            return ip if ip and mac in ask(ip) else None
        found = ask(EVERYONE, want=mac)
        if mac not in found:
            _searched, _seen = time.monotonic(), found
        return found.get(mac)


def located(camera: Camera) -> Camera:
    """`camera`, with its source at the address it has now. Unchanged without a `mac`, or if no
    camera answers for it (opening it then succeeds or fails as usual). CameraNotFound if another
    camera answers at its address and it can't be found elsewhere."""
    endpoint = camera.endpoint() if camera.mac else None
    if endpoint is None:
        return camera
    host = endpoint[0]
    at = _known.get(camera.mac, host)
    there = ask(at)
    if camera.mac not in there:
        if found := _search(camera.mac):
            if found != at:
                log.warning("%s: found at %s (it was %s)", camera.name, found, at)
            _known[camera.mac] = at = found
        elif there:
            raise CameraNotFound(f"another camera is at its address ({at}), and it wasn't found on the network")
    return camera if at == host else _moved(camera, at)


def _moved(camera: Camera, ip: str) -> Camera:
    parts = urlsplit(camera.source)
    login, at, _ = parts.netloc.rpartition("@")
    port = f":{parts.port}" if parts.port else ""
    return replace(camera, source=parts._replace(netloc=f"{login}{at}{ip}{port}").geturl())
