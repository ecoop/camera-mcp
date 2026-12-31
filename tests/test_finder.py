# Copyright (c) 2026 Eric Cooper.
"""Finding a camera by its MAC address after the router moved it."""

import socket
import threading
from types import SimpleNamespace

import pytest

from camera_mcp import capture, finder, monitor
from camera_mcp.config import Camera, ConfigError, load_cameras, normalize_mac
from camera_mcp.web import live

A, B = "00:00:5e:00:53:0a", "00:00:5e:00:53:0b"
CAM = Camera("yard", "rtsp://u:p%40ss@192.168.7.10/stream1", mac=A)


class Net:
    """A pretend network: `at` is which camera answers at each address."""

    def __init__(self, monkeypatch, at):
        self.at, self.searches = dict(at), 0
        monkeypatch.setattr(finder, "ask", self.ask)
        monkeypatch.setattr(finder, "_known", {})
        monkeypatch.setattr(finder, "_searched", -1e9)
        monkeypatch.setattr(finder, "_seen", {})

    def ask(self, to, want=None):
        if to == finder.EVERYONE:
            self.searches += 1
            return {mac: ip for ip, mac in self.at.items()}
        return {self.at[to]: to} if to in self.at else {}


def test_a_camera_at_its_address_is_left_alone(monkeypatch):
    net = Net(monkeypatch, {"192.168.7.10": A})
    assert finder.located(CAM) is CAM and net.searches == 0


def test_without_a_mac_or_for_a_file_nobody_is_asked(monkeypatch):
    monkeypatch.setattr(finder, "ask", lambda *a, **k: pytest.fail("asked"))
    for cam in (Camera("x", "rtsp://192.168.7.10/stream1"), Camera("f", "/tmp/clip.mp4", mac=A)):
        assert finder.located(cam) is cam


def test_a_moved_camera_is_found_and_keeps_its_login_and_stream(monkeypatch):
    net = Net(monkeypatch, {"192.168.7.99": A})
    assert finder.located(CAM).source == "rtsp://u:p%40ss@192.168.7.99/stream1"
    assert finder.located(CAM.substream()).source == "rtsp://u:p%40ss@192.168.7.99/stream2"
    assert net.searches == 1  # the new address is remembered


def test_it_can_move_again_and_back(monkeypatch):
    net = Net(monkeypatch, {"192.168.7.99": A})
    finder.located(CAM)
    for ip in ("192.168.7.50", "192.168.7.10"):
        net.at = {ip: A}
        assert finder.located(CAM).endpoint() == (ip, 554)


def test_cameras_that_swapped_addresses_are_told_apart(monkeypatch):
    Net(monkeypatch, {"192.168.7.10": B, "192.168.7.11": A})
    other = Camera("deck", "rtsp://192.168.7.11/stream1", mac=B)
    assert finder.located(CAM).endpoint()[0] == "192.168.7.11"
    assert finder.located(other).endpoint()[0] == "192.168.7.10"


def test_another_camera_at_its_address_is_never_opened(monkeypatch):
    Net(monkeypatch, {"192.168.7.10": B})
    with pytest.raises(finder.CameraNotFound):
        finder.located(CAM)
    with pytest.raises(capture.CaptureError, match="another camera"):
        capture.grab_frame(CAM)
    assert capture.reachable(CAM) is False
    feed = live.Feed(CAM, live.Analysis("none.db"))
    assert feed._read_some() is False and "another camera" in feed.error


def test_a_camera_that_is_off_is_tried_as_usual_and_searches_are_spaced_out(monkeypatch):
    net = Net(monkeypatch, {})
    for _ in range(3):
        assert finder.located(CAM) is CAM
    assert net.searches == 1
    monkeypatch.setattr(finder, "_searched", finder.time.monotonic() - finder.SEARCH_EVERY - 1)
    net.at = {"192.168.7.99": A}  # it's back, somewhere else
    assert finder.located(CAM).endpoint()[0] == "192.168.7.99"


def test_one_camera_being_off_does_not_hold_up_finding_another(monkeypatch):
    net = Net(monkeypatch, {"192.168.7.99": B})
    deck = Camera("deck", "rtsp://192.168.7.11/stream1", mac=B)
    assert finder.located(CAM) is CAM  # off: the search comes up short
    assert finder.located(deck).endpoint()[0] == "192.168.7.99" and net.searches == 1


ANSWER = """<e:Header><w:MessageID>uuid:11111111-2222-3333-4444-aaaaaaaaaaaa</w:MessageID>
<w:RelatesTo>uuid:99999999-2222-3333-4444-bbbbbbbbbbbb</w:RelatesTo></e:Header><e:Body><d:ProbeMatches><d:ProbeMatch>
<w:EndpointReference><w:Address>uuid:3fa1fe68-b915-4053-a3e1-00005E00530A</w:Address></w:EndpointReference>"""


def test_the_mac_is_read_from_the_devices_id_only():
    assert finder.answer_mac(ANSWER) == A
    assert finder.answer_mac(ANSWER.replace("00005E00530A", "x")) is None
    assert finder.answer_mac("nonsense") is None


def test_asking_over_a_real_socket(monkeypatch):
    """A lost first question is asked again; a device that isn't there gives nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cam:
        cam.bind(("127.0.0.1", 0))
        monkeypatch.setattr(finder, "PORT", cam.getsockname()[1])
        monkeypatch.setattr(finder, "ASK_SECONDS", 0.2)

        def answer():
            cam.recvfrom(65535)  # the first one is "lost"
            _, who = cam.recvfrom(65535)
            cam.sendto(ANSWER.encode(), who)

        t = threading.Thread(target=answer, daemon=True)
        t.start()
        assert finder.ask("127.0.0.1") == {A: "127.0.0.1"}
        t.join(5)
    assert finder.ask("127.0.0.1") == {}


def test_the_monitor_records_and_watches_at_the_new_address(monkeypatch, tmp_path):
    Net(monkeypatch, {"192.168.7.99": A})
    opened = []
    worker = monitor.CameraWorker.__new__(monitor.CameraWorker)

    class Stop:
        def is_set(self): return len(opened) >= 1

    worker.camera, worker.stop, worker.seg_dir = CAM, Stop(), tmp_path
    worker.s = SimpleNamespace(segment_seconds=5)
    worker._await_active = lambda: True
    worker.recorder_done = threading.Event()

    def run(args, **kw):
        opened.append(args[args.index("-i") + 1])
        raise RuntimeError("enough")

    worker._run = run
    with pytest.raises(RuntimeError):
        worker._record()
    assert opened == ["rtsp://u:p%40ss@192.168.7.99/stream1"]

    opened.clear()
    worker.windows = SimpleNamespace(close=lambda: None)
    worker.lock, worker.swoops, worker.watcher_done = threading.Lock(), None, threading.Event()

    def probe(source):
        opened.append(source.source)
        raise RuntimeError("enough")

    monkeypatch.setattr(monitor, "probe_stream", probe)
    with pytest.raises(RuntimeError):
        worker._watch()
    assert opened == ["rtsp://u:p%40ss@192.168.7.99/stream2"]


def _load(tmp_path, monkeypatch, cameras):
    monkeypatch.setenv("CAMERA_USER", "u")
    monkeypatch.setenv("CAMERA_PASS", "p")
    path = tmp_path / "cameras.yaml"
    path.write_text("cameras:\n" + cameras)
    return load_cameras(path)


def test_the_mac_setting(tmp_path, monkeypatch):
    cams = _load(tmp_path, monkeypatch, '  - {name: a, host: 10.0.0.2, mac: "0:0:5E:0:53:A"}\n  - {name: b, host: 10.0.0.3}\n')
    assert cams["a"].mac == A and cams["b"].mac == ""
    assert normalize_mac("00-00-5E-00-53-0A") == A


@pytest.mark.parametrize("cameras, why", [
    ('  - {name: a, host: 10.0.0.2, mac: "nope"}\n', "not a MAC"),
    ('  - {name: a, host: 10.0.0.2, mac: 123}\n', "in quotes"),
    (f'  - {{name: a, source: clip.mp4, mac: "{A}"}}\n', "needs a host"),
    (f'  - {{name: a, host: 10.0.0.2, mac: "{A}"}}\n  - {{name: b, host: 10.0.0.3, mac: "{A}"}}\n', "same mac"),
])
def test_a_bad_mac_is_refused(tmp_path, monkeypatch, cameras, why):
    with pytest.raises(ConfigError, match=why):
        _load(tmp_path, monkeypatch, cameras)
