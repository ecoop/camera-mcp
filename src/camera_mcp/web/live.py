# Copyright (c) 2026 Eric Cooper.
"""Live video for the dashboard's LIVE tiles: each camera's low-resolution stream, only while
someone is watching it.

One ffmpeg per camera, shared by every viewer of that camera, reads the camera's low-resolution
stream (a Tapo's /stream2, 640x360) and writes JPEGs at FEED_FPS. The tiles fetch the newest one at
a time (/frame, answered at once); a fetch keeps the feed running for LEASE seconds. They must not
hold a connection open each: a browser allows six to one site, so six cameras playing as streams
left nothing for the rest of the page. The big view, one at a time, plays the MJPEG stream. The
ffmpeg starts with the first viewer and stops GRACE seconds after the last one leaves (a stream's
connection drops, or a tile stops fetching: scrolled away, tab hidden, page closed), so nothing is
decoded for nobody. It runs at low CPU priority.

Detection comes first: while the monitor's analysis queue is behind (more than BEHIND segments
waiting, as its latest analysis_stats sample says), the ffmpeg is stopped and each camera's picture
is a single frame every SLOW_EVERY seconds instead.
"""

from __future__ import annotations

import asyncio
import select
import sqlite3
import subprocess
import threading
import time
from contextlib import closing

from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from camera_mcp.capture import FFMPEG, CaptureError, grab_frame
from camera_mcp.finder import located
from camera_mcp.credentials import redact
from camera_mcp.recorder import stop_process
from camera_mcp.times import epoch

FEED_FPS = 5  # what the shared ffmpeg writes; a viewer asks for this or less
RATES = (1, 5)  # frames per second a viewer may ask for
LEASE = 3.0  # seconds a /frame fetch counts as someone watching (tiles fetch at least once a second)
GRACE = 5.0  # seconds an unwatched feed keeps running (a quick reload or rate change reuses it)
BEHIND = 8  # queued segments beyond which live video gives way to detection (the monitor's BACKLOG)
STATS_FRESH = 180.0  # an analysis_stats sample older than this says nothing about now
SLOW_EVERY = 10.0  # seconds between pictures while detection is behind
BOUNDARY = b"frame"


class Analysis:
    """Whether the monitor's analysis is behind, from its latest analysis_stats sample (cached)."""

    def __init__(self, db_path, ttl: float = 10.0):
        self.db_path, self.ttl = db_path, ttl
        self._at, self._behind = 0.0, False
        self._lock = threading.Lock()

    def behind(self) -> bool:
        with self._lock:
            if time.time() - self._at >= self.ttl:
                self._at, self._behind = time.time(), self._read()
            return self._behind

    def _read(self) -> bool:
        try:
            with closing(sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=2)) as db:
                row = db.execute("SELECT at, queue_depth FROM analysis_stats ORDER BY at DESC LIMIT 1").fetchone()
        except sqlite3.Error:
            return False  # no log (yet): nothing to give way to
        if not row:
            return False
        return time.time() - epoch(row[0]) < STATS_FRESH and row[1] > BEHIND


def split_jpegs(buf: bytearray) -> list[bytes]:
    """Take the complete JPEGs (SOI .. EOI) off the front of `buf`; a partial one stays."""
    out = []
    while True:
        start = buf.find(b"\xff\xd8")
        if start < 0:
            buf.clear()
            return out
        end = buf.find(b"\xff\xd9", start + 2)
        if end < 0:
            del buf[:start]
            return out
        out.append(bytes(buf[start:end + 2]))
        del buf[:end + 2]


class Feed:
    """One camera's shared live picture: the newest JPEG, kept fresh while anyone watches."""

    def __init__(self, camera, analysis: Analysis):
        self.camera = camera
        self.source = camera.substream() or camera  # never the main stream: the recorder holds it
        self.analysis = analysis
        self.jpeg: bytes | None = None
        self.at = 0.0  # when self.jpeg arrived
        self.error: str | None = None
        self.slow = False  # true while detection is behind: a picture every SLOW_EVERY seconds
        self.viewers = 0  # open streams
        self.polled = 0.0  # the last /frame fetch
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None

    def join(self) -> None:
        with self._lock:
            self.viewers += 1
            self._start()

    def _start(self) -> None:
        if self._thread is None:  # (with the lock held)
            self._thread = threading.Thread(target=self._run, name=f"live-{self.camera.name}", daemon=True)
            self._thread.start()

    def touch(self) -> None:
        """A /frame fetch: watched for LEASE seconds from now."""
        with self._lock:
            self.polled = time.time()
            self._start()

    def watched(self) -> bool:
        return self.viewers > 0 or time.time() - self.polled < LEASE

    def leave(self) -> None:
        with self._lock:
            self.viewers = max(0, self.viewers - 1)

    def status(self) -> dict:
        return {"watching": self.viewers + (time.time() - self.polled < LEASE), "slow": self.slow, "error": self.error,
                "age": round(time.time() - self.at, 1) if self.at else None}

    def _run(self) -> None:
        idle_since = None
        try:
            while True:
                with self._lock:
                    if self.watched():
                        idle_since = None
                    elif idle_since is None:
                        idle_since = time.time()
                    elif time.time() - idle_since >= GRACE:
                        self._stop()  # before letting go, so a new viewer never meets a half-stopped feed
                        self._thread = None
                        return
                self.slow = self.analysis.behind()
                if self.slow:
                    self._stop()
                    self._grab_one()
                    self._wait(SLOW_EVERY)
                elif not self._read_some():
                    self._wait(2.0)  # the stream failed: retry shortly
        finally:
            self._stop()

    def _wait(self, seconds: float) -> None:
        """Sleep up to `seconds`, cut short once nobody is watching."""
        end = time.time() + seconds
        while time.time() < end and self.watched():
            time.sleep(0.25)

    def _store(self, jpeg: bytes) -> None:
        self.jpeg, self.at, self.error = jpeg, time.time(), None

    def _grab_one(self) -> None:
        try:
            import cv2
            frame = grab_frame(self.source)
            ok, buf = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self._store(buf.tobytes())
        except CaptureError as e:
            self.error = str(e)

    def args(self) -> list[str]:
        args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if self.source.is_stream:
            args += ["-rtsp_transport", "tcp", "-timeout", "10000000"]
        else:
            args += ["-re", "-stream_loop", "-1"]  # a file (tests, demos): play it on a loop
        return args + ["-i", located(self.source).source, "-an", "-vf", f"fps={FEED_FPS}", "-q:v", "5",
                       "-f", "image2pipe", "-c:v", "mjpeg", "-"]

    def _read_some(self) -> bool:
        """Run (or keep running) the ffmpeg and take what it has written, waiting half a second at most.
        False if it isn't running (it failed to start or has exited)."""
        if self._proc is None or self._proc.poll() is not None:
            if self._proc is not None:
                err = (self._proc.stderr.read() or b"").decode(errors="replace").strip().splitlines()
                self.error = redact(f"{self.camera.name}: {err[-1] if err else 'the stream ended'}")
                self._proc = None
                return False
            try:
                self._proc = subprocess.Popen(["nice", "-n", "15", *self.args()],
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except OSError as e:
                self.error = str(e)
                return False
            self._buf = bytearray()
        # wait at most half a second for output, so a camera that stalls never stops the loop from
        # noticing that nobody is watching any more
        if not select.select([self._proc.stdout], [], [], 0.5)[0]:
            return True
        chunk = self._proc.stdout.read1(65536)
        if not chunk:
            return self._proc.poll() is None
        self._buf += chunk
        for jpeg in split_jpegs(self._buf):
            self._store(jpeg)
        return True

    def _stop(self) -> None:
        if self._proc is not None:
            stop_process(self._proc, grace=(0.5,))  # a decoder into a pipe has nothing to finish: don't wait long
            self._proc = None


class Feeds:
    def __init__(self, cameras: dict, db_path):
        self.cameras = cameras
        self.analysis = Analysis(db_path)
        self._feeds: dict[str, Feed] = {}
        self._lock = threading.Lock()

    def get(self, name: str) -> Feed:
        with self._lock:
            if name not in self._feeds:
                self._feeds[name] = Feed(self.cameras[name], self.analysis)
            return self._feeds[name]

    def peek(self, name: str) -> Feed | None:
        return self._feeds.get(name)


def routes(ctx) -> list[Route]:
    from camera_mcp.config import find_camera
    feeds = Feeds(ctx.cameras, ctx.db_path)

    def camera_of(request):
        cam = find_camera(ctx.cameras, request.path_params["camera"])
        return cam if cam is not None and cam.enabled else None

    async def live(request):
        """multipart/x-mixed-replace JPEGs (an <img> plays it) at ?fps=1 or 5, until the viewer goes."""
        cam = camera_of(request)
        if cam is None:
            return Response(status_code=404)
        try:
            fps = int(request.query_params.get("fps", 1))
        except ValueError:
            fps = 1
        every = 1.0 / (fps if fps in RATES else 1)
        feed = feeds.get(cam.name)

        async def frames():
            feed.join()
            try:
                sent = 0.0
                while True:
                    if feed.at > sent and feed.jpeg:
                        sent, jpeg = feed.at, feed.jpeg
                        yield (b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                               + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    await asyncio.sleep(every if not feed.slow else 1.0)
            finally:
                feed.leave()

        return StreamingResponse(frames(), media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY.decode()}",
                                 headers={"Cache-Control": "no-store"})

    def frame(request):
        """The newest live picture, at once (204 until the first arrives); fetching keeps the feed
        running for LEASE seconds. The tiles play by fetching this over and over."""
        cam = camera_of(request)
        if cam is None:
            return Response(status_code=404)
        feed = feeds.get(cam.name)
        feed.touch()
        if not feed.jpeg:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(feed.jpeg, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Live-Slow": "1" if feed.slow else "0"})

    def last(request):
        """The newest live picture already held (a tile that stops playing shows it); 404 if none."""
        cam = camera_of(request)
        feed = feeds.peek(cam.name) if cam else None
        if feed is None or not feed.jpeg:
            return Response(status_code=404)
        return Response(feed.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def status(request):
        """Each watched camera's feed, and whether live video is giving way to detection."""
        out = {n: feeds.peek(n).status() for n in ctx.cameras if feeds.peek(n)}
        return JSONResponse({"behind": feeds.analysis.behind(), "slow_every": SLOW_EVERY, "feeds": out})

    return [
        Route("/api/live/{camera}", live),
        Route("/api/live/{camera}/frame", frame),
        Route("/api/live/{camera}/last", last),
        Route("/api/live-status", status),
    ]
