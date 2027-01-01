# Copyright (c) 2026 Eric Cooper.
"""The always-on monitor.

For each enabled camera it runs:

- a **recorder**: ffmpeg copies the main stream into the ring buffer (see ringbuffer.py);
- a **watcher**: ffmpeg decodes the low-resolution stream to small frames at a few frames
  per second; the motion detector opens and closes windows on them, and every few minutes,
  while all is still, the view is checked against its reference (has the camera moved?);
- **housekeeping**: finished segments that overlap motion, or arrive while an animal is in
  view, go to the shared analyzer; closed visits get a thumbnail and a clip joined from the
  buffer; old segments are deleted.

The **analyzer** (one for all cameras) runs the detector (SpeciesNet) on frames decoded from
those segments and feeds each camera's visit tracker. Without a detector the monitor watches
for motion only and keeps a clip of every motion window.

Streams that drop are reopened with backoff. A video file can stand in for a camera; it is
read at its own speed, once, and the monitor stops when every file has ended.

    camera-monitor [--config cameras.yaml] [--data-dir data] [--camera NAME ...] [--duration S]
                   [--detector auto|speciesnet|none] [--reset-view NAME ...]
"""

from __future__ import annotations

import argparse
import collections
import logging
import re
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone, tzinfo
from pathlib import Path

import cv2
import numpy as np

from camera_mcp import ringbuffer
from camera_mcp.alerts import Alerter, alert_frame
from camera_mcp.capture import FFMPEG
from camera_mcp.config import (Camera, ConfigError, default_config_path, default_data_dir, find_camera, load_cameras,
                               load_site)
from camera_mcp.detect import Detector, SpeciesNetDetector, available
from camera_mcp.draw import outline
from camera_mcp.finder import located
from camera_mcp.gate import GateRules, in_zones, judge
from camera_mcp.hours import HOURS_FILE, apply_hours, load_hours
from camera_mcp.motion import MotionDetector, MotionWindows, Window
from camera_mcp.probe import ProbeError, probe_stream
from camera_mcp.recorder import _tail, stop_process, stop_stale_recorder, watcher_args
from camera_mcp.scenery import Scenery
from camera_mcp.store import Store
from camera_mcp.swoop import Swoop, SwoopDetector, clip_moment
from camera_mcp.times import iso
from camera_mcp.view import ViewCheck, is_colour, is_infrared
from camera_mcp.visits import Visit, VisitTracker
from camera_mcp.zones import alert_hits, frame_box, zone_drop

log = logging.getLogger("camera_mcp.monitor")


def watermark(frame: np.ndarray, text: str) -> np.ndarray:
    """A small camera label in the bottom-left corner over a dim strip, so a crop can be traced to
    its camera without occluding much. `frame` is RGB uint8; returns a labelled copy."""
    if not text:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.35, min(w, h) / 320 * 0.45)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = 3
    band_h = min(h, th + base + 2 * pad)
    band_w = min(w, tw + 2 * pad)
    region = out[h - band_h:h, 0:band_w].astype(np.float32)
    out[h - band_h:h, 0:band_w] = (region * 0.35).astype(np.uint8)  # dim the strip behind the text
    cv2.putText(out, text, (pad, h - base - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out

BACKOFF = (2, 5, 10, 30, 60)  # seconds between reconnect attempts
STATUS_EVERY = 5.0  # seconds between status writes while watching
PRUNE_EVERY = 10.0  # seconds between clearing old segments out of a camera's ring buffer
OPEN_VISIT_LAG = 300.0  # with analysis further behind than this, an open visit alone doesn't queue footage
PAUSE_RECHECK = 5.0  # seconds between clock checks while a camera is outside its active window
SHUTDOWN_SECONDS = 120.0  # at most this long, after stopping, to save open visits and their media


def analysis_frame(full: np.ndarray, crop: tuple[int, int, int, int] | None,
                   scale: tuple[int, int] | None) -> np.ndarray:
    """The detector's input cut from a full decoded frame (RGB): the camera's roi `crop` (x, y, w, h
    in pixels), then scaled down to `scale` (w, h). Boxes are fractions of this frame."""
    frame = full
    if crop:
        x, y, w, h = crop
        frame = frame[y:y + h, x:x + w]
    if scale:
        frame = cv2.resize(frame, scale, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(frame)


def clip_window(visit: Visit, pre: float, post: float, max_len: float) -> tuple[float, float]:
    """The span of footage a visit's clip covers: from `pre` seconds before it started to `post`
    after it was last seen, but at most `max_len` from its start (a dove can sit for an hour). If
    the visit's best moment (the still) falls past that, the clip is instead the `max_len` seconds
    around it, so the clip always shows what the still does: a cat that turns up five minutes into a
    long songbird visit is in its clip, not cut off."""
    start, end = visit.start - pre, min(visit.last_seen + post, visit.start + max_len)
    best = visit.best_t
    if not best or best + post <= end:
        return start, end
    end = min(visit.last_seen + post, best + max_len / 2)
    return max(start, end - max_len), end


def frame_at(clip: Path, offset: float) -> np.ndarray | None:
    """The full-resolution frame `offset` seconds into a clip (RGB), or None if ffmpeg couldn't."""
    try:
        r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{max(0.0, offset):.2f}",
                            "-i", str(clip), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                           capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def swoop_crop(frame: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    """A swoop's thumbnail: the part of the frame it crossed, with room around it, at least a quarter
    of the frame wide, 4:3, and no wider than 640 pixels."""
    h, w = frame.shape[:2]
    x, y, bw, bh = bbox
    cx, cy = (x + bw / 2) * w, (y + bh / 2) * h
    cw = min(w, max(w / 4, bw * w * 1.3, bh * h * 1.3 * 4 / 3))
    ch = min(h, cw * 3 / 4)
    cw = ch * 4 / 3
    x0 = int(min(max(cx - cw / 2, 0), w - cw))
    y0 = int(min(max(cy - ch / 2, 0), h - ch))
    out = frame[y0:y0 + int(ch), x0:x0 + int(cw)]
    if out.shape[1] > 640:
        out = cv2.resize(out, (640, round(out.shape[0] * 640 / out.shape[1])), interpolation=cv2.INTER_AREA)
    return out


def encode_still(full: np.ndarray) -> bytes | None:
    """A full decoded frame (RGB) as JPEG bytes: the visit's still, the exact frame its boxes came
    from. imencode, not imwrite: SpeciesNet's yolov5 replaces cv2.imwrite with a 2-argument version."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(full, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes() if ok else None


def alert_photo(full: np.ndarray, box: tuple[float, float, float, float] | None) -> tuple[bytes | None, bytes | None]:
    """An alert's pictures from the full decoded frame (RGB), with `box` (fractions of the full frame)
    outlined: a close-up around the box at native resolution (never upscaled), and the whole frame.
    No box: no close-up, just the frame."""
    if box is None:
        return None, encode_still(full)
    h, w = full.shape[:2]
    img = full.copy()
    x0, y0 = round(box[0] * w), round(box[1] * h)
    x1, y1 = round((box[0] + box[2]) * w), round((box[1] + box[3]) * h)
    outline(img, (x0, y0, x1, y1), (230, 40, 40), max(2, round(w / 640)))  # RGB red
    cw = min(w, max(640, 4 * (x1 - x0)))  # the box with room around it, at least phone-screen sized
    ch = min(h, max(480, 4 * (y1 - y0)))
    cx = min(max((x0 + x1) // 2 - cw // 2, 0), w - cw)
    cy = min(max((y0 + y1) // 2 - ch // 2, 0), h - ch)
    return encode_still(img[cy:cy + ch, cx:cx + cw]), encode_still(img)


class CameraWorker:
    def __init__(self, camera: Camera, data_dir: Path, store: Store, stop: threading.Event,
                 tz: tzinfo | None = None):
        self.camera = camera
        self.tz = tz or datetime.now().astimezone().tzinfo  # local time for the active window
        self.s = camera.monitor
        self.data_dir = data_dir
        self.seg_dir = data_dir / "buffer" / camera.name
        self.pid_file = self.seg_dir / "recorder.pid"
        self.store = store
        self.stop = stop
        self.motion = MotionDetector(self.s, ignore=camera.motion_mask, areas=camera.motion_roi)
        self.windows = MotionWindows(self.s.quiet_seconds)
        # Swoops (swoop.py): on the motion frames, over the whole frame (motion masks still apply), if turned on.
        self.swoops = SwoopDetector(self.s, ignore=camera.motion_mask) if self.s.swoop else None
        self.pending_swoops: list[Swoop] = []  # waiting for their post-roll to reach disk
        self._swoop_day: tuple[str, int] = ("", 0)  # (local date, swoops kept that day), for the daily cap
        self.view = ViewCheck(data_dir / "views", camera.name, every=self.s.view_check_seconds,
                              threshold=self.s.view_threshold)
        self.pending: list[Window] = []  # closed, waiting for their post-roll to reach disk
        # Detection (phase 2b), when the monitor has an analyzer:
        self.analyzer: Analyzer | None = None
        self.tracker = VisitTracker(camera.name, close_after=self.s.visit_close_seconds)
        self.scenery = Scenery(data_dir / "scenery" / f"{camera.name}.json", roi=camera.roi)
        self.recent_windows: list[tuple[float, float]] = []  # (start, last motion) of closed windows
        self.considered_until = 0.0  # segments starting at or before this were already considered
        self.queued: dict[Path, float] = {}  # segments waiting for the analyzer -> their start
        self.pending_visits: list[Visit] = []  # closed visits waiting for their clip
        self.analysis_finished = threading.Event()
        self._last_frame_t = 0.0  # the last analysed frame's time (see frame_time)
        self._dims: tuple[int, int] | None = None  # main-stream frame size, for decoding segments
        self.lock = threading.Lock()
        self.procs: set[subprocess.Popen] = set()
        self.recorder_done = threading.Event()
        self.watcher_done = threading.Event()
        self.threads: list[threading.Thread] = []

    # ---- lifecycle ----------------------------------------------------------------

    def start(self) -> None:
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        if stop_stale_recorder(self.pid_file):
            log.warning("%s: stopped a recorder left running by an earlier monitor", self.camera.name)
        self.store.set_status(self.camera.name, "starting", now=time.time())
        if stale := self.store.close_stale_visits(self.camera.name):
            log.warning("%s: closed %d visit(s) left open by an earlier monitor", self.camera.name, stale)
        for target in (self._record, self._watch, self._housekeep, self._reap):
            t = threading.Thread(target=target, name=f"{self.camera.name}:{target.__name__[1:]}", daemon=True)
            t.start()
            self.threads.append(t)

    def join(self, timeout: float | None = None) -> None:
        for t in self.threads:
            t.join(timeout)

    @property
    def done(self) -> bool:
        return (self.recorder_done.is_set() and self.watcher_done.is_set() and not self.pending
                and not self.pending_visits and not self.pending_swoops
                and (self.analyzer is None or self.analysis_finished.is_set()))

    def _active_now(self) -> bool:
        """Is the camera inside its watch window right now? (Always, with no window.)"""
        return self.camera.is_active(datetime.now(self.tz))

    def priority_now(self) -> int:
        """The analyzer service priority in force right now (base, plus any `when:` override)."""
        return self.camera.settings_at(datetime.now(self.tz)).priority

    def _await_active(self) -> bool:
        """Block while the camera is outside its active window. False means stop was set."""
        if self._active_now():
            return True
        self.store.set_status(self.camera.name, "paused", now=time.time())
        log.info("%s: outside its active window (%s); paused until it reopens",
                 self.camera.name, self.camera.active)
        while not self.stop.wait(PAUSE_RECHECK):
            if self._active_now():
                return True
        return False

    def _reap(self) -> None:
        """On stop, end this camera's ffmpeg processes so blocked reads return."""
        self.stop.wait()
        for proc in list(self.procs):
            stop_process(proc)

    def _run(self, args: list[str], **kw) -> subprocess.Popen:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, **kw)
        self.procs.add(proc)
        if self.stop.is_set():
            stop_process(proc)
        return proc

    def _retry(self, attempt: int, error: str) -> bool:
        """Log a dropped stream and wait before reconnecting. False: give up (stop, or a file)."""
        if self.stop.is_set() or not self.camera.is_stream:
            return False
        delay = BACKOFF[min(attempt, len(BACKOFF) - 1)]
        log.warning("%s: %s; retrying in %ss", self.camera.name, error, delay)
        self.store.set_status(self.camera.name, "retrying", now=time.time(), error=error)
        return not self.stop.wait(delay)

    # ---- recorder -----------------------------------------------------------------

    def _record(self) -> None:
        attempt = 0
        try:
            while not self.stop.is_set():
                if not self._await_active():
                    break
                try:
                    camera = located(self.camera)  # the router may have given it a new address
                except OSError as e:
                    if not self._retry(attempt, str(e)):
                        break
                    attempt += 1
                    continue
                args = ringbuffer.recorder_args(camera, self.seg_dir, self.s.segment_seconds)
                proc = self._run(args, stdout=subprocess.DEVNULL, env=ringbuffer.recorder_env())
                self.pid_file.write_text(str(proc.pid))
                errors = _tail(proc)
                started = time.monotonic()
                code = proc.wait()
                self.procs.discard(proc)
                self.pid_file.unlink(missing_ok=True)
                if time.monotonic() - started > 60:
                    attempt = 0  # it ran for a while: start the backoff over
                if not self._active_now():
                    continue  # window closed: re-gate and pause, not a stream error
                if not self._retry(attempt, errors[-1] if errors else f"recorder exited ({code})"):
                    break
                attempt += 1
        finally:
            self.recorder_done.set()

    # ---- watcher ------------------------------------------------------------------

    def _watch(self) -> None:
        attempt = 0
        try:
            while not self.stop.is_set():
                if not self._await_active():
                    break
                try:
                    source = located(self.camera.substream() or self.camera)
                    info = probe_stream(source)
                except (ProbeError, OSError) as e:
                    if not self._retry(attempt, f"motion stream: {e}"):
                        break
                    attempt += 1
                    continue
                # Wide views decode motion frames at the low-res stream's full width, so a far-off
                # bird covers 4x the pixels.
                width = max(self.s.motion_width, 640) if "wide_view" in self.camera.tags else self.s.motion_width
                height = max(2, round(width * info.height / max(info.width, 1) / 2) * 2)
                proc = self._run(watcher_args(source, width, height, self.s.motion_fps), stdout=subprocess.PIPE)
                errors = _tail(proc)
                frames = self._read_frames(proc, width, height)
                proc.wait()
                self.procs.discard(proc)
                if frames:
                    attempt = 0
                if not self._active_now():
                    continue  # window closed: re-gate and pause, not a stream error
                if not self._retry(attempt, errors[-1] if errors else "motion stream ended"):
                    break
                attempt += 1
        finally:
            with self.lock:
                closed = self.windows.close()
            if closed:
                self._closed(closed)
            if self.swoops and (swoop := self.swoops.flush()):
                self._swooped(swoop)
            self.watcher_done.set()

    def _read_frames(self, proc: subprocess.Popen, width: int, height: int) -> int:
        luma = width * height
        size = luma * 3 // 2  # yuv420p: a full-size Y plane, then quarter-size U and V
        count = 0
        last_status = last_frame = 0.0
        span_start: float | None = None  # this stream session: the camera is being watched from here
        while not self.stop.is_set():
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            now = last_frame = time.time()
            span_start = span_start or now
            count += 1
            frame = np.frombuffer(buf, np.uint8)
            gray = frame[:luma].reshape(height, width)
            changed = self.motion.update(gray)
            moving = self.motion.is_motion(changed)
            if self.swoops and (swoop := self.swoops.update(now, self.motion.raw)):
                self._swooped(swoop)
            with self.lock:
                was_open = self.windows.open is not None
                closed = self.windows.feed(now, changed, moving)
            if not moving and not was_open and self.view.due(now):
                self._check_view(now, gray, frame[luma:luma + luma // 4], frame[luma + luma // 4:])
            if moving and not was_open:
                log.info("%s: motion (%.1f%% of pixels changed)", self.camera.name, changed * 100)
            if closed:
                self._closed(closed)
            if now - last_status >= STATUS_EVERY or moving and not was_open:
                self.store.set_status(self.camera.name, "watching", now=now, last_frame=now,
                                      last_motion=now if moving else None)
                self.store.extend_uptime(self.camera.name, span_start, now)
                last_status = now
        if count:  # the stream ended or we're stopping: record the last frame actually seen
            self.store.set_status(self.camera.name, "watching", now=time.time(), last_frame=last_frame)
            self.store.extend_uptime(self.camera.name, span_start, last_frame)
        return count

    def _check_view(self, now: float, gray: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        result = self.view.check(now, gray, colour=is_colour(u, v))
        if result is None:
            return
        self.store.set_view(self.camera.name, result.score, result.moved, now=now)
        if result.changed and result.moved:
            log.warning("%s: the view no longer matches its reference (score %.2f): moved or "
                        "blocked? If it was re-aimed on purpose: camera-monitor --reset-view %s",
                        self.camera.name, result.score, self.camera.name)
        elif result.changed:
            log.info("%s: the view matches its reference again (score %.2f)", self.camera.name, result.score)

    def _closed(self, window: Window) -> None:
        log.info("%s: motion window closed after %.1fs (%d motion frames)", self.camera.name,
                 window.last_motion - window.start, window.frames)
        with self.lock:
            self.pending.append(window)
            self.recent_windows = [w for w in self.recent_windows if window.start - w[1] < 600]
            self.recent_windows.append((window.start, window.last_motion))

    def _swooped(self, swoop: Swoop) -> None:
        """Something big crossed the frame fast: keep a clip of it, up to the daily cap."""
        day = datetime.fromtimestamp(swoop.start, self.tz).strftime("%Y-%m-%d")
        kept = self._swoop_day[1] if self._swoop_day[0] == day else 0
        if kept >= self.s.swoop_daily_cap:
            if kept == self.s.swoop_daily_cap:
                log.warning("%s: %d swoops today, the daily cap; no more clips until tomorrow (swoop_daily_cap)",
                            self.camera.name, kept)
                self._swoop_day = (day, kept + 1)
            return
        self._swoop_day = (day, kept + 1)
        log.info("%s: swoop: a patch crossed %.2f of the frame in %.1fs (%d frames)", self.camera.name,
                 swoop.travel, swoop.end - swoop.start, swoop.frames)
        with self.lock:
            self.pending_swoops.append(swoop)

    def _finish_swoops(self, final: bool) -> None:
        with self.lock:
            pending = list(self.pending_swoops)
        if not pending:
            return
        segments = ringbuffer.list_segments(self.seg_dir)
        for swoop in pending:
            clip_from, clip_end = swoop.start - self.s.pre_seconds, swoop.end + self.s.post_seconds
            if not (final or any(seg.start > clip_end for seg in segments)):
                continue  # the post-roll isn't on disk yet
            clip = clip_start = thumbnail = still = night = None
            stamp = datetime.fromtimestamp(swoop.start, timezone.utc)
            rel = f"{stamp:%Y-%m-%d}/{stamp:%H%M%SZ}-swoop.jpg"
            try:
                usable = segments if self.recorder_done.is_set() else segments[:-1]
                clip, clip_start = self._write_clip(ringbuffer.covering(usable, clip_from, clip_end), swoop.start,
                                                    f"{stamp:%H%M%SZ}-swoop.mp4")
                frame = None
                if clip:
                    at, box = swoop.mid - clip_start, swoop.bbox
                    if (moment := clip_moment(str(self.data_dir / clip), at)) is not None:
                        at, box = moment  # the frame it shows best (the two streams aren't quite in step)
                    frame = frame_at(self.data_dir / clip, at)
                if frame is not None:
                    thumb = watermark(swoop_crop(frame, box), self.camera.short)
                    night = is_infrared(thumb)
                    for folder, img in (("media", thumb), ("stills", frame)):
                        out = self.data_dir / folder / self.camera.name / rel
                        out.parent.mkdir(parents=True, exist_ok=True)
                        if (jpeg := encode_still(img)) is not None:
                            out.write_bytes(jpeg)
                            if folder == "media":
                                thumbnail = str(out.relative_to(self.data_dir))
                            else:
                                still = str(out.relative_to(self.data_dir))
            except Exception:  # keep the swoop even if its media can't be written
                log.exception("%s: couldn't save media for a swoop", self.camera.name)
            self.store.add_swoop(self.camera.name, swoop.start, swoop.end, swoop.frames, clip=clip,
                                 clip_start=clip_start, thumbnail=thumbnail, still=still, night=night)
            with self.lock:
                self.pending_swoops.remove(swoop)

    # ---- housekeeping -------------------------------------------------------------

    def _housekeep(self) -> None:
        last_prune = 0.0
        while True:
            if self.camera.active and not self._active_now():
                for proc in list(self.procs):  # window closed mid-stream: end it so we pause
                    stop_process(proc)
            finished = self.recorder_done.is_set() and self.watcher_done.is_set()
            steps = [lambda: self.analyzer and self._schedule(finished),
                     lambda: self._finish_pending(final=finished),
                     lambda: self._finish_swoops(final=finished),
                     lambda: self._finish_visits(final=finished and self.analysis_finished.is_set())]
            if finished or time.monotonic() - last_prune >= PRUNE_EVERY:  # it reads every segment's time
                steps.append(self._prune)
                last_prune = time.monotonic()
            for step in steps:
                try:
                    step()
                except Exception:  # one failure must not stop this camera's housekeeping
                    log.exception("%s: housekeeping step failed", self.camera.name)
            if self.done:
                self.store.set_status(self.camera.name, "stopped", now=time.time())
                return
            time.sleep(0.5)

    # ---- detection ----------------------------------------------------------------

    def _schedule(self, finished: bool) -> None:
        """Send finished segments to the analyzer if they overlap motion or an open visit."""
        segments = ringbuffer.list_segments(self.seg_dir, after=self.considered_until)
        complete = segments if self.recorder_done.is_set() else segments[:-1]
        for seg in complete:
            if seg.start <= self.considered_until:
                continue
            self.considered_until = seg.start
            if self._needs_analysis(seg) and not self.stop.is_set():
                with self.lock:
                    self.queued[seg.path] = seg.start
                self.analyzer.submit(self, seg)
        if finished and not self.queued and not self.analysis_finished.is_set():
            with self.lock:
                closed = self.tracker.close_all()  # input is over: whatever is open has ended
            for visit in closed:
                self._visit_closed(visit)
            self.analysis_finished.set()

    def _needs_analysis(self, seg: ringbuffer.Segment, margin: float = 1.0) -> bool:
        """Does it overlap motion, or an open visit? An open visit only counts while analysis is keeping
        up: one that's open just because nothing has looked lately would otherwise queue all of the
        camera's footage, and that backlog would keep it open. Once the queue is worked off, it counts
        again, and the next frame analysed decides whether the animal is still here."""
        limit = max(OPEN_VISIT_LAG, 2 * self.s.visit_close_seconds)  # enough queued to see it leave
        with self.lock:
            oldest = next(iter(self.queued.values()), seg.start)  # queued in time order
            if self.tracker.open and seg.start - oldest <= limit:
                return True  # keep looking while an animal is here, moving or not
            spans = list(self.recent_windows) + ([(self.windows.open.start, float("inf"))] if self.windows.open else [])
        return any(seg.end >= start - margin and seg.start <= end + margin for start, end in spans)

    def frame_size(self, seg: ringbuffer.Segment) -> tuple[int, int]:
        if self._dims is None:
            info = probe_stream(Camera("segment", str(seg.path)))
            self._dims = (info.width, info.height)
        return self._dims

    def _visit_closed(self, visit: Visit) -> None:
        label = visit.label
        s = self.camera.settings_at(datetime.fromtimestamp(visit.start, self.tz))  # the rules when it arrived
        boxes = [d.box for _, dets in visit.log for d in dets]
        heads = getattr(getattr(getattr(self, "analyzer", None), "detector", None), "heads", None)  # live tag model (#206)
        # an exclusion zone (the owner's) always hides; the gate and the tag model never hide a visit
        # that set off an alert, so the alert's visit can always be found
        visit.suppressed = (in_zones(visit.key, boxes, self.camera.exclude, self.camera.roi)
                            or (None if visit.alerted else judge(visit.key, boxes, GateRules.of(s)))
                            or (heads.judge(visit.log) if heads is not None and not visit.alerted else None))
        log.info("%s: %s visit ended: %s (%.0f%% of votes), %.0fs, up to %d at once%s", self.camera.name,
                 visit.key, label.name, label.score * 100, visit.last_seen - visit.start, visit.max_count,
                 f"; hidden ({visit.suppressed})" if visit.suppressed else "")
        with self.lock:
            self.pending_visits.append(visit)

    def frame_time(self, t: float) -> float:
        """`t`, or a millisecond after the last frame's time if that was the same. Segments are named to
        the second and run a little over, so one's last frame and the next one's first can both come out
        at the same second; a visit's frames are told apart by their times."""
        if 0 <= self._last_frame_t - t < 0.01:
            t = self._last_frame_t + 0.001
        self._last_frame_t = t
        return t

    def _finish_visits(self, final: bool) -> None:
        with self.lock:
            pending = list(self.pending_visits)
        if not pending:
            return
        segments = ringbuffer.list_segments(self.seg_dir)
        for visit in pending:
            clip_from, clip_end = clip_window(visit, self.s.pre_seconds, self.s.post_seconds, self.s.max_clip_seconds)
            if not (final or any(seg.start > clip_end for seg in segments)):
                continue
            thumbnail = clip = still = clip_start = None
            if self._keeps_images(visit):
                rel = self._media_name(visit)
                name = rel.split("/")[-1][:-4]
                try:
                    thumbnail = self._write_thumbnail(visit, rel)
                    still = self._write_still(visit, rel)  # full-res frame aligned to the detection
                    usable = segments if self.recorder_done.is_set() else segments[:-1]
                    clip, clip_start = self._write_clip(ringbuffer.covering(usable, clip_from, clip_end),
                                                        visit.start, f"{name}.mp4")
                except Exception:  # keep the visit even if its media can't be written
                    log.exception("%s: couldn't save media for the %s visit", self.camera.name, visit.key)
            night = is_infrared(visit.thumbnail) if visit.thumbnail is not None and visit.thumbnail.size else None
            self.store.add_visit(visit, model=self.analyzer.model if self.analyzer else "",
                                 thumbnail=thumbnail, clip=clip, still=still, suppressed=visit.suppressed, night=night,
                                 roi=self.camera.roi,  # the crop its boxes are fractions of
                                 clip_start=clip_start)  # the clip's time zero, so boxes line up with it
            with self.lock:
                self.pending_visits.remove(visit)

    def _keeps_images(self, visit: Visit) -> bool:
        return visit.key != "person" or self.s.save_people_images

    @staticmethod
    def _media_name(visit: Visit) -> str:
        """Where a visit's thumbnail and still go, under media/ and stills/: fixed the first time it's
        asked, so the pictures saved while it's open and those saved at close are the same files."""
        if visit.media_name is None:
            stamp = datetime.fromtimestamp(visit.start, timezone.utc)
            visit.media_name = f"{stamp:%Y-%m-%d}/{stamp:%H%M%SZ}-{re.sub(r'[^a-z0-9]+', '-', visit.key)}.jpg"
        return visit.media_name

    def save_open_media(self, visit: Visit) -> None:
        """Save an open visit's best picture so far (its thumbnail and full frame) and point its row at
        them. Done on arrival and on each better frame, so a visit cut short by a restart or a crash
        still shows up in the grid with a picture (and the alert's "open the visit" has one)."""
        if visit.db_id is None or not self._keeps_images(visit):
            return
        try:
            rel = self._media_name(visit)
            self.store.set_open_media(visit.db_id, self._write_thumbnail(visit, rel), self._write_still(visit, rel))
        except Exception:  # a picture is a nicety here; the visit is saved again at close
            log.exception("%s: couldn't save pictures for the open %s visit", self.camera.name, visit.key)

    def _write_thumbnail(self, visit: Visit, rel: str) -> str | None:
        if visit.thumbnail is None or visit.thumbnail.size == 0:
            return None
        out = self.data_dir / "media" / self.camera.name / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        labelled = watermark(visit.thumbnail, self.camera.short)  # which camera this crop came from
        # imencode, not imwrite: SpeciesNet's yolov5 replaces cv2.imwrite with a 2-argument version.
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(labelled, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        out.write_bytes(jpeg.tobytes())
        return str(out.relative_to(self.data_dir))

    def _write_still(self, visit: Visit, rel: str) -> str | None:
        """Write the full frame captured at the best moment (see encode_still) to disk. None if the
        visit never got one; the web app then falls back to a clip-extracted frame."""
        if not visit.still_jpeg:
            return None
        out = self.data_dir / "stills" / self.camera.name / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(visit.still_jpeg)
        return str(out.relative_to(self.data_dir))

    def _finish_pending(self, final: bool) -> None:
        with self.lock:
            pending = list(self.pending)
        if not pending:
            return
        segments = ringbuffer.list_segments(self.seg_dir)
        for window in pending:
            clip_start = window.start - self.s.pre_seconds
            clip_end = min(window.last_motion + self.s.post_seconds, window.start + self.s.max_clip_seconds)
            # The post-roll is on disk once a later segment has started (or recording is over).
            if not (final or (self.analyzer and not self.s.training_capture)
                    or any(seg.start > clip_end for seg in segments)):
                continue
            if self.analyzer and not self.s.training_capture:
                clip = None  # with detection on, clips are kept for visits, not for raw motion
            else:
                usable = segments if self.recorder_done.is_set() else segments[:-1]
                clip, _ = self._write_clip(ringbuffer.covering(usable, clip_start, clip_end), window.start)
            self.store.add_window(self.camera.name, window.start, window.last_motion, window.peak,
                                  window.frames, clip)
            with self.lock:
                self.pending.remove(window)

    def _write_clip(self, segments: list[ringbuffer.Segment], start: float,
                    name: str | None = None) -> tuple[str | None, float | None]:
        """Join `segments` into a clip named for `start`; returns its path (relative to the data dir)
        and when its first frame was recorded, or (None, None) if there's no footage."""
        stamp = datetime.fromtimestamp(start, timezone.utc)
        if not segments:
            log.warning("%s: no recorded footage for %s", self.camera.name, stamp.isoformat(timespec="seconds"))
            return None, None
        out = self.data_dir / "clips" / self.camera.name / f"{stamp:%Y-%m-%d}" / (name or f"{stamp:%H%M%SZ}.mp4")
        try:
            zero = ringbuffer.assemble_clip(segments, out)
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as e:
            log.warning("%s: %s", self.camera.name, e)
            return None, None
        log.info("%s: clip %s (%d segments)", self.camera.name, out.relative_to(self.data_dir), len(segments))
        return str(out.relative_to(self.data_dir)), zero

    def _prune(self) -> None:
        keep = time.time() - self.s.pre_seconds - 2 * self.s.segment_seconds
        with self.lock:
            starts = [w.start for w in self.pending] + ([self.windows.open.start] if self.windows.open else [])
            starts += list(self.queued.values()) + [v.start for v in self.pending_visits]
            starts += [v.start for v in self.tracker.open.values()] + [s.start for s in self.pending_swoops]
        if starts:
            keep = min(keep, min(starts) - self.s.pre_seconds - self.s.segment_seconds)
        ringbuffer.prune(self.seg_dir, keep)


class _Scheduler:
    """The analyzer's work queue: per-camera FIFO sub-queues, drained highest-priority first.

    One shared GPU can't keep up with every camera at once, so under a backlog the order in which
    cameras are serviced matters. Each camera keeps its own FIFO queue (the visit tracker is fed in
    time order, so a camera's segments must never be reordered). Across cameras, the next segment
    taken is the oldest of the highest-priority non-empty camera; among equal priority, the camera
    served least recently (round-robin fairness, so a high-priority camera can't starve the rest).
    Priority is read live from each camera, so a `when:` schedule change takes effect immediately.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._q: dict[str, collections.deque[tuple[CameraWorker, ringbuffer.Segment]]] = {}
        self._served = 0  # monotonic tick, stamped on a camera each time it is served (for LRU ties)
        self._last_served: dict[str, int] = {}

    def put(self, worker: CameraWorker, seg: ringbuffer.Segment) -> None:
        with self._cv:
            self._q.setdefault(worker.camera.name, collections.deque()).append((worker, seg))
            self._cv.notify()

    def get(self, timeout: float) -> tuple[CameraWorker, ringbuffer.Segment] | None:
        """The next (worker, segment) to analyse, or None if nothing arrives within `timeout`."""
        with self._cv:
            deadline = time.monotonic() + timeout
            while True:
                item = self._take()
                if item is not None:
                    return item
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._cv.wait(remaining):
                    return None

    def _take(self) -> tuple[CameraWorker, ringbuffer.Segment] | None:
        best_cam, best_key = None, None
        for cam, dq in self._q.items():
            if not dq:
                continue
            # higher priority sorts first (negate); then least-recently-served (smaller tick) first
            key = (-dq[0][0].priority_now(), self._last_served.get(cam, 0))
            if best_key is None or key < best_key:
                best_cam, best_key = cam, key
        if best_cam is None:
            return None
        self._served += 1
        self._last_served[best_cam] = self._served
        return self._q[best_cam].popleft()

    def take_before(self, camera: str, cutoff: float) -> list[ringbuffer.Segment]:
        """Remove and return the camera's queued segments that ended before `cutoff`, oldest first."""
        taken = []
        with self._cv:
            dq = self._q.get(camera)
            while dq and dq[0][1].end < cutoff:
                taken.append(dq.popleft()[1])
        return taken

    def qsize(self) -> int:
        with self._cv:
            return sum(len(dq) for dq in self._q.values())

    def depth(self) -> dict[str, int]:
        """Per-camera backlog (non-empty cameras only), for the analysis-stats sample."""
        with self._cv:
            return {cam: len(dq) for cam, dq in self._q.items() if dq}


class Analyzer:
    """One detection model shared by every camera, fed finished segments through a queue.

    Each segment is decoded at one frame per `detect_every_seconds`; when the queue backs up
    (a slow machine, many busy cameras), only one frame per segment is analysed until it
    catches up (counted as thinned in the stats). A burst is absorbed rather than dropped: motion
    segments are retained and queued, worked off as the machine catches up in the quiet that follows (the ring buffer
    keeps their footage while they wait). The queue (`_Scheduler`) drains the highest-priority
    camera's backlog first (`priority`, settable by time of day) while keeping each camera in
    its own time order. Once a camera's oldest segment has been deferred past `max_defer_seconds`
    (sustained overload beyond what the machine can ever analyse), its backlog is dropped back to
    half that age at once and recorded as a blind spot. That leaves the camera an unbroken run of
    footage to analyse. Dropping only what had expired would leave the next segment about to expire
    too, and dropping one per turn (as it once did) could leave a camera unanalysed for hours. On
    stop, queued segments are dropped and open visits are closed as they are.
    """

    BACKLOG = 8  # queued segments beyond which analysis thins out
    SKIP_REPORT_EVERY = 60.0  # seconds between overload warnings
    STATS_EVERY = 60.0  # seconds between analysis-stats samples (throughput / backlog / loss)

    def __init__(self, detector: Detector, stop: threading.Event, store: Store | None = None):
        self.detector = detector
        self.stop = stop
        self.store = store
        self.sched = _Scheduler()  # per-camera FIFO sub-queues, drained highest-priority first
        self.thread = threading.Thread(target=self._run, name="analyzer", daemon=True)
        self._behind = False
        self._skipped: dict[str, float] = defaultdict(float)  # seconds skipped per camera since the last report
        self._last_report = 0.0
        self._zoned: dict[str, int] = defaultdict(int)  # detections dropped in "ignore" zones since the last report
        self._last_zoned_report = 0.0
        # analysis-stats counters for the current interval, per camera (written only from the
        # analyzer thread). The aggregate written to analysis_stats is the sum/max across cameras.
        self._analyzed: dict[str, int] = defaultdict(int)
        self._dropped: dict[str, int] = defaultdict(int)
        self._thinned: dict[str, int] = defaultdict(int)  # segments analysed at one frame (behind)
        self._infer_seconds: dict[str, float] = defaultdict(float)
        self._max_lag: dict[str, float] = defaultdict(float)
        self._last_stats = 0.0
        self.alerter: Alerter | None = None  # set by main() when alerts are configured

    @property
    def model(self) -> str:
        return self.detector.model

    def submit(self, worker: CameraWorker, seg: ringbuffer.Segment) -> None:
        self.sched.put(worker, seg)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        while True:
            self._flush_stats()
            item = self.sched.get(timeout=0.5)
            if item is None:
                if self.stop.is_set():
                    self._flush_stats(force=True)
                    return
                continue
            worker, seg = item
            taken = [seg]
            try:
                now = time.time()
                if self.stop.is_set():
                    pass
                elif now - seg.end > worker.s.max_defer_seconds:
                    taken += self.sched.take_before(worker.camera.name, now - worker.s.max_defer_seconds / 2)
                    self._skip(worker, taken)
                else:
                    cam = worker.camera.name
                    lag = time.time() - seg.end
                    started = time.perf_counter()
                    frames = self._analyze(worker, seg)
                    self._infer_seconds[cam] += time.perf_counter() - started
                    self._analyzed[cam] += frames or 0  # frames (inferences) run, not segments
                    self._max_lag[cam] = max(self._max_lag[cam], lag)
            except Exception as e:  # a bad segment or a model error must not stop the monitor
                log.warning("%s: analysis failed for %s: %s", worker.camera.name, seg.path.name, e)
            finally:
                with worker.lock:
                    for s in taken:
                        worker.queued.pop(s.path, None)

    def _flush_stats(self, force: bool = False) -> None:
        """Write one analysis-stats sample per STATS_EVERY (throughput, backlog, thinning, loss), then reset."""
        now = time.time()
        if self._last_stats == 0.0:  # first tick: set the baseline, don't write an empty interval
            self._last_stats = now
            return
        if self.store is None or (not force and now - self._last_stats < self.STATS_EVERY):
            return
        depth = self.sched.depth()  # per-camera backlog: segments waiting, by camera
        cams = (set(self._analyzed) | set(self._dropped) | set(self._thinned) | set(self._infer_seconds)
                | set(self._max_lag) | set(depth))
        self.store.add_analysis_stats(now, sum(depth.values()), max(self._max_lag.values(), default=0.0),
                                      sum(self._analyzed.values()), sum(self._dropped.values()),
                                      sum(self._infer_seconds.values()), sum(self._thinned.values()))
        self.store.add_camera_stats(now, [(c, depth.get(c, 0), self._max_lag[c], self._analyzed[c],
                                           self._dropped[c], self._infer_seconds[c], self._thinned[c])
                                          for c in sorted(cams)])
        self._analyzed.clear()
        self._dropped.clear()
        self._thinned.clear()
        self._infer_seconds.clear()
        self._max_lag.clear()
        self._last_stats = now

    ZONED_REPORT_EVERY = 600.0  # seconds between "dropped in exclusion zones" log lines

    def _note_zoned(self, camera: str, n: int) -> None:
        """Count detections dropped in "ignore" exclusion zones (see zone_drop), and log a
        periodic per-camera tally so the drops stay visible."""
        self._zoned[camera] += n
        now = time.time()
        if self._zoned and now - self._last_zoned_report >= self.ZONED_REPORT_EVERY:
            if any(self._zoned.values()):
                log.info("exclusion zones dropped %s", ", ".join(f"{n} on {c}" for c, n in self._zoned.items() if n))
            self._zoned.clear()
            self._last_zoned_report = now

    def _skip(self, worker: CameraWorker, segs: list[ringbuffer.Segment]) -> None:
        """Deferred too long and still not reached: drop them (in time order), but record the blind
        spots, a run of touching segments as one."""
        spans: list[list[float]] = []
        for seg in segs:
            if spans and seg.start <= spans[-1][1] + 1.0:  # as close as add_skipped counts as touching
                spans[-1][1] = max(spans[-1][1], seg.end)
            else:
                spans.append([seg.start, seg.end])
        self._dropped[worker.camera.name] += len(segs)
        self._skipped[worker.camera.name] += sum(seg.end - seg.start for seg in segs)
        for start, end in spans:
            worker.store.add_skipped(worker.camera.name, start, end)
        now = time.time()
        if now - self._last_report >= self.SKIP_REPORT_EVERY:
            log.warning("analysis overloaded: dropped %s after deferring past %.0fs; sustained motion beyond what "
                        "this machine can analyse", ", ".join(f"{s:.0f}s on {c}" for c, s in self._skipped.items()),
                        worker.s.max_defer_seconds)
            self._skipped.clear()
            self._last_report = now

    def _analyze(self, worker: CameraWorker, seg: ringbuffer.Segment) -> None:
        s = worker.camera.settings_at(datetime.now(worker.tz))  # base settings + any time-of-day overrides
        wide = "wide_view" in worker.camera.tags
        tiles = (s.tile_rows or (2 if wide else 1), s.tile_cols or (2 if wide else 1))
        behind = self.sched.qsize() > self.BACKLOG
        if behind != self._behind:
            self._behind = behind
            log.warning("analysis is %s", "falling behind: one frame per segment until it catches up"
                        if behind else "caught up")
        if behind:
            self._thinned[worker.camera.name] += 1
        every = max(seg.end - seg.start, s.segment_seconds) if behind else s.detect_every_seconds
        native_w, native_h = worker.frame_size(seg)
        # Full frames are decoded once; the detector's input is cut from each in-process, and the very
        # same full frame becomes the visit's still. (Re-seeking the segment for the still drifted: its
        # timestamps don't start at 0, so a seek past the first frame found nothing, leaving a stale or
        # missing still that the boxes didn't line up with.)
        crop = scale = None
        width, height = native_w, native_h  # the detector's input size (post-crop, post-scale)
        if (roi := worker.camera.roi):  # analyse only this region; boxes stay fractions of the crop
            x, y, rw, rh = roi
            width, height = (int(rw * native_w) // 2) * 2, (int(rh * native_h) // 2) * 2
            crop = (int(x * native_w), int(y * native_h), width, height)
        if s.analysis_width and s.analysis_width < width:  # scale down for lighter inference
            scaled = s.analysis_width - (s.analysis_width % 2)
            height = max(2, round(height * scaled / width / 2) * 2)
            width = scaled
            scale = (width, height)
        proc = subprocess.run(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(seg.path),
             "-vf", f"fps=1/{every},scale={native_w}:{native_h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=60,
        )
        size = native_w * native_h * 3
        for i in range(len(proc.stdout) // size):
            if self.stop.is_set():
                return i  # frames analysed before the stop
            full = np.frombuffer(proc.stdout[i * size:(i + 1) * size], np.uint8).reshape(native_h, native_w, 3)
            frame = analysis_frame(full, crop, scale)
            t = worker.frame_time(seg.start + i * every)
            in_zone, zoned = zone_drop(worker.camera), [0]

            def drop(box, test=in_zone):  # counts each box it drops, whichever layer drops it
                hit = test(box)
                zoned[0] += hit
                return hit
            extra = {"drop": drop} if in_zone else {}  # only for cameras with "ignore" zones
            detections = self.detector.analyze(frame, tiles=tiles,
                                               min_conf=s.min_box_conf, max_boxes=s.max_boxes,
                                               vehicles=s.detect_vehicles, **extra)
            if in_zone:  # the detector drops these before classifying; this backstop keeps any detector honest
                detections = [d for d in detections if not drop(d.box)]
                self._note_zoned(worker.camera.name, zoned[0])
            detections, learned = worker.scenery.filter(t, detections, frame)
            for spot in learned:
                log.info("%s: learned scenery at x=%.2f y=%.2f (%.0f%% x %.0f%% of the frame): a \"%s\" that "
                         "keeps appearing in exactly the same place; ignoring it from now on",
                         worker.camera.name, spot.x, spot.y, spot.w * 100, spot.h * 100, spot.kind)
            with worker.lock:
                before = set(worker.tracker.open)
                closed = worker.tracker.feed(t, detections, frame)
                still_open = dict(worker.tracker.open)
                placed = dict(worker.tracker.placed)
            if any(visit.best_t == t for visit in still_open.values()):  # a new best: keep this exact frame
                jpeg = encode_still(full)
                for visit in still_open.values():
                    if visit.best_t == t:
                        visit.still_jpeg = jpeg
            for key, visit in sorted(still_open.items()):
                if visit.db_id is None:  # arrived (or took over an unidentified visit's row)
                    if key not in before:
                        log.info("%s: %s arrived", worker.camera.name, key)
                    visit.db_id = worker.store.open_visit(visit, model=self.model, roi=worker.camera.roi)
                    worker.save_open_media(visit)
                elif visit.last_seen == t:
                    worker.store.update_open_visit(visit)
                    if visit.best_t == t:  # a better picture than the one saved
                        worker.save_open_media(visit)
            if self.alerter is not None:  # after the visits have rows, so an alert can link to its visit
                self._alert(worker.camera, t, full, detections, still_open, worker.data_dir, placed, worker.store)
            for visit in closed:
                worker._visit_closed(visit)
        return len(proc.stdout) // size  # frames (inferences) run on this segment

    def _alert(self, camera: Camera, t: float, full: np.ndarray, detections, still_open: dict,
               data_dir: Path | None = None, placed: dict | None = None, store: Store | None = None) -> None:
        """Real-time alerts for this frame: anything in an alert area, whatever it's labelled, and
        any open visit of a high-priority species. Each carries this frame (a close-up of the box
        that set it off) and the visit it belongs to: the one the tracker filed the box in (`placed`,
        id(detection) -> visit key; a box's own key if missing). The pictures are made only if it's
        sent. A sent alert's frame is kept, unboxed (alerts.alert_frame), so its link opens this
        moment, and its visit is marked `alerted`, so it stays shown."""
        placed = placed or {}

        def key_of(d):
            return placed.get(id(d), d.key)

        def ids(key):
            visit = still_open.get(key)
            return visit.db_id if visit is not None else None

        def mark(key, sent, kind, name, label, visit):
            if sent and key in still_open:
                still_open[key].alerted = True
            if sent and store is not None:
                try:
                    store.add_alert(t, camera.name, kind, name, label, visit)
                except Exception:  # the record is for the Alerts page; never let it stop analysis
                    log.exception("couldn't record the alert for visit %s", visit)

        def photo(box, visit):
            if data_dir is not None and visit is not None:
                try:
                    jpeg = encode_still(full)
                    if jpeg:
                        path = alert_frame(data_dir, visit, iso(t))
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(jpeg)
                except OSError:
                    log.exception("couldn't keep the alert frame for visit %s", visit)
            return alert_photo(full, box)

        for area, d in alert_hits(camera, detections):
            key = key_of(d)
            box, vid = frame_box(camera, d.box), ids(key)
            mark(key, self.alerter.maybe_area_alert(camera.name, area.name, d.label.name, t,
                                                    photo=lambda b=box, v=vid: photo(b, v), visit=vid),
                 "area", area.name, d.label.name, vid)
        for key in sorted(still_open):  # the species alert: its biggest box in this frame, if any
            mine = [d for d in detections if key_of(d) == key]
            biggest = max(mine, key=lambda d: d.box.w * d.box.h) if mine else None
            box = frame_box(camera, biggest.box) if biggest else None
            vid = ids(key)
            mark(key, self.alerter.maybe_alert(camera.name, key, t, photo=lambda b=box, v=vid: photo(b, v), visit=vid),
                 "species", key, biggest.label.name if biggest else key, vid)


def backfill_night(store: Store, data_dir: Path, stop: threading.Event | None = None) -> int:
    """Record day/night for visits logged before it was, from their saved thumbnails (view.is_infrared):
    a few milliseconds each, newest first, in batches. Returns how many were filled in."""
    done = 0
    while not (stop and stop.is_set()):
        todo = store.visits_without_night()
        if not todo:
            break
        flags = []
        for vid, thumb in todo:
            img = cv2.imread(str(data_dir / thumb))
            flags.append((vid, None if img is None else is_infrared(img)))
        store.set_night(flags)
        done += len(flags)
    if done:
        log.info("recorded day/night for %d earlier visits", done)
    return done


class Monitor:
    def __init__(self, cameras: list[Camera], data_dir: Path, detector: Detector | None = None,
                 tz: tzinfo | None = None):
        self.data_dir = data_dir
        self.store = Store(data_dir / "monitor.db")
        self.stop = threading.Event()
        self.workers = [CameraWorker(c, data_dir, self.store, self.stop, tz) for c in cameras]
        self.analyzer = Analyzer(detector, self.stop, self.store) if detector else None
        for w in self.workers:
            w.analyzer = self.analyzer
        self._hours_seen = self._hours_stamp()

    def _hours_stamp(self) -> int:
        try:
            return (self.data_dir / HOURS_FILE).stat().st_mtime_ns
        except OSError:
            return 0

    def refresh_hours(self) -> None:
        """Take on recording times saved on the dashboard since the last look (hours.py). Each worker
        checks its camera's window all the time, so it pauses or starts by itself. A file that can't
        be read changes nothing."""
        if (stamp := self._hours_stamp()) == self._hours_seen:
            return
        self._hours_seen = stamp
        try:
            hours = load_hours(self.data_dir)
        except ConfigError as e:
            log.error("camera times not changed: %s", e)
            return
        for w in self.workers:
            h = hours.get(w.camera.name)
            if h is not None and h.active != w.camera.active:
                log.info("%s: now records %s (was %s)", w.camera.name, h.active or "all day", w.camera.active or "all day")
                w.camera = replace(w.camera, active=h.active)

    def run(self, duration: float | None = None) -> None:
        """Watch until stopped, until `duration` seconds pass, or until every file source ends."""
        if self.analyzer:
            self.analyzer.start()
        for w in self.workers:
            w.start()
        threading.Thread(target=backfill_night, args=(self.store, self.data_dir, self.stop), name="night-backfill",
                         daemon=True).start()
        deadline = time.monotonic() + duration if duration else None
        while not all(w.done for w in self.workers):
            self.refresh_hours()
            if self.stop.wait(0.5) or deadline and time.monotonic() >= deadline:
                break
        self.stop.set()
        # Let every camera finish: close its open visits, write their thumbnails and clips, and
        # store them. Only then close the store; a visit still unsaved at the deadline is named.
        finish_by = time.monotonic() + SHUTDOWN_SECONDS
        while not all(w.done for w in self.workers) and time.monotonic() < finish_by:
            time.sleep(0.5)
        for w in self.workers:
            w.join(timeout=5)
            for visit in w.pending_visits:
                log.warning("%s: shutting down before the %s visit from %s was saved", w.camera.name, visit.key,
                            datetime.fromtimestamp(visit.start, timezone.utc).isoformat(timespec="seconds"))
        if self.analyzer:
            self.analyzer.thread.join(timeout=30)
        self.store.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="camera-monitor", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=default_config_path(),
                        help="camera YAML (default: $CAMERA_MCP_CONFIG, else cameras.yaml at the repo root)")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir(),
                        help="where the buffer, clips and monitor.db go (default: $CAMERA_MCP_DATA, else data/)")
    parser.add_argument("--camera", action="append", default=[], metavar="NAME",
                        help="watch only this camera (repeatable; names match loosely)")
    parser.add_argument("--duration", type=float, help="stop after this many seconds")
    parser.add_argument("--detector", choices=("auto", "speciesnet", "none"), default="auto",
                        help="what identifies animals in motion: SpeciesNet if installed (auto, the default),"
                             " or none (motion and clips only)")
    parser.add_argument("--reset-view", action="append", default=[], metavar="NAME",
                        help="after re-aiming a camera on purpose: forget its reference view and learned"
                             " scenery, then exit (repeatable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        cameras = apply_hours(load_cameras(args.config, zones=args.data_dir / "zones.json"), args.data_dir)
    except ConfigError as e:
        print(f"camera-monitor: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    if args.reset_view:
        for name in args.reset_view:
            cam = find_camera(cameras, name)
            if cam is None:
                print(f"camera-monitor: unknown camera {name}", file=sys.stderr)
                raise SystemExit(2)
            removed = ViewCheck(args.data_dir / "views", cam.name).reset()
            spots = Scenery(args.data_dir / "scenery" / f"{cam.name}.json").reset()
            print(f"{cam.name}: {'reference view forgotten' if removed else 'no reference view yet'};"
                  f" a new one is taken on the next check. Learned scenery forgotten ({spots} spot(s)).")
        return
    chosen = [c for c in cameras.values() if c.enabled]
    if args.camera:
        found = {name: find_camera(cameras, name) for name in args.camera}
        if missing := [n for n, c in found.items() if c is None]:
            print(f"camera-monitor: unknown camera {', '.join(missing)}", file=sys.stderr)
            raise SystemExit(2)
        chosen = list({c.name: c for c in found.values()}.values())
    detector = None
    if args.detector != "none":
        if available():
            site = load_site(args.config)
            heads = None
            if site.tagmodel_live:  # the tag model's heads, live (#206)
                from camera_mcp.liveheads import LiveHeads
                heads = LiveHeads(args.data_dir, group_p=site.tagmodel_group_p, false_p=site.tagmodel_false_p)
                log.info("tag model heads on: naming boxes when %.0f%% sure, hiding visits when %.0f%% sure"
                         " there was no animal", site.tagmodel_group_p * 100, site.tagmodel_false_p * 100)
            detector = SpeciesNetDetector(site, heads=heads)
        elif args.detector == "speciesnet":
            print("camera-monitor: SpeciesNet isn't installed: pip install 'camera-mcp[detect]'", file=sys.stderr)
            raise SystemExit(2)
        else:
            log.info("SpeciesNet isn't installed: watching for motion only")
    site = load_site(args.config)
    monitor = Monitor(chosen, args.data_dir, detector, tz=site.tz())
    areas = [f"{c.name}: {a.name}" for c in chosen for a in c.alert if not a.off]
    from camera_mcp.alertrules import load_species_alerts
    species = [r for r in load_species_alerts(args.data_dir, site.alert_species) if not r.off]
    if monitor.analyzer is not None and (species or areas):  # real-time alerts (email, push)
        from camera_mcp.mailer import alert_recipient, email_settings, web_url
        from camera_mcp.push import push_settings
        alerter = Alerter(species, email_settings(), alert_recipient(), site.tz(), web_url(),
                          push=push_settings())
        monitor.analyzer.alerter = alerter
        what = ", ".join([*(r.name + (f" ({'/'.join(r.cameras)})" if r.cameras else "") for r in species),
                          *(f"alert area {a}" for a in areas)])
        if alerter.active:
            to = [*([alerter.recipient] if alerter.emails else []), *(["ntfy push"] if alerter.push else [])]
            log.info("alerts on for %s -> %s", what, ", ".join(to))  # not the topic: it's the secret
        else:
            log.warning("alerts set (%s) but inactive (no mail settings with SMS_ALERT_TO, and no NTFY_TOPIC)", what)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: monitor.stop.set())
    log.info("watching %s; data in %s", ", ".join(c.name for c in chosen), args.data_dir)
    monitor.run(args.duration)


if __name__ == "__main__":
    main()
