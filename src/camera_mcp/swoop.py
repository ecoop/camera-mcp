# Copyright (c) 2026 Eric Cooper.
"""Swoops: something big crossing the frame fast, caught on the motion stream alone.

A hawk swooping at a feeder is past in under a second, usually through open air the motion areas
don't cover, and the detector (about one frame a second, on a crop) rarely gets a usable look at it.
So the cheap motion stage, which sees every low-res frame, also tracks large patches of change over
the whole frame (motion masks still apply; motion areas don't). A patch that travels far, nearly in
a straight line, within a second or two is a swoop: the monitor saves a short clip of it, hidden
from the usual views, for a person to look at.

Swaying branches and flapping washing make big patches too, but they go back and forth and don't
get far; a porch light, the exposure settling at dusk or the switch to infrared changes much of the
frame at once and is skipped as a lighting change; a long thin patch (a clothesline lit by the
infrared) is left out by shape. What remains is worth a look, not proof of a hawk: tag the clip
with what it was.

Off unless a camera turns it on (`swoop: true` on the camera in cameras.yaml). To try settings on
footage first:

    python -m camera_mcp.swoop scan CLIP.mp4 [...] [--config cameras.yaml --camera backyard]
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

from camera_mcp.config import MonitorSettings
from camera_mcp.motion import keep_mask
from camera_mcp.zones import Shape

MAX_PATCHES = 8  # the largest patches tracked per frame; the rest are too small to matter
GAP_SECONDS = 0.5  # a track survives one missed frame (motion blur) at the default 5 frames a second
STRAIGHTNESS = 0.7  # how far it got / how far it went: a swoop goes somewhere, a branch sways back
LIGHTING = 0.08  # this share of the whole frame changing at once is the light changing (a porch light, the
LIGHTING_HOLD = 2.0  # exposure settling at dusk): stop tracking, and keep stopped this many seconds after
MAX_ASPECT = 4.0  # a patch longer than this many times its width is a wire or a branch, not a bird


@dataclass
class Swoop:
    start: float  # first and last frame of the crossing (epoch seconds)
    end: float
    travel: float  # how far it went, in frame widths
    frames: int  # motion frames it was seen in
    peak: float  # its largest patch, as a fraction of the frame
    bbox: tuple[float, float, float, float]  # everywhere it went, [x, y, w, h] fractions of the frame
    path: list[tuple[float, float]] = field(default_factory=list)  # its centre, frame by frame (fractions)

    @property
    def mid(self) -> float:
        return (self.start + self.end) / 2


@dataclass
class _Track:
    points: list[tuple[float, float, float, float, tuple[int, int, int, int]]]  # t, x, y (frame widths), area, bbox px
    since: float | None = None  # when the stretch that made it a swoop began (None: not a swoop yet)
    reported: bool = False


class SwoopDetector:
    """Feed it each motion frame's change mask (MotionDetector.raw); it returns a Swoop once a large
    patch has crossed the frame fast enough and the crossing is over (it went out of frame, stopped,
    or was lost), so the Swoop covers the whole crossing. Once per crossing."""

    def __init__(self, settings: MonitorSettings, ignore: tuple[Shape, ...] = ()):
        self.min_size = settings.swoop_min_size
        self.max_size = settings.swoop_max_size
        self.min_travel = settings.swoop_min_travel
        self.max_seconds = settings.swoop_max_seconds
        self.min_frames = max(2, settings.swoop_min_frames)
        self.cooldown = settings.swoop_cooldown_seconds
        self.ignore = ignore
        self.tracks: list[_Track] = []
        self.last_fired = -math.inf
        self._keep: np.ndarray | None = None
        self._size: tuple[int, int] | None = None
        self._dark_until = -math.inf  # lighting change: not tracking until then

    def update(self, t: float, mask: np.ndarray | None) -> Swoop | None:
        if mask is None:
            return None
        h, w = mask.shape
        if self._size != (h, w):
            self._size, self._keep, self.tracks = (h, w), keep_mask((h, w), self.ignore), []
        if mask.mean() >= LIGHTING:  # the light changed, not something moving
            self._dark_until, self.tracks = t + LIGHTING_HOLD, []
            return None
        if t < self._dark_until:
            return None
        if self._keep is not None:
            mask = mask * self._keep
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop lone pixels
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total = float(h * w)
        patches = []
        for i in range(1, count):
            area = stats[i, cv2.CC_STAT_AREA] / total
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if self.min_size <= area <= self.max_size and max(bw, bh) <= MAX_ASPECT * min(bw, bh):
                x, y = centroids[i]
                box = tuple(int(v) for v in stats[i, :4])
                patches.append((area, x / w, y / w, box))  # both in frame widths, so distance is true
        patches = sorted(patches, reverse=True)[:MAX_PATCHES]
        live = [tr for tr in self.tracks if t - tr.points[-1][0] <= GAP_SECONDS + 1e-6]
        extended: list[_Track] = []
        for area, x, y, box in patches:  # each patch extends the nearest live track, or starts one
            near = [tr for tr in live if tr not in extended]
            best = min(near, key=lambda tr: math.dist(tr.points[-1][1:3], (x, y)), default=None)
            if best is not None and math.dist(best.points[-1][1:3], (x, y)) <= 0.6:
                best.points.append((t, x, y, area, box))
                extended.append(best)
            else:
                tr = _Track([(t, x, y, area, box)])
                live.append(tr)
                extended.append(tr)
        for tr in extended:
            self._judge(tr)
        found = None
        for tr in self.tracks:  # a swoop whose track is lost (gone past one missed frame) is over: report it
            if tr.since is not None and not tr.reported and (tr not in live or t - tr.since > 2 * self.max_seconds):
                tr.reported = True
                found = found or self._swoop(tr, w, h)
        self.tracks = live
        return found

    def flush(self) -> Swoop | None:
        """At the end of the stream: a swoop still in progress, if any."""
        for tr in self.tracks:
            if tr.since is not None and not tr.reported and self._size:
                tr.reported = True
                return self._swoop(tr, self._size[1], self._size[0])
        return None

    def _judge(self, tr: _Track) -> None:
        """Mark the track a swoop once its last stretch went far enough, straight enough, fast enough."""
        if tr.since is not None:
            return
        t_end = tr.points[-1][0]
        pts = [p for p in tr.points if t_end - p[0] <= self.max_seconds + 1e-6]  # the last stretch only
        if len(pts) < self.min_frames:
            return
        net = math.dist(pts[0][1:3], pts[-1][1:3])
        path = sum(math.dist(a[1:3], b[1:3]) for a, b in zip(pts, pts[1:]))
        if net < self.min_travel or path <= 0 or net / path < STRAIGHTNESS:
            return
        if t_end - self.last_fired < self.cooldown:
            return
        tr.since = pts[0][0]
        self.last_fired = t_end

    def _swoop(self, tr: _Track, w: int, h: int) -> Swoop:
        pts = [p for p in tr.points if tr.since <= p[0] <= tr.since + 2 * self.max_seconds]
        t_end = pts[-1][0]
        net = math.dist(pts[0][1:3], pts[-1][1:3])
        x0 = min(p[4][0] for p in pts) / w
        y0 = min(p[4][1] for p in pts) / h
        x1 = max(p[4][0] + p[4][2] for p in pts) / w
        y1 = max(p[4][1] + p[4][3] for p in pts) / h
        return Swoop(start=pts[0][0], end=t_end, travel=round(net, 3), frames=len(pts),
                     peak=round(max(p[3] for p in pts), 4),
                     bbox=(round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)),
                     path=[(round(p[1], 4), round(p[2] * w / h, 4)) for p in pts])


def clip_moment(clip: str, around: float, within: float = 4.0, width: int = 320,
                fps: float = 10.0) -> tuple[float, tuple[float, float, float, float]] | None:
    """Where in a saved clip the swoop is easiest to see: (seconds into the clip, its patch as
    [x, y, w, h] fractions) for the frame, within `within` seconds of `around`, with the largest
    compact patch differing from the clip's typical (median) frame. The motion stream and the
    recording aren't exactly in step, so the moment is found in the clip itself rather than trusted
    from the clock. None if nothing stands out."""
    from camera_mcp.capture import FFMPEG
    probe = subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height", "-of", "csv=p=0", clip],
                           capture_output=True, text=True, timeout=30)
    try:
        vw, vh = (int(v) for v in probe.stdout.strip().split(",")[:2])
    except ValueError:
        return None
    height = max(2, round(width * vh / vw / 2) * 2)
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", clip, "-an",
                        "-vf", f"fps={fps},scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                       capture_output=True, timeout=60)
    n = len(r.stdout) // (width * height)
    if n < 3:
        return None
    frames = np.frombuffer(r.stdout[:n * width * height], np.uint8).reshape(n, height, width)
    typical = np.median(frames, axis=0).astype(np.uint8)
    best = None
    for i in range(n):
        t = i / fps
        if abs(t - around) > within:
            continue
        mask = (cv2.absdiff(cv2.GaussianBlur(frames[i], (5, 5), 0), cv2.GaussianBlur(typical, (5, 5), 0)) > 25)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for j in range(1, count):
            x, y, bw, bh, area = (int(v) for v in stats[j])
            compact = max(bw, bh) <= MAX_ASPECT * min(bw, bh) and area < 0.25 * width * height
            if compact and (best is None or area > best[0]):
                best = (area, t, (x / width, y / height, bw / width, bh / height))
    return None if best is None else (best[1], tuple(round(v, 4) for v in best[2]))


# ---- scan: try the detector on recorded footage --------------------------------------------------

def scan(path: str, settings: MonitorSettings, ignore: tuple[Shape, ...] = (), width: int = 320) -> list[Swoop]:
    """Run the motion stage over a video file the way the monitor does (low-res grey frames at
    motion_fps) and return the swoops it finds; times are seconds into the file."""
    from camera_mcp.capture import FFMPEG
    from camera_mcp.motion import MotionDetector
    probe = subprocess.run([FFMPEG.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=30)
    vw, vh = (int(v) for v in probe.stdout.strip().split(",")[:2])
    height = max(2, round(width * vh / vw / 2) * 2)
    proc = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", path, "-an",
                             "-vf", f"fps={settings.motion_fps},scale={width}:{height}",
                             "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    motion, swoops = MotionDetector(settings), SwoopDetector(settings, ignore=ignore)
    found, n = [], 0
    while len(buf := proc.stdout.read(width * height)) == width * height:
        t = n / settings.motion_fps
        n += 1
        motion.update(np.frombuffer(buf, np.uint8).reshape(height, width))
        if (s := swoops.update(t, motion.raw)) is not None:
            found.append(s)
    proc.wait()
    return found


def main(argv: list[str] | None = None) -> None:
    from dataclasses import replace

    from camera_mcp.config import ConfigError, default_config_path, find_camera, load_cameras
    ap = argparse.ArgumentParser(prog="python -m camera_mcp.swoop", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    sc = sub.add_parser("scan", help="find swoops in video files, to try settings before turning them on")
    sc.add_argument("files", nargs="+")
    sc.add_argument("--config", default=None, help="cameras.yaml, for a camera's settings and motion masks")
    sc.add_argument("--camera", default=None, help="use this camera's swoop settings and motion masks")
    for name in ("min_size", "max_size", "min_travel", "max_seconds", "cooldown_seconds"):
        sc.add_argument(f"--{name.replace('_', '-')}", type=float, default=None)
    sc.add_argument("--min-frames", type=int, default=None)
    args = ap.parse_args(argv)
    settings, ignore = MonitorSettings(), ()
    if args.camera:
        try:
            cam = find_camera(load_cameras(args.config or default_config_path(), require_login=False), args.camera)
        except ConfigError as e:
            sys.exit(str(e))
        if cam is None:
            sys.exit(f"no camera named {args.camera!r}")
        settings, ignore = cam.monitor, cam.motion_mask
    tunable = ("min_size", "max_size", "min_travel", "max_seconds", "cooldown_seconds", "min_frames")
    over = {f"swoop_{k}": v for k, v in vars(args).items() if k in tunable and v is not None}
    settings = replace(settings, **over)
    total = 0
    for f in args.files:
        for s in scan(f, settings, ignore):
            total += 1
            print(f"{f}\t{s.start:6.1f}s-{s.end:6.1f}s\ttravel {s.travel:.2f}\t{s.frames} frames\t"
                  f"peak {s.peak:.3f}\tbox {list(s.bbox)}")
    print(f"{total} swoop(s) in {len(args.files)} file(s)", file=sys.stderr)


if __name__ == "__main__":
    main()
