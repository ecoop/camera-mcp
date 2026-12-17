# Copyright (c) 2026 Eric Cooper.
"""Swoops: a big patch crossing the frame fast is caught on the motion stream; swaying, creeping
and whole-frame changes are not."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from camera_mcp.config import MonitorSettings
from camera_mcp.motion import MotionDetector
from camera_mcp.swoop import SwoopDetector

W, H, FPS = 320, 180, 5.0
S = replace(MonitorSettings(), swoop=True)


def frames(positions, size=24, bg=100, fg=220):
    """A still background, then one frame per (x, y) pixel position with a bright square there
    (None: an empty frame); the first two frames prime the background."""
    still = np.full((H, W), bg, np.uint8)
    out = [still, still]
    for pos in positions:
        f = still.copy()
        if pos == "all":
            f[:] = fg
        elif pos is not None:
            x, y = pos
            f[y:y + size, x:x + size] = fg
        out.append(f)
    return out


def run(seq, settings=S, ignore=()):
    motion, swoops, found = MotionDetector(settings), SwoopDetector(settings, ignore=ignore), []
    for i, f in enumerate(seq):
        motion.update(f)
        if (s := swoops.update(1000 + i / FPS, motion.raw)) is not None:
            found.append(s)
    if (s := swoops.flush()) is not None:  # the stream ended mid-crossing
        found.append(s)
    return found


def test_a_fast_crossing_is_a_swoop():
    # a 24-px bird crossing two thirds of the frame in 0.8 s (5 frames)
    found = run(frames([(20 + 50 * i, 40 + 15 * i) for i in range(5)]))
    assert len(found) == 1
    s = found[0]
    assert s.travel >= 0.6 and s.frames >= 3 and s.end - s.start <= 1.5
    x, y, w, h = s.bbox
    assert x < 0.15 and x + w > 0.7 and 0 < s.peak < 0.02  # where it went, and how big it was


def test_one_crossing_is_one_swoop_even_if_it_keeps_going():
    assert len(run(frames([(10 + 30 * i, 80) for i in range(10)]))) == 1


def test_it_is_reported_once_it_leaves_and_covers_the_whole_crossing():
    seq = frames([(20 + 50 * i, 40) for i in range(6)] + [None] * 4)  # crosses, then the frame is empty
    motion, swoops, got = MotionDetector(S), SwoopDetector(S), []
    for i, f in enumerate(seq):
        motion.update(f)
        if (s := swoops.update(1000 + i / FPS, motion.raw)) is not None:
            got.append((i, s))
    assert len(got) == 1 and got[0][0] >= 8  # after it's gone, not as soon as it qualified
    assert got[0][1].frames == 6 and got[0][1].travel > 0.75


def test_swaying_back_and_forth_is_not_a_swoop():
    # a branch tip swinging 60 px either way: big, quick, but it goes nowhere
    assert run(frames([(100 + (60 if i % 2 else 0), 60) for i in range(10)])) == []


def test_a_slow_walk_across_is_not_a_swoop():
    # the same distance as the crossing above, but over 5 s (a cat strolling past)
    assert run(frames([(20 + 10 * i, 60) for i in range(25)])) == []


def test_too_small_and_too_large_changes_are_left_out():
    assert run(frames([(20 + 50 * i, 40) for i in range(5)], size=4)) == []  # a moth near the lens
    assert run(frames(["all"] * 5)) == []  # the light switching to infrared


def test_a_lighting_change_and_a_long_thin_patch_are_not_swoops():
    still = np.full((H, W), 100, np.uint8)
    lit = still.copy()
    lit[:, :120] = 200  # a porch light: a third of the frame brightens at once...
    crossing = [(20 + 50 * i, 100) for i in range(5)]
    seq = [still, still, lit] + frames(crossing)[2:]  # ...and the same moment, something crosses
    for i in range(3, len(seq)):
        seq[i] = np.where(lit > 100, lit, seq[i])
    assert run(seq) == []  # within the hold after a lighting change: not tracked
    long_thin = [np.full((H, W), 100, np.uint8)] * 2
    for i in range(6):  # a 160 x 4 bright band sliding along: far, fast, straight, and a wire
        f = np.full((H, W), 100, np.uint8)
        f[60 + 2 * i:64 + 2 * i, 10 + 25 * i:170 + 25 * i] = 220
        long_thin.append(f)
    assert run(long_thin) == []


def test_a_motion_mask_hides_its_part_of_the_frame():
    path = [(20 + 50 * i, 40) for i in range(5)]
    assert len(run(frames(path))) == 1
    assert run(frames(path), ignore=((0.0, 0.0, 1.0, 0.5),)) == []  # the whole path is under the mask


def test_settings_tune_it():
    path = frames([(20 + 25 * i, 60) for i in range(5)])  # 100 px in 0.8 s: about 0.31 frame widths
    assert len(run(path)) == 1
    assert run(path, replace(S, swoop_min_travel=0.5)) == []
    assert run(path, replace(S, swoop_min_frames=6)) == []
