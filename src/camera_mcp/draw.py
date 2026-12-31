# Copyright (c) 2026 Eric Cooper.
"""Drawing a detection's box on a picture without covering what's in it."""

from __future__ import annotations

import numpy as np


def outline(img: np.ndarray, box: tuple[int, int, int, int], colour: tuple[int, int, int], thick: int) -> None:
    """Outline `box` (x0, y0, x1, y1 in pixels; x1 and y1 just past it) on `img`, in place. The line lies
    wholly outside the box, however thick, so a small bird isn't hidden by its own outline. Only where
    the box reaches the picture's edge does the line come inside, to stay visible."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    left, top = max(0, x0 - thick), max(0, y0 - thick)
    right, bottom = min(w, x1 + thick), min(h, y1 + thick)
    img[top:top + thick, left:right] = colour
    img[max(0, bottom - thick):bottom, left:right] = colour
    img[top:bottom, left:left + thick] = colour
    img[top:bottom, max(0, right - thick):right] = colour
