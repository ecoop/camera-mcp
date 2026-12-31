# Copyright (c) 2026 Eric Cooper.
"""A box's outline never covers what's in the box."""

import cv2
import numpy as np
import pytest

from camera_mcp.draw import outline
from camera_mcp.monitor import alert_photo
from camera_mcp.web.media import draw_boxes

RED = (0, 0, 255)


@pytest.mark.parametrize("thick", [1, 2, 4, 9])
def test_the_line_is_all_outside_the_box_at_any_thickness(thick):
    img = np.zeros((100, 200, 3), np.uint8)
    outline(img, (50, 30, 80, 60), RED, thick)
    drawn = img[..., 2] > 0
    assert not drawn[30:60, 50:80].any()  # every pixel of the box is as it was
    want = np.zeros_like(drawn)
    want[30 - thick:60 + thick, 50 - thick:80 + thick] = True
    want[30:60, 50:80] = False
    assert (drawn == want).all()


def test_at_the_pictures_edge_the_line_stays_in_view():
    img = np.zeros((100, 200, 3), np.uint8)
    outline(img, (0, 40, 200, 100), RED, 4)
    drawn = img[..., 2] > 0
    assert drawn[36:, :4].all() and drawn[36:, -4:].all() and drawn[-4:].all() and drawn[36:40].all()
    assert not drawn[40:96, 4:196].any() and not drawn[:36].any()


def test_the_full_res_image_and_the_alert_photo_leave_the_box_clear():
    still = np.full((1440, 2560, 3), 128, np.uint8)
    box = (0.5, 0.5, 0.02, 0.03)  # a small far-off bird: 51x43 pixels
    inside = (slice(724, 758), slice(1284, 1326))  # a few pixels in, clear of JPEG ringing
    _, jpeg = cv2.imencode(".jpg", still)
    boxed = cv2.imdecode(np.frombuffer(draw_boxes(jpeg.tobytes(), [dict(zip("xywh", box))]), np.uint8), 1)
    _, whole = alert_photo(still, box)
    for img in (boxed, cv2.imdecode(np.frombuffer(whole, np.uint8), 1)):
        assert abs(img[inside].astype(int) - 128).max() < 25
        assert img[740, 1278][2] > 180  # and the line is there, just outside
