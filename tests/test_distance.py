import math

import numpy as np
import pytest

from zelta.config import CameraConfig
from zelta.distance import GroundDistance, tilt_from_accelerometer
from scenes import scene


@pytest.mark.parametrize("distance", [1.0, 1.5, 2.0, 3.0, 5.0])
@pytest.mark.parametrize("pitch, roll", [(5, 0), (15, 0), (15, 12), (0, -10)])
def test_matches_drawn_scene(distance, pitch, roll):
    _, mask = scene(distance, pitch, roll, size=(360, 640))
    result = GroundDistance(CameraConfig()).measure(mask > 0, pitch, roll)
    assert result.nearest_m <= distance
    if not result.cut_off:
        assert result.distance_m == pytest.approx(distance, rel=0.06)


def test_known_angle_by_hand():
    # A level camera with a 90 degree view, 100 px wide: focal length 50 px.
    # The row 25 px below centre looks down by atan(0.5), so 0.5 m high sees 1 m ahead.
    camera = CameraConfig(hfov_deg=90, pitch_deg=0)
    ground = GroundDistance(camera).ground_map((101, 100), 0, 0, 0.5)
    assert ground[75, 49] == pytest.approx(1.0, abs=0.01)
    assert math.isinf(ground[10, 50])


def test_water_at_frame_bottom_counts_as_at_the_feet():
    mask = np.zeros((90, 160), bool)
    mask[60:] = True
    result = GroundDistance(CameraConfig()).measure(mask)
    assert result.cut_off and result.nearest_m == 0


def test_water_above_horizon_has_no_distance():
    mask = np.zeros((90, 160), bool)
    mask[:5] = True
    result = GroundDistance(CameraConfig()).measure(mask)
    assert result.seen and result.distance_m is None and result.nearest_m is None


def test_calibration_scales_with_frame_size():
    f = 640 / math.tan(math.radians(35))
    calibrated = CameraConfig(hfov_deg=None, fx=f, fy=f, cx=640, cy=360, calib_width=1280, calib_height=720,
                              distortion=[0.0] * 5)
    _, mask = scene(2.0, size=(180, 320))
    a = GroundDistance(calibrated).measure(mask > 0).distance_m
    assert a == pytest.approx(GroundDistance(CameraConfig()).measure(mask > 0).distance_m, rel=1e-4)


def test_accelerometer_tilt():
    assert tilt_from_accelerometer(0, -9.81, 0) == pytest.approx((0, 0))
    p, r = math.radians(20), math.radians(-7)
    down = (math.sin(r) * math.cos(p), math.cos(r) * math.cos(p), math.sin(p))
    assert tilt_from_accelerometer(*(-9.81 * d for d in down)) == pytest.approx((20, -7))
