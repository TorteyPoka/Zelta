import math

import numpy as np
import pytest

from notebook_code import Calibration, GroundDistance, LiveTilt, average_still, calibrate
from scenes import scene

SIZE = (720, 1280)


def mark(distance, pitch, height, hfov):
    """Pixel at which a point straight ahead on the ground appears, read off the drawn pool's near edge."""
    _, mask = scene(distance, pitch, 0, height, hfov, SIZE)
    column = np.flatnonzero(mask[:, SIZE[1] // 2])
    return SIZE[1] // 2, int(column.max()) + 1


@pytest.mark.parametrize("hfov, pitch, height", [(70, 15, 0.5), (55, 5, 0.45), (85, 25, 0.6), (70, -5, 0.5)])
def test_two_pictures_give_field_of_view_and_tilt(hfov, pitch, height):
    distance = 2.0
    result = calibrate((1280, 720), mark(distance, 0, 0.5, hfov), 0.5, mark(distance, pitch, height, hfov), height, distance)
    assert result.hfov_deg == pytest.approx(hfov, abs=0.6) and result.pitch_deg == pytest.approx(pitch, abs=0.3)
    # The calibrated camera then measures a pool at another distance.
    _, mask = scene(2.6, pitch, 0, height, hfov, SIZE)
    assert GroundDistance(result.camera()).measure(mask > 0).distance_m == pytest.approx(2.6, rel=0.05)


@pytest.mark.parametrize("change, words", [
    ({"level_mark": (640, 365)}, "clearly below"),
    ({"level_mark": (100, 600)}, "straight ahead"),
    ({"worn_mark": (640, 900)}, "outside"),
    ({"mark_distance_m": 0}, "positive"),
    ({"level_height_m": 5.0}, "unlikely"),
])
def test_bad_measurements_are_refused(change, words):
    good = dict(picture_size=(1280, 720), level_mark=(640, 660), level_height_m=0.5, worn_mark=(640, 450),
                worn_height_m=0.5, mark_distance_m=1.5)
    calibrate(**good)
    with pytest.raises(ValueError, match=words):
        calibrate(**{**good, **change})


def test_save_load_and_margin(tmp_path):
    fixed = Calibration(0.5, 15, 70)
    fixed.save(tmp_path / "c" / "calibration.json")
    assert Calibration.load(tmp_path / "c" / "calibration.json") == fixed
    sensor = Calibration(0.5, 15, 70, has_sensor=True)
    _, mask = scene(3.0, size=SIZE)
    near = [GroundDistance(c.camera()).measure(mask > 0).nearest_m for c in (fixed, sensor)]
    assert near[0] < near[1] < 3.0


def reading(pitch, roll=0.0, size=9.81):
    p, r = math.radians(pitch), math.radians(roll)
    return [-size * math.sin(r) * math.cos(p), -size * math.cos(r) * math.cos(p), -size * math.sin(p)]


def test_still_readings():
    noise = np.random.default_rng(0).normal(0, 0.05, (50, 3))
    assert average_still(np.array(reading(3)) + noise) == pytest.approx(reading(3), abs=0.05)
    with pytest.raises(ValueError, match="moved"):
        average_still([reading(a) for a in range(0, 40, 2)])
    with pytest.raises(ValueError, match="gravity"):
        average_still([reading(0, size=1.0)] * 20)


def test_live_tilt_is_measured_from_the_level_position():
    level = [reading(4, 2)] * 20        # the sensor sits slightly crooked in the case
    calibration = calibrate((1280, 720), (640, 660), 0.5, (640, 450), 0.5, 1.5, level)
    tilt = LiveTilt(calibration)
    assert tilt.at() is None
    tilt.update(reading(4, 2), now=0.0)
    assert tilt.read(0.1) == pytest.approx((0, 0), abs=0.01)
    assert tilt.read(1.0) is None       # the sensor went quiet


def test_live_tilt_follows_quick_leaning_through_shaking():
    """Lean from 0 to 30 degrees in 0.3 s while steps shake the accelerometer."""
    rng, tilt, step = np.random.default_rng(1), LiveTilt(Calibration(0.5, 15, 70, True)), 0.01
    for i in range(200):
        pitch = float(np.clip((i - 100) / 30, 0, 1)) * 30
        turning = 100 <= i < 130
        rate = (-math.radians(100) if turning else 0.0, 0.0, 0.0)      # leaning forward turns against x
        shake = rng.normal(0, 2.0, 3) if i > 50 else 0
        tilt.update(np.array(reading(pitch)) + shake, rate, now=i * step)
        if i in (130, 199):
            assert tilt.read(i * step)[0] == pytest.approx(pitch, abs=4)
