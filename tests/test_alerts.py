import numpy as np
import pytest

from zelta.alerts import AlertLogic, Level, frame_problem
from zelta.config import AlertConfig, DeviceConfig
from zelta.distance import WaterDistance

NONE = WaterDistance(False)


def at(metres):
    return WaterDistance(True, metres, metres)


def run(logic, items, start=0.0, step=0.1):
    return [logic.update(start + i * step, item) for i, item in enumerate(items)]


def test_two_metres_is_the_default_line():
    logic = AlertLogic(DeviceConfig.load("configs/device.yaml").alerts)
    assert logic.classify(at(2.0)) == Level.DANGER
    assert logic.classify(at(2.01)) == Level.WARNING
    assert logic.classify(WaterDistance(True)) == Level.WARNING     # distance unknown
    assert logic.classify(NONE) == Level.CLEAR


def test_warning_limit():
    logic = AlertLogic(AlertConfig(warning_distance_m=4))
    assert logic.classify(at(3.9)) == Level.WARNING and logic.classify(at(4.1)) == Level.CLEAR


def test_single_false_frame_is_ignored_but_two_raise():
    logic = AlertLogic(AlertConfig())
    assert run(logic, [NONE, NONE, at(1), NONE, NONE, NONE])[-1] == Level.CLEAR
    assert run(logic, [at(1), at(1)], start=1)[-1] == Level.DANGER


def test_flicker_does_not_drop_danger_and_it_lowers_after_hold():
    logic = AlertLogic(AlertConfig())
    run(logic, [at(1)] * 3)
    assert set(run(logic, [NONE] * 15, start=0.3)) == {Level.DANGER}
    assert run(logic, [NONE] * 10, start=1.8)[-1] == Level.CLEAR


def test_danger_steps_down_to_warning_when_water_is_farther():
    logic = AlertLogic(AlertConfig())
    run(logic, [at(1)] * 3)
    assert run(logic, [at(3)] * 30, start=0.3)[-1] == Level.WARNING


def test_blind_camera_is_a_fault_not_clear():
    logic = AlertLogic(AlertConfig())
    assert logic.update(0.0) == Level.FAULT
    assert run(logic, [NONE] * 3, start=0.1)[-1] == Level.CLEAR
    assert logic.update(0.4) == Level.CLEAR       # one dropped frame
    assert logic.update(0.9) == Level.FAULT
    assert run(logic, [NONE] * 3, start=1.0)[-1] == Level.CLEAR


def test_losing_sight_in_danger_stays_danger():
    logic = AlertLogic(AlertConfig())
    run(logic, [at(0.5)] * 3)
    assert run(logic, [None] * 100, start=0.3)[-1] == Level.DANGER


def test_covered_lens():
    assert frame_problem(np.zeros((90, 160, 3), np.uint8))
    assert frame_problem(np.full((90, 160, 3), 128, np.uint8))
    assert frame_problem(np.random.default_rng(0).integers(0, 255, (90, 160, 3), dtype=np.uint8)) is None


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        AlertConfig(warning_distance_m=1)
