"""Writes the files with which the phone app checks that it agrees with Zelta.ipynb.

Run from the repository's folder after changing picture preparation, detection, distance or alerts in the notebook:
    PYTHONPATH=tests python tests/make_app_fixtures.py
The model is a stand-in that only knows the colour of the drawn pools. It must never be used on real pictures.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from notebook_code import (MEAN, STD, AlertConfig, AlertLogic, CameraConfig, GroundDistance, WaterDetector,
                           WaterDistance)
from scenes import scene

OUT = Path(__file__).parent.parent / "app/app/src/test/resources"
SIZE = 128


def stand_in_model(path):
    # Water in scenes.py has much more blue than red and is darker than the sky.
    weight = np.array([-60.0, 0.0, 20.0], np.float32)            # per channel, in 0..1 colour
    kernel = np.ones((1, 3, 3, 3), np.float32) / 9 * (weight * STD).reshape(1, 3, 1, 1)
    bias = np.array([float((weight * MEAN).sum()) + 7.0], np.float32)
    graph = helper.make_graph(
        [helper.make_node("Conv", ["image", "w", "b"], ["water_logit"], pads=[1, 1, 1, 1])], "stand_in",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("water_logit", TensorProto.FLOAT, [1, 1, SIZE, SIZE])],
        [numpy_helper.from_array(kernel, "w"), numpy_helper.from_array(bias, "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    helper.set_model_props(model, {"zelta": json.dumps({"image_size": SIZE, "threshold": 0.3})})
    onnx.save(model, str(path))


def water_json(water):
    return {"seen": water.seen, "distance": water.distance_m, "nearest": water.nearest_m, "cut_off": water.cut_off}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stand_in_model(OUT / "stand_in.onnx")
    detector = WaterDetector(OUT / "stand_in.onnx", flip=False)
    bent = dict(hfov_deg=70, fx=460.0, fy=455.0, cx=310.0, cy=250.0, calib_width=640, calib_height=480,
                distortion=[-0.2, 0.05, 0.001, -0.002, 0.0])
    cases = []
    for i, (distance, pitch, roll, size, camera) in enumerate([
            (1.5, 15, 0, (240, 320), {}), (3.0, 15, 12, (240, 320), {}), (0.4, 20, 0, (200, 360), {}),
            (None, 15, 0, (240, 320), {}), (2.5, 5, -8, (75, 100), {}), (2.0, 15, 3, (240, 320), bent)]):
        frame, _ = scene(distance, pitch, roll, size=size, seed=[0, 1, 5, 6, 8, 9][i])
        cv2.imwrite(str(OUT / f"scene{i}.png"), frame[..., ::-1])
        settings = {"height_m": 0.5, "pitch_deg": 15.0, "roll_deg": 0.0, "hfov_deg": 70.0, "tilt_error_deg": 2.0 + i, **camera}
        mask = detector(frame)
        water = GroundDistance(CameraConfig(**settings)).measure(mask, pitch, roll)
        cases.append({"camera": settings, "pitch": pitch, "roll": roll, "width": mask.shape[1],
                      "height": mask.shape[0], "wet": int(mask.sum()), "mask": "".join("01"[int(v)] for v in mask.ravel()),
                      **water_json(water)})
        print(i, distance, mask.mean().round(3), water)

    rng, alerts = np.random.default_rng(0), []
    for limit in (None, 4.0):
        logic, now, steps = AlertLogic(AlertConfig(warning_distance_m=limit)), 0.0, []
        for _ in range(400):
            now += float(rng.choice([0.1, 0.1, 0.3, 0.8]))
            kind = rng.integers(8) if rng.random() < 0.3 or not steps else kind
            water = [None, WaterDistance(False), WaterDistance(False), WaterDistance(True), WaterDistance(True, 1.8, 1.5),
                     WaterDistance(True, 3.5, 3.0), WaterDistance(True, 6.0, 5.0), WaterDistance(True, 1.0, 0.0, True)][kind]
            level = logic.update(now, water)
            steps.append({"now": now, "water": water and water_json(water), "level": level.name})
        alerts.append({"warning": limit, "steps": steps})
    (OUT / "expected.json").write_text(json.dumps({"scenes": cases, "alerts": alerts}))


if __name__ == "__main__":
    sys.exit(main())
