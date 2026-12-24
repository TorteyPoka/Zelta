"""Run detection, distance and alerts on a picture, a video or a camera."""
import csv
import json
import threading
import time
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

from .alerts import AlertLogic, Level, frame_problem
from .detect import WaterDetector, full_size
from .distance import GroundDistance

COLOURS = {Level.CLEAR: (90, 200, 90), Level.WARNING: (255, 190, 0),
           Level.DANGER: (235, 50, 50), Level.FAULT: (170, 90, 230)}


class TiltLog:
    """Recorded motion-sensor tilt. CSV columns: time_s, pitch_deg, roll_deg."""

    MAX_AGE_S = 0.5

    def __init__(self, path):
        with open(path, newline="") as f:
            rows = sorted((float(r["time_s"]), float(r["pitch_deg"]), float(r["roll_deg"]))
                          for r in csv.DictReader(f))
        if not rows:
            raise ValueError(f"{path} has no tilt readings")
        self.times, self.rows = [r[0] for r in rows], rows

    def at(self, now):
        """Latest (pitch, roll), or None when the newest reading is too old to trust."""
        i = bisect_right(self.times, now) - 1
        if i < 0 or now - self.times[i] > self.MAX_AGE_S:
            return None
        return self.rows[i][1:]


class LatestFrame:
    """Reads a camera in the background so that detection always gets the newest frame."""

    def __init__(self, index):
        self._capture = cv2.VideoCapture(index)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open camera {index}")
        self._ready, self._frame, self._running = threading.Condition(), None, True
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while self._running:
            ok, frame = self._capture.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self._ready:
                self._frame = frame
                self._ready.notify()

    def get(self, timeout):
        """Newest unread frame, or None if the camera sent nothing in time."""
        with self._ready:
            self._ready.wait_for(lambda: self._frame is not None, timeout)
            frame, self._frame = self._frame, None
            return frame

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self._capture.release()


class Zelta:
    """The whole device loop for one frame at a time."""

    def __init__(self, weights, device_config, **detector_options):
        self.detector = WaterDetector(weights, **detector_options)
        self.distance = GroundDistance(device_config.camera)
        self.alerts = AlertLogic(device_config.alerts)

    def step(self, now, frame, tilt=None):
        """frame is RGB, or None when none arrived. Returns (level, WaterDistance or None, mask or None, problem)."""
        problem = "no frame from the camera" if frame is None else frame_problem(frame)
        if problem:
            return self.alerts.update(now), None, None, problem
        mask = self.detector(frame)
        water = self.distance.measure(mask, *(tilt or ()))
        return self.alerts.update(now, water), water, mask, None


def describe(water, problem=None):
    if problem:
        return problem
    if not water.seen:
        return "no water seen"
    if water.cut_off:
        return "water at the bottom of the frame"
    if water.distance_m is None:
        return "water in view, too far to measure" if water.nearest_m is None \
            else f"water about {water.nearest_m:.1f} m away or more"
    return f"water about {water.distance_m:.1f} m away"


def draw(frame, mask, level, text):
    out = frame.copy()
    if mask is not None:
        water = full_size(mask, frame)
        out[water] = (0.5 * out[water] + 0.5 * np.array([0, 140, 255])).astype(np.uint8)
    scale = max(0.5, frame.shape[1] / 1100)
    bar = int(48 * scale)
    cv2.rectangle(out, (0, 0), (out.shape[1], bar), COLOURS[level], -1)
    cv2.putText(out, f"{level.name}  {text}", (int(12 * scale), int(33 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(1, round(2 * scale)), cv2.LINE_AA)
    return out


def run_picture(app, path, out=None):
    """One picture has no history, so its level is shown without the several-frame confirmation."""
    from .data import read_image
    frame = read_image(path)
    problem = frame_problem(frame)
    if problem:
        level, water, mask = Level.FAULT, None, None
    else:
        mask = app.detector(frame)
        water = app.distance.measure(mask)
        level = app.alerts.classify(water)
    text = describe(water, problem)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(draw(frame, mask, level, text), cv2.COLOR_RGB2BGR))
    return level, water, text


def run_stream(app, source, tilt_log=None, out=None, events=None, on_change=None, seconds=None):
    """Process a video file, or a camera when source is a number. Returns the list of level changes.

    on_change(time, level, text) is the place to connect a buzzer, a vibration motor or a phone alert.
    """
    camera = str(source).isdigit()
    if camera and tilt_log:
        raise ValueError("A tilt file only fits a recorded video. A live device must pass tilt to Zelta.step")
    capture = None if camera else cv2.VideoCapture(str(source))
    if capture is not None and not capture.isOpened():
        raise RuntimeError(f"Could not open {source}")
    reader = LatestFrame(int(source)) if camera else None
    fps = 15.0 if camera else (capture.get(cv2.CAP_PROP_FPS) or 30.0)
    writer, changes, previous, index, began = None, [], None, 0, time.monotonic()
    try:
        while True:
            if camera:
                raw, now = reader.get(app.alerts.config.fault_after_s), time.monotonic() - began
            else:
                ok, raw = capture.read()
                if not ok:
                    break
                now = index / fps
            if seconds is not None and now >= seconds:
                break
            index += 1
            frame = None if raw is None else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            tilt = tilt_log.at(now) if tilt_log else None
            if tilt_log and tilt is None:
                # Without a current tilt the distance would be wrong, so this frame is not usable.
                level, water, mask, problem = app.alerts.update(now), None, None, "no tilt reading"
            else:
                level, water, mask, problem = app.step(now, frame, tilt)
            text = "starting up" if level == Level.FAULT and not problem else describe(water, problem)
            if level != previous:
                changes.append({"time_s": round(now, 2), "level": level.name, "detail": text})
                if on_change:
                    on_change(now, level, text)
                previous = level
            if out and frame is not None:
                if writer is None:
                    Path(out).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not write {out}")
                writer.write(cv2.cvtColor(draw(frame, mask, level, text), cv2.COLOR_RGB2BGR))
    finally:
        if writer:
            writer.release()
        reader.close() if camera else capture.release()
    if events:
        Path(events).parent.mkdir(parents=True, exist_ok=True)
        Path(events).write_text("\n".join(json.dumps(c) for c in changes) + "\n")
    return changes
