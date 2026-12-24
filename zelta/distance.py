"""Distance from the wearer to the nearest visible water, by geometry.

A pixel looks along a known direction. If the ground is level, a camera at height h whose ray
points an angle a below horizontal meets the ground h / tan(a) away. Tilt comes from a motion
sensor, or from the fixed mounting angle if there is none.

Water whose surface is above the ground the child stands on (a filled bath, a bucket) is CLOSER
than this estimate, because its surface is nearer to the camera's height.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

MAX_RANGE_M = 15.0    # beyond this a small tilt error swamps the estimate


@dataclass
class WaterDistance:
    seen: bool
    distance_m: float | None = None   # best estimate; None when it cannot be measured
    nearest_m: float | None = None    # closest it could be, given the tilt and height errors
    cut_off: bool = False             # water runs off the bottom of the frame, so it may be at the wearer's feet


def tilt_from_accelerometer(x, y, z):
    """(pitch, roll) in degrees from a still accelerometer reading.

    Camera axes: x right, y down, z out of the lens. At rest an accelerometer reads straight up,
    so a level camera gives (0, -9.8, 0). While the child runs, fuse with the gyroscope first.
    """
    size = math.sqrt(x * x + y * y + z * z)
    if size == 0:
        raise ValueError("The accelerometer reading is zero")
    down = (-x / size, -y / size, -z / size)
    return math.degrees(math.asin(down[2])), math.degrees(math.atan2(down[0], down[1]))


class GroundDistance:
    def __init__(self, camera):
        self.camera = camera
        self._rays = {}

    def _directions(self, height, width):
        """Ray direction (x, y, with z = 1) of every pixel of a height x width frame."""
        if (height, width) not in self._rays:
            c = self.camera
            u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
            if c.fx is not None:
                sx, sy = width / c.calib_width, height / c.calib_height
                fx, fy, cx, cy = c.fx * sx, c.fy * sy, c.cx * sx, c.cy * sy
            else:
                fx = fy = width / 2 / math.tan(math.radians(c.hfov_deg) / 2)
                cx, cy = width / 2, height / 2
            if c.distortion:
                matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
                points = np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float64)
                rays = cv2.undistortPoints(points, matrix, np.array(c.distortion, np.float64))
                x, y = rays[:, 0, 0].reshape(height, width), rays[:, 0, 1].reshape(height, width)
            else:
                x, y = (u - cx) / fx, (v - cy) / fy
            self._rays[(height, width)] = (x, y)
        return self._rays[(height, width)]

    def ground_map(self, shape, pitch_deg, roll_deg, height_m):
        """Distance along the ground to what each pixel sees; infinity at or above the horizon."""
        x, y = self._directions(*shape)
        p, r = math.radians(pitch_deg), math.radians(roll_deg)
        side = x * math.cos(r) - y * math.sin(r)
        lower = x * math.sin(r) + y * math.cos(r)
        down = lower * math.cos(p) + math.sin(p)
        ahead = math.cos(p) - lower * math.sin(p)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(down > 1e-6, height_m * np.hypot(side, ahead) / down, np.inf)

    @staticmethod
    def _nearest(mask, ground):
        """Nearest water, ignoring a few stray columns."""
        columns = np.where(mask, ground, np.inf).min(axis=0)
        columns = np.sort(columns[mask.any(axis=0)])
        value = columns[min(len(columns) - 1, max(2, len(columns) // 100))]
        return float(value) if value <= MAX_RANGE_M else None

    def measure(self, mask, pitch_deg=None, roll_deg=None) -> WaterDistance:
        if not mask.any():
            return WaterDistance(False)
        c = self.camera
        pitch = c.pitch_deg if pitch_deg is None else pitch_deg
        roll = c.roll_deg if roll_deg is None else roll_deg
        best = self._nearest(mask, self.ground_map(mask.shape, pitch, roll, c.height_m))
        near = self._nearest(mask, self.ground_map(mask.shape, pitch + c.tilt_error_deg, roll,
                                                   c.height_m - c.height_error_m))
        cut_off = bool(mask[-2:].any(axis=0).sum() >= max(3, mask.shape[1] // 100))
        return WaterDistance(True, best, 0.0 if cut_off else near, cut_off)
