"""Computer-drawn ground and pool scenes whose water distance is known exactly."""
import math

import cv2
import numpy as np


def scene(distance, pitch=15.0, roll=0.0, height=0.5, hfov=70.0, size=(180, 320), seed=0, half_width=1.5, length=4.0):
    """Returns (RGB image, water mask). distance=None draws dry ground. The pool starts `distance` m ahead."""
    rng = np.random.default_rng(seed)
    h, w = size
    f = w / 2 / math.tan(math.radians(hfov) / 2)
    x, y = np.meshgrid((np.arange(w) + 0.5 - w / 2) / f, (np.arange(h) + 0.5 - h / 2) / f)
    p, r = math.radians(pitch), math.radians(roll)
    # World axes: right, down, forward. Rotate each ray by roll, then by pitch.
    right = x * math.cos(r) - y * math.sin(r)
    low = x * math.sin(r) + y * math.cos(r)
    down = low * math.cos(p) + math.sin(p)
    ahead = math.cos(p) - low * math.sin(p)
    ground = down > 1e-3
    t = np.where(ground, height / np.where(ground, down, 1), 0)
    gx, gz = right * t, ahead * t

    base = np.array([[120, 130, 80], [150, 140, 125], [105, 100, 95], [170, 150, 120]][rng.integers(4)], float)
    image = np.empty((h, w, 3))
    image[:] = base + rng.normal(0, 10, (h, w, 1))
    image[~ground] = np.array([185, 205, 225]) + rng.normal(0, 3, (int((~ground).sum()), 1))
    if rng.random() < 0.5:   # a dry blue mat, so colour alone is not enough
        mx, mz = rng.uniform(-1.5, 0.5), rng.uniform(0.6, 3)
        image[ground & (gx > mx) & (gx < mx + 0.8) & (gz > mz) & (gz < mz + 0.8)] = [60, 110, 180]
    mask = np.zeros((h, w), np.uint8)
    if distance is not None:
        water = ground & (np.abs(gx) < half_width) & (gz > distance) & (gz < distance + length)
        ripple = 25 * np.sin(gx * 14 + 3 * np.sin(gz * 9 + rng.uniform(0, 6))) * np.sin(gz * 17)
        colour = np.array([70, 140, 175]) + rng.uniform(-20, 20, 3)
        image[water] = (colour + ripple[..., None])[water]
        mask[water] = 255
    return np.clip(image * rng.uniform(0.7, 1.15), 0, 255).astype(np.uint8), mask


def write_dataset(root, count, size=(180, 320), dry_every=5):
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rng = np.random.default_rng(1)
    for i in range(count):
        distance = None if i % dry_every == 0 else rng.uniform(0.3, 5)
        image, mask = scene(distance, rng.uniform(5, 30), rng.uniform(-8, 8), seed=i, size=size,
                            half_width=rng.uniform(0.6, 3), length=rng.uniform(1, 5))
        name = f"place{i // 4:03d}_{i % 4:04d}"
        cv2.imwrite(str(root / "images" / f"{name}.jpg"), image[..., ::-1])
        cv2.imwrite(str(root / "masks" / f"{name}.png"), mask)
