"""Typed settings loaded from the YAML files in configs/."""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


def _build(cls, values: dict, where: str):
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown setting(s) in {where}: {', '.join(sorted(unknown))}")
    return cls(**values)


@dataclass
class TrainConfig:
    architecture: str = "UPerNet"
    encoder: str = "tu-convnext_tiny"
    encoder_weights: str | None = "imagenet"
    image_size: int = 640
    batch_size: int = 8
    epochs: int = 80
    patience: int = 15
    lr_encoder: float = 1e-4
    lr_decoder: float = 5e-4
    weight_decay: float = 0.01
    workers: int = 2
    seed: int = 42
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    miss_weight: float = 0.7
    edge_weight: float = 3.0
    threshold_beta: float = 2.0

    def __post_init__(self):
        if self.image_size % 32:
            raise ValueError("image_size must be a multiple of 32")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2")
        if not 0 < self.val_ratio + self.test_ratio < 1 or min(self.val_ratio, self.test_ratio) <= 0:
            raise ValueError("val_ratio and test_ratio must be positive and leave room for training")

    @classmethod
    def load(cls, path):
        return _build(cls, yaml.safe_load(Path(path).read_text()) or {}, str(path))

    def to_dict(self):
        return asdict(self)


@dataclass
class CameraConfig:
    height_m: float = 0.5
    pitch_deg: float = 15.0
    roll_deg: float = 0.0
    hfov_deg: float | None = 70.0
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    calib_width: int | None = None
    calib_height: int | None = None
    distortion: list | None = None
    tilt_error_deg: float = 2.0
    height_error_m: float = 0.05

    def __post_init__(self):
        if not 0 <= self.height_error_m < self.height_m:
            raise ValueError("height_m must be larger than height_error_m")
        calibrated = [self.fx, self.fy, self.cx, self.cy, self.calib_width, self.calib_height]
        if any(v is not None for v in calibrated) and any(v is None for v in calibrated):
            raise ValueError("Give all of fx, fy, cx, cy, calib_width and calib_height, or none of them")
        if self.fx is None and not (self.hfov_deg and 0 < self.hfov_deg < 180):
            raise ValueError("Give hfov_deg between 0 and 180, or the calibrated fx, fy, cx, cy")


@dataclass
class AlertConfig:
    danger_distance_m: float = 2.0
    warning_distance_m: float | None = None
    confirm_frames: int = 2
    window_frames: int = 3
    hold_s: float = 2.0
    fault_after_s: float = 0.5

    def __post_init__(self):
        if self.danger_distance_m <= 0:
            raise ValueError("danger_distance_m must be positive")
        if self.warning_distance_m is not None and self.warning_distance_m < self.danger_distance_m:
            raise ValueError("warning_distance_m cannot be smaller than danger_distance_m")
        if not 1 <= self.confirm_frames <= self.window_frames:
            raise ValueError("confirm_frames must be between 1 and window_frames")


@dataclass
class DeviceConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)

    @classmethod
    def load(cls, path):
        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(raw) - {"camera", "alerts"}
        if unknown:
            raise ValueError(f"Unknown section(s) in {path}: {', '.join(sorted(unknown))}")
        return cls(_build(CameraConfig, raw.get("camera") or {}, f"{path}: camera"),
                   _build(AlertConfig, raw.get("alerts") or {}, f"{path}: alerts"))
