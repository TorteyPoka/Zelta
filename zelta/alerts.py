"""Turn distances into steady CLEAR, WARNING, DANGER and FAULT signals."""
from collections import deque
from enum import IntEnum


class Level(IntEnum):
    CLEAR = 0      # no water seen by the camera; NOT a promise that the area is safe
    WARNING = 1    # water in view, outside the danger distance or at an unknown distance
    DANGER = 2     # water at or inside the danger distance
    FAULT = 3      # the device cannot see, so an adult must take over


def frame_problem(frame):
    """Reason a frame cannot be trusted, or None."""
    small = frame[::8, ::8].mean(axis=2)
    if small.mean() < 12:
        return "too dark or covered"
    if small.std() < 3:
        return "covered or blank"
    return None


class AlertLogic:
    """Raises quickly, lowers slowly, and never treats a blind camera as clear."""

    def __init__(self, config):
        self.config = config
        self.level = Level.FAULT        # until the first good frames arrive
        self._recent = deque(maxlen=config.window_frames)
        self._last_good = None
        self._last_seen = {Level.WARNING: float("-inf"), Level.DANGER: float("-inf")}

    def classify(self, water) -> Level:
        """Level of one frame, using the closest the water could be."""
        if not water.seen:
            return Level.CLEAR
        if water.nearest_m is None:
            return Level.WARNING
        if water.nearest_m <= self.config.danger_distance_m:
            return Level.DANGER
        limit = self.config.warning_distance_m
        return Level.WARNING if limit is None or water.nearest_m <= limit else Level.CLEAR

    def update(self, now, water=None) -> Level:
        """Call once per frame, and also while waiting. water=None means there was no usable frame."""
        if water is None:
            if self._last_good is None or now - self._last_good >= self.config.fault_after_s:
                self._recent.clear()
                # Losing sight during DANGER may mean the child is in the water: stay in DANGER.
                if self.level != Level.DANGER:
                    self.level = Level.FAULT
            return self.level

        self._last_good = now
        raw = self.classify(water)
        self._recent.append(raw)
        target = Level.CLEAR
        for level in (Level.WARNING, Level.DANGER):
            if raw >= level:
                self._last_seen[level] = now
            if sum(r >= level for r in self._recent) >= self.config.confirm_frames:
                target = level
        if self.level == Level.FAULT:
            if len(self._recent) >= self.config.confirm_frames:
                self.level = target
        elif target > self.level:
            self.level = target
        elif target < self.level and now - self._last_seen[self.level] >= self.config.hold_s:
            self.level = target
        return self.level
