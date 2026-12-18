from dataclasses import dataclass
from math import ceil, floor, isfinite

import numpy as np

from .subgoals import clean


@dataclass(frozen=True)
class DepthSettings:
    minimum: float = 0.1
    maximum: float = 5.0
    normalized: bool = True
    stop_distance: float = 1.0

    def __post_init__(self):
        if not isfinite(self.maximum) or not 0 <= self.minimum < self.stop_distance < self.maximum:
            raise ValueError("Invalid depth range or stop distance")


def target_depth(frame, box, settings):
    if not isinstance(box, list) or len(box) != 4:
        return None
    for value in box:
        if type(value) not in (int, float) or not 0 <= value <= 1000:
            return None
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        return None

    depth = frame.get("depth")
    if not isinstance(depth, np.ndarray) or depth.dtype.kind not in "fiu":
        return None
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    if depth.ndim != 2:
        return None

    height, width = depth.shape
    rgb = frame.get("rgb")
    if isinstance(rgb, np.ndarray):
        if rgb.shape[:2] != depth.shape:
            return None
    elif getattr(rgb, "size", None) != (width, height):
        return None

    dx = (right - left) / 4
    dy = (bottom - top) / 4
    x1 = floor((left + dx) * width / 1000)
    x2 = ceil((right - dx) * width / 1000)
    y1 = floor((top + dy) * height / 1000)
    y2 = ceil((bottom - dy) * height / 1000)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None

    region = depth[y1:y2, x1:x2].astype(float)
    if settings.normalized:
        span = settings.maximum - settings.minimum
        region = settings.minimum + region * span

    valid = (region > settings.minimum) & (region < settings.maximum)
    samples = region[valid]
    if samples.size < 9 or samples.size < 0.6 * region.size:
        return None
    return float(np.median(samples))


def check_stop(reply, current, settings):
    decision = clean(reply.get("decision")).upper()
    if decision == "CONTINUE":
        return "model_continue", None
    if decision != "STOP":
        return "invalid_response", None
    if reply.get("visible") is not True:
        return "unconfirmed", None

    view = clean(reply.get("view"))
    if view not in current:
        return "missing_view", None
    distance = target_depth(current[view], reply.get("bbox_2d"), settings)
    if distance is None:
        return "missing_depth", None
    if distance >= settings.stop_distance:
        return "too_far", distance
    return "verified", distance


class StopMemory:
    def __init__(self):
        self.failures = 0
        self.feedback = ""

    def decide(self, reason):
        if reason == "verified":
            self.failures = 0
            self.feedback = ""
            return "STOP"

        self.failures += 1
        if self.failures >= 3:
            self.feedback = "Repeated STOP checks failed. Explore another viewpoint or backtrack."
            return "REPLAN"
        if reason == "too_far":
            self.feedback = "The candidate is still distant. Approach it from a reachable viewpoint."
            return "APPROACH"
        if reason in ("invalid_response", "missing_view", "missing_depth"):
            self.feedback = "The observation was inconclusive. Obtain a clearer view before stopping."
            return "RECHECK"
        self.feedback = "The target remains unconfirmed. Continue searching."
        return "CONTINUE"
