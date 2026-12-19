"""Validation and safe fallback for language-planner decisions."""

from dataclasses import dataclass, field
import re

from .json_utils import JsonObjectError, decode_json_object
from .memory import DEFAULT_MAX_TODO_ITEMS, clean_text


DIRECTIONS = ("forward", "left", "right", "behind")
_NAVIGATE_RE = re.compile(
    r"^(?:navigate\s+(?:to\s+)?)?(forward|left|right|behind)$"
)
_BACKTRACK_RE = re.compile(r"^backtrack\s+to\s+(?:waypoint\s*)?(\d+)$")


@dataclass(frozen=True)
class PlannerSettings:
    max_todo_items: int = DEFAULT_MAX_TODO_ITEMS
    max_retries: int = 2

    def __post_init__(self):
        if type(self.max_todo_items) is not int or self.max_todo_items < 1:
            raise ValueError("max_todo_items must be a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")


@dataclass(frozen=True)
class PlanDecision:
    action: str
    direction: str = ""
    waypoint: int = None
    stop_signal: bool = False
    stair: object = False
    todo_updates: tuple = field(default_factory=tuple)
    progress_analysis: str = ""
    reasoning: str = ""
    reasoning_todo: str = ""
    error: str = ""
    retryable: bool = False

    @property
    def valid(self):
        return not self.error

    def to_dict(self):
        if self.action == "BACKTRACK":
            return {
                "action": "BACKTRACK",
                "waypoint": self.waypoint,
                "progress_analysis": self.progress_analysis,
                "reasoning": self.reasoning,
            }
        return {
            "action": "NAVIGATE",
            "direction": self.direction,
            "progress_analysis": self.progress_analysis,
            "reasoning": self.reasoning,
            "stop_signal": self.stop_signal,
        }


def _directions(allowed):
    values = {value.lower() for value in (allowed or ()) if isinstance(value, str)}
    selected = tuple(value for value in DIRECTIONS if value in values)
    return selected or DIRECTIONS


def _text(value):
    return clean_text(value) if isinstance(value, str) else ""


def _fallback(reason, allowed):
    directions = _directions(allowed)
    direction = "forward" if "forward" in directions else directions[0]
    return PlanDecision(
        action="NAVIGATE",
        direction=direction,
        progress_analysis="Language-planner output rejected",
        reasoning="Safe fallback: " + reason,
        error=reason,
        retryable=True,
    )


def _stair(value):
    if value is False or value is None:
        return False, True
    if value is True:
        return True, True
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"false", "none"}:
            return False, True
        if value in {"up", "down"}:
            return value, True
    return False, False


def parse_navigation_decision(
    text,
    allowed_directions=DIRECTIONS,
    backtrack_ids=(),
    max_todo_items=DEFAULT_MAX_TODO_ITEMS,
):
    """Validate one LA decision and return a legacy-compatible decision object."""
    if type(max_todo_items) is not int or max_todo_items < 1:
        raise ValueError("max_todo_items must be a positive integer")

    try:
        reply = decode_json_object(text)
    except JsonObjectError:
        return _fallback("invalid_json", allowed_directions)

    directions = _directions(allowed_directions)
    default_direction = "forward" if "forward" in directions else directions[0]

    stop = reply.get("stop", False)
    if type(stop) is not bool:
        return _fallback("invalid_stop", directions)

    raw_action = reply.get("action")
    if not isinstance(raw_action, str):
        return _fallback("invalid_action", directions)
    action = " ".join(raw_action.strip().lower().split())

    progress = _text(reply.get("progress_analysis"))
    reasoning = _text(reply.get("reasoning_action")) or _text(
        reply.get("reasoning")
    )
    reasoning_todo = _text(reply.get("reasoning_todo")) or reasoning
    stair_value, stair_valid = _stair(reply.get("stair", False))

    if action == "stop":
        stop = True
        direction = default_direction
    else:
        navigate_match = _NAVIGATE_RE.fullmatch(action)
        backtrack_match = _BACKTRACK_RE.fullmatch(action)
        if navigate_match:
            direction = navigate_match.group(1)
            if direction not in directions:
                return _fallback("direction_not_allowed", directions)
        elif backtrack_match:
            if stop:
                return _fallback("contradictory_stop_and_backtrack", directions)
            waypoint = int(backtrack_match.group(1))
            valid_ids = {value for value in backtrack_ids if type(value) is int}
            if waypoint not in valid_ids:
                return _fallback("backtrack_not_allowed", directions)
            return PlanDecision(
                action="BACKTRACK",
                waypoint=waypoint,
                stair=stair_value,
                progress_analysis=progress,
                reasoning=reasoning,
                reasoning_todo=reasoning_todo,
            )
        else:
            return _fallback("invalid_action", directions)

    if not stair_valid:
        # An invalid stair annotation must never select a special controller.
        stair_value = False

    updates = reply.get("todo_updates", [])
    if not isinstance(updates, list):
        updates = []
    updates = tuple(dict(item) for item in updates[:max_todo_items] if isinstance(item, dict))
    return PlanDecision(
        action="NAVIGATE",
        direction=direction,
        stop_signal=stop,
        stair=stair_value,
        todo_updates=updates,
        progress_analysis=progress,
        reasoning=reasoning,
        reasoning_todo=reasoning_todo,
    )
