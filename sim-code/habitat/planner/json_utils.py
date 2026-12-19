"""Strict JSON extraction for language-model replies."""

import json


class JsonObjectError(ValueError):
    """Raised when a reply does not contain exactly one valid JSON object."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("repeated JSON field")
        result[key] = value
    return result


def decode_json_object(text):
    """Return the single JSON object in *text*, tolerating surrounding prose.

    Replies containing malformed JSON, repeated keys, or more than one complete
    object are rejected as ambiguous. The planner can then request a retry
    instead of silently accepting whichever fragment happened to be parsed
    first.
    """
    if not isinstance(text, str) or not text.strip():
        raise JsonObjectError("empty reply")

    fragments = []
    depth = 0
    start = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                fragments.append(text[start:index + 1])
                start = None

    if not fragments:
        raise JsonObjectError("no complete JSON object")
    if len(fragments) != 1:
        raise JsonObjectError("multiple JSON objects")

    try:
        value = json.loads(fragments[0], object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise JsonObjectError("invalid JSON object") from None

    if not isinstance(value, dict):
        raise JsonObjectError("JSON reply is not an object")
    return value
