import json

import numpy as np
from PIL import Image


DIRECTIONS = {0: "forward", 90: "left", 180: "behind", 270: "right"}


def valid_image(image):
    if isinstance(image, Image.Image):
        return image.width > 0 and image.height > 0
    if not isinstance(image, np.ndarray) or image.ndim != 3 or not image.size:
        return False
    if image.shape[2] not in (3, 4):
        return False
    if image.dtype == np.uint8:
        return True
    if image.dtype.kind != "f":
        return False
    return image.min() >= 0 and image.max() <= 1


def current_views(frames):
    views = {}
    if not isinstance(frames, (list, tuple)):
        return views
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or not valid_image(frame.get("rgb")):
            continue
        angle = frame.get("angle")
        if angle is None and len(frames) == 4:
            angle = index * 90
        if type(angle) not in (int, float) or angle not in DIRECTIONS:
            continue
        name = DIRECTIONS[angle]
        if name in views:
            return {}
        views[name] = frame
    return views


def previous_views(history, waypoints, step):
    selected = {}
    for item in reversed(history or []):
        if not isinstance(item, dict):
            continue
        when = item.get("step")
        if type(when) is not int or not valid_image(item.get("image")):
            continue
        if step is not None and when >= step:
            continue
        selected["history_" + str(when)] = item["image"]
        if len(selected) == 2:
            break

    if not selected:
        for point in reversed(waypoints or []):
            if not isinstance(point, dict):
                continue
            when = point.get("step")
            if type(when) is not int or point.get("is_revisit"):
                continue
            if step is not None and when >= step:
                continue
            image = point.get("dir_image")
            if not valid_image(image):
                image = point.get("init_image")
            if valid_image(image):
                selected["waypoint_" + str(when)] = image
                break
    return dict(reversed(list(selected.items())))


def unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError("Repeated response field")
        fields[name] = value
    return fields


def read_reply(text):
    if not isinstance(text, str):
        return {}
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    try:
        reply = json.loads(text, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        return {}
    return reply if isinstance(reply, dict) else {}


def image_content(current, previous, encode):
    content = []
    images = dict(previous)
    for name, frame in current.items():
        images[name] = frame["rgb"]

    for name, image in images.items():
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            image = Image.fromarray(image)
        label = "Current" if name in current else "Earlier"
        url = "data:image/png;base64," + encode(image)
        content.append({"type": "text", "text": label + " view " + name})
        content.append({"type": "image_url", "image_url": {"url": url}})
    return content
