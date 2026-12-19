"""Deterministic TODO-plan memory for the language planner.

The model proposes a plan and edits to it. This module is the authority that
validates and applies those edits; malformed operations never mutate the
current plan.
"""

from dataclasses import dataclass

from .json_utils import JsonObjectError, decode_json_object


DEFAULT_MAX_TODO_ITEMS = 16


def clean_text(value):
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def pending(content):
    return {"content": content, "status": "pending", "result": ""}


def _check_limit(max_items):
    if type(max_items) is not int or max_items < 1:
        raise ValueError("max_items must be a positive integer")


@dataclass
class InitialPlan:
    tasks: list
    last_object: str = ""
    valid: bool = True
    error: str = ""


def _fallback_plan(instruction, error):
    task = clean_text(instruction) or "Complete the navigation task"
    if task.casefold().startswith(
        ("find ", "locate ", "reach ", "go ", "navigate ", "walk ", "move ")
    ):
        content = task
    else:
        content = "Find " + task
    return InitialPlan(tasks=[pending(content)], error=error, valid=False)


def parse_initial_plan(text, instruction, max_items=DEFAULT_MAX_TODO_ITEMS):
    """Parse and normalise the initial TODO plan from an LA response."""
    _check_limit(max_items)
    try:
        reply = decode_json_object(text)
    except JsonObjectError:
        return _fallback_plan(instruction, "invalid_json")

    todos = reply.get("todos")
    if not isinstance(todos, list):
        return _fallback_plan(instruction, "invalid_todos")

    tasks = []
    for item in todos:
        if not isinstance(item, dict):
            continue
        content = clean_text(item.get("content"))
        if not content or content.casefold() in {"none", "null"}:
            continue
        # A newly created plan cannot already contain verified work.
        tasks.append(pending(content))
        if len(tasks) == max_items:
            break

    if not tasks:
        return _fallback_plan(instruction, "empty_todos")

    last_object = ""
    value = reply.get("last_object")
    if isinstance(value, str) and value.strip().casefold() not in {
        "none",
        "null",
        "unknown",
    }:
        last_object = clean_text(value)
    return InitialPlan(tasks=tasks, last_object=last_object)


def apply_todo_updates(tasks, updates, max_items=DEFAULT_MAX_TODO_ITEMS):
    """Return a validated copy of *tasks* after applying proposed edits.

    Operations are processed in order because inserts and removals change later
    indices. Invalid operations are skipped individually, while the input list
    is never modified in place.
    """
    _check_limit(max_items)
    state = []
    for item in tasks if isinstance(tasks, list) else []:
        if not isinstance(item, dict):
            continue
        content = clean_text(item.get("content"))
        if not content:
            continue
        result = clean_text(item.get("result"))
        if item.get("status") == "completed" and result:
            state.append({"content": content, "status": "completed", "result": result})
        else:
            state.append(pending(content))
        if len(state) == max_items:
            break

    if not isinstance(updates, (list, tuple)):
        return state

    for update in updates:
        if not isinstance(update, dict):
            continue
        op = update.get("op", "update")

        if op in ("add", "insert"):
            if len(state) >= max_items:
                continue
            content = clean_text(update.get("content"))
            if not content:
                continue
            index = update.get("index")
            if index is None:
                index = len(state)
            if type(index) is not int or not 0 <= index <= len(state):
                continue
            result = clean_text(update.get("result"))
            status = (
                "completed"
                if update.get("status") == "completed" and result
                else "pending"
            )
            item = {
                "content": content,
                "status": status,
                "result": result if status == "completed" else "",
            }
            state.insert(index, item)
            continue

        index = update.get("index")
        if type(index) is not int or not 0 <= index < len(state):
            continue

        if op == "remove":
            state.pop(index)
            continue

        if op == "rewrite":
            if state[index]["status"] != "pending":
                continue
            content = clean_text(update.get("content"))
            if content:
                state[index] = pending(content)
            continue

        if op != "update":
            continue

        status = update.get("status")
        result = clean_text(update.get("result"))
        if status == "completed":
            if result:
                state[index] = {
                    "content": state[index]["content"],
                    "status": "completed",
                    "result": result,
                }
            else:
                # Completion without concrete evidence is rolled back.
                state[index] = pending(state[index]["content"])
        elif status == "pending":
            state[index] = pending(state[index]["content"])
        elif result and state[index]["status"] == "completed":
            state[index]["result"] = result

    return state
