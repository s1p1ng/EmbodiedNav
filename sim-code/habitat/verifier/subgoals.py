def clean(value):
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def has_observation(value):
    text = clean(value).casefold().strip(" .!?。！？")
    placeholders = {
        "", "none", "null", "unknown", "n/a", "done", "completed", "yes",
        "not sure", "unsure", "uncertain", "i don't know", "不确定", "不知道", "已完成",
        "<visual evidence>", "specific visual evidence", "<required observation>",
    }
    return text not in placeholders


def pending(content):
    return {"content": content, "status": "pending", "result": ""}


def initial_tasks(items, instruction):
    tasks = []
    for item in items:
        content = clean(item.get("content"))
        if content and content.casefold() not in ("none", "null"):
            tasks.append(pending(content))
    return tasks or [pending(instruction)]


def collect_claims(tasks, updates):
    if not isinstance(updates, list):
        return {}

    claims = [None] * len(tasks)
    for update in updates:
        if not isinstance(update, dict):
            continue
        op = update.get("op", "update")
        index = update.get("index")
        content = clean(update.get("content"))

        if op in ("add", "insert"):
            if index is None:
                index = len(tasks)
            if not content or type(index) is not int:
                continue
            if index < 0 or index > len(tasks):
                continue
            task = pending(content)
            tasks.insert(index, task)
            claims.insert(index, None)
        else:
            if type(index) is not int or not 0 <= index < len(tasks):
                continue
            task = tasks[index]
            if op == "remove":
                tasks.pop(index)
                claims.pop(index)
                continue
            if op == "rewrite":
                if content and task["status"] == "pending":
                    task.update(pending(content))
                    claims[index] = None
                continue
            if op != "update":
                continue

        status = update.get("status")
        if status == "pending":
            task.update(pending(task["content"]))
            claims[index] = None
        elif status == "completed" and task["status"] == "pending":
            claims[index] = clean(update.get("result"))

    return {i: claim for i, claim in enumerate(claims) if claim is not None}


def review_subgoals(tasks, updates, views, review):
    claims = collect_claims(tasks, updates)
    requests = []
    for index, claim in claims.items():
        if views and has_observation(claim):
            requests.append({"index": index, "task": tasks[index]["content"]})

    answers = {}
    if requests:
        reply = review(requests)
        checks = reply.get("checks") if isinstance(reply, dict) else None
        if isinstance(checks, list):
            for item in checks:
                if not isinstance(item, dict):
                    continue
                index = item.get("index")
                if type(index) is int:
                    answers.setdefault(index, []).append(item)

    decisions = []
    for index, claim in claims.items():
        matches = answers.get(index, [])
        answer = matches[0] if len(matches) == 1 else {}
        view = clean(answer.get("view"))
        observation = clean(answer.get("observation"))

        if not has_observation(claim):
            reason = "missing_result"
        elif not views:
            reason = "missing_views"
        elif answer.get("supported") is False:
            reason = "contradicted"
        elif answer.get("supported") is not True:
            reason = "unverified"
        elif view not in views or not has_observation(observation):
            reason = "missing_evidence"
        else:
            reason = "verified"
            tasks[index].update(status="completed", result=observation)

        decisions.append({"index": index, "reason": reason, "view": view})
    return decisions
