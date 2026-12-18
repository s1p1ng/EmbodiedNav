import json

from habitat import logger
from vlnce_baselines.agent import VLMReasoningAgent

from .stop import DepthSettings, StopMemory, check_stop
from .subgoals import initial_tasks, review_subgoals
from .views import current_views, image_content, previous_views, read_reply


class VerifiedAgent(VLMReasoningAgent):
    def __init__(self, *args, use_subgoal_verifier=False, use_stop_verifier=False,
                 depth_settings=None, **kwargs):
        super().__init__(*args, **kwargs)
        object_nav = self.task_type == "OBJNAV"
        self.use_subgoal_verifier = object_nav and self.use_todo_list and use_subgoal_verifier
        self.use_stop_verifier = object_nav and use_stop_verifier
        self.depth_settings = depth_settings or DepthSettings()
        self.reset()

    def reset(self):
        super().reset()
        self.todo_verification_feedback = ""
        self.stop_memory = StopMemory()
        self.events = []
        self._context = None

    def _record(self, kind, episode_id, step, **data):
        event = dict(kind=kind, episode_id=episode_id, step=step, **data)
        self.events.append(event)
        logger.info("verifier %s", json.dumps(event, default=str))

    def _review(self, prompt, current, previous):
        content = [{"type": "text", "text": prompt}]
        content.extend(image_content(current, previous, self.img_to_base64))
        try:
            response = self.model.generate(
                messages=[{"role": "user", "content": content}],
                max_new_tokens=1024, temperature=0, use_la=True,
            )
        except (TimeoutError, ConnectionError) as error:
            logger.warning("Verification failed: %s", type(error).__name__)
            return {}
        return read_reply(response)

    def _parse_todo_json(self, text, instruction):
        tasks = super()._parse_todo_json(text, instruction)
        if self.use_subgoal_verifier:
            return initial_tasks(tasks, instruction)
        return tasks

    def navigate_or_backtrack(self, instruction, visited_targets, feedback="", episode_id=None,
                              step=None, history_images=None):
        if self.use_stop_verifier and self.stop_memory.feedback:
            feedback = (feedback + "\n" + self.stop_memory.feedback).strip()
            self.stop_memory.feedback = ""

        if self.use_subgoal_verifier:
            waypoints = visited_targets or []
            point = waypoints[-1] if waypoints else {}
            current = {}
            if not point.get("is_revisit") and point.get("step", step) == step:
                current = current_views(point.get("panorama_frames"))
            previous = previous_views(history_images, waypoints[:-1], step)
            self._context = (instruction, episode_id, step, current, previous)

        try:
            return super().navigate_or_backtrack(
                instruction, visited_targets, feedback=feedback, episode_id=episode_id,
                step=step, history_images=history_images,
            )
        finally:
            self._context = None

    def _apply_todo_updates(self, updates):
        if not self.use_subgoal_verifier:
            return super()._apply_todo_updates(updates)
        if not isinstance(self.todo_list, list):
            return

        instruction, episode, step, current, previous = self._context or ("", None, None, {}, {})

        def review(requests):
            prompt = (
                f"Navigation task: {instruction}\n"
                "Independently check each subgoal against the labeled images. "
                "An earlier view can support a past event, but cannot prove the current position. "
                "Mark uncertain or unobserved tasks unsupported. Return JSON only. "
                'Use {"checks":[{"index":0,"supported":true,"view":"left",'
                '"observation":"<visual evidence>"}]}. Use the exact view labels.\n'
                "Subgoals: " + json.dumps(requests, ensure_ascii=False)
            )
            return self._review(prompt, current, previous)

        views = set(current) | set(previous)
        results = review_subgoals(self.todo_list, updates, views, review)
        pending = []
        for result in results:
            self._record("subgoal", episode, step, **result)
            if result["reason"] != "verified":
                pending.append(str(result["index"]))

        self.todo_verification_feedback = ""
        if pending:
            indices = ", ".join(pending)
            self.todo_verification_feedback = (
                f"Subgoals {indices} remain pending. Seek direct evidence before completing them."
            )

    def double_check_stop(self, instruction, panorama_frames, visited_targets,
                          episode_id=None, step=None, history_images=None):
        if not self.use_stop_verifier:
            return super().double_check_stop(
                instruction, panorama_frames, visited_targets, episode_id=episode_id,
                step=step, history_images=history_images,
            )

        current = current_views(panorama_frames)
        previous = previous_views(history_images, visited_targets, step)
        reply = {}
        if current:
            intro = self.P.STOP_CHECK_PROMPT.split("{current_views}")[0]
            prompt = intro.format(instruction=instruction, target=self.last_object)
            prompt += (
                "Use earlier views only for context. The target must be clearly visible "
                f"in a current view and closer than {self.depth_settings.stop_distance:g} m. "
                "If unsure, continue. Return JSON only with decision (STOP or CONTINUE), "
                "visible (boolean), view (forward, left, behind, or right), and bbox_2d "
                "([left, top, right, bottom] normalized to 0..1000 in that view)."
            )
            reply = self._review(prompt, current, previous)
            reason, distance = check_stop(reply, current, self.depth_settings)
        else:
            reason, distance = "missing_view", None

        recovery = self.stop_memory.decide(reason)
        decision = "STOP" if recovery == "STOP" else "CONTINUE"
        self._record("stop", episode_id, step, reason=reason, distance_m=distance,
                     view=reply.get("view"), proposed=reply.get("decision"),
                     decision=decision, recovery=recovery, failures=self.stop_memory.failures)
        result = dict(reply, decision=decision, verification=reason, distance_m=distance,
                      recovery=recovery)
        return decision == "STOP", result
