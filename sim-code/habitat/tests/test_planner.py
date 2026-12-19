import importlib
import json
import logging
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch


HABITAT_ROOT = Path(__file__).resolve().parents[1]
if str(HABITAT_ROOT) not in sys.path:
    sys.path.insert(0, str(HABITAT_ROOT))

from planner import (  # noqa: E402
    PlannerSettings,
    apply_todo_updates,
    parse_initial_plan,
    parse_navigation_decision,
)


def load_agent_class():
    package = ModuleType("vlnce_baselines")
    package.__path__ = [str(HABITAT_ROOT / "vlnce_baselines")]
    habitat = ModuleType("habitat")
    habitat.logger = logging.getLogger("planner-offline")
    api = ModuleType("vlnce_baselines.utils.api")
    api.LaViRA_API = Mock
    visualization = ModuleType("vlnce_baselines.utils.visualization")
    visualization.LaViRAVisualizer = Mock
    modules = {
        "vlnce_baselines": package,
        "habitat": habitat,
        "vlnce_baselines.utils.api": api,
        "vlnce_baselines.utils.visualization": visualization,
    }
    with patch.dict(sys.modules, modules):
        agent = importlib.import_module("vlnce_baselines.agent")
    return agent.VLMReasoningAgent


Agent = load_agent_class()


def reply(**changes):
    value = {
        "progress_analysis": "Approaching the doorway",
        "reasoning_todo": "The landmark item is still pending",
        "reasoning_action": "The left doorway leads onward",
        "action": "navigate to left",
        "stop": False,
        "stair": False,
        "todo_updates": [],
    }
    value.update(changes)
    return json.dumps(value)


class NavigationParsingTests(unittest.TestCase):
    def parse(self, text, allowed=("forward", "left", "right", "behind"), ids=()):
        return parse_navigation_decision(
            text, allowed_directions=allowed, backtrack_ids=ids, max_todo_items=4
        )

    def test_valid_direction_is_normalised(self):
        result = self.parse(
            "Reasoning first.\n```json\n"
            + reply(action="  NAVIGATE   TO   RIGHT ", stair="up")
            + "\n```"
        )
        self.assertTrue(result.valid)
        self.assertEqual(result.to_dict()["direction"], "right")
        self.assertEqual(result.stair, "up")
        self.assertFalse(result.to_dict()["stop_signal"])

    def test_fenced_reply_and_plain_direction_are_accepted(self):
        self.assertEqual(self.parse(reply(action="behind")).direction, "behind")
        self.assertEqual(self.parse(reply(action="forward")).direction, "forward")
        braced = self.parse(reply(reasoning_action="Do not follow the {decoy} sign"))
        self.assertTrue(braced.valid)
        self.assertEqual(braced.direction, "left")

    def test_invalid_or_ambiguous_json_is_retryable(self):
        for text in (
            "",
            "not json",
            '{"action":"navigate to left","action":"stop"}',
            '{"stop":{"value":false},"stop":true,"action":"navigate to left"}',
            reply() + reply(),
            '{"action":',
        ):
            with self.subTest(text=text):
                result = self.parse(text, allowed=("left", "right"))
                self.assertFalse(result.valid)
                self.assertTrue(result.retryable)
                self.assertEqual(result.error, "invalid_json")
                self.assertEqual(result.direction, "left")

    def test_invalid_action_and_blocked_direction_are_rejected(self):
        cases = {
            reply(action="jump left"): "invalid_action",
            reply(action="navigate to forward"): "direction_not_allowed",
            reply(action=17): "invalid_action",
        }
        for text, reason in cases.items():
            with self.subTest(reason=reason, text=text):
                result = self.parse(text, allowed=("left", "right"))
                self.assertEqual(result.error, reason)
                self.assertEqual(result.direction, "left")
                self.assertTrue(result.retryable)

    def test_stop_must_be_a_real_boolean(self):
        for value in ("false", "true", 1, 0, [], {}):
            with self.subTest(value=value):
                result = self.parse(reply(stop=value))
                self.assertEqual(result.error, "invalid_stop")
                self.assertFalse(result.stop_signal)

        stop = self.parse(reply(stop=True))
        self.assertTrue(stop.valid)
        self.assertTrue(stop.stop_signal)
        self.assertEqual(stop.action, "NAVIGATE")

        legacy_stop = self.parse(reply(action="stop", stop=False))
        self.assertTrue(legacy_stop.valid)
        self.assertTrue(legacy_stop.stop_signal)
        self.assertEqual(legacy_stop.direction, "forward")

    def test_backtrack_requires_a_listed_waypoint(self):
        accepted = self.parse(reply(action="backtrack to waypoint 2"), ids=(0, 2))
        self.assertTrue(accepted.valid)
        self.assertEqual(accepted.action, "BACKTRACK")
        self.assertEqual(accepted.waypoint, 2)
        self.assertEqual(accepted.to_dict()["action"], "BACKTRACK")

        for action in ("backtrack to -1", "backtrack to waypoint two", "backtrack now"):
            with self.subTest(action=action):
                result = self.parse(reply(action=action), ids=(0, 2))
                self.assertFalse(result.valid)
                self.assertEqual(result.action, "NAVIGATE")
                self.assertEqual(result.error, "invalid_action")

        wrong_id = self.parse(reply(action="backtrack to 4"), ids=(0, 2))
        self.assertEqual(wrong_id.error, "backtrack_not_allowed")
        self.assertFalse(wrong_id.to_dict().get("stop_signal", False))
        self.assertEqual(
            self.parse(reply(action="backtrack to 3"), ids=(0, 2)).error,
            "backtrack_not_allowed",
        )

    def test_stop_and_backtrack_contradiction_is_rejected(self):
        result = self.parse(reply(action="backtrack to 1", stop=True), ids=(0, 1))
        self.assertEqual(result.error, "contradictory_stop_and_backtrack")
        self.assertEqual(result.action, "NAVIGATE")

    def test_stair_annotation_is_conservative(self):
        for value, expected in (
            (False, False),
            (None, False),
            (True, True),
            ("up", "up"),
            (" DOWN ", "down"),
            ("stairs", False),
            (1, False),
        ):
            with self.subTest(value=value):
                result = self.parse(reply(stair=value))
                self.assertTrue(result.valid)
                self.assertEqual(result.stair, expected)

    def test_bad_optional_todo_payload_is_ignored(self):
        result = self.parse(reply(todo_updates={"index": 0}))
        self.assertTrue(result.valid)
        self.assertEqual(result.todo_updates, ())

    def test_settings_reject_invalid_values(self):
        for kwargs in (
            dict(max_todo_items=0),
            dict(max_todo_items=True),
            dict(max_retries=-1),
            dict(max_retries=False),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    PlannerSettings(**kwargs)


class PlanMemoryTests(unittest.TestCase):
    def test_initial_plan_is_pending_and_bounded(self):
        text = json.dumps(
            {
                "todos": [
                    {"content": " Enter the room ", "status": "completed", "result": "seen"},
                    {"content": ""},
                    {"content": "Find the chair", "status": "pending"},
                    {"content": "Reach the table"},
                ],
                "last_object": " red chair ",
            }
        )
        plan = parse_initial_plan(text, "find the red chair", max_items=2)
        self.assertTrue(plan.valid)
        self.assertEqual(plan.last_object, "red chair")
        self.assertEqual(len(plan.tasks), 2)
        self.assertEqual(
            plan.tasks[0],
            {"content": "Enter the room", "status": "pending", "result": ""},
        )
        self.assertTrue(all(item["status"] == "pending" for item in plan.tasks))

    def test_invalid_initial_plan_gets_one_pending_fallback(self):
        for text in ("", "{}", '{"todos":[]}', '{"todos":[{"content":""}]}'):
            with self.subTest(text=text):
                plan = parse_initial_plan(text, "find the bed")
                self.assertFalse(plan.valid)
                self.assertEqual(
                    plan.tasks,
                    [{"content": "find the bed", "status": "pending", "result": ""}],
                )

    def test_completion_requires_evidence_and_updates_are_pure(self):
        tasks = [
            {"content": "Enter hall", "status": "pending", "result": ""},
            {"content": "Find chair", "status": "pending", "result": ""},
        ]
        original = [dict(item) for item in tasks]
        result = apply_todo_updates(
            tasks,
            [
                {"index": 0, "status": "completed", "result": "  "},
                {"index": 1, "status": "completed", "result": "Wooden chair visible left"},
            ],
            max_items=4,
        )
        self.assertEqual(tasks, original)
        self.assertEqual(
            result,
            [
                {"content": "Enter hall", "status": "pending", "result": ""},
                {
                    "content": "Find chair",
                    "status": "completed",
                    "result": "Wooden chair visible left",
                },
            ],
        )

    def test_bool_indices_and_malformed_operations_are_ignored(self):
        tasks = [{"content": "Enter hall", "status": "pending", "result": ""}]
        result = apply_todo_updates(
            tasks,
            [
                None,
                "bad",
                {"index": False, "status": "completed", "result": "no"},
                {"op": "remove", "index": True},
                {"op": "rewrite", "index": 0, "content": ""},
                {"op": "unknown", "index": 0},
                {"op": "add", "index": 9, "content": "too far"},
                {"op": "add", "index": False, "content": "bool index"},
            ],
            max_items=4,
        )
        self.assertEqual(result, tasks)

    def test_sequential_insert_remove_and_rewrite(self):
        tasks = [
            {"content": "Enter hall", "status": "completed", "result": "at waypoint one"},
            {"content": "Find chair", "status": "pending", "result": ""},
        ]
        result = apply_todo_updates(
            tasks,
            [
                {"op": "rewrite", "index": 0, "content": "Should not change"},
                {"op": "insert", "index": 1, "content": "Check left door"},
                {"op": "remove", "index": 1},
                {"op": "rewrite", "index": 1, "content": "Find the red chair"},
                {"op": "add", "content": "Approach chair"},
            ],
            max_items=8,
        )
        self.assertEqual(
            [item["content"] for item in result],
            ["Enter hall", "Find the red chair", "Approach chair"],
        )

    def test_limit_blocks_new_items_but_not_edits(self):
        tasks = [
            {"content": "One", "status": "pending", "result": ""},
            {"content": "Two", "status": "pending", "result": ""},
        ]
        result = apply_todo_updates(
            tasks,
            [
                {"op": "add", "content": "Blocked"},
                {"index": 0, "status": "completed", "result": "Observed one"},
            ],
            max_items=2,
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["status"], "completed")

    def test_new_completed_item_without_result_is_pending(self):
        result = apply_todo_updates(
            [],
            [
                {"op": "add", "content": "A", "status": "completed", "result": ""},
                {"op": "add", "content": "B", "status": "completed", "result": "Seen"},
            ],
        )
        self.assertEqual(result[0]["status"], "pending")
        self.assertEqual(result[1]["status"], "completed")
        self.assertEqual(result[1]["result"], "Seen")


class AgentIntegrationTests(unittest.TestCase):
    def make_agent(self, *, retries=2, todo=None):
        agent = object.__new__(Agent)
        agent.model = Mock()
        agent.use_structured_planner = True
        agent._planner_settings = PlannerSettings(max_todo_items=4, max_retries=retries)
        agent.use_todo_list = True
        agent.todo_list = todo or [
            {"content": "Find chair", "status": "pending", "result": ""}
        ]
        agent.reasoning_todo = ""
        agent.stair = False
        agent.debug_logging = False
        agent.last_planner_error = ""
        agent.last_planner_retries = 0
        return agent

    def decide(self, agent, text, allowed=("forward", "left", "right")):
        return agent._structured_navigation_decision(
            text,
            allowed_directions=allowed,
            backtrack_ids=(0,),
            messages=[{"role": "user", "content": "retry"}],
        )

    def test_retry_can_repair_output_and_validates_todo(self):
        agent = self.make_agent(retries=1)
        good = reply(
            action="navigate to left",
            stair="up",
            todo_updates=[
                {"index": 0, "status": "completed", "result": "Chair visible by window"}
            ],
        )
        agent.model.generate.return_value = good
        result = self.decide(agent, "not json", allowed=("left", "right"))
        self.assertEqual(result["direction"], "left")
        self.assertEqual(agent.stair, "up")
        self.assertEqual(agent.todo_list[0]["status"], "completed")
        self.assertEqual(agent.todo_list[0]["result"], "Chair visible by window")
        self.assertEqual(agent.last_planner_retries, 1)
        self.assertEqual(agent.last_planner_error, "")
        agent.model.generate.assert_called_once()
        self.assertEqual(agent.model.generate.call_args.kwargs["temperature"], 0.0)

    def test_exhausted_retries_fall_back_to_an_allowed_safe_direction(self):
        agent = self.make_agent(retries=2)
        agent.model.generate.side_effect = ["bad", '{"action":"navigate to forward"}', "still bad"]
        result = self.decide(agent, "bad", allowed=("left", "right"))
        self.assertEqual(
            result,
            {
                "action": "NAVIGATE",
                "direction": "left",
                "progress_analysis": "Language-planner output rejected",
                "reasoning": "Safe fallback: direction_not_allowed",
                "stop_signal": False,
            },
        )
        self.assertEqual(agent.model.generate.call_count, 2)
        self.assertEqual(agent.last_planner_retries, 2)
        self.assertEqual(agent.last_planner_error, "direction_not_allowed")
        self.assertEqual(agent.todo_list[0]["status"], "pending")

    def test_invalid_todo_updates_do_not_mutate_plan(self):
        agent = self.make_agent(todo=[
            {"content": "Find chair", "status": "pending", "result": ""}
        ])
        result = self.decide(
            agent,
            reply(todo_updates=[{"index": False, "status": "completed", "result": "seen"}]),
        )
        self.assertTrue(result["direction"] == "left")
        self.assertEqual(agent.todo_list[0]["status"], "pending")

    def test_valid_backtrack_is_returned_without_retry(self):
        agent = self.make_agent()
        result = self.decide(agent, reply(action="backtrack to 0"))
        self.assertEqual(result["action"], "BACKTRACK")
        self.assertEqual(result["waypoint"], 0)
        agent.model.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
