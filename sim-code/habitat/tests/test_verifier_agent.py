import importlib
import json
import logging
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

habitat_root = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(habitat_root)] + sys.path):
    from verifier import build_agent

offline_keys = {"LA_API_KEY": "offline", "VA_API_KEY": "offline"}


def load_agents():
    package = ModuleType("vlnce_baselines")
    package.__path__ = [str(habitat_root / "vlnce_baselines")]
    habitat = ModuleType("habitat")
    habitat.logger = logging.getLogger("offline")
    api = ModuleType("vlnce_baselines.utils.api")
    api.LaViRA_API = Mock
    visualization = ModuleType("vlnce_baselines.utils.visualization")
    visualization.LaViRAVisualizer = Mock
    modules = {
        "vlnce_baselines": package, "habitat": habitat,
        "vlnce_baselines.utils.api": api,
        "vlnce_baselines.utils.visualization": visualization,
    }
    with patch.dict(sys.modules, modules):
        agent = importlib.import_module("verifier.agent")
        modules["vlnce_baselines.agent"] = sys.modules["vlnce_baselines.agent"]
        modules["verifier.agent"] = agent
        return agent.VLMReasoningAgent, agent.VerifiedAgent, modules


OriginalAgent, VerifiedAgent, offline_modules = load_agents()


def agent_for(**options):
    options.setdefault("task_type", "OBJNAV")
    with patch.dict(os.environ, offline_keys):
        return VerifiedAgent(Mock(), **options)


def replies(agent, *items):
    answers = []
    for item in items:
        answers.append(item if isinstance(item, str) else json.dumps(item))
    agent.model.generate.side_effect = answers


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = agent_for(use_subgoal_verifier=True, use_stop_verifier=True)
        self.instruction = "Find the chair"
        self.frames = []
        for i in range(4):
            rgb = np.full((30, 40, 3), i, dtype=np.uint8)
            depth = np.full((30, 40, 1), 0.5, dtype=np.float32)
            self.frames.append(dict(rgb=rgb, depth=depth, angle=i * 90))
        self.frames[1]["depth"][:] = 0.12
        self.points = [dict(step=12, panorama_frames=self.frames)]
        self.stop = dict(decision="STOP", view="left", visible=True, bbox_2d=[0, 0, 1000, 1000])
        self.plan = dict(todos=[dict(content="Find the chair", status="completed")])
        self.update = dict(index=0, status="completed", result="Planner claims chair is here")
        self.action = dict(action="navigate to left", stop=False, todo_updates=[self.update])
        self.check = dict(index=0, supported=True, observation="A wooden chair is visible", view="left")

    def navigate(self):
        return self.agent.navigate_or_backtrack(self.instruction, self.points, episode_id="a", step=12)

    def stop_check(self, history=None):
        return self.agent.double_check_stop(self.instruction, self.frames, self.points,
                                            episode_id="a", step=30, history_images=history)

    def test_live_agent_methods_and_blind_review(self):
        replies(self.agent, self.plan, self.action, dict(checks=[self.check]))
        self.assertEqual(self.navigate()["direction"], "left")
        self.assertEqual(self.agent.todo_list[0]["status"], "completed")
        self.assertEqual(self.agent.todo_list[0]["result"], self.check["observation"])
        self.assertEqual(self.agent.model.generate.call_count, 3)
        content = self.agent.model.generate.call_args.kwargs["messages"][0]["content"]
        self.assertNotIn(self.update["result"], content[0]["text"])
        self.assertEqual(self.agent.events[0]["reason"], "verified")
        self.assertIsNone(self.agent._context)

    def test_missing_result_never_invokes_another_model_call(self):
        self.update["result"] = "Not sure"
        replies(self.agent, self.plan, self.action)
        self.navigate()
        self.assertEqual(self.agent.model.generate.call_count, 2)
        self.assertEqual(self.agent.todo_list[0]["status"], "pending")
        self.assertIn("pending", self.agent.todo_verification_feedback)

    def test_replayed_panorama_is_not_a_new_observation(self):
        for change in (dict(is_revisit=True), dict(step=1)):
            self.agent.reset()
            self.points = [dict(step=12, panorama_frames=self.frames)]
            self.points[0].update(change)
            replies(self.agent, self.plan, self.action)
            self.navigate()
            self.assertEqual(self.agent.todo_list[0]["status"], "pending")
            self.assertEqual(self.agent.events[-1]["reason"], "missing_views")

    def test_unconfirmed_subgoal_does_not_block_verified_stop(self):
        replies(self.agent, self.plan, self.action, "invalid", self.stop)
        self.navigate()
        self.assertEqual(self.agent.todo_list[0]["status"], "pending")
        self.assertTrue(self.stop_check()[0])

    def test_stop_uses_task_specific_text_and_bounded_history(self):
        history = [dict(step=i, image=Image.new("RGB", (4, 4))) for i in range(6)]
        replies(self.agent, self.stop)
        accepted, result = self.stop_check(history)
        self.assertTrue(accepted)
        self.assertAlmostEqual(result["distance_m"], 0.688, places=5)
        content = self.agent.model.generate.call_args.kwargs["messages"][0]["content"]
        self.assertIn("Find the chair", content[0]["text"])
        self.assertNotIn("Final Target:", content[0]["text"])
        images = [item for item in content if item["type"] == "image_url"]
        self.assertEqual(len(images), 6)
        self.assertEqual(content[1]["text"], "Earlier view history_4")
        self.assertEqual(content[3]["text"], "Earlier view history_5")
        self.assertEqual(content[5]["text"], "Current view forward")

    def test_history_only_or_missing_target_box_cannot_stop(self):
        replies(self.agent, dict(self.stop, view="history_1"), dict(decision="STOP"))
        history = [dict(step=1, image=Image.new("RGB", (4, 4)))]
        self.assertFalse(self.stop_check(history)[0])
        self.assertFalse(self.stop_check()[0])
        self.assertEqual(self.agent.events[0]["reason"], "missing_view")

    def test_repeated_denials_and_reset_between_episodes(self):
        replies(self.agent, *[dict(self.stop, view="forward")] * 3)
        for recovery in ("APPROACH", "APPROACH", "REPLAN"):
            accepted, data = self.stop_check()
            self.assertFalse(accepted)
            self.assertEqual(data["decision"], "CONTINUE")
            self.assertEqual(data["recovery"], recovery)
        self.agent.todo_verification_feedback = "previous feedback"
        self.agent.reset()
        self.assertFalse(self.agent.events)
        self.assertEqual(self.agent.stop_memory.failures, 0)
        self.assertEqual(self.agent.stop_memory.feedback, "")
        self.assertEqual(self.agent.todo_verification_feedback, "")
        self.assertIsNone(self.agent.todo_list)

    def test_rejection_feedback_is_used_once(self):
        replies(self.agent, dict(self.stop, view="forward"), self.plan, {}, {})
        self.stop_check()
        feedback = self.agent.stop_memory.feedback
        self.navigate()
        self.navigate()
        calls = self.agent.model.generate.call_args_list
        self.assertIn(feedback, calls[-2].kwargs["messages"][0]["content"][-1]["text"])
        self.assertNotIn(feedback, calls[-1].kwargs["messages"][0]["content"][-1]["text"])

    def test_independent_switches(self):
        for subgoals in (False, True):
            for stop in (False, True):
                with self.subTest(subgoals=subgoals, stop=stop):
                    self.agent = agent_for(use_subgoal_verifier=subgoals, use_stop_verifier=stop)
                    self.update["result"] = "not sure"
                    replies(self.agent, self.plan, self.action, dict(decision="STOP"))
                    self.navigate()
                    self.assertEqual(self.agent.todo_list[0]["status"] == "pending", subgoals)
                    self.assertEqual(self.stop_check()[0], not stop)
                    self.assertEqual(self.agent.model.generate.call_count, 3)

    def test_factory_defaults_and_task_scope(self):
        switches = SimpleNamespace()
        config = SimpleNamespace(TASK_TYPE="OBJNAV", EVAL=switches)
        with patch.dict(sys.modules, offline_modules), patch.dict(os.environ, offline_keys):
            self.assertIs(type(build_agent(Mock(), config)), OriginalAgent)
            switches.USE_SUBGOAL_VERIFIER = True
            self.assertTrue(build_agent(Mock(), config).use_subgoal_verifier)
            switches.USE_TODO_LIST = False
            self.assertIs(type(build_agent(Mock(), config)), OriginalAgent)
            switches.USE_STOP_VERIFIER = True
            for task in ("EQA", "VLN"):
                self.assertIs(type(build_agent(Mock(), config, task_type=task)), OriginalAgent)

    def test_factory_uses_sensor_and_distance_config(self):
        sensor = SimpleNamespace(MIN_DEPTH=0.2, MAX_DEPTH=6.0)
        config = SimpleNamespace(TASK_TYPE="OBJNAV", EVAL=SimpleNamespace(USE_STOP_VERIFIER=True))
        config.TASK_CONFIG = SimpleNamespace(
            SIMULATOR=SimpleNamespace(DEPTH_SENSOR=sensor),
            TASK=SimpleNamespace(SUCCESS_DISTANCE=0.7),
        )
        with patch.dict(sys.modules, offline_modules), patch.dict(os.environ, offline_keys):
            self.agent = build_agent(Mock(), config)
            self.assertTrue(self.agent.depth_settings.normalized)
            replies(self.agent, self.stop)
            accepted, data = self.stop_check()
            self.assertFalse(accepted)
            self.assertEqual(data["verification"], "too_far")
            self.assertAlmostEqual(data["distance_m"], 0.896, places=5)
            sensor.NORMALIZE_DEPTH = False
            self.agent = build_agent(Mock(), config)
            replies(self.agent, dict(self.stop, view="forward"))
            self.assertTrue(self.stop_check()[0])

    def test_failed_review_cannot_approve_completion_or_stop(self):
        self.agent.model.generate.side_effect = [
            json.dumps(self.plan), json.dumps(self.action), TimeoutError(), ConnectionError(),
        ]
        with self.assertLogs("offline", level="WARNING"):
            self.navigate()
            self.assertEqual(self.agent.todo_list[0]["status"], "pending")
            self.assertFalse(self.stop_check()[0])
        self.assertEqual(self.agent.events[-1]["reason"], "invalid_response")

    def test_no_current_view_skips_model_and_rejects_stop(self):
        self.frames = []
        self.assertFalse(self.stop_check()[0])
        self.agent.model.generate.assert_not_called()
        self.assertEqual(self.agent.events[-1]["reason"], "missing_view")

    def test_log_records_rejected_stop_without_images(self):
        replies(self.agent, dict(self.stop, view="forward"))
        with self.assertLogs("offline", level="INFO") as log:
            self.stop_check()
        event = json.loads(log.records[-1].getMessage().split(" ", 1)[1])
        self.assertEqual(event["proposed"], "STOP")
        self.assertEqual(event["decision"], "CONTINUE")
        self.assertEqual(event["episode_id"], "a")
        self.assertEqual(event["step"], 30)
        self.assertEqual(event["view"], "forward")
        self.assertNotIn("image", event)

    def test_defaults_delegate_to_original(self):
        self.agent = agent_for()
        with patch.object(OriginalAgent, "double_check_stop", return_value=(True, {})) as check:
            self.assertEqual(self.stop_check(), (True, {}))
            check.assert_called_once()
        with patch.object(OriginalAgent, "_apply_todo_updates") as update:
            self.agent._apply_todo_updates([self.update])
            update.assert_called_once_with([self.update])

    def test_other_tasks_and_disabled_memory(self):
        for task in ("VLN", "EQA"):
            agent = agent_for(task_type=task, use_subgoal_verifier=True, use_stop_verifier=True)
            self.assertFalse(agent.use_subgoal_verifier)
            self.assertFalse(agent.use_stop_verifier)
        agent = agent_for(use_todo_list=False, use_subgoal_verifier=True, use_stop_verifier=True)
        self.assertFalse(agent.use_subgoal_verifier)
        self.assertTrue(agent.use_stop_verifier)
