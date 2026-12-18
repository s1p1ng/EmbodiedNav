from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

habitat_root = str(Path(__file__).resolve().parents[1])
with patch.object(sys, "path", [habitat_root] + sys.path):
    from verifier.stop import DepthSettings, StopMemory, check_stop, target_depth
    from verifier.subgoals import initial_tasks, pending, review_subgoals
    from verifier.views import current_views, previous_views, read_reply


class SubgoalTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [pending("Locate the room"), pending("Find the bed")]
        self.claim = dict(index=1, status="completed", result="Bed seen to the left")
        self.check = dict(index=1, supported=True, observation="A bed is visible", view="left")
        self.review = Mock(return_value={"checks": [self.check]})

    def apply(self, *updates):
        return review_subgoals(self.tasks, list(updates), {"left", "right"}, self.review)

    def test_initial_plan_is_unverified(self):
        item = dict(content="Find the bed", status="completed", result="Saw the bed")
        self.assertEqual(initial_tasks([item], "instruction"), [pending("Find the bed")])
        self.assertEqual(initial_tasks([], "instruction"), [pending("instruction")])

    def test_missing_results_are_not_sent_for_review(self):
        for result in (None, "", "   ", "Not  sure.", "unknown", 1, False, [], {}, "不确定"):
            with self.subTest(result=result):
                decisions = self.apply(dict(self.claim, result=result))
                self.assertEqual(decisions[0]["reason"], "missing_result")
                self.assertEqual(self.tasks[1]["status"], "pending")
        self.review.assert_not_called()

    def test_inserted_goal_has_same_checks(self):
        for op in ("add", "insert"):
            decisions = self.apply(dict(op=op, content="Enter bedroom", status="completed"))
            self.assertEqual(decisions[0]["reason"], "missing_result")
            self.assertEqual(self.tasks[-1]["status"], "pending")
        self.review.assert_not_called()

    def test_out_of_order_completion_uses_review_observation(self):
        self.apply(self.claim)
        self.assertEqual(self.tasks[0]["status"], "pending")
        self.assertEqual(self.tasks[1]["status"], "completed")
        self.assertEqual(self.tasks[1]["result"], self.check["observation"])
        self.review.assert_called_once_with([{"index": 1, "task": "Find the bed"}])

    def test_batch_uses_indices_after_insert_and_remove(self):
        self.check["index"] = 2
        self.review.return_value["checks"].append(dict(self.check, index=0, supported=False))
        updates = [
            self.claim,
            dict(op="insert", index=0, content="Go left", status="completed", result="Turned"),
            dict(op="remove", index=1),
            dict(op="insert", index=1, content="Check the door"),
        ]
        self.apply(*updates)
        self.review.assert_called_once_with([
            {"index": 0, "task": "Go left"}, {"index": 2, "task": "Find the bed"},
        ])
        self.assertEqual([t["status"] for t in self.tasks], ["pending", "pending", "completed"])

    def test_rewrite_and_removal_cancel_stale_claims(self):
        self.apply(self.claim, dict(op="rewrite", index=1, content="Find a sofa"))
        self.assertEqual(self.tasks[1], pending("Find a sofa"))
        self.apply(self.claim, dict(op="remove", index=1))
        self.assertEqual(self.tasks, [pending("Locate the room")])
        self.review.assert_not_called()

    def test_verified_result_is_stable_until_explicit_reopen(self):
        self.apply(self.claim)
        self.apply(dict(op="rewrite", index=1, content="Different goal"),
                   dict(index=1, result="unverified"), self.claim)
        self.assertEqual(self.tasks[1]["content"], "Find the bed")
        self.assertEqual(self.tasks[1]["result"], "A bed is visible")
        self.review.assert_called_once()
        self.apply(dict(index=1, status="pending"))
        self.assertEqual(self.tasks[1], pending("Find the bed"))

    def test_missing_ambiguous_and_invalid_evidence(self):
        for answer in (
            None, [], {}, {"checks": {}}, {"checks": [self.check, self.check]},
            {"checks": [dict(self.check, index=True)]},
            {"checks": [dict(self.check, supported="true")]},
            {"checks": [dict(self.check, observation="")]},
            {"checks": [dict(self.check, observation="<visual evidence>")]},
            {"checks": [dict(self.check, view="absent")]},
        ):
            with self.subTest(reply=answer):
                self.review.return_value = answer
                self.apply(self.claim)
                self.assertEqual(self.tasks[1], pending("Find the bed"))

    def test_malformed_operations_do_not_change_tasks(self):
        before = [dict(item) for item in self.tasks]
        self.apply(None, "bad", dict(op="remove", index=-1), dict(op="remove", index=False),
                   dict(op="insert", index=3, content="door"), dict(op="update", index="0"),
                   dict(op="rewrite", index=1, content=""), dict(op="invalid", index=0))
        self.assertEqual(self.tasks, before)
        self.review.assert_not_called()

    def test_no_images_means_no_verification(self):
        result = review_subgoals(self.tasks, [self.claim], set(), self.review)
        self.assertEqual(result[0]["reason"], "missing_views")
        self.assertEqual(self.tasks[1]["status"], "pending")
        self.review.assert_not_called()


class StopTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((40, 60, 3), dtype=np.uint8)
        self.depth = np.full((40, 60), 0.8)
        self.frame = dict(angle=90, rgb=self.rgb, depth=self.depth)
        self.current = {"left": self.frame}
        self.settings = DepthSettings(normalized=False)
        self.reply = dict(decision="STOP", visible=True, view="left", bbox_2d=[0, 0, 1000, 1000])

    def check(self, **changes):
        return check_stop(dict(self.reply, **changes), self.current, self.settings)

    def test_normalized_depth_single_channel(self):
        self.frame["depth"] = ((self.depth - 0.1) / 4.9)[:, :, None]
        reason, distance = check_stop(self.reply, self.current, DepthSettings())
        self.assertEqual(reason, "verified")
        self.assertAlmostEqual(distance, 0.8)

    def test_roi_and_near_outliers(self):
        self.depth[:] = 3.0
        self.depth[0, 0] = 0.3
        self.depth[20:, 30:] = 0.6
        self.assertEqual(self.check(bbox_2d=[0, 0, 500, 500]), ("too_far", 3.0))
        self.assertEqual(self.check(bbox_2d=[500, 500, 1000, 1000]), ("verified", 0.6))

    def test_distance_boundary(self):
        self.depth[:] = 1.0
        self.assertEqual(self.check()[0], "too_far")
        self.depth[:] = 0.99
        self.assertEqual(self.check()[0], "verified")

    def test_invalid_depth_cannot_authorize_stop(self):
        for value in (0, np.nan, np.inf, -1, 5.0):
            self.depth[:] = value
            self.assertEqual(self.check()[0], "missing_depth")
        self.depth[18:22, 20:40] = 0.6
        self.assertEqual(self.check()[0], "missing_depth")
        for depth in (None, self.depth[:30], self.rgb):
            self.frame["depth"] = depth
            self.assertEqual(self.check()[0], "missing_depth")

    def test_malformed_and_tiny_boxes(self):
        for box in (None, [], [0, 1, 2], [0, 0, 4, 4], [5, 5, 4, 8],
                    [0, 0, 1200, 1000], [0, -1, 999, 999], [True, 0, 1000, 1000],
                    [0, 0, 900, np.nan], [0, 0, 900, "999"]):
            self.assertIsNone(target_depth(self.frame, box, self.settings))

    def test_history_is_not_current_evidence(self):
        self.assertEqual(self.check(view="history_1")[0], "missing_view")
        self.assertEqual(self.check(view="forward")[0], "missing_view")
        self.assertEqual(self.check(visible="true")[0], "unconfirmed")
        self.assertEqual(self.check(visible=False)[0], "unconfirmed")
        self.assertEqual(self.check(decision="CONTINUE")[0], "model_continue")
        self.assertEqual(self.check(decision="STOP or CONTINUE")[0], "invalid_response")

    def test_failure_policy_never_forces_stop(self):
        memory = StopMemory()
        self.assertEqual(memory.decide("missing_depth"), "RECHECK")
        self.assertEqual(memory.decide("too_far"), "APPROACH")
        for _ in range(6):
            self.assertEqual(memory.decide("model_continue"), "REPLAN")
        self.assertEqual(memory.decide("verified"), "STOP")
        self.assertEqual(memory.failures, 0)
        self.assertEqual(memory.feedback, "")

    def test_views_use_angles_and_reject_duplicates(self):
        frames = [dict(self.frame, angle=angle) for angle in (90, 0, 270, 180)]
        self.assertIs(current_views(frames)["right"], frames[2])
        self.assertEqual(current_views([self.frame, self.frame]), {})
        self.assertEqual(current_views([]), {})

    def test_invalid_images_are_not_evidence(self):
        self.assertEqual(current_views(None), {})
        for image in (None, "bad", self.depth, self.rgb[:0], self.rgb * np.nan):
            self.assertEqual(current_views([dict(angle=0, rgb=image)]), {})
            self.assertEqual(previous_views([None, dict(step=1, image=image)], [None], 2), {})
        views = current_views([dict(angle=0, rgb=self.rgb.astype(float))])
        self.assertIn("forward", views)

    def test_history_window_and_waypoint_fallback(self):
        history = [{"step": step, "image": self.rgb} for step in (0, 1, 2, 3, 4)]
        self.assertEqual(list(previous_views(history, [], 3)), ["history_1", "history_2"])
        waypoints = [dict(step=1, dir_image=self.rgb), dict(step=2, is_revisit=True)]
        self.assertEqual(list(previous_views([], waypoints, 3)), ["waypoint_1"])

    def test_invalid_replies(self):
        self.assertEqual(read_reply('{"decision":"CONTINUE","decision":"STOP"}'), {})
        for text in (None, "", "[]", "bad JSON", "1", "{}", '{"decision":"STOP"} {}'):
            self.assertEqual(read_reply(text), {})
        self.assertEqual(read_reply('```json\n{"decision":"STOP"}\n```'), {"decision": "STOP"})
