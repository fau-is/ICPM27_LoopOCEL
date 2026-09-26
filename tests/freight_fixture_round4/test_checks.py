"""Tests for the round-four independent checks and fault injection.

Each check is exercised twice: it must pass on the recorded fixture, and it must
fail on a targeted corruption of exactly the evidence it is responsible for.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from loopocel.freight_fixture_round4 import checks, fixture   # noqa: E402

SCRATCH = Path(os.environ.get("R04_SCRATCH", Path(tempfile.gettempdir()) / "r04-fixture-tests"))


def _find(ocel, oid):
    return next(obj for obj in ocel["objects"] if obj["id"] == oid)


class CheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = SCRATCH / "checks-run"
        if directory.exists():
            shutil.rmtree(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        fixture.run(directory)
        cls.directory = directory
        cls.ocel = json.loads((directory / "loopocel.json").read_text())
        cls.oracle = json.loads((directory / "harness-oracle.json").read_text())
        cls.agent = directory / "service.jsonl"
        cls.exogenous = directory / "exogenous" / "service.jsonl"

    # ---- passing on the recorded evidence

    def test_turn_outcomes_pass(self):
        found = checks.turn_outcomes(self.ocel)
        self.assertTrue(found["passed"])
        self.assertEqual(found["turns"], 8)
        self.assertEqual(found["failed_turns"], ["turn:3"])
        self.assertTrue(found["failed_turn_continuations"]["turn:3"]["evidenced_continuation"])

    def test_request_disposition_passes(self):
        found = checks.request_disposition(self.ocel)
        self.assertTrue(found["passed"])
        self.assertEqual(found["requests"], 6)
        self.assertEqual(found["rejected_before_dispatch"], ["request:5.1"])

    def test_state_change_provenance_passes(self):
        found = checks.state_change_provenance(self.ocel, self.agent, self.exogenous)
        self.assertTrue(found["passed"])
        self.assertTrue(found["agent_journal_covers_executions"])
        self.assertTrue(found["single_registration_boundary"])
        self.assertEqual(found["exogenous_versions"], 3)
        transition = found["exogenous_transitions"][0]
        self.assertEqual(transition["journal_changed"], transition["ocel_changed"])
        self.assertTrue(transition["world_before_matches"])
        self.assertTrue(transition["world_after_matches"])
        self.assertTrue(transition["label_is_not_an_object"])

    def test_result_journal_passes(self):
        found = checks.result_journal(self.ocel, self.agent)
        self.assertTrue(found["passed"])
        kinds = {row["result"]: row["kind"] for row in found["rows"]}
        self.assertEqual(kinds["result:5.1"], "request_level_feedback")
        self.assertEqual(kinds["result:1.1"], "execution_result")

    def test_carry_forward_history_passes(self):
        found = checks.carry_forward_history(self.ocel)
        self.assertTrue(found["passed"])
        self.assertEqual(found["prompts"], 8)
        self.assertEqual(list(found["reused_histories"].values()),
                         [["prompt:3", "prompt:4"]])
        self.assertTrue(all(count == 1 for count in found["history_assembly_events"].values()))

    # ---- failing on a targeted corruption

    def test_turn_outcomes_detect_a_response_on_a_failed_turn(self):
        changed = deepcopy(self.ocel)
        _find(changed, "turn:3")["relationships"].append(
            {"objectId": "response:4", "qualifier": "hasResponse"})
        self.assertFalse(checks.turn_outcomes(changed)["passed"])

    def test_request_disposition_detects_a_fabricated_dispatch(self):
        changed = deepcopy(self.ocel)
        rejected = next(event for event in changed["events"]
                        if event["type"] == "ActionRequest.Rejected")
        rejected["type"] = "ActionRequest.Dispatched"
        self.assertFalse(checks.request_disposition(changed)["passed"])

    def test_state_change_provenance_detects_a_deleted_exogenous_event(self):
        changed = deepcopy(self.ocel)
        changed["events"] = [
            event for event in changed["events"]
            if not (event["type"] == "ProcessObject.StateChanged"
                    and event["relationships"][0]["objectId"] == "sailing:X"
                    and not any(rel["qualifier"] == "execution"
                                for rel in event["relationships"]))]
        self.assertFalse(
            checks.state_change_provenance(changed, self.agent, self.exogenous)["passed"])

    def test_state_change_provenance_detects_a_deleted_creation_event(self):
        changed = deepcopy(self.ocel)
        changed["events"] = [event for event in changed["events"]
                             if not (event["type"] == "ProcessObject.Created"
                                     and event["relationships"][0]["objectId"] == "shipment:S1")]
        self.assertFalse(
            checks.state_change_provenance(changed, self.agent, self.exogenous)["passed"])

    def test_result_journal_detects_rewritten_returned_data(self):
        changed = deepcopy(self.ocel)
        obj = _find(changed, "result:1.1")
        attr = next(a for a in obj["attributes"] if a["name"] == "payload")
        payload = json.loads(attr["value"])
        payload["data"]["objects"][0]["capacity"] = 0
        attr["value"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self.assertFalse(checks.result_journal(changed, self.agent)["passed"])

    def test_result_journal_detects_an_execution_on_request_level_feedback(self):
        changed = deepcopy(self.ocel)
        _find(changed, "request:5.1")["relationships"].append(
            {"objectId": "execution:6.1.1", "qualifier": "hasExecution"})
        self.assertFalse(checks.result_journal(changed, self.agent)["passed"])

    def test_carry_forward_history_detects_a_dropped_source(self):
        changed = deepcopy(self.ocel)
        obj = _find(changed, "history:6")
        obj["relationships"] = [edge for edge in obj["relationships"]
                                if edge["qualifier"] != "hasSourcePrompt"]
        self.assertFalse(checks.carry_forward_history(changed)["passed"])

    def test_carry_forward_history_detects_a_dropped_result(self):
        changed = deepcopy(self.ocel)
        obj = _find(changed, "history:6")
        obj["relationships"] = [edge for edge in obj["relationships"]
                                if edge["qualifier"] != "hasSourceActionResult"]
        found = checks.carry_forward_history(changed)
        self.assertFalse(found["passed"])
        self.assertTrue(any(row["missing"] for row in found["rows"]))

    # ---- fault injection

    def test_every_mutation_is_detected(self):
        found = checks.fault_injection(self.ocel, self.oracle, self.agent, self.exogenous)
        self.assertEqual(found["mutations"], 8)
        self.assertTrue(found["passed"])
        for row in found["rows"]:
            self.assertTrue(row["detected"], row["mutation"])
            self.assertTrue(row["detected_by"], row["mutation"])

    def test_fault_injection_requires_the_new_content(self):
        without = deepcopy(self.ocel)
        without["events"] = [event for event in without["events"]
                             if event["type"] != "Turn.Failed"]
        with self.assertRaises(checks.CheckError):
            checks.fault_injection(without, self.oracle, self.agent, self.exogenous)


if __name__ == "__main__":
    unittest.main()
