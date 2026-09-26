"""Tests for the OCEL-only coverage, association and staleness queries."""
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

from loopocel.freight_fixture_round4 import analysis, fixture   # noqa: E402

SCRATCH = Path(os.environ.get("R04_SCRATCH", Path(tempfile.gettempdir()) / "r04-fixture-tests"))


def _object(oid, typ, payload, time, relationships=(), states=()):
    attributes = [{"name": "payload", "time": time,
                   "value": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]
    attributes += [{"name": "state", "time": when,
                    "value": json.dumps(state, ensure_ascii=False, separators=(",", ":"))}
                   for when, state in states]
    return {"id": oid, "type": typ, "attributes": attributes,
            "relationships": [{"objectId": target, "qualifier": qualifier}
                              for qualifier, target in relationships]}


def _event(eid, typ, time, relationships):
    return {"id": eid, "type": typ, "time": time, "attributes": [],
            "relationships": [{"objectId": target, "qualifier": qualifier}
                              for qualifier, target in relationships]}


def prompt_sourced_log() -> dict:
    """A minimal log whose only admission path runs through hasSourcePrompt.

    prompt:1 directly admits result:1. prompt:2 admits no result directly and
    holds no ActionResult source; its History reuses prompt:1 as a whole, so the
    result reaches prompt:2 only through History hasSourcePrompt Prompt
    hasActionResult ActionResult.
    """
    t = [f"2026-09-19T00:00:{second:02d}+00:00" for second in range(20)]
    objects = [
        _object("process:inv", "ProcessObject", {"quantity": 10}, t[0],
                states=[(t[0], {"quantity": 10}), (t[5], {"quantity": 7})]),
        _object("turn:0", "Turn", {"index": 0}, t[0], [("hasResponse", "response:0")]),
        _object("response:0", "Response", {"message": {}}, t[0],
                [("hasActionRequest", "request:1")]),
        _object("request:1", "ActionRequest", {"name": "look"}, t[0],
                [("hasExecution", "execution:1")]),
        _object("execution:1", "Execution", {"outcome": "success"}, t[1],
                [("producesResult", "result:1"), ("actOn", "process:inv")]),
        _object("result:1", "ActionResult",
                {"data": {"ok": True, "objects": [{"id": "process:inv", "quantity": 10}]}}, t[2],
                [("resultOf", "request:1"), ("describesObject", "process:inv")]),
        _object("turn:1", "Turn", {"index": 1}, t[3], [("hasPrompt", "prompt:1")]),
        _object("prompt:1", "Prompt", {"layout": ["result:1"]}, t[3],
                [("hasActionResult", "result:1")]),
        _object("turn:2", "Turn", {"index": 2}, t[8], [("hasPrompt", "prompt:2")]),
        _object("prompt:2", "Prompt", {"layout": ["history:1"]}, t[8],
                [("hasHistory", "history:1")]),
        _object("history:1", "History", {"sources": ["prompt:1"]}, t[8],
                [("hasSourcePrompt", "prompt:1")]),
    ]
    events = [
        _event("event:1", "ActionResult.Received", t[2], [("subject", "result:1")]),
        _event("event:2", "Prompt.Submitted", t[3], [("subject", "prompt:1")]),
        _event("event:3", "ProcessObject.StateChanged", t[6], [("subject", "process:inv")]),
        _event("event:4", "Prompt.Submitted", t[8], [("subject", "prompt:2")]),
    ]
    return {"objectTypes": [], "eventTypes": [], "objects": objects, "events": events}


class FixtureLogTests(unittest.TestCase):
    ocel: dict

    @classmethod
    def setUpClass(cls):
        directory = SCRATCH / "analysis-run"
        if directory.exists():
            shutil.rmtree(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        fixture.run(directory)
        cls.ocel = json.loads((directory / "loopocel.json").read_text())

    def test_full_coverage(self):
        found = analysis.coverage(self.ocel)
        self.assertEqual(found["classes"], "9/9")
        self.assertEqual(found["relations"], "16/16")
        self.assertEqual(found["baseline_event_types"], "14/14")
        self.assertEqual(found["classes_unexercised"], [])
        self.assertEqual(found["relations_unexercised"], [])
        self.assertEqual(found["baseline_event_types_unexercised"], [])
        self.assertEqual(found["extension_event_types"], ["ProcessObject.Registered"])

    def test_coverage_rejects_an_object_type_outside_the_nine(self):
        changed = deepcopy(self.ocel)
        changed["objects"][0] = {**changed["objects"][0], "type": "Snapshot"}
        with self.assertRaises(analysis.QueryError):
            analysis.coverage(changed)

    def test_three_associations(self):
        found = analysis.three_associations(self.ocel)
        rows = {row["request"]: row for row in found["rows"]}
        self.assertEqual(found["requests"], 6)
        self.assertEqual(found["requests_with_differing_sets"], 5)
        self.assertEqual(rows["request:1.1"]["targetsObject"], ["order:O1"])
        self.assertEqual(rows["request:1.1"]["actOn"],
                         ["order:O1", "sailing:X", "sailing:Y"])
        self.assertEqual(rows["request:1.1"]["describesObject"], ["sailing:X", "sailing:Y"])
        self.assertEqual(rows["request:2.1"]["describesObject"], [])
        self.assertEqual(rows["request:5.1"]["actOn"], [])
        self.assertEqual(rows["request:5.1"]["targets_without_involvement"],
                         ["order:O1", "sailing:X"])
        self.assertFalse(rows["request:4.1"]["differ"])

    def test_staleness_counts(self):
        found = analysis.stale_descriptions(self.ocel)
        self.assertEqual(found["result_object_pairs"], 7)
        self.assertEqual(found["pairs_differing_at_reception"], 0)
        self.assertEqual(found["admission_pairs"], 24)
        self.assertEqual(found["admission_pairs_differing"], 9)
        self.assertEqual(found["admission_pairs_became_outdated"], 9)
        self.assertEqual(found["became_outdated_without_execution"], 7)
        self.assertEqual(found["became_outdated_with_execution"], 2)
        self.assertEqual(found["incomparable_receptions"], 0)
        self.assertEqual(found["incomparable_admissions"], 0)

    def test_staleness_evidence_path_for_the_exogenous_change(self):
        found = analysis.stale_descriptions(self.ocel)
        rows = [row for row in found["differing_admissions"]
                if row["object"] == "sailing:X" and row["result"] == "result:1.1"]
        self.assertEqual([row["prompt"] for row in rows],
                         [f"prompt:{n}" for n in range(2, 9)])
        self.assertEqual(rows[0]["path"], ["hasActionResult"])
        self.assertEqual(rows[1]["path"], ["hasHistory", "hasSourceActionResult"])
        for row in rows:
            self.assertEqual(row["differences"],
                             [{"attribute": "capacity", "described": 1, "recorded": 0}])
            self.assertFalse(row["changed_by_execution"])
            self.assertTrue(row["became_outdated"])

    def test_staleness_needs_a_reception_occurrence(self):
        changed = deepcopy(self.ocel)
        changed["events"] = [event for event in changed["events"]
                             if event["type"] != "ActionResult.Received"]
        with self.assertRaises(analysis.QueryError):
            analysis.stale_descriptions(changed)


class PromptSourcedAdmissionTests(unittest.TestCase):
    def test_admission_through_whole_source_prompt_reuse_is_found(self):
        log = prompt_sourced_log()
        found = analysis.stale_descriptions(log)
        by_prompt = {row["prompt"]: row for row in found["differing_admissions"]}
        self.assertEqual(found["pairs_differing_at_reception"], 0)
        self.assertEqual(found["admission_pairs"], 2)
        self.assertEqual(sorted(by_prompt), ["prompt:2"])
        self.assertEqual(by_prompt["prompt:2"]["path"],
                         ["hasHistory", "hasSourcePrompt", "hasActionResult"])
        self.assertEqual(by_prompt["prompt:2"]["differences"],
                         [{"attribute": "quantity", "described": 10, "recorded": 7}])
        self.assertTrue(by_prompt["prompt:2"]["became_outdated"])
        self.assertFalse(by_prompt["prompt:2"]["changed_by_execution"])

    def test_dropping_the_source_prompt_edge_hides_the_admission(self):
        log = prompt_sourced_log()
        for obj in log["objects"]:
            if obj["id"] == "history:1":
                obj["relationships"] = []
        found = analysis.stale_descriptions(log)
        self.assertEqual(found["admission_pairs"], 1)
        self.assertEqual(found["admission_pairs_differing"], 0)

    def test_cyclic_prompt_provenance_is_reported(self):
        log = prompt_sourced_log()
        for obj in log["objects"]:
            if obj["id"] == "prompt:1":
                obj["relationships"].append({"objectId": "history:2",
                                             "qualifier": "hasHistory"})
        log["objects"].append(_object("history:2", "History", {"sources": ["prompt:2"]},
                                      "2026-09-19T00:00:08+00:00",
                                      [("hasSourcePrompt", "prompt:2")]))
        with self.assertRaises(analysis.QueryError):
            analysis.stale_descriptions(log)


if __name__ == "__main__":
    unittest.main()
