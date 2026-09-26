"""Tests for the scripted fixture harness and its declared profile extensions."""
from __future__ import annotations

import hashlib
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

from loopocel.freight_ablation_round3 import scenario as business   # noqa: E402
from loopocel.freight_round1 import run as capture_module           # noqa: E402
from loopocel.freight_fixture_round4 import fixture                 # noqa: E402

SCRATCH = Path(os.environ.get("R04_SCRATCH", Path(tempfile.gettempdir()) / "r04-fixture-tests"))


def fresh(name: str) -> Path:
    directory = SCRATCH / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    return directory


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LogicalClockTests(unittest.TestCase):
    def test_installs_and_restores_both_modules(self):
        original = (capture_module.now, business.now)
        with fixture.logical_clock("2026-01-01T00:00:00+00:00") as tick:
            self.assertIs(capture_module.now, tick)
            self.assertIs(business.now, tick)
            self.assertEqual(tick(), "2026-01-01T00:00:00.000000+00:00")
            self.assertEqual(tick(), "2026-01-01T00:00:01.000000+00:00")
        self.assertEqual((capture_module.now, business.now), original)

    def test_restores_after_an_error(self):
        original = (capture_module.now, business.now)
        with self.assertRaises(RuntimeError):
            with fixture.logical_clock():
                raise RuntimeError("scripted failure")
        self.assertEqual((capture_module.now, business.now), original)


class WorldTests(unittest.TestCase):
    def test_published_listing_equals_current_state_at_the_start(self):
        world = fixture.build_world()
        for vid in ("sailing:X", "sailing:Y"):
            current = {k: v for k, v in world[vid].items() if k != "published_snapshot"}
            self.assertEqual(world[vid]["published_snapshot"], current)

    def test_sailing_x_is_eligible_until_its_capacity_is_consumed(self):
        world = fixture.build_world()
        self.assertTrue(business.feasible(world["order:O1"], world["sailing:X"]))
        world["sailing:X"]["capacity"] = 0
        self.assertFalse(business.feasible(world["order:O1"], world["sailing:X"]))
        self.assertTrue(business.feasible(world["order:O1"], world["sailing:Y"]))


class ExogenousPartyTests(unittest.TestCase):
    def test_shares_the_world_and_journals_separately(self):
        directory = fresh("exogenous")
        directory.mkdir(parents=True)
        with fixture.logical_clock():
            service = business.Service(directory, fixture.build_world(), fixture.CASE, "broad")
            other = fixture.ExogenousParty(service, directory / "exogenous")
            _, outcome, _, _, changes = other.invoke(
                "exogenous:1", "book_shipment",
                {"order_id": "order:O2", "vessel_id": "sailing:X"})
        self.assertEqual(outcome, "success")
        self.assertEqual(service.objects["sailing:X"]["capacity"], 0)
        self.assertEqual(sorted(change["id"] for change in changes),
                         ["order:O2", "sailing:X", "shipment:S2"])
        self.assertFalse((directory / "service.jsonl").exists())
        rows = [json.loads(line) for line
                in (directory / "exogenous" / "service.jsonl").read_text().splitlines()]
        self.assertEqual([row["execution_id"] for row in rows], ["exogenous:1"])

    def test_a_rejected_transition_is_reported_not_silently_detached(self):
        directory = fresh("exogenous-rejected")
        directory.mkdir(parents=True)
        with fixture.logical_clock():
            service = business.Service(directory, fixture.build_world(), fixture.CASE, "broad")
            other = fixture.ExogenousParty(service, directory / "exogenous")
            with self.assertRaises(fixture.FixtureError):
                other.invoke("exogenous:bad", "book_shipment",
                             {"order_id": "order:O2", "vessel_id": "sailing:missing"})


class RunTests(unittest.TestCase):
    directory: Path
    ocel: dict
    oracle: dict

    @classmethod
    def setUpClass(cls):
        cls.directory = fresh("run")
        cls.outcome = fixture.run(cls.directory)
        cls.ocel = json.loads((cls.directory / "loopocel.json").read_text())
        cls.oracle = json.loads((cls.directory / "harness-oracle.json").read_text())
        cls.objects = {obj["id"]: obj for obj in cls.ocel["objects"]}

    def payload(self, oid):
        attrs = [a for a in self.objects[oid]["attributes"] if a["name"] == "payload"]
        return json.loads(attrs[-1]["value"])

    def edges(self, oid, qualifier):
        return [edge["objectId"] for edge in self.objects[oid]["relationships"]
                if edge["qualifier"] == qualifier]

    def incoming(self, target, qualifier):
        return [oid for oid, obj in self.objects.items()
                for edge in obj["relationships"]
                if edge["qualifier"] == qualifier and edge["objectId"] == target]

    def test_preregistered_counts(self):
        self.assertEqual(
            {key: self.outcome[key] for key in
             ("turns", "failed_turns", "responses", "requests", "executions", "results",
              "requests_rejected_before_dispatch", "executions_rejected_by_service")},
            {"turns": 8, "failed_turns": 1, "responses": 7, "requests": 6, "executions": 5,
             "results": 6, "requests_rejected_before_dispatch": 1,
             "executions_rejected_by_service": 1})

    def test_failed_turn_has_a_prompt_and_no_response(self):
        failed = [event for event in self.ocel["events"] if event["type"] == "Turn.Failed"]
        self.assertEqual(len(failed), 1)
        turn = failed[0]["relationships"][0]["objectId"]
        self.assertEqual(turn, "turn:3")
        self.assertEqual(self.edges(turn, "hasResponse"), [])
        self.assertEqual(self.edges(turn, "hasPrompt"), ["prompt:3"])
        self.assertEqual(self.edges(turn, "hasNextTurn"), ["turn:4"])

    def test_retry_reuses_the_identical_input_and_the_same_history_object(self):
        third, fourth = self.payload("prompt:3"), self.payload("prompt:4")
        self.assertEqual(third["layout"], fourth["layout"])
        self.assertEqual(third["parameters"], fourth["parameters"])
        self.assertEqual(self.edges("prompt:3", "hasHistory"),
                         self.edges("prompt:4", "hasHistory"))
        turns = {turn["id"]: turn for turn in self.oracle["turns"]}
        self.assertEqual(turns["turn:3"]["request"]["messages"],
                         turns["turn:4"]["request"]["messages"])
        assembled = [event for event in self.ocel["events"]
                     if event["type"] == "History.Assembled"
                     and event["relationships"][0]["objectId"]
                     == self.edges("prompt:3", "hasHistory")[0]]
        self.assertEqual(len(assembled), 1, "a reused History is assembled once")

    def test_pre_dispatch_rejection_has_no_execution(self):
        rejected = [event for event in self.ocel["events"]
                    if event["type"] == "ActionRequest.Rejected"]
        self.assertEqual(len(rejected), 1)
        request = rejected[0]["relationships"][0]["objectId"]
        self.assertEqual(self.payload(request)["name"], "join_waitlist")
        self.assertEqual(self.edges(request, "hasExecution"), [])
        self.assertEqual(sorted(self.edges(request, "targetsObject")),
                         ["order:O1", "sailing:X"])
        dispatched = [event for event in self.ocel["events"]
                      if event["type"] == "ActionRequest.Dispatched"
                      and event["relationships"][0]["objectId"] == request]
        self.assertEqual(dispatched, [])
        feedback = [oid for oid in self.objects
                    if self.objects[oid]["type"] == "ActionResult"
                    and self.edges(oid, "resultOf") == [request]]
        self.assertEqual(len(feedback), 1)
        self.assertEqual(self.incoming(feedback[0], "producesResult"), [])
        self.assertEqual(self.edges(feedback[0], "describesObject"), [])

    def test_exogenous_change_has_no_execution_participant(self):
        changes = [event for event in self.ocel["events"]
                   if event["type"] in ("ProcessObject.Created", "ProcessObject.StateChanged")]
        without = [event for event in changes
                   if not any(rel["qualifier"] == "execution"
                              for rel in event["relationships"])]
        self.assertEqual(
            sorted(event["relationships"][0]["objectId"] for event in without),
            ["order:O2", "sailing:X", "shipment:S2"])
        self.assertEqual(len(without), 3)

    def test_stale_result_content_is_preserved(self):
        listing = self.payload("result:1.1")["data"]["objects"]
        described = {item["id"]: item for item in listing}
        self.assertEqual(described["sailing:X"]["capacity"], 1)
        states = [json.loads(a["value"]) for a in self.objects["sailing:X"]["attributes"]
                  if a["name"] == "state"]
        self.assertEqual(states[-1]["capacity"], 0)

    def test_history_sources_the_first_prompt(self):
        histories = [oid for oid, obj in self.objects.items() if obj["type"] == "History"]
        self.assertTrue(histories)
        for hid in histories:
            self.assertEqual(self.edges(hid, "hasSourcePrompt"), ["prompt:1"])

    def test_two_runs_are_byte_identical(self):
        other = fresh("run-determinism")
        fixture.run(other)
        for name in ("capture.jsonl", "harness-oracle.json", "loopocel.json",
                     "service.jsonl", "exogenous/service.jsonl", "protocol.json"):
            self.assertEqual(digest(self.directory / name), digest(other / name), name)

    def test_a_run_refuses_an_existing_directory(self):
        with self.assertRaises(FileExistsError):
            fixture.run(self.directory)


if __name__ == "__main__":
    unittest.main()
