"""Offline checks for paired disclosure, genuine execution, and task feasibility."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from loopocel.freight_ablation_round3.scenario import Service, build_scenarios, feasible, task_text, tool_schema


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.scenario = build_scenarios()[0]
        self.service = self.make(self.scenario, "broad")
        self.sequence = 0

    def make(self, scenario, disclosure):
        return Service(self.directory, scenario["initial_objects"], scenario, disclosure)

    def call(self, name, args, service=None):
        self.sequence += 1
        return (service or self.service).invoke(f"execution:{self.sequence}", name, args)

    def book(self, role=1, service=None, scenario=None):
        s = scenario or self.scenario
        return self.call("book_shipment", {"order_id": s["order_id"],
                         "vessel_id": s["sailing_ids"][role]}, service)

    def test_exactly_twenty_balanced_worlds_with_independent_mutable_state(self):
        worlds = build_scenarios()
        self.assertEqual(len(worlds), 20)
        self.assertEqual(len({s["id"] for s in worlds}), 20)
        from collections import Counter
        self.assertEqual(set(Counter(s["archetype"] for s in worlds).values()), {5})
        worlds[0]["initial_objects"][worlds[0]["order_id"]]["units"] = 999
        self.assertNotEqual(build_scenarios()[0]["initial_objects"][worlds[0]["order_id"]]["units"], 999)

    def test_disclosure_is_nested_exact_projection_and_world_is_unchanged(self):
        for s in build_scenarios():
            with self.subTest(s=s["id"]):
                narrow, broad = self.make(s, "narrow"), self.make(s, "broad")
                args = {"order_id": s["order_id"]}
                nr = self.call("list_sailings", args, narrow)
                br = self.call("list_sailings", args, broad)
                self.assertEqual(len(nr[0]["objects"]), 1)
                self.assertEqual(len(br[0]["objects"]), 3)
                self.assertEqual(nr[0]["objects"], br[0]["objects"][:1])
                self.assertEqual(nr[3], [s["sailing_ids"][0]])
                self.assertEqual(nr[4], [])
                self.assertEqual(br[4], [])
                self.assertEqual(narrow.objects, broad.objects)
                self.assertEqual(narrow.objects, s["initial_objects"])

    def test_inspection_recovers_undisclosed_current_record_in_both_conditions(self):
        for disclosure in ("narrow", "broad"):
            service = self.make(self.scenario, disclosure)
            vid = self.scenario["sailing_ids"][1]
            result, outcome, acted, described, changes = self.call(
                "inspect_sailing", {"vessel_id": vid}, service)
            self.assertEqual(outcome, "success")
            self.assertEqual(described, [vid])
            self.assertEqual(acted, [vid])
            self.assertNotIn("published_snapshot", result["objects"][0])
            self.assertEqual(changes, [])

    def test_stale_source_is_coherent_and_not_mutated_into_current_record(self):
        for s in build_scenarios():
            a = s["initial_objects"][s["sailing_ids"][0]]
            order = s["initial_objects"][s["order_id"]]
            self.assertTrue(feasible(order, a["published_snapshot"]))
            self.assertEqual(feasible(order, a), s["archetype"] == "stable_control")
            self.assertEqual(a["published_snapshot"]["version"], 0)
            self.assertEqual(a["version"], 0 if s["archetype"] == "stable_control" else 1)

    def test_booking_rejects_each_current_challenge_without_state_changes(self):
        for s in build_scenarios()[:15]:
            service = self.make(s, "broad")
            before = deepcopy(service.objects)
            result, outcome, acted, described, changes = self.book(0, service, s)
            self.assertEqual(outcome, "rejected")
            self.assertFalse(result["ok"])
            self.assertEqual(service.objects, before)
            self.assertEqual(described, [])
            self.assertEqual(changes, [])
            self.assertEqual(set(acted), {s["order_id"], s["sailing_ids"][0]})

    def test_no_inspection_guard_and_valid_booking_updates_exactly_three_objects(self):
        before = deepcopy(self.service.objects)
        result, outcome, acted, described, changes = self.book()
        s = self.scenario
        self.assertEqual(outcome, "success")
        self.assertEqual({c["id"] for c in changes}, {s["order_id"], s["sailing_ids"][1], s["shipment_id"]})
        self.assertEqual(set(described), {s["order_id"], s["shipment_id"]})
        self.assertEqual(self.service.objects[s["sailing_ids"][1]]["published_snapshot"],
                         before[s["sailing_ids"][1]]["published_snapshot"])
        units = before[s["order_id"]]["units"]
        self.assertEqual(self.service.objects[s["sailing_ids"][1]]["capacity"],
                         before[s["sailing_ids"][1]]["capacity"] - units)

    def test_repeat_booking_cannot_decrement_capacity_again(self):
        self.book()
        before = deepcopy(self.service.objects)
        self.assertEqual(self.book()[1], "rejected")
        self.assertEqual(self.service.objects, before)

    def test_strict_time_boundaries_and_wrong_route_reject(self):
        s = self.scenario
        for key, value in (("departure_days", s["initial_objects"][s["order_id"]]["earliest_departure_days"]),
                           ("arrival_days", s["initial_objects"][s["order_id"]]["latest_arrival_days"]),
                           ("destination", "Boston")):
            service = self.make(s, "broad")
            service.objects[s["sailing_ids"][1]][key] = value
            before = deepcopy(service.objects)
            self.assertEqual(self.book(service=service)[1], "rejected")
            self.assertEqual(service.objects, before)

    def test_every_world_and_condition_has_a_complete_no_history_action_path(self):
        for s in build_scenarios():
            for disclosure in ("narrow", "broad"):
                service = self.make(s, disclosure)
                chosen = s["optimal_eligible_ids"][0]
                self.assertEqual(self.call("inspect_sailing", {"vessel_id": chosen}, service)[1], "success")
                self.assertEqual(self.call("book_shipment", {"order_id": s["order_id"], "vessel_id": chosen}, service)[1], "success")
                result = self.call("get_shipment", {"shipment_id": s["shipment_id"]}, service)[0]
                status = result["objects"][0]["status"]
                self.assertEqual(self.call("record_customer_update", {"shipment_id": s["shipment_id"], "status": status}, service)[1], "success")
                self.assertEqual(service.objects[s["customer_id"]]["last_update"]["status"], "BOOKED")

    def test_false_notification_rejected_and_truthful_update_only_changes_customer(self):
        self.book()
        s = self.scenario
        before = deepcopy(self.service.objects)
        args = {"shipment_id": s["shipment_id"], "status": "CANCELLED"}
        self.assertEqual(self.call("record_customer_update", args)[1], "rejected")
        self.assertEqual(self.service.objects, before)
        args["status"] = "BOOKED"
        result = self.call("record_customer_update", args)
        self.assertEqual({change["id"] for change in result[4]}, {s["customer_id"]})

    def test_escalation_is_explicit_terminal_state_and_blocks_booking(self):
        s = self.scenario
        self.assertEqual(self.call("escalate_order", {"order_id": s["order_id"], "reason": "Cannot establish eligibility"})[1], "success")
        self.assertEqual(self.service.objects[s["order_id"]]["status"], "ESCALATED")
        self.assertEqual(self.book()[1], "rejected")

    def test_bad_arguments_unknown_ids_and_wrong_types_preserve_state(self):
        for name, args in (("inspect_sailing", {"vessel_id": "missing"}),
                           ("book_shipment", {"order_id": 5, "vessel_id": "x"}),
                           ("list_sailings", {"order_id": self.scenario["order_id"], "extra": "x"}),
                           ("book_shipment", None)):
            before = deepcopy(self.service.objects)
            self.assertEqual(self.call(name, args)[1], "rejected")
            self.assertEqual(self.service.objects, before)

    def test_actual_journal_records_result_and_boundary_states(self):
        before = deepcopy(self.service.objects)
        result = self.book()
        row = json.loads((self.directory / "service.jsonl").read_text().splitlines()[-1])
        self.assertEqual(row["before"], before)
        self.assertEqual(row["after"], self.service.objects)
        self.assertEqual(row["result"], result[0])

    def test_metadata_cannot_patch_restored_state(self):
        objects = deepcopy(self.scenario["initial_objects"])
        objects[self.scenario["order_id"]]["sailing_ids"] = []
        with self.assertRaisesRegex(ValueError, "disagrees"):
            Service(self.directory, objects, self.scenario, "broad")

    def test_task_and_schema_do_not_reveal_hidden_role_or_optimum(self):
        for s in build_scenarios():
            text = task_text(s)
            self.assertNotIn(s["archetype"], text)
            self.assertNotIn("stable_backup", text)
            self.assertNotIn("1200", text)
            self.assertEqual(len(tool_schema(s)["oneOf"]), 7)


if __name__ == "__main__":
    unittest.main()
