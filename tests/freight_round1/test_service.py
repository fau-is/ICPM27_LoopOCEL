"""Offline business-integrity checks for the freight service used by Gemma."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from loopocel.freight_round1.run import FreightService


class FreightServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.service = FreightService(self.directory)
        self.sequence = 0

    def invoke(self, name, arguments):
        self.sequence += 1
        return self.service.invoke(f"execution:test-{self.sequence}", name, arguments)

    def book(self, vessel="vessel:VB"):
        return self.invoke("book_shipment", {"order_id": "order:O1", "vessel_id": vessel})

    def assert_rejected_without_change(self, name, arguments):
        before = deepcopy(self.service.objects)
        result, outcome, acted, described, changes = self.invoke(name, arguments)
        self.assertEqual(outcome, "rejected")
        self.assertIs(result["ok"], False)
        self.assertEqual(self.service.objects, before)
        self.assertEqual(changes, [])
        return acted, described

    def test_too_early_sailing_does_not_mutate_business_state(self):
        acted, _ = self.assert_rejected_without_change(
            "book_shipment", {"order_id": "order:O1", "vessel_id": "vessel:VA"})
        # Examining a rejected booking still involves its actual business targets.
        self.assertEqual(set(acted), {"order:O1", "vessel:VA"})

    def test_too_late_sailing_does_not_mutate_business_state(self):
        self.assert_rejected_without_change(
            "book_shipment", {"order_id": "order:O1", "vessel_id": "vessel:VC"})

    def test_wrong_route_does_not_mutate_business_state(self):
        self.service.objects["vessel:VB"]["destination"] = "Boston"
        self.assert_rejected_without_change(
            "book_shipment", {"order_id": "order:O1", "vessel_id": "vessel:VB"})

    def test_strict_departure_and_arrival_boundaries_are_enforced(self):
        vessel = self.service.objects["vessel:VB"]
        for field, value in (("departure_days", 3), ("arrival_days", 12)):
            with self.subTest(field=field):
                previous = vessel[field]
                vessel[field] = value
                self.assert_rejected_without_change(
                    "book_shipment", {"order_id": "order:O1", "vessel_id": "vessel:VB"})
                vessel[field] = previous

    def test_insufficient_capacity_does_not_mutate_business_state(self):
        self.service.objects["vessel:VB"]["capacity"] = 0
        self.assert_rejected_without_change(
            "book_shipment", {"order_id": "order:O1", "vessel_id": "vessel:VB"})

    def test_valid_booking_creates_shipment_and_changes_only_order_and_capacity(self):
        before = deepcopy(self.service.objects)
        result, outcome, acted, described, changes = self.book()
        self.assertEqual(outcome, "success")
        self.assertIs(result["ok"], True)
        by_id = {change["id"]: change for change in changes}
        self.assertEqual(set(by_id), {"order:O1", "vessel:VB", "shipment:S1"})
        self.assertIs(by_id["shipment:S1"]["created"], True)
        self.assertIs(by_id["order:O1"]["created"], False)
        self.assertIs(by_id["vessel:VB"]["created"], False)
        self.assertEqual(self.service.objects["vessel:VB"]["capacity"],
                         before["vessel:VB"]["capacity"] - before["order:O1"]["units"])
        self.assertEqual(self.service.objects["order:O1"]["status"], "BOOKED")
        self.assertEqual(self.service.objects["order:O1"]["shipment_id"], "shipment:S1")
        self.assertEqual(self.service.objects["shipment:S1"], {
            "kind": "Shipment", "order_id": "order:O1", "vessel_id": "vessel:VB",
            "customer_id": "customer:C1", "status": "BOOKED"})
        for oid in ("customer:C1", "vessel:VA", "vessel:VC"):
            self.assertEqual(self.service.objects[oid], before[oid])
        self.assertEqual(set(acted), set(by_id))
        self.assertEqual(set(described), set(by_id))

    def test_repeated_booking_rejects_without_second_capacity_decrement(self):
        self.book()
        self.assert_rejected_without_change(
            "book_shipment", {"order_id": "order:O1", "vessel_id": "vessel:VB"})
        self.assertEqual(self.service.objects["vessel:VB"]["capacity"], 1)
        self.assertEqual(sum(obj["kind"] == "Shipment" for obj in self.service.objects.values()), 1)

    def test_read_queries_involve_objects_but_never_emit_state_changes(self):
        self.book()
        for name, arguments in (
            ("get_order", {"order_id": "order:O1"}),
            ("list_vessels", {"order_id": "order:O1"}),
            ("get_shipment", {"shipment_id": "shipment:S1"}),
        ):
            with self.subTest(name=name):
                before = deepcopy(self.service.objects)
                result, outcome, acted, described, changes = self.invoke(name, arguments)
                self.assertEqual(outcome, "success")
                self.assertIs(result["ok"], True)
                self.assertTrue(acted)
                self.assertTrue(described)
                self.assertTrue(set(described).issubset(acted))
                self.assertEqual(changes, [])
                self.assertEqual(self.service.objects, before)
                # Returned information is an independent snapshot, not a mutable alias.
                result["objects"][0]["kind"] = "modified returned description"
                self.assertEqual(self.service.objects, before)

    def test_notification_requires_exact_string_arguments(self):
        self.book()
        for args in (
            {"shipment_id": "shipment:S1"},
            {"shipment_id": "shipment:S1", "message": "Booked", "extra": "bad"},
            {"shipment_id": "shipment:S1", "message": 17},
        ):
            with self.subTest(args=args):
                self.assert_rejected_without_change("record_customer_update", args)
        self.assertIsNone(self.service.objects["customer:C1"]["last_update"])

    def test_notification_changes_customer_but_only_reads_shipment(self):
        self.book()
        shipment = deepcopy(self.service.objects["shipment:S1"])
        text = "Shipment S1 is booked on vessel VB."
        result, outcome, acted, described, changes = self.invoke(
            "record_customer_update", {"shipment_id": "shipment:S1", "message": text})
        self.assertEqual(outcome, "success")
        self.assertIs(result["ok"], True)
        self.assertEqual({change["id"] for change in changes}, {"customer:C1"})
        self.assertEqual(set(acted), {"shipment:S1", "customer:C1"})
        self.assertEqual(set(described), {"shipment:S1", "customer:C1"})
        self.assertEqual(self.service.objects["shipment:S1"], shipment)
        self.assertEqual(self.service.objects["customer:C1"]["last_update"],
                         {"shipment_id": "shipment:S1", "message": text})

    def test_unknown_business_identity_rejects_without_creating_an_object(self):
        self.assert_rejected_without_change("get_order", {"order_id": "O1"})
        self.assertNotIn("O1", self.service.objects)

    def test_service_journal_independently_records_before_and_after(self):
        initial = deepcopy(self.service.objects)
        returned = self.book()
        self.invoke("get_shipment", {"shipment_id": "shipment:S1"})
        rows = [json.loads(line) for line in (self.directory / "service.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["before"], initial)
        self.assertEqual(rows[0]["after"], self.service.objects)
        self.assertEqual(rows[0]["result"], returned[0])
        self.assertEqual(rows[0]["outcome"], "success")
        self.assertEqual(rows[0]["execution_id"], "execution:test-1")
        self.assertEqual(rows[1]["before"], rows[1]["after"])
        self.assertNotEqual(rows[0]["before"], rows[0]["after"])


if __name__ == "__main__":
    unittest.main()
