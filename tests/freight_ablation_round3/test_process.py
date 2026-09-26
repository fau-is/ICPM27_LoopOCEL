"""Focused process-metric checks using explicitly synthetic OCEL graphs."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import unittest

PACKAGE = Path(__file__).resolve().parents[2] / "src/loopocel/freight_ablation_round3"
spec = importlib.util.spec_from_file_location("process_metrics", PACKAGE / "summarize_process.py")
process = importlib.util.module_from_spec(spec)
spec.loader.exec_module(process)
CASE = {"order_id": "order:1", "customer_id": "customer:1", "shipment_id": "shipment:1",
        "optimal_eligible_ids": ["sailing:2"],
        "role_by_object": {"sailing:1": "advertised", "sailing:2": "backup"}}


def obj(oid, typ, payload, edges=()):
    return {"id": oid, "type": typ, "attributes": [{"name": "payload", "time": "2026-09-18T00:00:00Z", "value": json.dumps(payload)}],
            "relationships": [{"qualifier": q, "objectId": target} for q, target in edges]}


def trace(actions, *, booked=None, notified=False):
    states = {"order:1": {"kind": "Order", "status": "BOOKED" if booked else "PENDING"},
              "customer:1": {"kind": "Customer", "last_update": {"shipment_id": "shipment:1", "status": "BOOKED"} if notified else None},
              "sailing:1": {"kind": "Sailing"}, "sailing:2": {"kind": "Sailing"}}
    if booked:
        states["shipment:1"] = {"kind": "Shipment", "vessel_id": booked, "status": "BOOKED"}
    objects = [obj(oid, "ProcessObject", state) for oid, state in states.items()]
    for i, (name, args, outcome) in enumerate(actions, 1):
        turn, prompt, response, request, execution = [f"{kind}:{i}" for kind in ("turn", "prompt", "response", "request", "execution")]
        edges = [("hasPrompt", prompt), ("hasResponse", response)]
        if i < len(actions):
            edges.append(("hasNextTurn", f"turn:{i+1}"))
        targets = [v for v in args.values() if v in states]
        objects.extend([
            obj(turn, "Turn", {"index": i}, edges), obj(prompt, "Prompt", {}),
            obj(response, "Response", {}, [("hasActionRequest", request)]),
            obj(request, "ActionRequest", {"name": name, "arguments": args}, [("hasExecution", execution)]),
            obj(execution, "Execution", {"outcome": outcome}, [("actOn", t) for t in targets]),
        ])
    return {"objects": objects, "events": []}


class ProcessTests(unittest.TestCase):
    def test_nonconsecutive_information_repeat_differs_from_consecutive(self):
        query = ("list_sailings", {"order_id": "order:1"}, "success")
        rejected = ("book_shipment", {"order_id": "order:1", "vessel_id": "sailing:1"}, "rejected")
        result = process.metrics(trace([query, rejected, query, query]), CASE)
        self.assertEqual(result["information_requests"], 3)
        self.assertEqual(result["repeated_information_requests"], 2)
        self.assertEqual(result["consecutive_information_repeats"], 1)

    def test_rejected_optimal_request_is_not_optimal_booking(self):
        result = process.metrics(trace([("book_shipment", {"vessel_id": "sailing:2"}, "rejected")]), CASE)
        self.assertEqual(result["accepted_bookings"], 0)
        self.assertFalse(result["optimal_booking"])
        self.assertEqual(result["accepted_booking_role"], "unbooked")

    def test_successful_nonoptimal_and_optimal_bookings(self):
        for vessel, expected in (("sailing:1", False), ("sailing:2", True)):
            result = process.metrics(trace([("book_shipment", {"vessel_id": vessel}, "success")], booked=vessel), CASE)
            self.assertEqual(result["optimal_booking"], expected)
            self.assertEqual(result["accepted_bookings"], 1)

    def test_terminal_booking_requires_matching_accepted_request(self):
        with self.assertRaisesRegex(ValueError, "no evidenced accepted booking"):
            process.metrics(trace([("book_shipment", {"vessel_id": "sailing:1"}, "success")], booked="sailing:2"), CASE)

    def test_successful_status_inspection_must_precede_notification(self):
        book = ("book_shipment", {"vessel_id": "sailing:2"}, "success")
        inspect = ("get_shipment", {"shipment_id": "shipment:1"}, "success")
        notify = ("record_customer_update", {"shipment_id": "shipment:1", "status": "BOOKED"}, "success")
        first = process.metrics(trace([book, inspect, notify], booked="sailing:2", notified=True), CASE)
        last = process.metrics(trace([book, notify, inspect], booked="sailing:2", notified=True), CASE)
        self.assertTrue(first["status_inspection_before_notification"])
        self.assertFalse(last["status_inspection_before_notification"])
        failed = process.metrics(trace([book, (inspect[0], inspect[1], "rejected"), notify], booked="sailing:2", notified=True), CASE)
        self.assertFalse(failed["status_inspection_before_notification"])

    def test_absent_notification_is_not_applicable_not_failed_inspection(self):
        result = process.metrics(trace([("list_sailings", {"order_id": "order:1"}, "success")]), CASE)
        self.assertIsNone(result["status_inspection_before_notification"])
        self.assertEqual(result["notification_inspection_state"], "no_notification")
        self.assertFalse(result["valid_notification"])

    def test_chain_cannot_be_reconstructed_from_numeric_ids(self):
        query = ("list_sailings", {"order_id": "order:1"}, "success")
        log = trace([query, query])
        turn = next(o for o in log["objects"] if o["id"] == "turn:1")
        turn["relationships"] = [r for r in turn["relationships"] if r["qualifier"] != "hasNextTurn"]
        with self.assertRaisesRegex(ValueError, "one initial Turn"):
            process.metrics(log, CASE)

    def test_missing_metrics_remain_unknown_in_group_summary(self):
        row = {**dict.fromkeys(process.NUMERIC), "group": "test", "ocel_present": False,
               "status": "not_started", "accepted_booking_role": "unknown_missing_ocel",
               "notification_inspection_state": "unknown_missing_ocel"}
        summary = process.grouped([row], ("group",))[0]
        self.assertEqual(summary["planned_n"], 1)
        self.assertEqual(summary["turns"]["observed_n"], 0)
        self.assertIsNone(summary["turns"]["mean"])


if __name__ == "__main__":
    unittest.main()
