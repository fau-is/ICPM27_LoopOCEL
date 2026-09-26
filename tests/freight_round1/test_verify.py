"""Independent hand-authored oracle plus destructive verification controls."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from loopocel.freight_round1.verify import CLASSES, VerificationError, business_evidence_check, compare_to_oracle, history_check, mutation_checks, pm4py_check, reconstruct, validate_schema


def fixture():
    time = "2026-09-18T16:00:00.000001+00:00"
    later = "2026-09-18T16:00:01.000001+00:00"
    instruction = [{"role": "system", "content": "Book freight."},
                   {"role": "user", "content": "Use order:1."}]
    message1 = {"role": "assistant", "content": '{"name":"book","arguments":{"order":"order:1"}}'}
    feedback = {"role": "user", "content": "Booked order:1."}
    message2 = {"role": "assistant", "content": "Booking complete."}
    provider1 = {"choices": [{"message": message1, "finish_reason": "stop"}], "usage": {"total_tokens": 32}}
    provider2 = {"choices": [{"message": message2, "finish_reason": "stop"}], "usage": {"total_tokens": 48}}
    params = {"model": "fixture", "temperature": 0, "stream": False}
    objects = []

    def obj(oid, kind, payload, relations=(), state=None):
        value = {"id": oid, "type": kind,
                 "attributes": [{"name": "payload", "time": time, "value": json.dumps(payload)}],
                 "relationships": [{"qualifier": prop, "objectId": target} for prop, target in relations]}
        if state is not None:
            value["attributes"].append({"name": "state", "time": later, "value": json.dumps(state)})
        objects.append(value)

    obj("order:1", "ProcessObject", {"status": "pending"}, state={"status": "booked"})
    # A state version is registered with the object and one is appended per
    # recorded change, the shape the captures actually carry.
    objects[-1]["attributes"].insert(1, {"name": "state", "time": time, "value": json.dumps({"status": "pending"})})
    obj("instruction:1", "Instruction", {"messages": instruction})
    obj("turn:1", "Turn", {"index": 1, "task_id": "task:1"},
        [("hasPrompt", "prompt:1"), ("hasResponse", "response:1"), ("hasNextTurn", "turn:2")])
    obj("prompt:1", "Prompt", {"parameters": params, "layout": ["instruction:1"]}, [("hasInstruction", "instruction:1")])
    obj("response:1", "Response", {"provider": provider1, "message": message1}, [("hasActionRequest", "request:1")])
    obj("request:1", "ActionRequest", {"name": "book", "arguments": {"order": "order:1"}},
        [("hasExecution", "execution:1"), ("targetsObject", "order:1")])
    obj("execution:1", "Execution", {"outcome": "pending"}, [("actOn", "order:1"), ("producesResult", "result:1")])
    objects[-1]["attributes"].append({"name": "payload", "time": later, "value": json.dumps({"outcome": "success"})})
    obj("result:1", "ActionResult", {"message": feedback, "data": {"status": "booked"}},
        [("resultOf", "request:1"), ("describesObject", "order:1")])
    obj("history:2", "History", {"sources": ["response:1"]}, [("hasSourceResponse", "response:1")])
    obj("turn:2", "Turn", {"index": 2, "task_id": "task:1"}, [("hasPrompt", "prompt:2"), ("hasResponse", "response:2")])
    obj("prompt:2", "Prompt", {"parameters": params, "layout": ["instruction:1", "history:2", "result:1"]},
        [("hasInstruction", "instruction:1"), ("hasHistory", "history:2"), ("hasActionResult", "result:1")])
    obj("response:2", "Response", {"provider": provider2, "message": message2})
    # Every fixture object has an explicit occurrence so native reader behavior
    # for this test is not confounded by absent event-object participation.
    event_types = {"Turn": "Turn.Started", "Prompt": "Prompt.Submitted", "Response": "Response.Received",
                   "ActionRequest": "ActionRequest.Dispatched", "Execution": "Execution.Finished",
                   "ActionResult": "ActionResult.Received", "History": "History.Assembled",
                   "Instruction": "Instruction.Registered", "ProcessObject": "ProcessObject.StateChanged"}
    # A state change is recorded when it happens, so the business occurrence
    # coincides with the state version rather than with the registration.
    events = [{"id": f"event:{i}", "type": event_types[o["type"]],
               "time": later if o["type"] == "ProcessObject" else time,
               "attributes": [], "relationships": [{"objectId": o["id"], "qualifier": "subject"}]}
              for i, o in enumerate(objects)]
    ocel = {"objectTypes": [{"name": kind, "attributes": [{"name": "payload", "type": "string"}]
                            + ([{"name": "state", "type": "string"}] if kind == "ProcessObject" else [])}
                           for kind in sorted(CLASSES)],
            "eventTypes": [{"name": kind, "attributes": []} for kind in sorted(set(event_types.values()))],
            "objects": objects, "events": events}
    oracle = {
        "turns": [
            {"id": "turn:1", "prompt_id": "prompt:1", "response_id": "response:1",
             "request": {**params, "messages": instruction}, "provider_response": provider1,
             "message": message1, "previous_turn": None, "action_request_ids": ["request:1"]},
            {"id": "turn:2", "prompt_id": "prompt:2", "response_id": "response:2",
             "request": {**params, "messages": instruction + [message1, feedback]}, "provider_response": provider2,
             "message": message2, "previous_turn": "turn:1", "action_request_ids": []}],
        "requests": [{"id": "request:1", "turn_id": "turn:1", "name": "book", "arguments": {"order": "order:1"}}],
        "executions": [{"id": "execution:1", "request_id": "request:1", "result_id": "result:1", "outcome": "success", "acted_on": ["order:1"]}],
        "results": [{"id": "result:1", "request_id": "request:1", "execution_id": "execution:1", "message": feedback, "data": {"status": "booked"}}],
        "final_objects": {"order:1": {"status": "booked"}},
        "events": [{key: event[key] for key in ("id", "type", "time", "relationships")} for event in events],
        "instructions": [{"id": "instruction:1", "messages": instruction, "request_fields": {}}],
        "histories": [{"id": "history:2", "sources": ["response:1"]}],
        "provenance": [
            {"turn_id": "turn:1", "prompt_id": "prompt:1", "layout": ["instruction:1"], "histories": []},
            {"turn_id": "turn:2", "prompt_id": "prompt:2",
             "layout": ["instruction:1", "history:2", "result:1"],
             "histories": [{"id": "history:2", "sources": ["response:1"]}]},
        ],
    }
    return ocel, oracle


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.ocel, self.oracle = fixture()

    def object(self, oid):
        return next(obj for obj in self.ocel["objects"] if obj["id"] == oid)

    def assert_detected(self):
        try:
            recovered = reconstruct(self.ocel)
        except VerificationError:
            return
        self.assertFalse(compare_to_oracle(recovered, self.oracle)["passed"])

    def test_exact_reconstruction_from_hand_authored_evidence(self):
        actual = reconstruct(self.ocel)
        self.assertEqual(actual, self.oracle)
        self.assertTrue(compare_to_oracle(actual, self.oracle)["passed"])

    def test_source_object_array_order_is_irrelevant(self):
        self.ocel["objects"].reverse()
        self.assertTrue(compare_to_oracle(reconstruct(self.ocel), self.oracle)["passed"])

    def test_missing_continuation_cannot_be_inferred_from_indices(self):
        self.object("turn:1")["relationships"] = [r for r in self.object("turn:1")["relationships"]
                                                    if r["qualifier"] != "hasNextTurn"]
        with self.assertRaisesRegex(VerificationError, "one root"):
            reconstruct(self.ocel)

    def test_missing_execution_result_link_is_detected(self):
        self.object("execution:1")["relationships"] = [r for r in self.object("execution:1")["relationships"]
                                                          if r["qualifier"] != "producesResult"]
        self.assert_detected()

    def test_prompt_order_change_is_detected_despite_equal_membership(self):
        attr = self.object("prompt:2")["attributes"][0]
        payload = json.loads(attr["value"])
        payload["layout"] = ["instruction:1", "result:1", "history:2"]
        attr["value"] = json.dumps(payload)
        self.assert_detected()

    def test_business_state_change_is_detected(self):
        self.object("order:1")["attributes"][-1]["value"] = json.dumps({"status": "cancelled"})
        self.assert_detected()

    def test_wrong_forward_relation_range_is_rejected(self):
        self.object("turn:1")["relationships"][0]["objectId"] = "order:1"
        with self.assertRaisesRegex(VerificationError, "domain/range"):
            reconstruct(self.ocel)

    def test_provider_response_mutation_is_detected(self):
        attr = self.object("response:1")["attributes"][0]
        payload = json.loads(attr["value"])
        payload["provider"]["usage"]["total_tokens"] += 1
        attr["value"] = json.dumps(payload)
        self.assert_detected()

    def test_missing_history_source_link_is_rejected(self):
        self.object("history:2")["relationships"] = []
        with self.assertRaisesRegex(VerificationError, "History source"):
            reconstruct(self.ocel)

    def test_execution_terminal_payload_is_selected_by_time(self):
        self.object("execution:1")["attributes"].reverse()
        self.assertTrue(compare_to_oracle(reconstruct(self.ocel), self.oracle)["passed"])

    def test_uncompressed_append_only_history(self):
        self.assertTrue(history_check(reconstruct(self.ocel))["passed"])

    def test_all_four_fault_injections_are_detected(self):
        report = mutation_checks(self.ocel, self.oracle)
        self.assertTrue(report["passed"], report)

    def test_service_journal_detects_wrong_initial_state_with_unchanged_final_state(self):
        action = self.object("request:1")["attributes"][0]
        action["value"] = json.dumps({"name": "book", "arguments": {"order_id": "order:1"}})
        returned = self.object("result:1")["attributes"][0]
        payload = json.loads(returned["value"])
        payload["data"] = {"ok": True, "objects": [{"id": "order:1", "status": "booked"}]}
        returned["value"] = json.dumps(payload)
        for event in self.ocel["events"]:
            if event["type"] == "Execution.Finished":
                event["time"] = "2026-09-18T16:00:02.000001+00:00"
        self.ocel["events"].append({"id": "event:start", "type": "Execution.Started",
                                    "time": "2026-09-18T16:00:00.500001+00:00",
                                    "relationships": [{"objectId": "execution:1", "qualifier": "subject"}]})
        row = {"execution_id": "execution:1", "before": {"order:1": {"status": "pending"}},
               "after": {"order:1": {"status": "booked"}}}
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "service.jsonl"
            journal.write_text(json.dumps(row) + "\n")
            self.assertTrue(business_evidence_check(self.ocel, journal)["passed"])
            registered = min((a for a in self.object("order:1")["attributes"] if a["name"] == "state"),
                             key=lambda a: a["time"])
            registered["value"] = json.dumps({"status": "tampered"})
            self.assertEqual(reconstruct(self.ocel)["final_objects"], self.oracle["final_objects"])
            report = business_evidence_check(self.ocel, journal)
            self.assertFalse(report["passed"])
            self.assertFalse(report["execution_boundary_states"][0]["before_matches"])
            self.assertTrue(report["execution_boundary_states"][0]["after_matches"])

    def test_compressed_history_is_rejected_even_without_an_oracle(self):
        recovered = reconstruct(self.ocel)
        recovered["turns"][1]["request"]["messages"][2]["content"] = "Summary of previous action."
        self.assertFalse(history_check(recovered)["passed"])

    def test_response_format_requires_instruction_provenance(self):
        attr = self.object("prompt:1")["attributes"][0]
        payload = json.loads(attr["value"])
        payload["parameters"]["response_format"] = {"type": "json_object"}
        attr["value"] = json.dumps(payload)
        with self.assertRaisesRegex(VerificationError, "Unattributed residual"):
            reconstruct(self.ocel)

    def test_official_ocel_schema(self):
        self.assertTrue(validate_schema(self.ocel, Path(__file__).parent)["passed"])

    @unittest.skipUnless(importlib.util.find_spec("pm4py"), "PM4Py required")
    def test_native_pm4py_reader_and_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loopocel.json"
            path.write_text(json.dumps(self.ocel))
            report = pm4py_check(path, self.ocel, self.oracle)
        self.assertTrue(report["ingestion_passed"])
        self.assertTrue(report["ocdfg_discovery_passed"])
        self.assertEqual(report["events"], len(self.ocel["events"]))
        self.assertEqual(report["objects"], len(self.ocel["objects"]))
        self.assertTrue(report["qualified_graph_and_payload_preserved"], report["losses"])
        self.assertTrue(report["reconstruction_from_native_tables"]["passed"], report["reconstruction_from_native_tables"])


if __name__ == "__main__":
    unittest.main()
