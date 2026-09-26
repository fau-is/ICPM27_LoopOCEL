"""Small adversarial fixtures for the independent evidence-only decoder."""
import json
from copy import deepcopy
import unittest

from loopocel.tau_retail_round2.verify import (VerificationError, compare, event_checks, identities,
                    mutation_checks, reconstruct, source_oracle)


STAMP = "2026-02-24T12:00:00.000000"


def fixture():
    """Literal source/graph fixture, independent of the converter implementation."""
    objects, events, simulations = [], [], []
    for sid in ("world-a", "world-b"):
        # Worlds and separate source occurrences deliberately reuse textual IDs/content.
        calls = [{"id": "call-one", "name": "get_order_details", "arguments": {"order_id": "order-1"}, "requestor": "assistant"},
                 {"id": "call-two", "name": "get_order_details", "arguments": {"order_id": "order-1"}, "requestor": "assistant"}]
        response = {"role": "assistant", "timestamp": STAMP, "content": None,
                    "tool_calls": calls, "raw_data": {"id": f"provider-{sid}"}}
        answer = {"role": "assistant", "timestamp": STAMP, "content": "Here is the order.",
                  "tool_calls": None, "raw_data": {"id": f"answer-{sid}"}}
        final = {"role": "assistant", "timestamp": STAMP, "content": "Confirmed.",
                 "tool_calls": None, "raw_data": {"id": f"final-{sid}"}}
        tool_messages = [{"role": "tool", "id": call["id"], "timestamp": STAMP,
                          "content": json.dumps({"order_id": "order-1", "status": "pending"}),
                          "requestor": "assistant", "error": False} for call in calls]
        greeting = {"role": "assistant", "content": "seeded", "tool_calls": None, "raw_data": None, "timestamp": STAMP}
        user = {"role": "user", "content": "Please check.", "timestamp": STAMP}
        terminal = {"role": "user", "content": "Thank you.", "timestamp": STAMP}
        simulations.append({"id": sid, "task_id": 1,
                            "messages": [greeting, user, response, *tool_messages, answer, deepcopy(user), final, terminal]})
        po, ro = f"{sid}-po", f"{sid}-response"

        def add(oid, kind, payload, relations=()):
            objects.append({"id": oid, "type": kind,
                            "attributes": [{"name": "payload", "value": json.dumps(payload), "time": STAMP + "Z"}],
                            "relationships": [{"objectId": target, "qualifier": q} for target, q in relations]})

        def event(oid, kind, index, incidence):
            events.append({"id": f"{oid}-event", "type": kind, "time": STAMP + "Z",
                           "attributes": [{"name": "source_position", "value": json.dumps({"simulation_id": sid, "message_index": index, "source_timestamp": STAMP})}],
                           "relationships": [{"objectId": target, "qualifier": q} for target, q in incidence]})

        add(po, "ProcessObject", {"simulation_id": sid, "kind": "Order", "business_id": "order-1"})
        request_ids = [f"{sid}-request-{i}" for i in range(2)]
        result_ids = [f"{sid}-result-{i}" for i in range(2)]
        response_ids = [ro, f"{sid}-answer", f"{sid}-final"]
        for ordinal, (index, message, response_id, inputs) in enumerate(zip(
                [2, 5, 7], [response, answer, final], response_ids, [[1], [3, 4], [6]]), 1):
            turn_id, prompt_id = f"{sid}-turn-{index}", f"{sid}-prompt-{index}"
            links = [(prompt_id, "hasPrompt"), (response_id, "hasResponse")]
            if index != 7:
                links.append((f"{sid}-turn-{5 if index == 2 else 7}", "hasNextTurn"))
            add(turn_id, "Turn", {"simulation_id": sid, "message_index": index, "turn_index": ordinal,
                                   "admission_basis": "transcript_alternation"}, links)
            input_links = ([(rid, "hasActionResult") for rid in result_ids] if index == 5
                           else [(f"{sid}-instruction-{inputs[0]}", "hasInstruction")])
            add(prompt_id, "Prompt", {"simulation_id": sid, "message_index": index,
                                       "input_message_indices": inputs, "capture_completeness": "partial",
                                       "membership_basis": "transcript_alternation", "capture_scope": "newly_visible_input"}, input_links)
            add(response_id, "Response", {"simulation_id": sid, "message_index": index, "message": message},
                [(rid, "hasActionRequest") for rid in request_ids] if index == 2 else [])
            incidence = [(response_id, "response"), (turn_id, "turn"), (prompt_id, "prompt")]
            incidence.extend((rid, "inputResult" if q == "hasActionResult" else "instruction") for rid, q in input_links)
            if index == 2:
                incidence.extend([(po, "requestedObject"), *[(rid, "request") for rid in request_ids]])
            event(response_id, "Response.Recorded", index, incidence)
        for index in (1, 6):
            add(f"{sid}-instruction-{index}", "Instruction", {"simulation_id": sid, "message_index": index, "message": deepcopy(user)})
        for i, (rid, call, message) in enumerate(zip(request_ids, calls, tool_messages)):
            result_id = result_ids[i]
            add(rid, "ActionRequest", {"simulation_id": sid, "message_index": 2, "call_index": i, "call": call}, [(po, "targetsObject")])
            add(result_id, "ActionResult", {"simulation_id": sid, "message_index": i + 3, "message": message},
                [(rid, "resultOf"), (po, "describesObject")])
            event(result_id, "ActionResult.Recorded", i + 3, [(result_id, "result"), (rid, "request"), (po, "describedObject")])
    return {"objects": objects, "events": events}, {"simulations": simulations}


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.ocel, self.source = fixture()

    def object(self, oid):
        return next(obj for obj in self.ocel["objects"] if obj["id"] == oid)

    def test_recovers_two_isolated_worlds_and_multi_request_response(self):
        graph = reconstruct(self.ocel)
        oracle, counts = source_oracle(self.source)
        self.assertTrue(compare(graph, oracle)["passed"])
        self.assertEqual(len(graph["responses"]), 6)
        self.assertEqual(len(graph["requests"]), 4)
        self.assertEqual(len(graph["results"]), 4)
        self.assertEqual(len(graph["process_objects"]), 2)
        self.assertEqual(counts["assistant_without_provider_response"], 2)
        self.assertTrue(event_checks(self.ocel)["passed"])

    def test_removed_ownership_edge_is_rejected(self):
        self.object("world-a-response")["relationships"].pop()
        with self.assertRaises(VerificationError):
            reconstruct(self.ocel)

    def test_same_call_id_does_not_allow_cross_world_correspondence(self):
        self.object("world-a-result-0")["relationships"][0]["objectId"] = "world-b-request-0"
        with self.assertRaisesRegex(VerificationError, "Cross-simulation"):
            reconstruct(self.ocel)

    def test_same_world_wrong_call_is_rejected(self):
        self.object("world-a-result-0")["relationships"][0]["objectId"] = "world-a-request-1"
        with self.assertRaisesRegex(VerificationError, "Result/call"):
            reconstruct(self.ocel)

    def test_deleted_business_object_is_rejected(self):
        self.ocel["objects"].remove(self.object("world-a-po"))
        with self.assertRaisesRegex(VerificationError, "Dangling"):
            reconstruct(self.ocel)

    def test_business_link_loss_detected_by_source_oracle(self):
        self.object("world-a-request-0")["relationships"].clear()
        oracle, _ = source_oracle(self.source)
        self.assertFalse(compare(reconstruct(self.ocel), oracle)["passed"])

    def test_source_content_corruption_detected(self):
        attr = self.object("world-a-result-0")["attributes"][0]
        p = json.loads(attr["value"])
        p["message"]["content"] = "unsubstantiated success"
        attr["value"] = json.dumps(p)
        oracle, _ = source_oracle(self.source)
        self.assertFalse(compare(reconstruct(self.ocel), oracle)["passed"])

    def test_duplicate_business_identity_is_rejected(self):
        obj = deepcopy(self.object("world-a-po"))
        obj["id"] = "alias"
        self.ocel["objects"].append(obj)
        with self.assertRaisesRegex(VerificationError, "Duplicate source identity"):
            reconstruct(self.ocel)

    def test_invented_execution_class_is_rejected(self):
        self.object("world-a-po")["type"] = "Execution"
        with self.assertRaisesRegex(VerificationError, "Unevidenced"):
            reconstruct(self.ocel)

    def test_event_retention_link_is_semantically_checked(self):
        self.ocel["events"][0]["relationships"].pop()
        with self.assertRaisesRegex(VerificationError, "Wrong event incidence"):
            event_checks(self.ocel)

    def test_event_raw_clock_provenance_cannot_be_changed(self):
        self.ocel["events"][0]["time"] = "2026-02-24T12:00:01Z"
        with self.assertRaisesRegex(VerificationError, "clock normalization"):
            event_checks(self.ocel)

    def test_all_eleven_fault_injections_are_detected(self):
        oracle, _ = source_oracle(self.source)
        report = mutation_checks(self.ocel, oracle)
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(report["checks"]), 11)

    def alter_payload(self, oid, transform):
        attr = self.object(oid)["attributes"][0]
        payload = json.loads(attr["value"])
        transform(payload)
        attr["value"] = json.dumps(payload)

    def test_seeded_greeting_and_terminal_input_excluded_from_completed_turns(self):
        graph = reconstruct(self.ocel)
        self.assertEqual(len(graph["turns"]), 6)
        self.assertEqual(len(graph["prompts"]), 6)
        self.assertEqual({row["message_index"] for row in graph["instructions"]}, {1, 6})
        self.assertTrue(all(row["capture_completeness"] == "partial" for row in graph["prompts"]))

    def test_multiple_tool_results_form_one_ordered_prompt_and_reuse_result_identity(self):
        graph = reconstruct(self.ocel)
        prompt = next(p for p in graph["prompts"] if p["simulation_id"] == "world-a" and p["message_index"] == 5)
        self.assertEqual(prompt["input_message_indices"], [3, 4])
        self.assertEqual([i["type"] for i in prompt["input_constituents"]], ["ActionResult", "ActionResult"])
        self.assertEqual(len(graph["results"]), 4)

    def test_equal_user_text_keeps_distinct_source_occurrence_identities(self):
        graph = reconstruct(self.ocel)
        rows = [r for r in graph["instructions"] if r["simulation_id"] == "world-a"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["message"], rows[1]["message"])
        self.assertNotEqual(rows[0]["message_index"], rows[1]["message_index"])

    def test_turn_cannot_own_another_turns_prompt(self):
        self.object("world-a-turn-2")["relationships"][0]["objectId"] = "world-a-prompt-5"
        with self.assertRaisesRegex(VerificationError, "temporal|owner"):
            reconstruct(self.ocel)

    def test_prompt_cannot_reuse_previous_windows_results(self):
        self.object("world-a-prompt-7")["relationships"].append({"objectId": "world-a-result-0", "qualifier": "hasActionResult"})
        with self.assertRaisesRegex(VerificationError, "adjacent transcript window"):
            reconstruct(self.ocel)

    def test_prompt_cannot_include_result_of_its_own_response(self):
        self.object("world-a-prompt-2")["relationships"].append({"objectId": "world-a-result-0", "qualifier": "hasActionResult"})
        with self.assertRaisesRegex(VerificationError, "adjacent transcript window"):
            reconstruct(self.ocel)

    def test_prompt_cannot_include_other_worlds_result(self):
        self.object("world-a-prompt-5")["relationships"][0]["objectId"] = "world-b-result-0"
        with self.assertRaisesRegex(VerificationError, "Cross-simulation"):
            reconstruct(self.ocel)

    def test_input_order_cannot_be_swapped(self):
        self.alter_payload("world-a-prompt-5", lambda p: p.update(input_message_indices=[4, 3]))
        with self.assertRaisesRegex(VerificationError, "input order"):
            reconstruct(self.ocel)

    def test_input_payload_does_not_substitute_for_missing_membership_edge(self):
        self.object("world-a-prompt-5")["relationships"].pop()
        with self.assertRaisesRegex(VerificationError, "composition"):
            reconstruct(self.ocel)

    def test_adjacent_turn_continuation_cannot_be_skipped(self):
        next(r for r in self.object("world-a-turn-2")["relationships"] if r["qualifier"] == "hasNextTurn")["objectId"] = "world-a-turn-7"
        with self.assertRaisesRegex(VerificationError, "Nonadjacent"):
            reconstruct(self.ocel)

    def test_partial_prompt_cannot_be_relabelled_complete(self):
        self.alter_payload("world-a-prompt-5", lambda p: p.update(capture_completeness="complete"))
        with self.assertRaisesRegex(VerificationError, "completeness overclaim"):
            reconstruct(self.ocel)

    def test_transcript_user_content_corruption_detected_by_source_oracle(self):
        self.alter_payload("world-a-instruction-1", lambda p: p["message"].update(content="different"))
        oracle, _ = source_oracle(self.source)
        self.assertFalse(compare(reconstruct(self.ocel), oracle)["passed"])

    def test_later_unbacked_assistant_is_not_silently_dropped(self):
        self.source["simulations"][0]["messages"][5]["raw_data"] = None
        with self.assertRaises(VerificationError):
            source_oracle(self.source)

    def test_id_extraction_avoids_prose_payment_ids_and_guessing(self):
        value = {"summary": "order-99", "payment_method_id": "card-1", "orders": ["order-2"],
                 "items": [{"item_id": "item-1"}], "new_item_ids": ["item-2", 123],
                 "user_id": "user-1", "order_id": "order-1"}
        self.assertEqual(identities(value), {("Item", "item-1"), ("Item", "item-2"), ("User", "user-1"), ("Order", "order-1")})


if __name__ == "__main__":
    unittest.main()
