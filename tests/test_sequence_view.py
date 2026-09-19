"""Independent OCEL sequence-projection contract tests; no provider calls.

The handwritten fixture deliberately separates an action's target/involvement,
the result consumed by the following Turn, and actual business-state changes.
It does not import the trace generator or its converter.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import unittest

from pm4a.sequence.model import compile_log, project_view


CLASSES = ("Turn", "ProcessObject", "Prompt", "Response", "Instruction", "History", "ActionRequest", "Execution", "ActionResult")
FIRST, SECOND, THIRD = "turn:9", "turn:2", "turn:11"
ORDER, SAILING, SHIPMENT = "order:fixture", "sailing:fixture", "shipment:fixture"


def stamp(seconds):
    return (datetime(2026, 9, 18, tzinfo=timezone.utc) + timedelta(seconds=seconds)).isoformat()


def attribute(name, value, at=0):
    return {"name": name, "time": stamp(at), "value": json.dumps(value)}


def object_(oid, kind, payload, edges=(), *, at=0, states=()):
    return {"id": oid, "type": kind,
            "attributes": [attribute("payload", payload, at)] + [attribute("state", state, time) for time, state in states],
            "relationships": [{"qualifier": q, "objectId": target} for q, target in edges]}


def event(eid, kind, at, *relations):
    return {"id": eid, "type": kind, "time": stamp(at), "attributes": [],
            "relationships": [{"qualifier": q, "objectId": oid} for q, oid in relations]}


def fixture():
    instruction = {"messages": [{"role": "system", "content": "Fixture freight task"}]}
    response1 = {"role": "assistant", "content": json.dumps({"name": "inspect_sailing", "arguments": {"vessel_id": SAILING}})}
    response2 = {"role": "assistant", "content": json.dumps({"name": "book_shipment", "arguments": {"order_id": ORDER, "vessel_id": SAILING}})}
    response3 = {"role": "assistant", "content": json.dumps({"name": "final", "arguments": {"message": "Booked"}})}
    result1 = {"ok": True, "objects": [{"id": SAILING, "capacity": 2}]}
    result2 = {"ok": True, "objects": [{"id": ORDER, "status": "BOOKED"}, {"id": SHIPMENT, "status": "BOOKED"}]}
    objects = [
        object_(ORDER, "ProcessObject", {"kind": "Order", "status": "PENDING"},
                states=[(0, {"kind": "Order", "status": "PENDING"}), (15, {"kind": "Order", "status": "BOOKED"}),
                        (99, {"kind": "Order", "status": "SHIPPED"})]),
        object_(SAILING, "ProcessObject", {"kind": "Sailing", "capacity": 2},
                states=[(0, {"kind": "Sailing", "capacity": 2}), (15, {"kind": "Sailing", "capacity": 1})]),
        object_(SHIPMENT, "ProcessObject", {"kind": "Shipment", "status": "BOOKED"}, at=16,
                states=[(16, {"kind": "Shipment", "status": "BOOKED"})]),
        object_("instruction:shared", "Instruction", instruction),
        object_(FIRST, "Turn", {"index": 1}, [("hasPrompt", "prompt:9"), ("hasResponse", "response:9"), ("hasNextTurn", SECOND)], at=1),
        object_(SECOND, "Turn", {"index": 2}, [("hasPrompt", "prompt:2"), ("hasResponse", "response:2"), ("hasNextTurn", THIRD)], at=10),
        object_(THIRD, "Turn", {"index": 3}, [("hasPrompt", "prompt:11"), ("hasResponse", "response:11")], at=20),
        object_("prompt:9", "Prompt", {"parameters": {"model": "fixture"}, "layout": ["instruction:shared"]}, [("hasInstruction", "instruction:shared")], at=1),
        object_("prompt:2", "Prompt", {"parameters": {"model": "fixture"}, "layout": ["instruction:shared", "history:2", "result:9"]},
                [("hasInstruction", "instruction:shared"), ("hasHistory", "history:2"), ("hasActionResult", "result:9")], at=10),
        object_("prompt:11", "Prompt", {"parameters": {"model": "fixture"}, "layout": ["instruction:shared", "history:11", "result:2"]},
                [("hasInstruction", "instruction:shared"), ("hasHistory", "history:11"), ("hasActionResult", "result:2")], at=20),
        object_("response:9", "Response", {"provider": {}, "message": response1}, [("hasActionRequest", "request:9")], at=2),
        object_("response:2", "Response", {"provider": {}, "message": response2}, [("hasActionRequest", "request:2")], at=11),
        object_("response:11", "Response", {"provider": {}, "message": response3}, at=21),
        object_("request:9", "ActionRequest", {"name": "inspect_sailing", "arguments": {"vessel_id": SAILING}},
                [("targetsObject", SAILING), ("hasExecution", "execution:9")], at=4),
        object_("request:2", "ActionRequest", {"name": "book_shipment", "arguments": {"order_id": ORDER, "vessel_id": SAILING}},
                [("targetsObject", ORDER), ("targetsObject", SAILING), ("hasExecution", "execution:2")], at=13),
        object_("execution:9", "Execution", {"outcome": "success"}, [("actOn", SAILING), ("producesResult", "result:9")], at=6),
        object_("execution:2", "Execution", {"outcome": "success"}, [("actOn", ORDER), ("actOn", SAILING), ("actOn", SHIPMENT), ("producesResult", "result:2")], at=14),
        object_("result:9", "ActionResult", {"message": {"role": "user", "content": json.dumps(result1)}, "data": result1},
                [("resultOf", "request:9"), ("describesObject", SAILING)], at=7),
        object_("result:2", "ActionResult", {"message": {"role": "user", "content": json.dumps(result2)}, "data": result2},
                [("resultOf", "request:2"), ("describesObject", ORDER), ("describesObject", SHIPMENT)], at=17),
        object_("history:2", "History", {"sources": ["response:9"]}, [("hasSourceResponse", "response:9")], at=10),
        object_("history:11", "History", {"sources": ["response:9", "result:9", "response:2"]},
                [("hasSourceResponse", "response:9"), ("hasSourceActionResult", "result:9"), ("hasSourceResponse", "response:2")], at=20),
    ]
    events = [event("event:registration", "ProcessObject.Registered", 0, ("subject", ORDER)),
              event("event:t9-start", "Turn.Started", 1, ("subject", FIRST), ("prompt", "prompt:9")),
              event("event:p9", "Prompt.Submitted", 1.1, ("subject", "prompt:9"), ("turn", FIRST)),
              event("event:r9", "Response.Received", 2, ("subject", "response:9"), ("turn", FIRST)),
              event("event:t9-finish", "Turn.Finished", 3, ("subject", FIRST), ("response", "response:9")),
              event("event:x9-start", "Execution.Started", 4, ("subject", "execution:9"), ("request", "request:9")),
              event("event:x9-finish", "Execution.Finished", 6, ("subject", "execution:9"), ("process_object", SAILING)),
              event("event:result9", "ActionResult.Received", 7, ("subject", "result:9")),
              event("event:t2-start", "Turn.Started", 10, ("subject", SECOND), ("prompt", "prompt:2")),
              event("event:r2", "Response.Received", 11, ("subject", "response:2"), ("turn", SECOND)),
              event("event:t2-finish", "Turn.Finished", 12, ("subject", SECOND), ("response", "response:2")),
              event("event:x2-start", "Execution.Started", 13, ("subject", "execution:2")),
              event("event:x2-finish", "Execution.Finished", 14, ("subject", "execution:2"), ("process_object", ORDER), ("process_object", SAILING)),
              event("event:order-change", "ProcessObject.StateChanged", 15, ("subject", ORDER), ("execution", "execution:2")),
              event("event:sailing-change", "ProcessObject.StateChanged", 15.5, ("subject", SAILING), ("execution", "execution:2")),
              event("event:shipment-created", "ProcessObject.Created", 16, ("subject", SHIPMENT), ("execution", "execution:2")),
              event("event:result2", "ActionResult.Received", 17, ("subject", "result:2")),
              event("event:t11-start", "Turn.Started", 20, ("subject", THIRD), ("prompt", "prompt:11")),
              event("event:r11", "Response.Received", 21, ("subject", "response:11"), ("turn", THIRD)),
              event("event:t11-finish", "Turn.Finished", 22, ("subject", THIRD), ("response", "response:11"))]
    return {"objectTypes": [{"name": name, "attributes": []} for name in CLASSES],
            "eventTypes": [{"name": name, "attributes": []} for name in sorted({e["type"] for e in events})],
            "objects": objects, "events": events}


def turns_by_id(compiled):
    return {turn["id"]: turn for turn in compiled["turns"]}


def process_object(turn, oid):
    return next(obj for obj in turn["process_objects"] if obj["id"] == oid)


class SequenceCompileTests(unittest.TestCase):
    def test_all_classes_and_decoded_payloads_are_retained(self):
        compiled = compile_log(fixture(), log_id="fixture", source="fixture.json")
        self.assertEqual(set(obj["type"] for obj in compiled["objects"].values()), set(CLASSES))
        self.assertEqual(len(compiled["events"]), 20)
        self.assertIsInstance(compiled["objects"][ORDER]["attributes"][0]["value"], dict)

    def test_explicit_turn_edges_override_ids_indices_and_timestamp_order(self):
        log = fixture()
        for obj in log["objects"]:
            if obj["type"] == "Turn":
                obj["attributes"][0]["value"] = json.dumps({"index": {FIRST: 99, SECOND: 5, THIRD: -2}[obj["id"]]})
        for e in log["events"]:
            if e["type"] == "Turn.Started":
                e["time"] = stamp({FIRST: 30, SECOND: 20, THIRD: 10}[e["relationships"][0]["objectId"]])
        log["objects"].reverse()
        log["events"].reverse()
        compiled = compile_log(log)
        self.assertEqual([turn["id"] for turn in compiled["turns"]], [FIRST, SECOND, THIRD])
        self.assertEqual(turns_by_id(compiled)[SECOND]["predecessor_ids"], [FIRST])
        self.assertEqual(turns_by_id(compiled)[SECOND]["next_ids"], [THIRD])

    def test_tool_events_extend_context_beyond_model_turn_finished(self):
        turns = turns_by_id(compile_log(fixture()))
        self.assertEqual(datetime.fromisoformat(turns[FIRST]["end_time"]), datetime.fromisoformat(stamp(7)))
        self.assertIn("event:x9-finish", turns[FIRST]["event_ids"])
        self.assertIn("event:result9", turns[FIRST]["event_ids"])
        self.assertNotIn("event:result9", turns[SECOND]["event_ids"])
        self.assertIn("event:shipment-created", turns[SECOND]["event_ids"])

    def test_current_result_is_context_without_changing_its_event_owner(self):
        turns = turns_by_id(compile_log(fixture()))
        self.assertIn("result:9", turns[SECOND]["object_ids"]["ActionResult"])
        self.assertNotIn("event:result9", turns[SECOND]["event_ids"])

    def test_readonly_involvement_does_not_imply_state_change(self):
        turns = turns_by_id(compile_log(fixture()))
        sailing = process_object(turns[FIRST], SAILING)
        self.assertIn("actOn", sailing["roles"])
        self.assertEqual(sailing["change_event_ids"], [])
        self.assertEqual(sailing["state_at_end"]["capacity"], 2)
        changed = process_object(turns[SECOND], SAILING)
        self.assertEqual(changed["change_event_ids"], ["event:sailing-change"])
        self.assertEqual(changed["state_at_end"]["capacity"], 1)

    def test_state_at_end_does_not_use_a_future_attribute_value(self):
        turns = turns_by_id(compile_log(fixture()))
        order = process_object(turns[THIRD], ORDER)
        self.assertEqual(order["state_at_end"]["status"], "BOOKED")
        self.assertEqual(datetime.fromisoformat(order["state_time"]), datetime.fromisoformat(stamp(15)))

    def test_shared_business_object_event_is_not_assigned_by_timestamp(self):
        log = fixture()
        log["events"].append(event("event:unowned", "ProcessObject.StateChanged", 15, ("subject", ORDER)))
        compiled = compile_log(log)
        self.assertIn("event:registration", compiled["unassigned_event_ids"])
        self.assertIn("event:unowned", compiled["unassigned_event_ids"])
        self.assertTrue(all("event:unowned" not in turn["event_ids"] for turn in compiled["turns"]))

    def test_two_explicit_core_owners_can_share_an_event(self):
        log = fixture()
        log["events"].append(event("event:joint", "Fixture.Joint", 18, ("request", "request:9"), ("request", "request:2")))
        turns = turns_by_id(compile_log(log))
        self.assertIn("event:joint", turns[FIRST]["event_ids"])
        self.assertIn("event:joint", turns[SECOND]["event_ids"])
        self.assertNotIn("event:joint", turns[THIRD]["event_ids"])

    def test_parallel_branches_preserve_explicit_adjacency(self):
        log = fixture()
        first = next(o for o in log["objects"] if o["id"] == FIRST)
        first["relationships"].append({"qualifier": "hasNextTurn", "objectId": "turn:branch"})
        log["objects"].extend([object_("turn:branch", "Turn", {"index": 100}, [("hasPrompt", "prompt:branch"), ("hasResponse", "response:branch")], at=8),
                               object_("prompt:branch", "Prompt", {"parameters": {}, "layout": ["instruction:shared"]}, [("hasInstruction", "instruction:shared")], at=8),
                               object_("response:branch", "Response", {"provider": {}, "message": {"role": "assistant", "content": "branch"}}, at=9)])
        compiled = compile_log(log)
        ids = [t["id"] for t in compiled["turns"]]
        turns = turns_by_id(compiled)
        self.assertEqual(set(turns[FIRST]["next_ids"]), {SECOND, "turn:branch"})
        self.assertEqual(turns["turn:branch"]["predecessor_ids"], [FIRST])
        self.assertLess(ids.index(FIRST), ids.index("turn:branch"))
        self.assertLess(ids.index(FIRST), ids.index(SECOND))
        self.assertLess(ids.index(SECOND), ids.index(THIRD))

    def test_duplicate_object_and_event_ids_are_rejected(self):
        for category in ("objects", "events"):
            with self.subTest(category=category):
                log = fixture()
                log[category].append(deepcopy(log[category][0]))
                with self.assertRaises(ValueError):
                    compile_log(log)

    def test_dangling_object_and_event_relationships_are_rejected(self):
        for category in ("objects", "events"):
            with self.subTest(category=category):
                log = fixture()
                log[category][0]["relationships"].append({"objectId": "missing:object", "qualifier": "subject" if category == "events" else "targetsObject"})
                with self.assertRaises(ValueError):
                    compile_log(log)

    def test_continuation_cycles_are_rejected(self):
        log = fixture()
        next(o for o in log["objects"] if o["id"] == THIRD)["relationships"].append({"qualifier": "hasNextTurn", "objectId": FIRST})
        with self.assertRaises(ValueError):
            compile_log(log)


class SequenceProjectionTests(unittest.TestCase):
    def setUp(self):
        self.compiled = compile_log(fixture(), log_id="fixture", source="fixture.json")

    def test_three_presets_select_expected_lanes(self):
        for preset, classes in (("response", {"Response"}), ("prompt-response", {"Prompt", "Response"}),
                                ("prompt-response-process", {"Prompt", "Response", "ProcessObject"})):
            with self.subTest(preset=preset):
                view = project_view(self.compiled, {"preset": preset})
                self.assertEqual(view["matched_turn_ids"], [FIRST, SECOND, THIRD])
                for turn in view["turns"]:
                    self.assertEqual(set(turn["lane_ids"]), classes)
                self.assertEqual(view["log_id"], "fixture")

    def test_pinned_result_matches_producing_and_consuming_turns(self):
        view = project_view(self.compiled, {"object_ids": ["result:9"]})
        self.assertEqual(view["matched_turn_ids"], [FIRST, SECOND])
        self.assertEqual(view["selected_turn_ids"], [FIRST, SECOND])

    def test_history_expansion_adds_historical_objects_but_not_their_events(self):
        base = project_view(self.compiled, {"object_ids": [SAILING], "include_history": False})
        history = project_view(self.compiled, {"object_ids": [SAILING], "include_history": True})
        self.assertEqual(base["matched_turn_ids"], [FIRST, SECOND])
        self.assertEqual(history["matched_turn_ids"], [FIRST, SECOND, THIRD])
        exact_event = project_view(self.compiled, {"event_ids": ["event:result9"], "include_history": True})
        self.assertEqual(exact_event["matched_turn_ids"], [FIRST])

    def test_all_pins_must_match_within_the_same_expanded_turn(self):
        query = {"object_ids": ["response:2"], "event_ids": ["event:result9"], "match": "all"}
        self.assertEqual(project_view(self.compiled, query)["matched_turn_ids"], [])
        self.assertEqual(project_view(self.compiled, {**query, "match": "any"})["matched_turn_ids"], [FIRST, SECOND])

    def test_history_can_satisfy_an_object_pin_without_propagating_event_ownership(self):
        query = {"object_ids": [SAILING], "event_ids": ["event:r11"], "match": "all"}
        self.assertEqual(project_view(self.compiled, query)["matched_turn_ids"], [])
        self.assertEqual(project_view(self.compiled, {**query, "include_history": True})["matched_turn_ids"], [THIRD])

    def test_object_and_event_type_filters_use_same_turn_semantics(self):
        self.assertEqual(project_view(self.compiled, {"event_types": ["ProcessObject.Created"]})["matched_turn_ids"], [SECOND])
        self.assertEqual(project_view(self.compiled, {"object_types": ["Execution"]})["matched_turn_ids"], [FIRST, SECOND])

    def test_context_retains_other_turns_without_marking_them_matched(self):
        view = project_view(self.compiled, {"event_ids": ["event:shipment-created"], "context": True})
        self.assertEqual(view["matched_turn_ids"], [SECOND])
        self.assertEqual(view["selected_turn_ids"], [FIRST, SECOND, THIRD])
        self.assertEqual({turn["id"]: turn["matched"] for turn in view["turns"]}, {FIRST: False, SECOND: True, THIRD: False})

    def test_custom_classes_select_lanes_without_changing_matches(self):
        view = project_view(self.compiled, {"preset": "custom", "classes": ["Prompt", "Execution"], "object_ids": ["response:2"]})
        self.assertEqual(view["matched_turn_ids"], [SECOND])
        self.assertEqual(view["turns"][0]["lane_ids"], {"Prompt": ["prompt:2"], "Execution": ["execution:2"]})

    def test_named_preset_ignores_stale_custom_classes(self):
        view = project_view(self.compiled, {"preset": "response", "classes": ["Prompt"], "object_ids": ["response:2"]})
        self.assertEqual(view["turns"][0]["lane_ids"], {"Response": ["response:2"]})
        self.assertNotIn("classes", view["query"])


class RealSequenceIntegrationTests(unittest.TestCase):
    ROOT = Path(os.environ.get("LOOPOCEL_WORKSPACE", Path(__file__).resolve().parents[1]))

    def load(self, relative):
        path = self.ROOT / relative / "loopocel.json"
        if not path.exists():
            self.skipTest("Optional archived experiment is not present in the workspace")
        return compile_log(json.loads(path.read_text()), log_id=relative, source=str(path))

    def test_real_rejected_then_successful_booking(self):
        compiled = self.load("results/freight-ablation-round3/trajectories/qwen/narrow-full/F01")
        self.assertEqual(len(compiled["turns"]), 8)
        view = project_view(compiled, {"event_ids": ["event:51"], "preset": "prompt-response-process"})
        self.assertEqual(view["matched_turn_ids"], ["turn:5"])
        self.assertIn("shipment:F01", view["turns"][0]["lane_ids"]["ProcessObject"])
        self.assertEqual(process_object(turns_by_id(compiled)["turn:3"], "sailing:F01-A")["change_event_ids"], [])

    def test_real_headless_readonly_cycle_has_no_mutations(self):
        compiled = self.load("results/freight-ablation-round3/trajectories/qwen/broad-headless/F03")
        self.assertEqual(len(compiled["turns"]), 12)
        self.assertFalse(any(obj["type"] == "History" for obj in compiled["objects"].values()))
        self.assertTrue(all(not obj["change_event_ids"] for turn in compiled["turns"] for obj in turn["process_objects"]))
        self.assertGreater(len(project_view(compiled, {"object_ids": ["sailing:F03-A"]})["matched_turn_ids"]), 3)

    def test_real_invalid_response_is_preserved_without_invented_request(self):
        compiled = self.load("results/freight-ablation-round3-skill/trajectories/gemma/narrow-full-skill/F07")
        view = project_view(compiled, {"event_ids": ["event:55"], "preset": "prompt-response"})
        self.assertEqual(view["matched_turn_ids"], ["turn:6"])
        self.assertEqual(view["turns"][0]["lane_ids"]["Response"], ["response:6"])
        self.assertEqual(view["turns"][0]["actions"], [])


if __name__ == "__main__":
    unittest.main()
