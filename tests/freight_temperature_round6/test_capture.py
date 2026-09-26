"""Offline capture checks: the temperature override must reach the evidence.

No network, no model: R03's harness runs against a stub provider patched into the
module it already imports. This file also holds the fixture helpers reused by the
audit and analysis suites.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from loopocel.freight_temperature_round6 import run as r6

ROOT = r6.ROOT
R03_ROOT = ROOT / "data/freight-ablation-round3"
FIXTURE_WORLDS = ["F04", "F07", "F12", "F16", "F20"]
MODEL_IDS = tuple(r6.r3.MODELS.values())


def fake_r05_protocol(path, *, colliding=False):
    """A minimal frozen-protocol stand-in for the seed-disjointness reference."""
    seeds = [91173 + index + 1000 * replicate for replicate in range(1, 6) for index in range(20)]
    if colliding:
        seeds.append(r6.slot_seed(0, 0.3, 2))
    r6.r3.write(Path(path), {"max_turns": 12, "trajectories": [{"seed": seed} for seed in seeds]})
    return Path(path)


def make_study(directory, *, worlds=None, r05=True):
    root = Path(directory) / "study"
    references = {"r03": R03_ROOT / "study-protocol.json"}
    if r05:
        references["r05"] = fake_r05_protocol(Path(directory) / "r05-study-protocol.json")
    plan = r6.prepare(root, worlds or FIXTURE_WORLDS, R03_ROOT, references)
    return root, plan


class StubProvider:
    """Deterministic offline llama.cpp stand-in; records every request body."""

    def __init__(self, action_for_turn):
        self.action_for_turn = action_for_turn
        self.requests = []
        self.calls = 0

    def __call__(self, endpoint, path, body=None, *args, **kwargs):
        if path == "/v1/models":
            return {"data": [{"id": name} for name in MODEL_IDS]}, b"{}"
        if path == "/props":
            return {"default_generation_settings": {"n_ctx": 8192}}, b"{}"
        if path == "/v1/chat/completions/input_tokens":
            return {"input_tokens": 120}, b"{}"
        if path != "/v1/chat/completions":
            raise AssertionError(f"Unexpected provider path: {path}")
        self.calls += 1
        self.requests.append(deepcopy(body))
        action = self.action_for_turn(self.calls, body)
        if isinstance(action, BaseException):
            raise action
        message = {"role": "assistant", "content": json.dumps(action)}
        response = {"choices": [{"message": message, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144}}
        return response, json.dumps(response, ensure_ascii=False).encode()


def success_plan(case, *, message="Booked the cheapest eligible sailing and notified the customer."):
    vessel = case["optimal_eligible_ids"][0]
    steps = [{"name": "list_sailings", "arguments": {"order_id": case["order_id"]}},
             {"name": "inspect_sailing", "arguments": {"vessel_id": vessel}},
             {"name": "book_shipment", "arguments": {"order_id": case["order_id"], "vessel_id": vessel}},
             {"name": "get_shipment", "arguments": {"shipment_id": case["shipment_id"]}},
             {"name": "record_customer_update", "arguments": {"shipment_id": case["shipment_id"], "status": "BOOKED"}},
             {"name": "final", "arguments": {"message": message}}]
    return lambda turn, body: deepcopy(steps[min(turn, len(steps)) - 1])


def loop_plan(case):
    """Repeat one information request until the Turn ceiling stops the attempt."""
    return lambda turn, body: {"name": "list_sailings", "arguments": {"order_id": case["order_id"]}}


def final_only_plan():
    return lambda turn, body: {"name": "final", "arguments": {"message": "Nothing attempted."}}


def timeout_plan(case, *, at=2):
    steps = success_plan(case)
    return lambda turn, body: TimeoutError("offline injected timeout") if turn == at else steps(turn, body)


def case_spec(root, case_id):
    return json.loads((Path(root) / "cases" / (case_id + ".json")).read_bytes())


def slot(plan, **constraints):
    rows = [row for row in plan["trajectories"]
            if all(row[key] == value for key, value in constraints.items()
                   if key != "history")
            and row["condition"]["history"] == constraints.get("history", row["condition"]["history"])]
    if len(rows) != 1:
        raise AssertionError(f"Expected one slot for {constraints}, found {len(rows)}")
    return rows[0]


def run_stub_slot(root, row, stub):
    with patch.object(r6.r3.llm, "http", side_effect=stub):
        return r6.run_slot(root, row, r6.ENDPOINTS)


def prompt_parameters(root, row):
    log = json.loads((Path(root) / row["directory"] / "loopocel.json").read_bytes())
    return [json.loads(obj["attributes"][0]["value"])["parameters"]
            for obj in log["objects"] if obj["type"] == "Prompt"]


class TemperatureCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="r06-capture-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.frozen, cls.plan = make_study(cls.temporary.name)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=self.temporary.name, prefix="case-"))
        shutil.copytree(self.frozen, self.root, dirs_exist_ok=True)

    def test_scheduled_temperature_reaches_request_protocol_and_ocel(self):
        for temperature in r6.TEMPERATURES:
            row = slot(self.plan, temperature=temperature, replicate=1, provider="qwen",
                       history="full", run_kind="primary", case_id=FIXTURE_WORLDS[0])
            case = case_spec(self.root, row["case_id"])
            stub = StubProvider(success_plan(case))
            with self.subTest(temperature=temperature):
                outcome = run_stub_slot(self.root, row, stub)
                self.assertEqual(outcome["status"], "completed")
                self.assertTrue(outcome["business_success"])
                directory = self.root / row["directory"]
                # The bodies actually handed to the transport.
                self.assertEqual({body["temperature"] for body in stub.requests}, {temperature})
                self.assertEqual([body["seed"] for body in stub.requests],
                                 [row["seed"] + index for index in range(1, len(stub.requests) + 1)])
                # The captured request evidence on disk.
                raws = sorted((directory / "provider").glob("turn-*-request.raw"))
                self.assertEqual(len(raws), len(stub.requests))
                for path in raws:
                    self.assertEqual(json.loads(path.read_bytes())["temperature"], temperature)
                self.assertEqual(json.loads((directory / "protocol.json").read_bytes())["sampling"]["temperature"],
                                 temperature)
                # The constructed OCEL record.
                parameters = prompt_parameters(self.root, row)
                self.assertEqual(len(parameters), len(stub.requests))
                self.assertEqual({item["temperature"] for item in parameters}, {temperature})
                self.assertEqual(outcome["captured_temperature"]["captured_requests_checked"], len(raws))

    def test_only_the_temperature_differs_from_r03_sampling(self):
        row = slot(self.plan, temperature=1.0, replicate=2, provider="gemma", history="headless",
                   run_kind="primary", case_id=FIXTURE_WORLDS[1])
        case = case_spec(self.root, row["case_id"])
        run_stub_slot(self.root, row, StubProvider(success_plan(case)))
        recorded = json.loads((self.root / row["directory"] / "protocol.json").read_bytes())["sampling"]
        frozen = dict(r6.r3.SAMPLING)
        self.assertEqual(recorded["temperature"], 1.0)
        self.assertNotEqual(frozen["temperature"], 1.0)
        self.assertEqual({key: value for key, value in recorded.items() if key != "temperature"},
                         {key: value for key, value in frozen.items() if key != "temperature"})
        self.assertEqual(json.loads((self.root / "study-protocol.json").read_bytes())["sampling_base"], frozen)

    def test_r03_module_settings_are_restored_even_when_a_slot_raises(self):
        sampling, endpoints = dict(r6.r3.SAMPLING), dict(r6.r3.ENDPOINTS)
        with self.assertRaises(RuntimeError):
            with r6.r03_overrides(0.3, r6.ENDPOINTS):
                self.assertEqual(r6.r3.SAMPLING["temperature"], 0.3)
                raise RuntimeError("injected")
        self.assertEqual(dict(r6.r3.SAMPLING), sampling)
        self.assertEqual(dict(r6.r3.ENDPOINTS), endpoints)

    def test_override_refuses_an_unregistered_temperature_or_endpoint_set(self):
        with self.assertRaisesRegex(ValueError, "outside the frozen factor"):
            with r6.r03_overrides(0.7, r6.ENDPOINTS):
                pass
        with self.assertRaisesRegex(ValueError, "Endpoints must cover"):
            with r6.r03_overrides(0.0, {"qwen": "http://127.0.0.1:1"}):
                pass

    def test_rewritten_captured_request_is_rejected(self):
        row = slot(self.plan, temperature=0.0, replicate=1, provider="qwen", history="full",
                   run_kind="primary", case_id=FIXTURE_WORLDS[2])
        case = case_spec(self.root, row["case_id"])
        run_stub_slot(self.root, row, StubProvider(success_plan(case)))
        directory = self.root / row["directory"]
        target = sorted((directory / "provider").glob("turn-*-request.raw"))[1]
        body = json.loads(target.read_bytes())
        body["temperature"] = 0.7
        target.write_bytes(json.dumps(body, separators=(",", ":")).encode())
        with self.assertRaisesRegex(ValueError, "Captured requests disagree"):
            r6.captured_temperature_check(directory, 0.0)

    def test_failed_attempt_is_retained_with_its_captured_temperature(self):
        row = slot(self.plan, temperature=0.3, replicate=3, provider="qwen", history="full",
                   run_kind="primary", case_id=FIXTURE_WORLDS[3])
        case = case_spec(self.root, row["case_id"])
        outcome = run_stub_slot(self.root, row, StubProvider(timeout_plan(case)))
        self.assertEqual(outcome["status"], "provider_error")
        self.assertEqual(outcome["turns"], 2)
        self.assertFalse(outcome["business_success"])
        self.assertEqual(outcome["captured_temperature"]["captured_requests_checked"], 2)
        self.assertEqual({item["temperature"] for item in prompt_parameters(self.root, row)}, {0.3})

    def test_capped_attempt_keeps_its_repeated_requests_and_ceiling(self):
        row = slot(self.plan, temperature=1.0, replicate=1, provider="gemma", history="headless",
                   run_kind="primary", case_id=FIXTURE_WORLDS[4])
        case = case_spec(self.root, row["case_id"])
        outcome = run_stub_slot(self.root, row, StubProvider(loop_plan(case)))
        self.assertEqual(outcome["status"], "turn_limit")
        self.assertEqual(outcome["turns"], r6.MAX_TURNS)
        self.assertEqual(len(prompt_parameters(self.root, row)), r6.MAX_TURNS)


class ExecutionOrderTests(unittest.TestCase):
    """The block loop, receipts and evidence manifest, still without a network."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="r06-execute-")
        self.addCleanup(self.temporary.cleanup)
        self.root, self.plan = make_study(self.temporary.name)

    def _inline_worker(self):
        """Run each scheduled worker in-process against the stub instead of spawning it."""
        def fake_run(command, **kwargs):
            row = r6.find_row(self.plan, command[command.index("worker") + 2])
            run_stub_slot(self.root, row, StubProvider(final_only_plan()))
            return None
        return patch.object(r6.subprocess, "run", side_effect=fake_run)

    def test_block_admission_rule_reserves_room_for_a_whole_block(self):
        self.assertTrue(r6.block_admitted(0.0, [], 0))
        self.assertTrue(r6.block_admitted(600.0, [600.0], 1200))
        self.assertFalse(r6.block_admitted(601.0, [600.0], 1200))
        self.assertTrue(r6.block_admitted(2600.0, [600.0, 900.0], 3600))
        self.assertFalse(r6.block_admitted(2800.0, [600.0, 900.0], 3600))

    def test_every_block_completes_with_receipts_and_bound_evidence(self):
        with self._inline_worker():
            summary = r6.execute(self.root, ["gemma"], r6.ENDPOINTS, budget_seconds=3600)
        self.assertEqual(summary["stop_reason"], "all blocks attempted")
        self.assertEqual(summary["complete_blocks"], [0, 1, 2, 3])
        self.assertEqual(summary["incomplete_blocks"], [])
        self.assertEqual(summary["attempted_trajectories"], 72)
        self.assertEqual(summary["determinism_reruns_attempted"], 2)
        self.assertEqual(summary["verifications_passed"], 72)
        self.assertEqual(summary["generation_calls_recorded"], 72)
        self.assertEqual(summary["errors"], {})
        self.assertEqual(summary["budget_stops"], {})
        self.assertEqual(summary["primary_cell_counts"],
                         {"gemma/full/t000": 5, "gemma/full/t030": 15, "gemma/full/t100": 15,
                          "gemma/headless/t000": 5, "gemma/headless/t030": 15, "gemma/headless/t100": 15})
        manifest = [json.loads(line) for line in
                    (self.root / "execution/evidence-manifest.jsonl").read_text().splitlines()]
        self.assertEqual(len(manifest), 72)
        self.assertTrue(all("protocol.json" in entry["files"] and entry["role_map_sha256"]
                            for entry in manifest))
        receipts = [json.loads(line) for line in
                    (self.root / "execution/gemma.jsonl").read_text().splitlines()]
        self.assertEqual([receipt["block"] for receipt in receipts], sorted(r["block"] for r in receipts))
        self.assertEqual({receipt["captured_temperature"]["temperature"] == receipt["temperature"]
                          for receipt in receipts}, {True})

    def test_a_spent_budget_stops_the_run_and_is_not_an_infrastructure_failure(self):
        with self._inline_worker():
            summary = r6.execute(self.root, ["gemma"], r6.ENDPOINTS, budget_seconds=0)
        self.assertEqual(summary["attempted_trajectories"], 0)
        self.assertEqual(summary["complete_blocks"], [])
        self.assertEqual(summary["errors"], {})
        self.assertIn("gemma", summary["budget_stops"])
        self.assertIn("budget spent inside block 0", summary["stop_reason"])

    def test_execute_refuses_without_an_r05_seed_reference(self):
        temporary = tempfile.TemporaryDirectory(prefix="r06-no-r05-")
        self.addCleanup(temporary.cleanup)
        root, _ = make_study(temporary.name, r05=False)
        with self.assertRaisesRegex(RuntimeError, "seed disjointness against R05"):
            r6.execute(root, ["gemma"], r6.ENDPOINTS)


if __name__ == "__main__":
    unittest.main()
