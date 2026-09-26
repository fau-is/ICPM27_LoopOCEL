"""Offline checks on the treatment audit and the greedy determinism comparison."""
import json
from pathlib import Path
import tempfile
import unittest

from loopocel.freight_temperature_round6 import audit_treatment as audit
from loopocel.freight_temperature_round6 import run as r6
from tests.freight_temperature_round6.test_capture import (FIXTURE_WORLDS, StubProvider, case_spec, make_study, run_stub_slot,
                           slot, success_plan)


def rewrite_log(directory, mutate):
    path = Path(directory) / "loopocel.json"
    log = json.loads(path.read_bytes())
    mutate(log)
    path.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n")
    return log


def set_prompt_parameter(log, name, value, *, index=1):
    prompts = [obj for obj in log["objects"] if obj["type"] == "Prompt"]
    target = prompts[index - 1]
    payload = json.loads(target["attributes"][0]["value"])
    payload["parameters"][name] = value
    target["attributes"][0]["value"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return target["id"]


class TreatmentAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="r06-audit-")
        self.addCleanup(self.temporary.cleanup)
        self.root, self.plan = make_study(self.temporary.name)
        self.rows = []
        for temperature in r6.TEMPERATURES:
            row = slot(self.plan, temperature=temperature, replicate=1, provider="qwen",
                       history="full", run_kind="primary", case_id=FIXTURE_WORLDS[1])
            run_stub_slot(self.root, row, StubProvider(success_plan(case_spec(self.root, row["case_id"]))))
            self.rows.append(row)

    def test_every_recorded_turn_carries_its_scheduled_temperature(self):
        report = audit.audit(self.root)
        self.assertEqual(report["turns_audited"], 18)
        self.assertEqual(report["turns_matching_schedule"], 18)
        self.assertEqual(report["turns_disagreeing"], 0)
        self.assertEqual(report["slots_audited"], 144)
        self.assertEqual(report["slots_without_ocel"], 141)
        self.assertEqual(report["slots_with_temperature_mismatch"], [])
        self.assertEqual(report["temperature_histogram"], {"0.0": 1, "0.3": 1, "1.0": 1})
        self.assertTrue(report["passed"])

    def test_altered_captured_temperature_is_reported_as_a_mismatch(self):
        row = self.rows[1]
        prompt = None

        def mutate(log):
            nonlocal prompt
            prompt = set_prompt_parameter(log, "temperature", 0.7, index=3)

        rewrite_log(self.root / row["directory"], mutate)
        report = audit.audit(self.root)
        self.assertFalse(report["passed"])
        self.assertEqual(report["slots_with_temperature_mismatch"], [row["directory"]])
        self.assertEqual(report["turns_disagreeing"], 1)
        self.assertEqual(report["turns_matching_schedule"], 17)
        entry = next(item for item in report["slots"] if item["directory"] == row["directory"])
        self.assertEqual(entry["outcome"], "mismatch")
        self.assertEqual(entry["mismatched_turns"],
                         [{"index": 3, "prompt_id": prompt, "observed_temperature": 0.7}])
        self.assertEqual(entry["observed_temperatures"], [0.3, 0.7])

    def test_altered_captured_seed_is_reported(self):
        row = self.rows[0]
        rewrite_log(self.root / row["directory"], lambda log: set_prompt_parameter(log, "seed", 1, index=2))
        report = audit.audit(self.root)
        self.assertFalse(report["passed"])
        self.assertEqual(report["slots_with_seed_or_model_mismatch"], [row["directory"]])
        self.assertEqual(report["slots_with_temperature_mismatch"], [])

    def test_a_prompt_without_a_captured_temperature_is_an_error(self):
        row = self.rows[2]
        path = self.root / row["directory"] / "loopocel.json"

        def mutate(log):
            prompt = [obj for obj in log["objects"] if obj["type"] == "Prompt"][0]
            payload = json.loads(prompt["attributes"][0]["value"])
            del payload["parameters"]["temperature"]
            prompt["attributes"][0]["value"] = json.dumps(payload, separators=(",", ":"))

        rewrite_log(path.parent, mutate)
        with self.assertRaisesRegex(ValueError, "without a captured temperature"):
            audit.prompt_temperatures(json.loads(path.read_bytes()))

    def test_the_audit_reads_the_log_and_not_the_trajectory_sidecars(self):
        row = self.rows[0]
        directory = self.root / row["directory"]
        expected = audit.prompt_temperatures(json.loads((directory / "loopocel.json").read_bytes()))
        for name in ("protocol.json", "run-result.json", "decision-index.json", "harness-oracle.json"):
            (directory / name).unlink()
        report = audit.audit(self.root)
        entry = next(item for item in report["slots"] if item["directory"] == row["directory"])
        self.assertEqual(entry["outcome"], "match")
        self.assertEqual(entry["turns"], len(expected))
        self.assertEqual(audit.prompt_temperatures(json.loads((directory / "loopocel.json").read_bytes())),
                         expected)


class DeterminismTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="r06-determinism-")
        self.addCleanup(self.temporary.cleanup)
        self.root, self.plan = make_study(self.temporary.name)
        self.world = self.plan["determinism_check"]["world"]
        self.case = case_spec(self.root, self.world)

    def _pair(self, history="full", provider="gemma"):
        return (slot(self.plan, temperature=0.0, replicate=1, provider=provider, history=history,
                     run_kind="primary", case_id=self.world),
                slot(self.plan, temperature=0.0, replicate=1, provider=provider, history=history,
                     run_kind="determinism_rerun", case_id=self.world))

    def test_identical_requests_and_responses_report_as_reproducible(self):
        for row in self._pair():
            run_stub_slot(self.root, row, StubProvider(success_plan(self.case)))
        report = audit.determinism(self.root)
        self.assertEqual(report["pairs_planned"], 4)
        self.assertEqual(report["pairs_compared"], 1)
        self.assertEqual(report["reproducible_pairs"], 1)
        self.assertTrue(report["passed"])
        pair = next(item for item in report["pairs"] if item["outcome"] == "reproducible")
        self.assertTrue(pair["identical_request_chain"])
        self.assertTrue(pair["identical_responses"])
        self.assertIsNone(pair["first_divergent_turn"])
        self.assertEqual(pair["turns"], [6, 6])
        self.assertEqual(pair["seed"], self._pair()[0]["seed"])

    def test_a_differing_response_names_the_first_divergent_turn(self):
        original, repeat = self._pair(history="headless", provider="qwen")
        run_stub_slot(self.root, original, StubProvider(success_plan(self.case)))
        run_stub_slot(self.root, repeat,
                      StubProvider(success_plan(self.case, message="A different closing summary.")))
        report = audit.determinism(self.root)
        self.assertFalse(report["passed"])
        pair = next(item for item in report["pairs"]
                    if item["repeat"] == repeat["directory"])
        self.assertEqual(pair["outcome"], "not_reproducible")
        self.assertTrue(pair["identical_request_chain"])
        self.assertFalse(pair["identical_responses"])
        self.assertEqual(pair["first_divergent_turn"], 6)
        difference = pair["response_differences"][0]
        self.assertEqual(difference["turn"], 6)
        self.assertNotEqual(difference["left_sha256"], difference["right_sha256"])
        self.assertEqual(difference["content_difference"]["kind"], "string")
        self.assertIn("different closing summary", difference["content_difference"]["right_excerpt"])

    def test_an_unrun_pair_is_reported_as_incomplete_rather_than_reproducible(self):
        original, _ = self._pair()
        run_stub_slot(self.root, original, StubProvider(success_plan(self.case)))
        report = audit.determinism(self.root)
        self.assertEqual(report["pairs_compared"], 0)
        self.assertFalse(report["passed"])
        self.assertEqual({pair["outcome"] for pair in report["pairs"]}, {"incomplete_pair"})


if __name__ == "__main__":
    unittest.main()
