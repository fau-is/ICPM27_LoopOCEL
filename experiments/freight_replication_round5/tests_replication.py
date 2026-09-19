"""Offline checks for the R05 runner and analysis. No model calls, no inference endpoint.

Scratch directories live under R05_SCRATCH or, by default, the system temporary
directory. The fixture copies frozen R03 trajectories into R05 slots to
exercise the real OCEL/landmark path; it is synthetic test input, not evidence.
"""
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
sys.path.insert(0, str(ROOT))
import experiments.freight_replication_round5.run as r05  # noqa: E402
import experiments.freight_replication_round5.analyze as r05a  # noqa: E402

SCRATCH = Path(os.environ.get("R05_SCRATCH", Path(tempfile.gettempdir()) / "r05-replication-fixture"))
R03_ROOT = ROOT / "results/freight-ablation-round3"
STAMP = "2026-09-19T00:00:00.000000+00:00"


def landmarks(values):
    return {key: {"tool": values.get(key, "not_reached"), "semantic": values.get(key, "not_reached"),
                  "turn_id": None if values.get(key, "not_reached") == "not_reached" else "turn:1"}
            for key in ("first_turn", *r05a.LANDMARKS)}


def row(provider, history, case_id, replicate, *, status="completed", success=True, turns=6,
        repeated=0, decisions=None):
    return {"provider": provider, "model": "test-model", "case_id": case_id,
            "disclosure": "narrow", "history": history, "replicate": replicate, "archetype": "a",
            "directory": f"trajectories/{provider}/narrow-{history}/r{replicate}/{case_id}",
            "status": status, "business_success": success, "turns": turns, "turns_ocel": turns,
            "repeated_information_requests": repeated, "information_requests": repeated,
            "verification_passed": True, "ocel_present": True, "booked": success,
            "optimal_booking": success, "accepted_booking_role": "stable_backup",
            "terminal_booking_role": "stable_backup", "landmarks": landmarks(decisions or {})}


class SeedAndScheduleTests(unittest.TestCase):
    def test_world_rule_picks_one_per_archetype_plus_the_last_case(self):
        from experiments.freight_ablation_round3.scenario import build_scenarios
        self.assertEqual(r05.select_worlds(build_scenarios()), ["F01", "F06", "F11", "F16", "F20"])

    def test_replicate_seeds_never_equal_the_r03_seed_and_are_distinct(self):
        seeds = {(index, replicate): r05.slot_seed(index, replicate)
                 for index in range(20) for replicate in range(1, r05.REPLICATES + 1)}
        self.assertEqual(len(set(seeds.values())), len(seeds))
        for (index, _), seed in seeds.items():
            self.assertNotEqual(seed, r05.R03_SEED_BASE + index)

    def test_turn_seed_spans_of_r03_and_every_replicate_index_are_disjoint(self):
        separation = r05.seed_separation([0, 5, 10, 15, 19])
        self.assertEqual(separation["turn_seed_span"]["0"], [91174, 91204])
        self.assertEqual(separation["turn_seed_span"]["1"], [92174, 92204])
        with self.assertRaisesRegex(ValueError, "Seed ranges overlap"):
            original = r05.REPLICATE_OFFSET
            try:
                r05.REPLICATE_OFFSET = 4
                r05.seed_separation([0, 5, 10, 15, 19])
            finally:
                r05.REPLICATE_OFFSET = original

    def test_schedule_has_the_pre_registered_size_and_matched_histories(self):
        worlds = ["F01", "F06", "F11", "F16", "F20"]
        index = {"F01": 0, "F06": 5, "F11": 10, "F16": 15, "F20": 19}
        schedule = r05.build_schedule(worlds, index)
        self.assertEqual(len(schedule), 100)
        self.assertEqual(len({r["directory"] for r in schedule}), 100)
        for replicate in range(1, 6):
            for provider in ("gemma", "qwen"):
                block = [r for r in schedule if r["replicate"] == replicate and r["provider"] == provider]
                self.assertEqual(len(block), 10)
        for replicate in range(1, 6):
            for case in worlds:
                seeds = {r["seed"] for r in schedule if r["replicate"] == replicate and r["case_id"] == case}
                self.assertEqual(len(seeds), 1, "full and headless must share one seed")
        self.assertEqual(len({r["seed"] for r in schedule}), 25)

    def test_replicate_index_outside_the_frozen_range_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "Replicate index outside"):
            r05.slot_seed(0, 6)


class AnalysisShapeTests(unittest.TestCase):
    def test_not_reached_landmarks_and_capped_trajectories_are_kept(self):
        rows = [row("qwen", "full", "F01", 1, decisions={"after_first_listing": "inspect_sailing:stable_backup",
                                                         "first_booking": "book_shipment:stable_backup"}),
                row("qwen", "full", "F01", 2, status="turn_limit", success=False, turns=12, repeated=4,
                    decisions={"after_first_listing": "list_sailings"})]
        table = r05a.outcome_table(rows, [])
        self.assertEqual(table[0]["replicates"]["turn_limit"], 1)
        self.assertEqual(table[0]["replicates"]["business_success_true"], 1)
        self.assertEqual(table[0]["replicates"]["turns"]["max"], 12)
        self.assertEqual(table[0]["replicates"]["repeated_information_requests"]["mean"], 2)
        self.assertIsNone(table[0]["r03_reference"])
        variability = r05a.within_cell(rows, ["F01"])
        self.assertEqual(variability[0]["worlds_disagreeing_on_business_success"], 1)
        self.assertEqual(variability[0]["per_world"][0]["business_success"], "1/2")
        self.assertEqual(variability[0]["turns_range_over_all_replicates"], [6, 12])
        labels = [r["landmarks"]["first_booking"]["semantic"] for r in rows]
        self.assertEqual(labels, ["book_shipment:stable_backup", "not_reached"])

    def test_missing_numeric_values_are_unknown_not_zero(self):
        rows = [row("qwen", "full", "F01", 1), row("qwen", "full", "F01", 2)]
        rows[1]["turns_ocel"] = None
        rows[1]["repeated_information_requests"] = None
        table = r05a.outcome_table(rows, [])
        self.assertEqual(table[0]["replicates"]["turns"]["observed_n"], 1)
        self.assertEqual(table[0]["replicates"]["turns"]["unknown_n"], 1)
        self.assertEqual(table[0]["replicates"]["repeated_information_requests"]["unknown_n"], 1)

    def test_same_input_and_between_condition_distances_are_computed_separately(self):
        worlds = ["F01", "F06", "F11", "F16", "F20"]
        rows = []
        for replicate in (1, 2):
            for position, case in enumerate(worlds):
                full = "book_shipment:stable_backup" if position < 3 or replicate == 1 else "escalate_order"
                rows.append(row("qwen", "full", case, replicate, decisions={"first_booking": full}))
                rows.append(row("qwen", "headless", case, replicate, decisions={"first_booking": "escalate_order"}))
        result = [r for r in r05a.decision_variability(rows, worlds, iterations=25, seed=1)
                  if r["landmark"] == "first_booking" and r["dimension"] == "semantic"]
        self.assertEqual(len(result), 1)
        entry = result[0]
        self.assertAlmostEqual(entry["same_input_mean_pairwise_tv"]["full"], 0.4)
        self.assertEqual(entry["same_input_mean_pairwise_tv"]["headless"], 0.0)
        self.assertAlmostEqual(entry["between_condition_mean_tv_within_replicate"], (1.0 + 0.6) / 2)
        self.assertEqual(len(entry["between_condition_per_replicate"]), 2)
        self.assertEqual(entry["same_input_estimator"], r05a.SAME_INPUT_ESTIMATOR)
        self.assertIsNotNone(entry["between_condition_tv_bootstrap_percentile_95"])

    def test_incomplete_world_coverage_is_an_error(self):
        rows = [row("qwen", "full", "F01", 1), row("qwen", "headless", "F01", 1)]
        with self.assertRaisesRegex(ValueError, "Incomplete world coverage"):
            r05a.decision_variability(rows, ["F01", "F06"], iterations=5, seed=1)


class FixturePipelineTests(unittest.TestCase):
    """Real R03 OCELs replanted into R05 slots: manifest binding and full reports."""

    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(dir=str(SCRATCH))
        cls.root = Path(cls.temporary.name) / "study"
        cls.study = r05.prepare(cls.root)
        r05.freeze(cls.root)
        receipts, replicates = [], (1, 2)
        for index, plan in enumerate(cls.study["trajectories"]):
            if plan["replicate"] not in replicates or plan["provider"] != "qwen":
                continue
            source = R03_ROOT / f"trajectories/qwen/narrow-{plan['condition']['history']}/{plan['case_id']}"
            target = cls.root / plan["directory"]
            shutil.copytree(source, target)
            protocol = json.loads((target / "protocol.json").read_text())
            protocol.update(version=cls.study["version"], seed=plan["seed"],
                            study_protocol_sha256=r05.sha(cls.root / "study-protocol.json"))
            (target / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
            result = json.loads((target / "run-result.json").read_text())
            receipts.append({**plan, "index": index, "started_at": STAMP, "finished_at": STAMP, "exit_code": 0,
                             "status": result["status"], "turns": result["turns"],
                             "business_success": result["business_success"],
                             "verification_passed": json.loads((target / "verification.json").read_text())["passed"],
                             "generation_requests": len(list((target / "provider").glob("turn-*-request.raw"))),
                             "generation_responses": len(list((target / "provider").glob("turn-*-response.raw"))),
                             "files": {name: r05.sha(target / name) for name in r05.HASHED_FILES
                                       if (target / name).exists()},
                             "role_map_sha256": r05.digest(protocol["scenario"]["role_by_object"])})
        execution = cls.root / "execution"
        r05.r3.write(execution / "clock.json", {"first_started_at": STAMP, "first_started_epoch": 0.0})
        with (execution / "receipts.jsonl").open("w") as stream:
            for receipt in receipts:
                stream.write(r05.r3.canonical(receipt) + "\n")
        cls.manifest = r05.write_manifest(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_manifest_records_one_provider_arm_as_incomplete_replicate_indices(self):
        self.assertEqual(self.manifest["attempted_trajectories"], 20)
        self.assertEqual(self.manifest["slots_per_replicate_index"], 10)
        self.assertEqual(self.manifest["complete_replicate_indices"], [1, 2])

    def test_reports_bind_every_trajectory_and_report_both_distances(self):
        output = self.root / "analysis"
        summary = r05a.reports(self.root, R03_ROOT, output, iterations=25, seed=7)
        self.assertTrue(summary["manifest_binding"]["passed"])
        self.assertEqual(summary["attempted_trajectories"], 20)
        self.assertEqual(summary["analysed_trajectories"], 20)
        self.assertEqual(summary["manifest_binding"]["role_maps_checked"], 20)
        self.assertEqual(summary["realised_replicates"], [1, 2])
        self.assertEqual(summary["r03_reference_trajectories"], 20)
        self.assertEqual(summary["worlds"], ["F01", "F06", "F11", "F16", "F20"])
        for entry in summary["decision_variability"]:
            self.assertEqual(entry["same_input_mean_pairwise_tv"]["full"], 0.0)
            self.assertIsNotNone(entry["between_condition_mean_tv_within_replicate"])
        for path in ("summary.json", "outcome-table.json", "within-cell-variability.json",
                     "decision-variability.json", "manifest-verification.json",
                     "trajectory-outcomes.csv", "r03-reference-outcomes.csv"):
            self.assertTrue((output / path).exists(), path)

    def test_tampered_protocol_json_fails_the_manifest_hash_check(self):
        directory = self.root / self.manifest["trajectories"][0]["directory"]
        path = directory / "protocol.json"
        original = path.read_bytes()
        try:
            protocol = json.loads(original)
            protocol["scenario"]["role_by_object"] = {"sailing:X": "advertised_low_cost"}
            path.write_text(json.dumps(protocol, indent=2) + "\n")
            with self.assertRaisesRegex(ValueError, "Recorded evidence changed"):
                r05a.verify_manifest(self.root, self.manifest, self.study)
            patched = deepcopy(self.manifest)
            patched["trajectories"][0]["files"]["protocol.json"] = r05.sha(path)
            with self.assertRaisesRegex(ValueError, "Semantic role map differs from the manifest"):
                r05a.verify_manifest(self.root, patched, self.study)
        finally:
            path.write_bytes(original)
        self.assertTrue(r05a.verify_manifest(self.root, self.manifest, self.study)["passed"])

    def test_tampered_study_protocol_fails_before_any_trajectory_is_read(self):
        path = self.root / "study-protocol.json"
        original = path.read_bytes()
        try:
            path.write_text(original.decode().replace('"skill": "none"', '"skill": "guided"'))
            with self.assertRaisesRegex(ValueError, "does not bind the present study-protocol.json"):
                r05a.verify_manifest(self.root, self.manifest, self.study)
        finally:
            path.write_bytes(original)

    def test_freeze_receipt_is_never_rewritten(self):
        with self.assertRaisesRegex(ValueError, "never rewritten"):
            r05.freeze(self.root)

    def test_prepare_refuses_to_refreeze_a_study(self):
        with self.assertRaisesRegex(ValueError, "already frozen"):
            r05.prepare(self.root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
