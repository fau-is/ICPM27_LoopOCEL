"""Offline checks on the R06 analysis: evidence binding, unreached landmarks,
capped attempts, k = 1 cells and separately labelled temperature-0.7 references.
"""
import json
from pathlib import Path
import tempfile
import unittest

from loopocel.freight_temperature_round6 import analyze as r6analyze
from loopocel.freight_temperature_round6 import run as r6
from tests.freight_temperature_round6.test_capture import (FIXTURE_WORLDS, R03_ROOT, StubProvider, case_spec, final_only_plan,
                           loop_plan, make_study, run_stub_slot, success_plan)


def manifest_lines(root):
    path = Path(root) / "execution" / "evidence-manifest.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rewrite_manifest(root, entries):
    path = Path(root) / "execution" / "evidence-manifest.jsonl"
    path.write_text("".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries))


class AnalysisFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="r06-analysis-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root, cls.plan = make_study(cls.temporary.name)
        cls.unreached, cls.capped = FIXTURE_WORLDS[0], FIXTURE_WORLDS[1]
        rows = [row for row in cls.plan["trajectories"]
                if row["provider"] == "gemma" and row["temperature"] == 1.0
                and row["replicate"] in (1, 2) and row["run_kind"] == "primary"]
        for row in rows:
            case = case_spec(cls.root, row["case_id"])
            if row["replicate"] == 1 and row["case_id"] == cls.unreached:
                plan = final_only_plan()
            elif row["replicate"] == 1 and row["case_id"] == cls.capped:
                plan = loop_plan(case)
            else:
                plan = success_plan(case)
            run_stub_slot(cls.root, row, StubProvider(plan))
            r6.append(cls.root / "execution" / "evidence-manifest.jsonl", r6.threading.Lock(),
                      r6.evidence_entry(cls.root, row))
        cls.rows = rows


class EvidenceBindingTests(AnalysisFixture):
    def setUp(self):
        self.entries = manifest_lines(self.root)

    def tearDown(self):
        rewrite_manifest(self.root, self.entries)
        for entry in self.entries:
            directory = self.root / entry["directory"]
            protocol = json.loads((directory / "protocol.json").read_bytes())
            if protocol["scenario"]["role_by_object"] != entry["role_map"]:
                protocol["scenario"]["role_by_object"] = entry["role_map"]
                r6.r3.write(directory / "protocol.json", protocol)

    def test_intact_evidence_passes_and_reports_what_it_bound(self):
        report = r6analyze.manifest_check(self.root)
        self.assertEqual(report["entries"], len(self.rows))
        self.assertEqual(report["completed_trajectories"], len(self.rows))
        self.assertEqual(report["role_maps_bound_to_frozen_world"], len(self.rows))
        self.assertGreater(report["files_rehashed"], len(self.rows))

    def test_a_tampered_trajectory_protocol_is_rejected(self):
        entry = self.entries[0]
        directory = self.root / entry["directory"]
        protocol = json.loads((directory / "protocol.json").read_bytes())
        protocol["scenario"]["role_by_object"] = {key: "advertised_low_cost"
                                                 for key in protocol["scenario"]["role_by_object"]}
        r6.r3.write(directory / "protocol.json", protocol)
        with self.assertRaisesRegex(ValueError, "Captured evidence changed after the run"):
            r6analyze.manifest_check(self.root)

    def test_a_role_map_rehashed_to_match_a_forged_protocol_is_still_rejected(self):
        """The R03 finding: an analysis that trusts the trajectory's own copy of the
        role map can be steered by rewriting it. Binding it to the frozen world
        catches the coordinated tamper that a self-consistent hash would not."""
        entry = dict(self.entries[0])
        directory = self.root / entry["directory"]
        protocol = json.loads((directory / "protocol.json").read_bytes())
        forged = {key: "stable_backup" for key in protocol["scenario"]["role_by_object"]}
        protocol["scenario"]["role_by_object"] = forged
        r6.r3.write(directory / "protocol.json", protocol)
        entry["files"] = {**entry["files"], "protocol.json": r6.sha(directory / "protocol.json")}
        entry["role_map_sha256"] = r6.digest(forged)
        entry["role_map"] = forged
        rewrite_manifest(self.root, [entry] + self.entries[1:])
        with self.assertRaisesRegex(ValueError, "differs from the frozen world"):
            r6analyze.manifest_check(self.root)

    def test_a_tampered_frozen_world_is_rejected(self):
        entry = self.entries[0]
        case_path = self.root / entry["case_file"]
        case = json.loads(case_path.read_bytes())
        case["role_by_object"] = {key: "ineligible_option" for key in case["role_by_object"]}
        r6.r3.write(case_path, case)
        with self.assertRaisesRegex(ValueError, "Frozen world changed after the run"):
            r6analyze.manifest_check(self.root)
        r6.r3.write(case_path, json.loads((R03_ROOT / "cases" / entry["case_file"].split("/")[-1]).read_bytes())
                    | {"source_checkpoint": case["source_checkpoint"]})

    def test_missing_and_duplicated_manifest_entries_are_rejected(self):
        rewrite_manifest(self.root, self.entries[1:])
        with self.assertRaisesRegex(ValueError, "absent from the manifest"):
            r6analyze.manifest_check(self.root)
        rewrite_manifest(self.root, self.entries + self.entries[:1])
        with self.assertRaisesRegex(ValueError, "twice"):
            r6analyze.manifest_check(self.root)


def synthetic_row(**overrides):
    """Minimal row shaped like `read_trajectory` output, for the grouping functions."""
    row = {"study": "r06", "provider": "gemma", "history": "full", "temperature": 1.0,
           "replicate": 1, "case_id": "F01", "run_kind": "primary", "ocel_present": True,
           "status": "completed", "business_success": True, "turns": 6, "directory": "d",
           "metrics": None,
           "landmarks": {key: {"tool": "final", "semantic": "final", "turn_id": "turn:1"}
                         for key in r6analyze.base.METRICS}}
    row.update(overrides)
    return row


class PartialCoverageTests(unittest.TestCase):
    """An interrupted run can leave a cell whose two arms share no world. That is not
    computable, and must be reported as such rather than crash the record."""

    def test_disjoint_history_coverage_is_reported_not_computable(self):
        rows = [synthetic_row(history="full", case_id="F06"),
                synthetic_row(history="headless", case_id="F11")]
        contrasts = r6analyze.history_contrasts(rows, 50)
        self.assertEqual(len(contrasts), 1)
        self.assertFalse(contrasts[0]["computable"])
        self.assertIn("no world", contrasts[0]["reason"])
        self.assertEqual(contrasts[0]["slots_with_evidence"], 2)

    def test_disjoint_replicate_coverage_is_reported_not_computable(self):
        rows = [synthetic_row(replicate=1, case_id="F06"),
                synthetic_row(replicate=2, case_id="F11")]
        cells = r6analyze.variability(rows, 50)
        self.assertEqual(len(cells), 1)
        self.assertFalse(cells[0]["computable"])
        self.assertIn("no world", cells[0]["reason"])
        self.assertEqual(cells[0]["replicates_with_evidence"], [1, 2])

    def test_shared_worlds_still_compute_normally(self):
        rows = [synthetic_row(history=history, case_id=case)
                for history in ("full", "headless") for case in ("F06", "F11")]
        contrasts = r6analyze.history_contrasts(rows, 50)
        self.assertTrue(contrasts[0]["computable"])
        self.assertEqual(contrasts[0]["n_worlds"], 2)


class SummaryTests(AnalysisFixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.output = Path(cls.temporary.name) / "analysis"
        cls.summary = r6analyze.reports(cls.root, cls.output, (), iterations=50)

    def cell(self, **keys):
        rows = [row for row in self.summary["cells"]
                if all(row[key] == value for key, value in keys.items())]
        self.assertEqual(len(rows), 1, keys)
        return rows[0]

    def test_every_scheduled_slot_stays_in_the_denominator(self):
        self.assertEqual(self.summary["planned_trajectories"], 144)
        self.assertEqual(self.summary["r06_trajectories_read"], 144)
        self.assertEqual(self.summary["r06_primary_trajectories"], 140)
        self.assertEqual(self.summary["r06_determinism_reruns"], 4)
        self.assertEqual(self.summary["r06_ocel_logs"], len(self.rows))
        self.assertEqual(sum(cell["n"] for cell in self.summary["cells"]), 140)
        self.assertEqual(self.summary["temperature_agreement"]["captured_differs_from_scheduled"], [])
        self.assertEqual(self.summary["temperature_agreement"]["captured_equals_scheduled"], len(self.rows))

    def test_unreached_landmarks_and_capped_attempts_are_explicit_categories(self):
        cell = self.cell(study="r06", provider="gemma", history="full", temperature=1.0)
        self.assertEqual(cell["n"], 15, "never-started slots stay in the denominator")
        self.assertEqual(cell["worlds"], 5)
        self.assertEqual(cell["replicates"], [1, 2, 3])
        self.assertEqual(cell["ocel_logs"], 10)
        self.assertEqual(cell["statuses"]["counts"]["not_started"], 5)
        self.assertEqual(cell["turn_limit"], 1)
        self.assertEqual(cell["completed"], 9)
        self.assertEqual(cell["business_success_true"], 8)
        landmark = cell["landmarks"]["after_first_listing"]["counts"]
        self.assertEqual(landmark.get("not_reached"), 1)
        self.assertEqual(cell["landmarks"]["first_booking"]["counts"].get("not_reached"), 2)
        capped = next(row for row in json.loads((self.output / "trajectories.json").read_bytes())
                      if row["case_id"] == self.capped and row["replicate"] == 1
                      and row["history"] == "full" and row["study"] == "r06"
                      and row["temperature"] == 1.0)
        self.assertEqual(capped["status"], "turn_limit")
        self.assertEqual(capped["turns"], 12)
        self.assertEqual(capped["metrics"]["repeated_information_requests"], 11)
        self.assertEqual(cell["repeated_information_requests"]["trajectories_with_any"], 1)

    def test_a_single_replicate_cell_reports_that_variability_is_not_estimable(self):
        greedy = [row for row in self.summary["within_cell_variability"] if row["temperature"] == 0.0]
        self.assertEqual(len(greedy), 4)
        for row in greedy:
            self.assertEqual(row["k"], 1)
            self.assertEqual(row["scheduled_replicates"], [1])
            self.assertFalse(row["computable"])
            self.assertIn("k = 1", row["reason"])
        varied = next(row for row in self.summary["within_cell_variability"]
                      if row["provider"] == "gemma" and row["history"] == "full" and row["temperature"] == 1.0)
        self.assertTrue(varied["computable"])
        self.assertEqual(varied["scheduled_replicates"], [1, 2, 3])
        self.assertEqual(varied["replicates_with_evidence"], [1, 2])
        self.assertEqual(varied["replicates_without_evidence"], [3],
                         "a never-started replicate is missing evidence, not a disagreement")
        self.assertEqual(varied["shared_worlds"], 5)
        self.assertEqual(varied["worlds_with_business_success_disagreement"], 2)
        self.assertEqual(sorted(varied["unstable_worlds"]), sorted([self.unreached, self.capped]))
        pair = next(item for item in varied["pairs"] if item["replicates"] == [1, 2])
        self.assertEqual(pair["business_success"]["disagreements"], 2)
        self.assertEqual(pair["landmarks"]["first_booking"]["n_pairs"], 5)
        self.assertEqual(pair["landmarks"]["first_booking"]["paired_disagreement"], 0.4)

    def test_between_condition_and_same_input_variation_are_reported_separately(self):
        contrast = next(row for row in self.summary["full_vs_headless"]
                        if row["provider"] == "gemma" and row["temperature"] == 1.0 and row["replicate"] == 2)
        self.assertTrue(contrast["computable"])
        self.assertEqual(contrast["n_worlds"], 5)
        self.assertEqual(contrast["business_success"]["left_true"], 5)
        self.assertEqual(contrast["business_success"]["right_true"], 5)
        self.assertEqual(contrast["landmarks"]["first_booking"]["bootstrap_seed"], r6analyze.BOOTSTRAP_SEED)
        self.assertTrue(any("never subtracted" in note for note in self.summary["limitations"]))
        for name in ("cells.csv", "landmark-decisions.csv", "replicate-variability.csv",
                     "history-contrasts.csv", "summary.json", "manifest-check.json"):
            self.assertTrue((self.output / name).exists(), name)

    def test_reference_rows_carry_their_own_study_label_and_temperature(self):
        output = Path(self.temporary.name) / "analysis-with-reference"
        summary = r6analyze.reports(self.root, output, [("r03", R03_ROOT)], iterations=50)
        studies = {cell["study"] for cell in summary["cells"]}
        self.assertEqual(studies, {"r06", "r03"})
        for cell in summary["cells"]:
            if cell["study"] == "r03":
                self.assertEqual(cell["temperature"], 0.7)
                self.assertEqual(cell["n"], 5)
                self.assertEqual(cell["worlds"], 5)
            else:
                self.assertNotEqual(cell["temperature"], 0.7)
        self.assertEqual(len([cell for cell in summary["cells"] if cell["study"] == "r03"]), 4)
        self.assertEqual(summary["references"][0]["study"], "r03")
        self.assertEqual(summary["r06_trajectories_read"], 144)


if __name__ == "__main__":
    unittest.main()
