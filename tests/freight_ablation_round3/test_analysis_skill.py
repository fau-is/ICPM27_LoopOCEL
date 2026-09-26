"""Skill-analysis tests use graph/configuration fixtures and make no model calls."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PACKAGE = Path(__file__).resolve().parents[2] / "src/loopocel/freight_ablation_round3"
_spec = importlib.util.spec_from_file_location("skill_analysis", PACKAGE / "analyze_skill.py")
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)
_fixtures = importlib.util.spec_from_file_location("analysis_fixtures", Path(__file__).with_name("test_analysis.py"))
fixtures = importlib.util.module_from_spec(_fixtures)
_fixtures.loader.exec_module(fixtures)


def fixture_study(root, *, missing_guided=False):
    baseline, guided = root / "baseline", root / "guided"
    baseline.mkdir()
    guided.mkdir()
    entries = fixtures.StudyTests().write_study(baseline)
    base_messages = [{"role": "system", "content": "Fixed system"}, {"role": "user", "content": "Fixed task"}]
    skill_file = root / "SKILL.md"
    skill_file.write_text("---\nname: fixture-skill\n---\nUse source versions.\n")
    suffix = "\n\n# Freight recovery guidance\n\n" + skill_file.read_text()
    skill = {"path": str(skill_file), "sha256": analysis.sha(skill_file), "addendum": suffix,
             "addendum_sha256": analysis.text_sha(suffix), "baseline_system_sha256": analysis.text_sha("Fixed system")}
    guided_entries = []
    for entry in entries:
        directory = baseline / entry["directory"]
        protocol = analysis.read(directory / "protocol.json")
        protocol.update(base_messages=deepcopy(base_messages), max_turns=12, seed=91, sampling={"temperature": .4},
                        source_checkpoint={"sha256": "fixture-checkpoint", "initial_state_sha256": "fixture-state"})
        protocol["scenario"].update(task_instruction="Fixed task", output_schema={"type": "object"})
        analysis.write(directory / "protocol.json", protocol)
        log = analysis.read(directory / "loopocel.json")
        log["objects"].append(fixtures.obj("instruction:base", "Instruction", {"messages": deepcopy(base_messages)}))
        analysis.write(directory / "loopocel.json", log)
        result = analysis.read(directory / "run-result.json")
        result.update(turns=1, rejected_requests=0)
        analysis.write(directory / "run-result.json", result)
        if entry["condition"]["disclosure"] != "narrow":
            continue
        guided_entry = deepcopy(entry)
        guided_entry["condition"]["skill"] = "guided"
        guided_entry.pop("base_messages", None)
        guided_entries.append(guided_entry)
        gp = deepcopy(protocol)
        gp["condition"]["skill"] = "guided"
        gp["base_messages"][0]["content"] += suffix
        gp.update(skill_sha256=skill["sha256"], skill_addendum_sha256=skill["addendum_sha256"])
        gd = guided / entry["directory"]
        gd.mkdir(parents=True)
        analysis.write(gd / "protocol.json", gp)
        gl = deepcopy(log)
        gl["objects"][-1]["attributes"][0]["value"] = json.dumps({"messages": gp["base_messages"]})
        analysis.write(gd / "loopocel.json", gl)
        analysis.write(gd / "run-result.json", result)
        analysis.write(gd / "decision-index.json", analysis.read(directory / "decision-index.json"))
    if missing_guided:
        directory = guided / guided_entries[-1]["directory"]
        for path in directory.iterdir():
            path.unlink()
    analysis.write(guided / "study-protocol.json", {"skill": skill, "trajectories": guided_entries,
        "case_hashes": fixtures.StudyTests().write_cases(guided),
        "baseline": {"root": "../baseline", "study_protocol_sha256": analysis.sha(baseline / "study-protocol.json")}})
    return baseline, guided, guided_entries


class SkillAnalysisTests(unittest.TestCase):
    def test_real_baseline_protocol_uses_checkpoint_not_embedded_world(self):
        source = Path(__file__).resolve().parents[2] / "data/freight-ablation-round3/trajectories/qwen/narrow-full/F01/protocol.json"
        if not source.exists():
            self.skipTest("The optional real F01 protocol is unavailable in this checkout")
        control = analysis.read(source)
        self.assertNotIn("initial_objects", control["scenario"])
        suffix = "\n\n# Freight recovery guidance\n\nConfiguration-audit fixture only."
        skill = {"sha256": "synthetic-skill-hash", "addendum": suffix,
                 "addendum_sha256": analysis.text_sha(suffix),
                 "baseline_system_sha256": analysis.text_sha(control["base_messages"][0]["content"])}
        guided = deepcopy(control)
        guided["condition"]["skill"] = "guided"
        guided["base_messages"][0]["content"] += suffix
        guided.update(skill_sha256=skill["sha256"], skill_addendum_sha256=skill["addendum_sha256"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm, protocol in (("baseline", control), ("guided", guided)):
                directory = root / arm / "case"
                directory.mkdir(parents=True)
                analysis.write(directory / "protocol.json", protocol)
            def row(protocol):
                return {"directory": "case", "ocel_present": True, "instruction_messages": protocol["base_messages"]}
            result = analysis.audit_pair(row(guided), row(control), root / "guided", root / "baseline", skill)
            self.assertEqual(result["status"], "passed")

    def test_exact_addendum_audit_and_nine_class_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, guided, _ = fixture_study(Path(tmp))
            result = analysis.reports(guided, baseline, guided / "analysis", iterations=30)
            self.assertTrue(result["formal_complete"])
            self.assertEqual(result["input_audits_passed"], 4)
            self.assertEqual(result["guided_ocel_logs"], 4)
            csv = (guided / "analysis/per-ocel-class-distribution.csv").read_text().splitlines()
            self.assertEqual(len(csv), 1 + 8 * 9)
            self.assertTrue((guided / "analysis/index.html").exists())

    def test_missing_attempt_retained_in_interim_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, guided, _ = fixture_study(Path(tmp), missing_guided=True)
            result = analysis.reports(guided, baseline, guided / "analysis", iterations=30, allow_incomplete=True)
            self.assertEqual(result["guided_slots"], 4)
            self.assertEqual(result["guided_ocel_logs"], 3)
            self.assertFalse(result["formal_complete"])
            self.assertEqual(result["input_audits_pending"], 1)
            self.assertTrue(any(c["right"]["counts"].get("missing_ocel:not_started") for c in result["contrasts"] if c["kind"] == "categorical"))

    def test_missing_attempt_rejected_for_final_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, guided, _ = fixture_study(Path(tmp), missing_guided=True)
            with self.assertRaisesRegex(ValueError, "protocol is missing"):
                analysis.collect(guided, baseline)

    def test_task_treatment_leak_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, guided, entries = fixture_study(Path(tmp))
            path = guided / entries[0]["directory"] / "protocol.json"
            protocol = analysis.read(path)
            protocol["scenario"]["task_instruction"] += " Different task"
            analysis.write(path, protocol)
            with self.assertRaisesRegex(ValueError, "changes scenario.task_instruction"):
                analysis.collect(guided, baseline)

    def test_source_world_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, guided, entries = fixture_study(Path(tmp))
            path = guided / entries[0]["directory"] / "protocol.json"
            protocol = analysis.read(path)
            protocol["source_checkpoint"]["initial_state_sha256"] = "changed"
            analysis.write(path, protocol)
            with self.assertRaisesRegex(ValueError, "changes source-world"):
                analysis.collect(guided, baseline)

    def test_ocel_instruction_must_contain_real_addendum(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, guided, entries = fixture_study(Path(tmp))
            path = guided / entries[0]["directory"] / "loopocel.json"
            log = analysis.read(path)
            log["objects"][-1]["attributes"][0]["value"] = json.dumps({"messages": [{"role": "system", "content": "not captured"}]})
            analysis.write(path, log)
            with self.assertRaisesRegex(ValueError, "OCEL guided Instruction differs"):
                analysis.collect(guided, baseline)

    def test_skill_hash_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, guided, _ = fixture_study(Path(tmp))
            (Path(tmp) / "SKILL.md").write_text("changed")
            with self.assertRaisesRegex(ValueError, "skill file hash changed"):
                analysis.collect(guided, baseline)

    def test_baseline_relative_path_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, guided, _ = fixture_study(Path(tmp))
            with self.assertRaisesRegex(ValueError, "frozen relative baseline path"):
                analysis.collect(guided, guided)

    def test_categorical_interaction_is_shift_magnitude(self):
        value = analysis.skill_interaction([["a", "a", "a", "b"]] * 20, kind="categorical", iterations=30)
        self.assertEqual(value["estimate"], 1)
        self.assertEqual(value["bootstrap_percentile_95"], [1, 1])

    def test_interaction_bootstrap_keeps_all_four_cells_paired(self):
        value = analysis.skill_interaction([["a", "b", "a", "b"], ["b", "a", "b", "a"]] * 10,
                                          kind="categorical", iterations=100)
        self.assertEqual(value["bootstrap_percentile_95"], [0, 0])

    def test_scalar_difference_and_missingness(self):
        value = analysis.paired_mean_difference([0, 0, 1], [1, None, 0], iterations=30)
        self.assertEqual(value["observed_pairs"], 2)
        self.assertEqual(value["missing_pairs"], 1)
        self.assertEqual(value["difference"], 0)
        interaction = analysis.skill_interaction([[0, 0, 0, 1]] * 20, kind="scalar", iterations=30)
        self.assertEqual(interaction["estimate"], 1)


if __name__ == "__main__":
    unittest.main()
