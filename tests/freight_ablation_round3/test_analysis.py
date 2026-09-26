"""Evidence-integrity checks for the independent freight analysis."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


PACKAGE = Path(__file__).resolve().parents[2] / "src/loopocel/freight_ablation_round3"
spec = importlib.util.spec_from_file_location("freight_analysis", PACKAGE / "analyze.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def obj(oid, typ, payload=None, edges=()):
    return {"id": oid, "type": typ,
            "attributes": [{"name": "payload", "time": "2026-09-18T00:00:00+00:00",
                            "value": json.dumps(payload or {})}],
            "relationships": [{"objectId": target, "qualifier": qualifier} for qualifier, target in edges]}


def sample():
    return {"objects": [
        obj("turn:1", "Turn", {"index": 1}, [("hasPrompt", "prompt:1"), ("hasResponse", "response:1")]),
        obj("prompt:1", "Prompt"),
        obj("response:1", "Response", edges=[("hasActionRequest", "request:1")]),
        obj("request:1", "ActionRequest", {"name": "book", "arguments": {"order_id": "order:1"}},
            [("targetsObject", "order:1")]),
        obj("order:1", "ProcessObject", {"kind": "Order"}),
    ], "events": [{"id": "event:1", "type": "ActionRequest.Dispatched", "relationships": [
        {"objectId": "request:1", "qualifier": "request"},
        {"objectId": "order:1", "qualifier": "target"},
        {"objectId": "order:1", "qualifier": "related"},
    ]}]}


class AnalysisTests(unittest.TestCase):
    def test_all_nine_class_counts_include_zeros(self):
        view = analysis.graph_view(sample())
        self.assertEqual(set(view["counts"]), set(analysis.OBJECT_TYPES))
        self.assertEqual(sum(view["counts"].values()), 5)
        self.assertEqual(view["counts"]["History"], 0)
        self.assertEqual(view["business_kinds"], {"Order": 1})

    def test_decision_ownership_requires_relations(self):
        view = analysis.graph_view(sample())
        self.assertEqual(view["decisions"]["request:1"]["turn_id"], "turn:1")
        changed = sample()
        changed["objects"][2]["relationships"] = []
        with self.assertRaisesRegex(ValueError, "Request needs one owning Response"):
            analysis.graph_view(changed)

    def test_event_incidence_counts_event_once_per_object(self):
        view = analysis.graph_view(sample())
        row = next(row for row in view["object_rows"] if row["object_id"] == "order:1")
        self.assertEqual(row["event_count"], 1)
        self.assertEqual(view["e2o_edges"], 3)

    def test_dangling_and_wrong_type_edges_rejected(self):
        changed = sample()
        changed["objects"][3]["relationships"][0]["objectId"] = "missing"
        with self.assertRaisesRegex(ValueError, "Dangling O2O"):
            analysis.graph_view(changed)
        changed["objects"][3]["relationships"][0]["objectId"] = "prompt:1"
        with self.assertRaisesRegex(ValueError, "domain/range"):
            analysis.graph_view(changed)

    def test_duplicate_object_rejected(self):
        changed = sample()
        changed["objects"].append(deepcopy(changed["objects"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate OCEL object"):
            analysis.graph_view(changed)

    def test_tv_bounds_and_failure_outcome(self):
        self.assertEqual(analysis.total_variation(["book"] * 20, ["book"] * 20), 0)
        self.assertEqual(analysis.total_variation(["book"] * 20, ["provider_failure"] * 20), 1)
        self.assertEqual(analysis.total_variation(["book", "book"], ["book", "provider_failure"]), .5)

    def test_paired_bootstrap_does_not_break_pairs(self):
        result = analysis.paired_contrast(["a", "b"] * 10, ["a", "b"] * 10, iterations=100)
        self.assertEqual(result["tv_bootstrap_percentile_95"], [0, 0])
        self.assertEqual(result["n_pairs"], 20)
        self.assertEqual(result["paired_disagreement"], 0)

    def test_tv_and_paired_disagreement_are_distinct(self):
        result = analysis.paired_contrast(["a", "b"] * 10, ["b", "a"] * 10, iterations=100)
        self.assertEqual(result["tv"], 0)
        self.assertEqual(result["paired_disagreement"], 1)

    def test_final_output_is_read_from_response_not_faked_request(self):
        log = sample()
        log["objects"][2]["relationships"] = []
        log["objects"][2]["attributes"][0]["value"] = json.dumps({"message": {"content": '{"name":"final","arguments":{}}'}})
        log["objects"] = [o for o in log["objects"] if o["id"] != "request:1"]
        log["events"] = []
        view = analysis.graph_view(log)
        self.assertEqual(analysis.turn_decision(view, "turn:1", "completed", {})["tool"], "final")
        self.assertEqual(view["counts"]["ActionRequest"], 0)

    def test_landmark_uses_explicit_continuation(self):
        log = sample()
        log["objects"][3]["attributes"][0]["value"] = json.dumps({"name": "list_sailings", "arguments": {}})
        log["objects"][3]["relationships"].append({"qualifier": "hasExecution", "objectId": "execution:1"})
        log["objects"].extend([
            obj("execution:1", "Execution", edges=[("producesResult", "result:1")]),
            obj("result:1", "ActionResult", edges=[("resultOf", "request:1")]),
            obj("turn:2", "Turn", edges=[("hasPrompt", "prompt:2")]),
            obj("prompt:2", "Prompt"),
        ])
        log["objects"][0]["relationships"].append({"qualifier": "hasNextTurn", "objectId": "turn:2"})
        landmarks = analysis.graph_landmarks(analysis.graph_view(log))
        self.assertEqual(landmarks["after_first_listing"], "turn:2")
        log["objects"][0]["relationships"].pop()
        with self.assertRaisesRegex(ValueError, "one initial Turn"):
            analysis.graph_landmarks(analysis.graph_view(log))


class StudyTests(unittest.TestCase):
    def write_cases(self, root, case_ids=("case-01", "case-02"), roles=None):
        """Frozen case definitions plus their hashes, as the study root carries them."""
        (root / "cases").mkdir(parents=True, exist_ok=True)
        hashes = {}
        for case_id in case_ids:
            path = root / "cases" / f"{case_id}.json"
            analysis.write_json(path, {"id": case_id, "role_by_object": roles or {"vessel:1": "safe"}})
            hashes[case_id] = hashlib.sha256(path.read_bytes()).hexdigest()
        return hashes

    def write_study(self, root, missing_last=False):
        entries = []
        for disclosure in ("broad", "narrow"):
            for history in ("full", "headless"):
                for case_id in ("case-01", "case-02"):
                    entry = {"provider": "gemma", "model": "observed-model", "case_id": case_id,
                             "condition": {"disclosure": disclosure, "history": history},
                             "cohort": "formal", "scenario": {"role_by_object": {"vessel:1": "safe"}},
                             "base_messages": [{"role": "system", "content": "same task"}],
                             "directory": f"trajectories/gemma/{disclosure}-{history}/{case_id}"}
                    entries.append(entry)
        for entry in entries[:-1] if missing_last else entries:
            directory = root / entry["directory"]
            directory.mkdir(parents=True)
            analysis.write_json(directory / "protocol.json", entry)
            analysis.write_json(directory / "run-result.json", {"status": "completed", "business_success": True})
            analysis.write_json(directory / "decision-index.json", {"landmarks": {
                "after_first_listing": None, "after_first_inspection": None, "first_booking": "turn:1"}})
            log = sample()
            log["objects"][3]["attributes"][0]["value"] = json.dumps({"name": "book_shipment", "arguments": {"vessel_id": "vessel:1"}})
            analysis.write_json(directory / "loopocel.json", log)
        analysis.write_json(root / "study-protocol.json",
                            {"trajectories": entries, "case_hashes": self.write_cases(root)})
        return entries

    def test_frozen_schedule_retains_never_started_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_study(root, missing_last=True)
            rows, _ = analysis.collect(root)
            self.assertEqual(len(rows), 8)
            self.assertEqual(sum(row["ocel_present"] for row in rows), 7)
            self.assertEqual(rows[-1]["status"], "not_started")
            self.assertEqual(rows[-1]["counts"], None)
            summary = analysis.reports(root, root / "analysis", iterations=50)
            self.assertFalse(summary["formal_complete"])
            self.assertEqual(summary["cells"][-1]["n"], 2)
            self.assertTrue((root / "analysis/index.html").is_file())

    def test_landmark_index_cannot_substitute_for_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = self.write_study(root)
            path = root / entries[0]["directory"] / "decision-index.json"
            analysis.write_json(path, {"landmarks": dict.fromkeys(analysis.LANDMARKS)})
            with self.assertRaisesRegex(ValueError, "landmark index differs"):
                analysis.collect(root)

    def test_semantic_decision_comes_from_request_and_frozen_role_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_study(root)
            rows, _ = analysis.collect(root)
            self.assertEqual(rows[0]["landmarks"]["first_booking"]["semantic"], "book_shipment:safe")

    def test_permuted_trajectory_role_map_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = self.write_study(root)
            path = root / entries[0]["directory"] / "protocol.json"
            protocol = analysis.read_json(path)
            protocol["scenario"]["role_by_object"] = {"vessel:1": "ineligible"}
            analysis.write_json(path, protocol)
            with self.assertRaisesRegex(ValueError, "role map differs from the frozen case definition"):
                analysis.collect(root)

    def test_changed_frozen_case_definition_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_study(root)
            analysis.write_json(root / "cases/case-01.json",
                                {"id": "case-01", "role_by_object": {"vessel:1": "ineligible"}})
            with self.assertRaisesRegex(ValueError, "Frozen case definition changed"):
                analysis.collect(root)

    def test_missing_frozen_case_hashes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = self.write_study(root)
            analysis.write_json(root / "study-protocol.json", {"trajectories": entries})
            with self.assertRaisesRegex(ValueError, "frozen case hashes"):
                analysis.collect(root)

    def test_instruction_treatment_leak_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = self.write_study(root)
            path = root / entries[0]["directory"] / "protocol.json"
            protocol = analysis.read_json(path)
            protocol["base_messages"][0]["content"] = "You are in the broad condition"
            analysis.write_json(path, protocol)
            with self.assertRaisesRegex(ValueError, "Base instructions/task differ"):
                analysis.collect(root)


if __name__ == "__main__":
    unittest.main()
