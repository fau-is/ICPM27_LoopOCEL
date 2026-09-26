"""Offline checks on the frozen R06 design: size, order, seeds and worlds."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from loopocel.freight_temperature_round6 import run as r6
from tests.freight_temperature_round6.test_capture import FIXTURE_WORLDS, R03_ROOT, fake_r05_protocol, make_study


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="r06-schedule-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root, cls.plan = make_study(cls.temporary.name)
        cls.rows = cls.plan["trajectories"]

    def primary(self):
        return [row for row in self.rows if row["run_kind"] == "primary"]

    def test_schedule_has_the_pre_registered_size_and_cell_counts(self):
        self.assertEqual(len(self.rows), 144)
        self.assertEqual(self.plan["planned_trajectories"], 144)
        self.assertEqual(sum(row["run_kind"] == "determinism_rerun" for row in self.rows), 4)
        counts = Counter((row["provider"], row["condition"]["history"], row["temperature"])
                         for row in self.primary())
        self.assertEqual(len(counts), 12)
        for (provider, history, temperature), count in counts.items():
            self.assertEqual(count, 5 * r6.REPLICATES[temperature], (provider, history, temperature))
        self.assertEqual({row["condition"]["disclosure"] for row in self.rows}, {"narrow"})
        self.assertEqual({row["temperature"] for row in self.rows}, {0.0, 0.3, 1.0})
        self.assertNotIn(0.7, {row["temperature"] for row in self.rows})
        self.assertEqual(self.plan["reference_temperature"], 0.7)
        self.assertEqual({row["case_id"] for row in self.rows}, set(FIXTURE_WORLDS))

    def test_blocks_are_the_stop_boundaries_and_each_is_balanced(self):
        blocks = [row["block"] for row in self.rows]
        self.assertEqual(blocks, sorted(blocks), "rows must be grouped in block order")
        per_block = Counter(blocks)
        self.assertEqual(per_block[0], 24)
        for block in (1, 2, 3):
            self.assertEqual(per_block[block], 40)
            arms = {(row["temperature"], row["replicate"]) for row in self.rows if row["block"] == block}
            self.assertEqual(arms, {(1.0, block), (0.3, block)})
            cells = Counter((row["provider"], row["condition"]["history"], row["temperature"])
                            for row in self.rows if row["block"] == block)
            self.assertEqual(set(cells.values()), {5})
            self.assertEqual(len(cells), 8)
        first = {(row["provider"], row["condition"]["history"], row["run_kind"])
                 for row in self.rows if row["block"] == 0}
        self.assertEqual(len(first), 8)
        self.assertEqual({row["temperature"] for row in self.rows if row["block"] == 0}, {0.0})

    def test_seeds_follow_the_documented_rule_and_are_matched_across_history(self):
        index = self.plan["case_index_in_r03"]
        for row in self.rows:
            self.assertEqual(row["seed"], 610000 + 10000 * r6.TEMPERATURE_INDEX[row["temperature"]]
                             + 1000 * row["replicate"] + index[row["case_id"]])
        paired = {}
        for row in self.primary():
            key = (row["provider"], row["temperature"], row["replicate"], row["case_id"])
            paired.setdefault(key, set()).add((row["condition"]["history"], row["seed"]))
        for key, entries in paired.items():
            self.assertEqual({history for history, _ in entries}, {"full", "headless"}, key)
            self.assertEqual(len({seed for _, seed in entries}), 1, key)

    def test_seeds_are_disjoint_from_r03_and_the_r05_reference(self):
        used = {seed for row in self.rows for seed in r6.turn_seeds(row["seed"], r6.MAX_TURNS)}
        r03 = r6.protocol_seeds(json.loads((R03_ROOT / "study-protocol.json").read_bytes()))
        r05 = r6.protocol_seeds(json.loads(
            (Path(self.temporary.name) / "r05-study-protocol.json").read_bytes()))
        self.assertEqual(used & r03, set())
        self.assertEqual(used & r05, set())
        self.assertGreater(min(used), max(r03 | r05))
        self.assertEqual(sorted(self.plan["seed_disjointness"]["checked"]), ["r03", "r05"])

    def test_a_colliding_reference_seed_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="r06-collide-") as temporary:
            reference = fake_r05_protocol(Path(temporary) / "r05.json", colliding=True)
            with self.assertRaisesRegex(ValueError, "seeds collide with r05"):
                r6.prepare(Path(temporary) / "study", FIXTURE_WORLDS, R03_ROOT,
                           {"r03": R03_ROOT / "study-protocol.json", "r05": reference})

    def test_determinism_reruns_are_predeclared_repeats_of_a_primary_slot(self):
        world = self.plan["determinism_check"]["world"]
        self.assertEqual(world, sorted(FIXTURE_WORLDS)[0])
        reruns = [row for row in self.rows if row["run_kind"] == "determinism_rerun"]
        self.assertEqual({(row["provider"], row["condition"]["history"]) for row in reruns},
                         {(provider, history) for provider in r6.r3.MODELS for history in r6.HISTORIES})
        for rerun in reruns:
            self.assertEqual(rerun["case_id"], world)
            self.assertEqual((rerun["temperature"], rerun["replicate"], rerun["block"]), (0.0, 1, 0))
            twin = [row for row in self.primary()
                    if (row["provider"], row["condition"], row["case_id"], row["temperature"],
                        row["replicate"]) == (rerun["provider"], rerun["condition"], rerun["case_id"],
                                              rerun["temperature"], rerun["replicate"])]
            self.assertEqual(len(twin), 1)
            self.assertEqual(twin[0]["seed"], rerun["seed"])
            self.assertNotEqual(twin[0]["directory"], rerun["directory"])

    def test_prepared_worlds_are_r03_worlds_and_only_the_checkpoint_path_differs(self):
        r03 = json.loads((R03_ROOT / "study-protocol.json").read_bytes())
        for case_id in FIXTURE_WORLDS:
            mine = json.loads((self.root / "cases" / (case_id + ".json")).read_bytes())
            theirs = json.loads((R03_ROOT / "cases" / (case_id + ".json")).read_bytes())
            self.assertEqual({k: v for k, v in mine.items() if k != "source_checkpoint"},
                             {k: v for k, v in theirs.items() if k != "source_checkpoint"})
            self.assertEqual(mine["source_checkpoint"]["initial_state_sha256"],
                             theirs["source_checkpoint"]["initial_state_sha256"])
            self.assertEqual(r6.sha(self.root / "cases" / (case_id + ".json")),
                             self.plan["case_hashes"][case_id])
            self.assertIn(case_id, r03["case_ids"])

    def test_freeze_refuses_bad_world_lists_and_a_second_freeze(self):
        with tempfile.TemporaryDirectory(prefix="r06-bad-") as temporary:
            references = {"r03": R03_ROOT / "study-protocol.json"}
            root = Path(temporary) / "study"
            with self.assertRaisesRegex(ValueError, "exactly 5 worlds"):
                r6.prepare(root, FIXTURE_WORLDS[:4], R03_ROOT, references)
            with self.assertRaisesRegex(ValueError, "Duplicate world"):
                r6.prepare(root, FIXTURE_WORLDS[:4] + FIXTURE_WORLDS[:1], R03_ROOT, references)
            with self.assertRaisesRegex(ValueError, "Unknown world"):
                r6.prepare(root, FIXTURE_WORLDS[:4] + ["F99"], R03_ROOT, references)
            with self.assertRaisesRegex(ValueError, "R03 protocol as a seed reference"):
                r6.prepare(root, FIXTURE_WORLDS, R03_ROOT, {})
        with self.assertRaisesRegex(ValueError, "already frozen"):
            r6.prepare(self.root, FIXTURE_WORLDS, R03_ROOT,
                       {"r03": R03_ROOT / "study-protocol.json"})

    def test_frozen_protocol_records_the_greedy_and_reference_boundaries(self):
        self.assertIn("greedy", self.plan["greedy_note"])
        self.assertIn("top_p", self.plan["greedy_note"])
        self.assertIn("never pooled", self.plan["reference_use"])
        self.assertEqual(self.plan["sampling_override"].split(";")[0], "temperature only")
        self.assertEqual(self.plan["max_turns"], 12)
        self.assertEqual(self.plan["landmarks"],
                         ["after_first_listing", "after_first_inspection", "first_booking"])
        for name in ("src/loopocel/freight_temperature_round6/run.py",
                     "src/loopocel/freight_ablation_round3/run.py",
                     "src/loopocel/freight_ablation_round3/scenario.py",
                     "src/loopocel/freight_round1/run.py",
                     "src/loopocel/freight_round1/convert.py"):
            self.assertEqual(self.plan["source_hashes"][name], r6.sha(r6.ROOT / name), name)


if __name__ == "__main__":
    unittest.main()
