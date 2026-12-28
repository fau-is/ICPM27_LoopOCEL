"""Checks of the intervention analysis: synthetic Turns, then the released trajectories."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src/loopocel/freight_ablation_round3"
spec = importlib.util.spec_from_file_location("intervention_analysis", PACKAGE / "analyze_intervention.py")
intervention = importlib.util.module_from_spec(spec)
spec.loader.exec_module(intervention)
BASELINE = ROOT / "data/freight-ablation-round3"
SKILL = ROOT / "data/freight-ablation-round3-skill"


def turn(code, outcome="success", target=None, inspected=(), direct=(), returned=None, rejection=False):
    return {"code": code, "arguments": {}, "outcome": outcome, "target": target, "listed": set(),
            "inspected": set(inspected), "holds_rejected_booking": rejection, "direct": list(direct),
            "returned": returned or {}, "described": set()}


def turns(spec_):
    return [turn(*item) if isinstance(item, tuple) else turn(item) for item in spec_]


class OrderFitTests(unittest.TestCase):
    def test_booking_path_fits(self):
        self.assertEqual(intervention.order_fit(turns("LIIBGUF")), "fit_booking")

    def test_escalation_path_fits(self):
        self.assertEqual(intervention.order_fit(turns("LIEF")), "fit_escalation")

    def test_rejected_booking_keeps_the_search_open(self):
        sequence = turns(["L", ("B", "rejected"), "I", "B", "G", "U", "F"])
        self.assertEqual(intervention.order_fit(sequence), "fit_booking")

    def test_inspection_before_listing_deviates(self):
        self.assertEqual(intervention.order_fit(turns("IIBGUF")), "deviation")

    def test_update_without_confirmation_deviates(self):
        self.assertEqual(intervention.order_fit(turns("LIBUF")), "deviation")

    def test_stopping_inside_the_order_is_incomplete(self):
        self.assertEqual(intervention.order_fit(turns("LIIII")), "incomplete")
        self.assertEqual(intervention.order_fit(turns("LIBG")), "incomplete")

    def test_deviation_counts_before_incompleteness(self):
        self.assertEqual(intervention.order_fit(turns("LIG")), "deviation")


class RepeatTests(unittest.TestCase):
    def test_repeat_with_and_without_the_earlier_result_in_the_input(self):
        record = {"s:A": {"id": "s:A", "price": 1}}
        listing = ("L", {"s:A", "s:B"}, {})
        sequence = [
            turn("I", target="s:A", returned=record),
            turn("I", target="s:B", returned={"s:B": {"id": "s:B"}}),
            turn("I", target="s:A", inspected={"s:A"}, returned=record),
            turn("L"),
            turn("I", target="s:A", direct=[listing], returned={"s:A": {"id": "s:A", "price": 2}}),
        ]
        counts = intervention.count_repeats(sequence)
        self.assertEqual(counts["count"], 2)
        self.assertEqual(counts["earlier_result_in_input"], 1)
        self.assertEqual(counts["directly_after_inspection"], 0)
        self.assertEqual(counts["latest_result_is_listing_of_sailing"], 1)
        self.assertEqual(counts["same_record_returned"], 1)

    def test_consecutive_inspection_of_the_same_sailing(self):
        sequence = [turn("I", target="s:A"), turn("I", target="s:A")]
        self.assertEqual(intervention.count_repeats(sequence)["directly_after_inspection"], 1)

    def test_repeat_after_a_rejected_booking(self):
        sequence = [
            turn("I", target="s:A"),
            turn("I", target="s:A"),
            turn("B", "rejected", target="s:B"),
            turn("I", target="s:A", rejection=True),
            turn("I", target="s:A"),
        ]
        counts = intervention.count_repeats(sequence)
        self.assertEqual(counts["count"], 3)
        self.assertEqual(counts["after_rejected_booking"], 2)
        self.assertEqual(counts["rejected_booking_in_input"], 1)


class OperationTests(unittest.TestCase):
    def test_malformed_responses_are_invalid(self):
        for content in (None, "", "not json", "[]", '{"name":"unknown","arguments":{}}', '{"name":"final"}'):
            self.assertEqual(intervention.decode_operation({"content": content}), ("X", {}))

    def test_free_text_is_left_out_of_the_comparison(self):
        first = {"code": "F", "arguments": {"message": "done"}}
        second = {"code": "F", "arguments": {"message": "finished"}}
        self.assertEqual(intervention.comparable_operation(first), intervention.comparable_operation(second))


class ReleasedTrajectoriesTests(unittest.TestCase):
    """The counts over the 240 released trajectories; needs the two capture archives unpacked."""

    @classmethod
    def setUpClass(cls):
        probe = BASELINE / "trajectories/gemma/broad-full/F01/provider"
        if not probe.is_dir():
            raise unittest.SkipTest("unpack the capture archives of the context-ablation and guidance-extension roots first")
        cls.summary, cls.runs, cls.pairs = intervention.analyse(BASELINE, SKILL)

    def test_corpus(self):
        corpus = self.summary["corpus"]
        self.assertEqual((corpus["trajectories"], corpus["turns"], corpus["turn_limit"]), (240, 2047, [12]))
        self.assertEqual(corpus["pairs"], {"disclosure": 80, "history": 120, "skill": 80})
        self.assertEqual(corpus["temperatures"], [0.7])

    def test_checks_of_the_setup(self):
        checks = self.summary["checks_of_the_setup"]
        self.assertEqual(checks["pairs_with_different_model_sampling_or_seed"], 0)
        self.assertEqual(checks["identical_request_groups"], {"gemma": 259, "qwen": 157})
        self.assertEqual(checks["identical_request_groups_with_different_responses"], {"gemma": 0, "qwen": 0})
        self.assertEqual(checks["pairs_with_operations_differing_before_inputs"], 0)
        self.assertEqual(checks["first_input_difference_turn"], {"history": {"2": 120}, "skill": {"1": 80}})

    def test_results_per_condition(self):
        expected = {
            "gemma": {"broad-full": (5, 1, 0, 19, 0, 0, 19, 7), "narrow-full": (5, 1, 0, 19, 0, 0, 19, 7),
                      "narrow-full-skill": (7, 5, 0, 15, 0, 0, 19, 7), "broad-headless": (11, 1, 0, 19, 0, 5, 18, 6),
                      "narrow-headless": (11, 1, 0, 19, 0, 5, 18, 6),
                      "narrow-headless-skill": (12, 4, 0, 14, 2, 9, 17, 7)},
            "qwen": {"broad-full": (8, 13, 7, 0, 0, 12, 13, 9), "narrow-full": (5, 19, 1, 0, 0, 2, 19, 8),
                     "narrow-full-skill": (4, 20, 0, 0, 0, 0, 20, 8), "broad-headless": (1, 0, 0, 0, 20, 20, 0, 12),
                     "narrow-headless": (7, 0, 0, 0, 20, 15, 0, 12),
                     "narrow-headless-skill": (13, 0, 0, 0, 20, 20, 0, 12)},
        }
        keys = ("variants", *intervention.FIT_CLASSES, "with_repeat", "optimal", "median_turns")
        for setup, cells in expected.items():
            for condition, values in cells.items():
                cell = self.summary["per_condition"][setup][condition]
                self.assertEqual(tuple(cell[key] for key in keys), values, (setup, condition))
        notes = self.summary["per_condition_notes"]
        self.assertEqual(notes["gemma"]["narrow_full_deviations_inspecting_without_listing"], 19)
        self.assertEqual(notes["qwen"]["narrow_full_deviations_inspecting_without_listing"], 0)
        self.assertEqual(notes["qwen"]["headless"], {"trajectories": 60, "at_turn_limit_without_booking": 60,
                                                    "with_repeat": 55})
        self.assertEqual(notes["qwen"]["full"]["with_repeat"], 14)

    def test_results_per_pair(self):
        expected = [("disclosure", "gemma", 40, 4, 1, 0, 0, 0), ("disclosure", "qwen", 40, 40, 29, 6, 19, 6),
                    ("history", "gemma", 60, 60, 47, 2, 19, 10), ("history", "qwen", 60, 60, 60, 60, 45, 52),
                    ("skill", "gemma", 40, 40, 30, 13, 10, 5), ("skill", "qwen", 40, 40, 26, 1, 7, 1)]
        rows = [(row["setting"], row["setup"], row["pairs"], *(row[flag] for flag in intervention.FLAGS))
                for row in self.summary["per_pair"]]
        self.assertEqual(rows, expected)
        notes = self.summary["per_pair_notes"]
        self.assertEqual(notes["disclosure"]["gemma"], {"identical_inputs": 36, "of_these_neither_lists": 36})
        self.assertEqual(notes["disclosure_pairs_with_same_booking"],
                         {"pairs": 74, "change_never_in_input": 36, "in_input_same_operations": 14,
                          "operations_differ": 24, "no_booking_in_either": 23})
        self.assertEqual(notes["skill_with_full_history"]["gemma"], {"deviation_to_fit": 5, "fit_to_deviation": 1})
        self.assertEqual(notes["history_pairs_with_repeat_only_without_history"]["gemma"], 19)
        self.assertEqual(notes["all_pairs_with_same_booking"],
                         {"pairs": 206, "fit_differs": 21, "repeat_in_exactly_one": 44})

    def test_repeats_and_recorded_input(self):
        repeats = self.summary["repeats"]
        self.assertEqual((repeats["full"]["repeats"], repeats["full"]["per_setup"]), (19, {"gemma": 0, "qwen": 19}))
        self.assertEqual(repeats["full"]["earlier_result_in_input"], 19)
        self.assertEqual(repeats["full"]["after_rejected_booking"], 19)
        self.assertEqual(repeats["full"]["rejected_booking_in_input"], 19)
        self.assertEqual(repeats["headless"]["repeats"], 487)
        self.assertEqual(repeats["headless"]["earlier_result_in_input"], 0)
        self.assertEqual(repeats["headless"]["directly_after_inspection"], 0)
        self.assertEqual(repeats["headless"]["latest_result_is_listing_of_sailing"], 27)
        self.assertEqual(repeats["full"]["same_record_returned"] + repeats["headless"]["same_record_returned"], 506)
        self.assertEqual(self.summary["recorded_input"],
                         {"turns": 2047, "log_relations_give_the_sailing_records_of_the_request": 2047,
                          "headless_turns": 1150, "headless_turns_where_earlier_events_give_them": 348})

    def test_example(self):
        full, headless = self.summary["example"]["full"], self.summary["example"]["headless"]
        self.assertEqual([row["operation"] for row in full],
                         ["L", "I:C", "I:A", "I:B", "B:B", "I:C", "B:C", "G", "U", "F"])
        self.assertEqual([row["outcome"] for row in full], ["success"] * 4 + ["rejected"] + ["success"] * 4 + [""])
        self.assertEqual([row["rejected_booking"] for row in full], [False] * 5 + [True] * 5)
        self.assertEqual(full[5]["from_inspection"], ["A", "B", "C"])
        self.assertEqual([row["operation"] for row in headless],
                         ["L", "I:C", "I:A", "I:B"] + ["I:A", "I:B"] * 4)
        self.assertEqual([row["from_inspection"] for row in headless[2:6]], [["C"], ["A"], ["B"], ["A"]])
        self.assertFalse(any(row["rejected_booking"] for row in headless))


if __name__ == "__main__":
    unittest.main()
