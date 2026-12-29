import unittest

import numpy as np

from regression import g53, guard, read, replay


class RegressionTests(unittest.TestCase):
    def test_search_recovers_original_config_and_frontier(self):
        result = replay()["g46"]
        expected = read("g46-expected.json")
        for name, generation in result.items():
            with self.subTest(generation=name):
                search = dict(generation["proxy_search"])
                reference = expected[name]["search"]
                np.testing.assert_allclose(search.pop("objectives"), reference.pop("objectives"),
                                           rtol=0., atol=1e-12)
                self.assertEqual(generation["archived_measured_configurations"],
                                 reference.pop("measured_configurations"))
                self.assertEqual(search, reference)
                self.assertEqual(generation["archived_video_runs"], 6)

    def test_all_six_seed_vetoes_recomputed_for_both_rounds(self):
        result = replay()["g46"]
        expected = read("g46-expected.json")
        for name, generation in result.items():
            with self.subTest(generation=name):
                self.assertEqual(generation["measured_guard"], expected[name]["guard"])
                self.assertFalse(generation["measured_guard"]["eligible"])
                self.assertTrue(all(row["forgone"] for row in generation["measured_guard"]["rows"]))

    def test_missing_seed_cannot_promote(self):
        data = read("g46-input.json")
        data["stages"]["tune"]["gate"].pop()
        with self.assertRaises(ValueError):
            guard(data["stages"], data["historical"], "tune")

    def test_g53_counts_execution_and_visual_review_separately(self):
        result = g53(read("g53-g4.json"))
        self.assertEqual(len(result["formal_executed"]), 3)
        self.assertEqual(len(result["excluded_wrong_conditions"]), 2)
        self.assertEqual(result["visual_review"]["pairs_improved"], 0)
        self.assertFalse(result["advance"])

    def test_wrong_condition_receipt_cannot_become_formal(self):
        receipts = read("g53-g4.json")
        receipts["formal_takes"][4] = "g4-jflux-wrongargs-s2"
        with self.assertRaises(ValueError):
            g53(receipts)

    def test_mismatched_seed_is_rejected(self):
        receipts = read("g53-g4.json")
        receipts["runs"]["g4-jflux-s1"]["base_trace_seed"] = 9653172
        with self.assertRaises(ValueError):
            g53(receipts)

    def test_string_boolean_is_rejected(self):
        receipts = read("g53-g4.json")
        receipts["runs"]["g4-jflux-s1"]["ok"] = "true"
        with self.assertRaises(ValueError):
            g53(receipts)
