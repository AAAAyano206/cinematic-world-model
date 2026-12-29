import unittest

import numpy as np

from audit import DATA, force_audit, g4_audit, prefix_audit
from conditions import (donor_force, inject_packed, lock_packed, registered_flux,
                        signed_coefficients, token_start_frames)


class ConditionTest(unittest.TestCase):
    def test_signed_coefficients_use_no_future_ticks(self):
        self.assertEqual(token_start_frames(17)[13:17].tolist(), [43, 47, 51, 52])
        force = np.array([0, 0, 10000, 10000, 10000, 10000] + [1000] * 20)[:, None]
        prediction = np.ones_like(force) * 56.18137741088867
        history = np.ones((3, 1), dtype=bool)
        expected = [0, .2, -.18]
        np.testing.assert_allclose(signed_coefficients(force, prediction, history)[:, 0], expected)
        changed = force.copy()
        changed[6:] = 1_000_000
        self.assertEqual(signed_coefficients(changed, prediction, history)[1, 0],
                         signed_coefficients(force, prediction, history)[1, 0])
        history[1] = False
        self.assertEqual(signed_coefficients(force, prediction, history)[1, 0], 0)

    def test_g3_donor_force_respects_zeroed_cells(self):
        base = np.array([[1, 2], [3, 4]], np.float32)
        driver = np.array([[3, 0], [6, 8]], np.float32)
        np.testing.assert_array_equal(donor_force(base, driver, [0.5, 0]), [[3, -3], [0, 0]])

    def test_g4_multi_corner_normalization_and_exclusions(self):
        features = np.zeros((2, 5, 4, 2), dtype=np.float32)
        features[..., 0] = np.arange(5)[None, :, None]
        features[..., 1] = -features[..., 0]
        projected = np.zeros((2, 2, 5, 4), dtype=bool)
        projected[:, :, 1:4, 1:3] = True
        registered = np.ones((2, 5, 4), dtype=bool)
        protected = np.zeros_like(registered)
        protected[:, 1, 1] = True
        allowed = [False, True]
        coefficients = np.array([[4, -2], [4, -2]])
        args = (projected, registered, protected, allowed)
        flux, parts = registered_flux(features, coefficients, *args)
        np.testing.assert_array_equal(parts[:, 1, 2, 1], [[-2, 2], [1, -1]])
        np.testing.assert_array_equal(flux[1, 2, 1], [-1, 1])
        self.assertEqual(np.count_nonzero(flux[0]), 0)
        self.assertEqual(np.count_nonzero(flux[1, 1, 1]), 0)
        self.assertEqual(np.count_nonzero(flux[1, :, 3]), 0)
        flipped, _ = registered_flux(features, -coefficients, *args)
        constant, _ = registered_flux(np.ones_like(features), coefficients, *args)
        cut, _ = registered_flux(features, coefficients * 0, *args)
        np.testing.assert_array_equal(flipped, -flux)
        self.assertFalse(constant.any())
        self.assertFalse(cut.any())

    def test_native_update_locks_nonselected_packed_rows(self):
        initial = np.zeros((12, 2), np.float32)
        targets = np.array([5, 7, 10])
        selected = np.array([1])
        shifted = inject_packed(initial, targets, selected, [[2, 3]])
        np.testing.assert_array_equal(np.flatnonzero(shifted.any(axis=1)), [7])
        self.assertFalse(initial.any())
        locked = lock_packed(initial, shifted + 1, targets, selected)
        np.testing.assert_array_equal(np.flatnonzero(locked.any(axis=1)), [7])
        np.testing.assert_array_equal(locked[7], [3, 4])
        with self.assertRaises(ValueError):
            inject_packed(initial, [5, 5, 9], selected, [[2, 3]])


class EvidenceTest(unittest.TestCase):
    def test_real_g3_inputs_and_energy_accounting(self):
        report = force_audit(DATA)
        for key, count in zip("123", [63, 76, 74]):
            row = report[key]
            self.assertEqual(row["active_rows"], count)
            self.assertEqual(row["steps"], 13)
            self.assertEqual(row["corners"]["3"]["assigned_rows"], 0)
            self.assertEqual(row["corners"]["3"]["removed_squared_energy"], 0)
            self.assertEqual(row["ungated_changed_rows"], 0)
            self.assertEqual(row["protected_overlap_rows"], 0)
            self.assertLess(row["max_abs_l2_error_vs_runtime"], 1e-5)
            energy = sum(corner["removed_squared_energy"] for corner in row["corners"].values())
            self.assertAlmostEqual(energy, row["total_squared_energy"], delta=.002)

    def test_real_visual_prefix_differences_precede_support(self):
        report = prefix_audit(DATA)
        self.assertEqual([r["first_decoded_difference_frame"] for r in report["g53_g1"].values()],
                         [25, 17, 21])
        self.assertEqual([r["first_mean_abs_gt_0_1_frame"] for r in report["g53_g3"].values()],
                         [17, 11, 9])
        self.assertEqual(report["g52"]["physical_first_positive_tick_by_arm"],
                         {"rebound": 201, "norebound": None})
        self.assertEqual(report["g52"]["reference_first_decoded_difference_frame"], 37)
        self.assertEqual(report["g52"]["reference_changed_pixels_f0_36"], 0)
        self.assertTrue(all(value > 19000 for value in report["g52"]["generated_prefix_mean_pixels_gt24"].values()))

    def test_real_g4_packed_run_and_wrong_condition_controls(self):
        report = g4_audit(DATA)
        formal = [row for row in report.values() if row["formal"]]
        wrong = [row for row in report.values() if not row["formal"]]
        self.assertEqual(len(formal), 3)
        self.assertEqual(len(wrong), 2)
        self.assertEqual([r["c3_ablation_rows"] for r in formal], [13, 13, 8])
        for row in formal:
            self.assertEqual(row["packed_target_bounds"], [36678, 68933])
            self.assertTrue(row["paired_runtime_seed"])
            self.assertTrue(row["changed_rows_match_offline"])
            self.assertLess(row["force_l2_max_abs_error"], 1e-6)
            self.assertEqual(row["contact_event_cut_remaining_rows"], 0)
            self.assertEqual(row["signed_force_flip_residual_l2"], 0)
        for row in wrong:
            self.assertEqual(row["packed_target_bounds"], [36686, 68941])


if __name__ == "__main__":
    unittest.main()
