import csv
import json
from pathlib import Path
import unittest

import numpy as np

from branches import compare
from controls import PALETTE, enhance_depth, fit_control, inverse_depth, rebar_depth, segmentation
from evaluate import frame_support, summarize

DATA = Path(__file__).resolve().parent / "data"


class ControlsTest(unittest.TestCase):
    def test_metric_depth_and_id_channel_are_distinct(self):
        np.testing.assert_array_equal(inverse_depth([1, 4, 130, np.inf]), [255, 255, 0, 0])
        source = np.full((3, 3, 4), [1, 2, 80, 255], dtype=np.uint8)
        other_id = source.copy()
        other_id[..., 0] = 4
        np.testing.assert_array_equal(rebar_depth(source, source, 0),
                                      rebar_depth(other_id, other_id, 0))
        self.assertEqual(rebar_depth(source, source, 0)[0, 0], inverse_depth(80 * 65 / 255))

    def test_segmentation_fit_preserves_palette(self):
        ids = np.zeros((624, 1344), np.uint8)
        ids[:, 672:] = 4
        fitted = fit_control(segmentation(ids), "seg")
        self.assertEqual(fitted.shape, (480, 832, 3))
        self.assertFalse(fitted[:47].any())
        self.assertFalse(fitted[433:].any())
        np.testing.assert_array_equal(fitted[100, 415], PALETTE[0])
        np.testing.assert_array_equal(fitted[100, 416], PALETTE[4])

    def test_w3_high_pass_is_bounded_without_cable_dilation(self):
        base = np.zeros((25, 25), dtype=np.uint8)
        base[10:15, 10:15] = 100
        ids = np.ones_like(base)
        enhanced = enhance_depth(base, ids)
        self.assertLessEqual(np.abs(enhanced.astype(int) - base).max(), 6)
        self.assertEqual(enhanced[12, 12], 106)
        np.testing.assert_array_equal(enhance_depth(base, np.zeros_like(ids)), base)

    def test_boundary_coverage_detects_edges_but_not_identity(self):
        labels = np.zeros((96, 96), np.uint8)
        labels[20:76, 20:76] = 4
        frame = np.repeat(((labels > 0) * 255).astype(np.uint8)[..., None], 3, axis=-1)
        _, outlined = frame_support(frame, labels)
        _, blank = frame_support(np.zeros_like(frame), labels)
        self.assertGreater(outlined["police"][1], 0.95)
        self.assertEqual(blank["police"][1], 0)
        self.assertNotIn("yellow", outlined)

    def test_historical_csv_reproduces_summary(self):
        with (DATA / "boundary.csv").open(newline="") as handle:
            replay = summarize(csv.DictReader(handle))
        expected = json.loads((DATA / "boundary.json").read_text())
        self.assertEqual(set(replay), set(expected))
        for name, result in replay.items():
            self.assertEqual(result["samples"], expected[name]["samples"])
            for label, value in result["support_pct"].items():
                self.assertAlmostEqual(value, expected[name]["support_pct"][label], delta=.01)

    def test_rebar_branches_improve_score_without_visual_pass(self):
        w1, w2, w3 = [json.loads((DATA / f"{name}.json").read_text())
                      for name in ("world", "world2", "world3")]
        key = "visible_boundary_edge_coverage_mean"
        self.assertGreater(w3[key], w2[key])
        self.assertGreater(w1[key], w3[key])
        self.assertAlmostEqual(w3[key] - w2[key], 0.022159)
        decision = compare(DATA)
        self.assertEqual(decision["highest_coverage"], "world")
        self.assertEqual(decision["highest_coverage_valid_depth"], "world3")
        self.assertEqual(decision["qualified_branches"], [])


if __name__ == "__main__":
    unittest.main()
