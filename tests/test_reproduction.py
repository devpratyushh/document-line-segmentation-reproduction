import unittest
import numpy as np

from src.degrade import degrade
from src.evaluation import evaluate, overlap_table
from src.segment import METHODS, segment
from src.strips import bands, split_band, width_estimate


class SegmentationTests(unittest.TestCase):
    def test_band_boundaries(self):
        self.assertEqual(bands(np.array([0, 1, 2, 0, 0, 1])), [(1, 3), (5, 6)])

    def test_perfect_relabel_and_threshold_tie(self):
        gt = np.ones((1, 20), np.int32)
        pred = gt * 701
        self.assertEqual(evaluate(gt, pred)["matches_95"], 1)
        pred[0, 0] = 0
        self.assertEqual(evaluate(gt, pred)["matches_95"], 1)
        pred[0, 1] = 0
        self.assertEqual(evaluate(gt, pred)["matches_95"], 0)
        self.assertEqual(evaluate(gt, pred)["matches_90"], 1)

    def test_split_merge_and_false_ink(self):
        single = np.array([[1, 1, 1, 1, 0, 0]])
        split = np.array([[1, 1, 2, 2, 0, 0]])
        self.assertEqual(evaluate(single, split)["fragmented"], 1)
        self.assertEqual(evaluate(split, single)["merged"], 1)
        extra_ink = np.ones_like(single)
        self.assertAlmostEqual(overlap_table(single, extra_ink)[1][0, 0], 2/3)

    def test_empty_prediction(self):
        truth = np.array([[0, 1]])
        self.assertEqual(evaluate(truth, np.zeros_like(truth))["matches_95"], 0)
        self.assertEqual(evaluate(np.zeros_like(truth), np.zeros_like(truth))["reference"], 0)

    def test_two_line_page_and_foreground_preservation(self):
        image = np.full((100, 240), 255, np.uint8)
        for y in (20, 60):
            image[y:y+10, 8:232] = 0
        self.assertEqual(width_estimate((image == 0).astype(np.uint8)), 120)
        labels, *_ = segment(image)
        self.assertEqual(np.unique(labels).tolist(), [0, 1, 2])
        for method in METHODS:
            with self.subTest(method=method):
                labels, ink, *_ = segment(image, method)
                np.testing.assert_array_equal(labels > 0, ink > 0)

    def test_touching_cut_preserves_ink(self):
        ink = np.zeros((24, 24), np.uint8)
        ink[:7, 2:20] = 1
        ink[17:, 2:20] = 1
        ink[7:17, 10] = 1
        parts = split_band(ink, 7)
        self.assertEqual(len(parts), 2)
        self.assertEqual(sum(part.sum() for _, part in parts), ink.sum())

    def test_geometry_transports_ground_truth(self):
        truth = np.zeros((72, 96), np.int32)
        truth[25:35, 20:70] = 2
        image = np.where(truth > 0, 0, 255).astype(np.uint8)
        for kind in ("rotation", "skew"):
            changed, transformed = degrade(image, truth, kind, 3, 7)
            self.assertEqual(np.unique(transformed).tolist(), [0, 2])
            mask = transformed > 0
            self.assertGreater((changed[mask] < 160).mean(), .99)
        a, _ = degrade(image, truth, "gaussian", 2, 13)
        b, _ = degrade(image, truth, "gaussian", 2, 13)
        np.testing.assert_array_equal(a, b)
