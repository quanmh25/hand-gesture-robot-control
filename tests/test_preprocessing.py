"""Basic tests for the hand landmark preprocessing function.

Run this file from the project root:
    python tests/test_preprocessing.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

# Add the project root to the Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import normalize_landmarks


class TestNormalizeLandmarks(unittest.TestCase):

    def setUp(self):
        # Create a small set of synthetic samples for testing
        rng = np.random.default_rng(42)
        self.X = rng.random((5, 42), dtype=np.float32)

    def test_output_shape(self):
        X_norm = normalize_landmarks(self.X)
        self.assertEqual(X_norm.shape, (5, 42))

    def test_wrist_is_at_origin(self):
        X_norm = normalize_landmarks(self.X)
        hands = X_norm.reshape(-1, 21, 2)

        self.assertTrue(np.allclose(hands[:, 0, :], 0))

    def test_maximum_distance_is_one(self):
        X_norm = normalize_landmarks(self.X)
        hands = X_norm.reshape(-1, 21, 2)

        max_distances = np.linalg.norm(hands, axis=2).max(axis=1)
        self.assertTrue(np.allclose(max_distances, 1))

    def test_input_is_not_modified(self):
        X_original = self.X.copy()

        normalize_landmarks(self.X)

        self.assertTrue(np.array_equal(self.X, X_original))

    def test_invalid_shape_raises_error(self):
        X_invalid = np.random.default_rng(42).random((5, 40))

        with self.assertRaises(ValueError):
            normalize_landmarks(X_invalid)

    def test_nan_values_raise_error(self):
        X_invalid = self.X.copy()
        X_invalid[0, 0] = np.nan

        with self.assertRaises(ValueError):
            normalize_landmarks(X_invalid)


if __name__ == "__main__":
    unittest.main()
