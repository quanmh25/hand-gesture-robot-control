"""Basic tests for feature extraction."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import (
    extract_features,
    extract_distance_features,
    extract_angle_features,
    calculate_angle
)

from src.preprocessing import normalize_landmarks


class TestFeatures(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.random((5, 42))
        self.X_norm = normalize_landmarks(self.X)

    def test_original_shape(self):
        features = extract_features(self.X)
        self.assertEqual(features.shape, (5, 42))

    def test_engineered_shape(self):
        features = extract_features(
            self.X, engineered=True
        )
        self.assertEqual(features.shape, (5, 52))

    def test_distance_shape(self):
        distances = extract_distance_features(self.X_norm)
        self.assertEqual(distances.shape, (5, 5))

    def test_angle_shape(self):
        angles = extract_angle_features(self.X_norm)
        self.assertEqual(angles.shape, (5, 5))

    def test_angle_calculation(self):
        A = np.array([[1.0, 0.0]])
        B = np.array([[0.0, 0.0]])
        C = np.array([[0.0, 1.0]])

        angle = calculate_angle(A, B, C)

        self.assertTrue(np.allclose(angle, 90.0))

    def test_finite_features(self):
        features = extract_features(
            self.X, engineered=True
        )
        self.assertTrue(np.isfinite(features).all())

    def test_original_features_preserved(self):
        original = extract_features(self.X)

        engineered = extract_features(
            self.X, engineered=True
        )

        self.assertTrue(
            np.allclose(original, engineered[:, :42])
        )


if __name__ == "__main__":
    unittest.main()