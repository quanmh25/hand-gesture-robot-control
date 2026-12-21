"""Preprocessing functions for hand landmark features.

The project represents each hand with 21 (x, y) landmarks,
so each sample contains 42 numerical features.
"""

import numpy as np


def normalize_landmarks(X):
    """Center each hand at the wrist and normalize its scale.

    Parameters
    ----------
    X : array-like, shape (n_samples, 42)
        Raw hand landmark coordinates.

    Returns
    -------
    numpy.ndarray, shape (n_samples, 42)
        Normalized hand landmark coordinates.

    Notes
    -----
    1. Landmark 0 (the wrist) is moved to (0, 0).
    2. All coordinates are divided by the maximum distance
       from the wrist to any landmark.
    3. The output still contains 42 features per sample.
    """

    X = np.asarray(X, dtype=np.float32)

    # Check the input format
    if X.ndim != 2 or X.shape[1] != 42:
        raise ValueError("Expected X to have shape (n_samples, 42).")

    # Check that all coordinates are valid numbers
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values.")

    # Reshape 42 features into 21 landmarks with (x, y) coordinates
    hands = X.reshape(-1, 21, 2).copy()

    # Step 1: Move the wrist (landmark 0) to the origin
    hands = hands - hands[:, 0:1, :]

    # Step 2: Find the maximum distance from the wrist
    distances = np.linalg.norm(hands, axis=2)
    scale = np.max(distances, axis=1)

    # Avoid division by zero for a sample with identical landmarks
    scale = np.maximum(scale, 1e-8)

    # Step 3: Normalize hand size
    hands = hands / scale[:, None, None]

    # Return to the original 42-feature format
    return hands.reshape(-1, 42)
