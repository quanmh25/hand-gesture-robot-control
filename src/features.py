"""Feature extraction for hand gesture recognition."""

import numpy as np

from .preprocessing import normalize_landmarks


def extract_distance_features(X):
    """Calculate five wrist-to-fingertip distances."""

    hands = X.reshape(-1, 21, 2)
    wrist = hands[:, 0, :]

    fingertips = [4, 8, 12, 16, 20]
    distances = []

    for index in fingertips:
        distance = np.linalg.norm(
            hands[:, index, :] - wrist,
            axis=1
        )

        distances.append(distance)

    return np.column_stack(distances)


def calculate_angle(A, B, C):
    """Calculate angle ABC in degrees."""

    BA = A - B
    BC = C - B

    dot_product = np.sum(BA * BC, axis=1)

    norm_BA = np.linalg.norm(BA, axis=1)
    norm_BC = np.linalg.norm(BC, axis=1)

    denominator = norm_BA * norm_BC
    denominator = np.maximum(denominator, 1e-8)

    cosine = dot_product / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def extract_angle_features(X):
    """Calculate five finger joint angles."""

    hands = X.reshape(-1, 21, 2)

    finger_joints = [
        (1, 2, 3),
        (5, 6, 7),
        (9, 10, 11),
        (13, 14, 15),
        (17, 18, 19)
    ]

    angles = []

    for a, b, c in finger_joints:
        angle = calculate_angle(
            hands[:, a, :],
            hands[:, b, :],
            hands[:, c, :]
        )

        angles.append(angle)

    return np.column_stack(angles)


def extract_features(X, engineered=False):
    """Return 42 or 52 features from raw landmarks."""

    X_norm = normalize_landmarks(X)

    if not engineered:
        return X_norm

    distances = extract_distance_features(X_norm)
    angles = extract_angle_features(X_norm)

    return np.concatenate(
        [X_norm, distances, angles],
        axis=1
    )