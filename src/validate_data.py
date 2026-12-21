"""Validate processed HaGRID data and check subject-level overlap."""

from pathlib import Path
import numpy as np


# Define the project root, processed data directory, gesture classes, and sample limits.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'processed'
GESTURES = ('like', 'dislike', 'one', 'peace', 'stop')
LIMITS = {'train': 5000, 'val': 1000, 'test': 1000}


def main():
    # Store feature and user ID sets for cross-split overlap checks.
    feature_sets = {}
    user_sets = {}
    all_ok = True
    print('PROCESSED DATA VALIDATION')
    print('=' * 56)

    # Load and validate each dataset split independently.
    for split, limit in LIMITS.items():
        X = np.load(DATA_DIR / f'X_{split}.npy', allow_pickle=False)
        y = np.load(DATA_DIR / f'y_{split}.npy', allow_pickle=False)
        users = np.load(DATA_DIR / f'user_{split}.npy', allow_pickle=False)

        # Count the number of samples belonging to each gesture class.
        counts = {g: int(np.sum(y == g)) for g in GESTURES}

        # Check feature dimensions, array consistency, numerical validity,
        # expected classes, class balance, and missing user IDs.
        checks = {
            'Expected feature shape': X.shape == (limit * len(GESTURES), 42),
            'Matching label and user ID shapes': y.shape == users.shape == (len(X),),
            'No NaN/Inf': bool(np.isfinite(X).all()),
            'Expected classes': set(np.unique(y)) == set(GESTURES),
            'Balanced class counts': all(n == limit for n in counts.values()),
            'No missing user IDs': all(str(u).strip() not in ('', 'None', 'nan') for u in users.flat),
        }

        # Display the validation results and sample counts for each class.
        print(f'\n{split.upper()}')
        print(f'X: {X.shape}; y: {y.shape}; user IDs: {users.shape}')
        for name, passed in checks.items():
            print(f'{name}: {passed}')
        all_ok &= all(checks.values())

        for gesture, count in counts.items():
            print(f'  {gesture:12s}: {count}')

        # Ensure arrays have the expected dimensions before duplicate checks.
        if X.ndim != 2 or users.ndim != 1:
            raise ValueError(f'Invalid array dimensions in {split}')

        # Convert feature rows and user IDs into sets to identify duplicates.
        feature_sets[split] = set(map(tuple, X))
        user_sets[split] = set(users.tolist())

        # Count repeated feature vectors and unique users within each split.
        duplicates = len(X) - len(feature_sets[split])
        print('Repeated feature rows:', duplicates)
        print('Unique users:', len(user_sets[split]))
        all_ok &= duplicates == 0

    # Compare feature vectors across all pairs of dataset splits.
    pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
    print('\nEXACT FEATURE OVERLAP BETWEEN SPLITS')
    for first, second in pairs:
        count = len(feature_sets[first] & feature_sets[second])
        print(f'{first} - {second}: {count}')
        all_ok &= count == 0

    # Check whether the same users appear in multiple dataset splits.
    print('\nUSER ID OVERLAP BETWEEN SPLITS')
    for first, second in pairs:
        count = len(user_sets[first] & user_sets[second])
        print(f'{first} - {second}: {count} shared users')
        all_ok &= count == 0

    # Report the overall validation result and return its status.
    print('\nOVERALL:', 'PASS' if all_ok else 'CHECK REQUIRED')
    print('Checks apply to the selected subset and recorded user IDs only.')
    return all_ok


# Run validation and return an appropriate process exit code.
if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
