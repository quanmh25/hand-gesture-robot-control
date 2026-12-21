"""Prepare a balanced 5-class HaGRID landmark dataset from ann.zip.

Expected layout:
ITMO/
  hagrid_data/ann.zip
  ml-project/
    ml-project-team-2/
      src/prepare_data.py
      data/processed/

Run from the repository root:
    python src/prepare_data.py

Override the annotation archive:
    python src/prepare_data.py --zip "C:/path/to/ann.zip"

The script saves nine files in data/processed/:
    X_train.npy, y_train.npy, user_train.npy
    X_val.npy,   y_val.npy,   user_val.npy
    X_test.npy,  y_test.npy,  user_test.npy
"""

import argparse
import json
import random
import zipfile
from pathlib import Path
import numpy as np


# Define the project root and the directory for processed datasets.
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "processed"

# Define the five gesture classes, sample limits, and dataset splits.
GESTURES = ("like", "dislike", "one", "peace", "stop")
LIMITS = {"train": 5000, "val": 1000, "test": 1000}
SPLITS = ("train", "val", "test")


# Return the default path to ann.zip outside the Git repository.
def default_zip_path():
    return ROOT.parent / "hagrid_data" / "ann.zip"


# Extract valid hand landmarks belonging to the requested gesture.
def extract_hand_features(sample, gesture):
    """Return valid 42-value feature vectors for the requested gesture."""
    labels = sample.get("labels")
    hands = sample.get("hand_landmarks")

    if not isinstance(labels, list) or not isinstance(hands, list):
        return []

    if len(labels) != len(hands):
        return []

    features_list = []

    for label, hand in zip(labels, hands):
        if label != gesture:
            continue

        try:
            hand_array = np.asarray(hand, dtype=np.float32)
        except (TypeError, ValueError):
            continue

        if hand_array.shape != (21, 2):
            continue

        if not np.isfinite(hand_array).all():
            continue

        # Flatten the (21, 2) landmark array into a 42-value feature vector.
        features_list.append(hand_array.reshape(42))

    return features_list


# Load one dataset split, select samples from each gesture,
# and collect features, labels, and corresponding user IDs.
def load_split(archive, split, seed):
    """Load a balanced split and retain the source user ID for every hand."""
    X, y, user_ids = [], [], []

    for class_index, gesture in enumerate(GESTURES):
        member = f"annotations/{split}/{gesture}.json"

        # Read the corresponding JSON annotation file directly from the ZIP archive.
        try:
            with archive.open(member) as file:
                annotations = json.load(file)
        except KeyError as exc:
            raise FileNotFoundError(
                f"Missing annotation file inside ann.zip: {member}"
            ) from exc

        samples = list(annotations.values())

        # Use a deterministic but different sampling order for each
        # split and gesture class.
        rng = random.Random(
            seed + SPLITS.index(split) * 100 + class_index
        )
        rng.shuffle(samples)

        count = 0

        for sample in samples:
            features_list = extract_hand_features(sample, gesture)

            if not features_list:
                continue

            # User ID is needed to check whether the same person appears
            # in more than one data split.
            user_id = sample.get("user_id")

            if user_id is None or str(user_id).strip() == "":
                raise ValueError(
                    "A valid landmark sample has no user_id: "
                    f"split={split}, gesture={gesture}"
                )

            for features in features_list:
                if count >= LIMITS[split]:
                    break

                X.append(features)
                y.append(gesture)
                user_ids.append(str(user_id))
                count += 1

            if count >= LIMITS[split]:
                break

        # Report the number of valid samples collected for each gesture.
        if count < LIMITS[split]:
            print(
                f"WARNING: {split} | {gesture}: found {count}, "
                f"expected {LIMITS[split]}"
            )
        else:
            print(f"{split} | {gesture}: {count} samples")

    # Convert Python lists into NumPy arrays with appropriate data types.
    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=str),
        np.asarray(user_ids, dtype=str),
    )


# Parse input arguments, validate paths, and prepare all three dataset splits.
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert HaGRID hand landmarks into balanced NumPy arrays "
            "and preserve user IDs for leakage checks."
        )
    )
    parser.add_argument(
        "--zip",
        dest="zip_path",
        type=Path,
        default=default_zip_path(),
        help="Path to HaGRID ann.zip (default: auto-detected).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for deterministic sample selection.",
    )
    args = parser.parse_args()

    zip_path = args.zip_path.expanduser()

    if not zip_path.is_file():
        raise FileNotFoundError(
            f"Cannot find ann.zip: {zip_path}\n"
            "Pass its location explicitly with --zip."
        )

    # Create the output directory if it does not already exist.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Annotation archive:", zip_path.resolve())
    print("Output directory:", OUTPUT_DIR)
    print("Classes:", ", ".join(GESTURES))
    print("Random seed:", args.seed)
    print()

    with zipfile.ZipFile(zip_path, "r") as archive:
        for split in SPLITS:
            X, y, user_ids = load_split(archive, split, args.seed)

            # Save features, labels, and user IDs as nine separate NumPy files.
            np.save(OUTPUT_DIR / f"X_{split}.npy", X)
            np.save(OUTPUT_DIR / f"y_{split}.npy", y)
            np.save(OUTPUT_DIR / f"user_{split}.npy", user_ids)

            # Print array shapes to verify the processed dataset dimensions.
            print(
                f"\n{split}: "
                f"X shape = {X.shape}, "
                f"y shape = {y.shape}, "
                f"user_ids shape = {user_ids.shape}"
            )
            print("-" * 56)

    print("Dataset preparation completed.")
    print("Saved feature, label, and user ID arrays for all splits.")


if __name__ == "__main__":
    main()
