"""Inspect HaGRID annotation metadata and one example sample.

Run from the repository root:
python src/inspect_annotations.py
python src/inspect_annotations.py --gesture like --split train
"""

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from pprint import pprint

ROOT = Path(__file__).resolve().parents[1]


def default_zip_path():
    return ROOT.parent / "hagrid_data" / "ann.zip"


def main():
    parser = argparse.ArgumentParser(description="Inspect HaGRID annotations.")
    parser.add_argument("--zip", dest="zip_path", type=Path, default=default_zip_path())
    parser.add_argument("--gesture", default="like")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    args = parser.parse_args()

    if not args.zip_path.is_file():
        raise FileNotFoundError(f"Cannot find ann.zip: {args.zip_path}")

    with zipfile.ZipFile(args.zip_path, "r") as archive:
        prefix = f"annotations/{args.split}/"
        json_files = [
            name for name in archive.namelist()
            if name.startswith(prefix)
            and name.endswith(".json")
            and "/.ipynb_checkpoints/" not in name
        ]

        counts = Counter()
        for name in json_files:
            with archive.open(name) as file:
                data = json.load(file)
            gesture = Path(name).stem
            counts[gesture] = len(data)

        print(f"Split: {args.split}")
        print("Number of gesture classes:", len(counts))
        print("\nSamples per gesture:")
        for gesture, count in sorted(counts.items()):
            print(f"{gesture:20s}: {count}")
        print("\nTotal annotation records:", sum(counts.values()))

        sample_path = f"annotations/{args.split}/{args.gesture}.json"
        if sample_path not in archive.namelist():
            raise FileNotFoundError(f"Gesture annotation file not found: {sample_path}")

        with archive.open(sample_path) as file:
            samples = json.load(file)

        if not samples:
            print("\nNo samples found in", sample_path)
            return

        sample_id, sample = next(iter(samples.items()))
        labels = sample.get("labels", [])
        landmarks = sample.get("hand_landmarks", [])

        print("\nEXAMPLE SAMPLE")
        print("Sample ID:", sample_id)
        print("Labels:")
        pprint(labels)
        print("Number of hands:", len(landmarks))
        if landmarks:
            print("First hand landmarks (21 points, x/y):")
            pprint(landmarks[0])
        print("Bounding boxes:")
        pprint(sample.get("bboxes", []))


if __name__ == "__main__":
    main()
