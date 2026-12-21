import urllib.request
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT.parent / "hagrid_data"
ZIP_PATH = DATA_DIR / "ann.zip"

# HaGRIDv2 annotation URL
URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
    "datasets/hagrid_v2/annotations_with_landmarks/annotations.zip"
)


def download_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if ZIP_PATH.exists():
        print("Annotations already downloaded.")
        print("Path:", ZIP_PATH)
        return

    print("Downloading HaGRIDv2 annotations...")

    temp_path = DATA_DIR / "ann.zip.part"

    urllib.request.urlretrieve(URL, temp_path)
    temp_path.replace(ZIP_PATH)

    print("Download completed!")
    print("Path:", ZIP_PATH)


if __name__ == "__main__":
    download_data()