"""
download_dataset.py
Downloads a subset of the Google Magenta Groove MIDI Dataset.

The full Groove dataset is ~3 GB. We download the smaller "drummer1" subset
(~50 MB) which contains enough variation for academic training purposes.
"""

import os
import zipfile
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset", "groove")
DATASET_DIR = os.path.abspath(DATASET_DIR)

# Groove MIDI Dataset — MIDI-only version (3.11 MB)
# Source: https://magenta.tensorflow.org/datasets/groove
SUBSET_URL = (
    "https://storage.googleapis.com/magentadata/datasets/groove/"
    "groove-v1.0.0-midionly.zip"
)
ARCHIVE_NAME = "groove-v1.0.0-midionly.zip"


def download_file(url: str, dest_path: str) -> None:
    """Stream-download a file with a progress bar."""
    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    print(f"Downloading {os.path.basename(dest_path)} ({total / 1e6:.1f} MB)…")
    with open(dest_path, "wb") as fh, tqdm(total=total, unit="B", unit_scale=True) as bar:
        for chunk in response.iter_content(chunk_size=65536):
            fh.write(chunk)
            bar.update(len(chunk))


def extract_archive(archive_path: str, dest_dir: str) -> None:
    """Extract a .zip archive, skipping macOS junk files with invalid filenames."""
    print(f"Extracting {os.path.basename(archive_path)}…")
    skipped = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            # Skip macOS resource forks and files with control characters
            if "\r" in name or name.startswith("__MACOSX") or os.path.basename(name) in (".DS_Store", "Icon"):
                skipped += 1
                continue
            try:
                zf.extract(member, path=dest_dir)
            except (OSError, Exception) as exc:
                skipped += 1
    print(f"Extraction complete. Skipped {skipped} invalid entries.")


def main() -> None:
    os.makedirs(DATASET_DIR, exist_ok=True)
    archive_path = os.path.join(DATASET_DIR, ARCHIVE_NAME)

    if not os.path.exists(archive_path):
        download_file(SUBSET_URL, archive_path)
    else:
        print(f"Archive already downloaded: {archive_path}")

    # Check if already extracted
    extracted_marker = os.path.join(DATASET_DIR, "groove")
    if not os.path.exists(extracted_marker):
        extract_archive(archive_path, DATASET_DIR)
    else:
        print("Dataset already extracted.")

    # Report what we have
    midi_files = []
    for root, _, files in os.walk(DATASET_DIR):
        for f in files:
            if f.endswith(".mid") or f.endswith(".midi"):
                midi_files.append(os.path.join(root, f))

    print(f"\nDataset ready at: {DATASET_DIR}")
    print(f"Total MIDI files found: {len(midi_files)}")


if __name__ == "__main__":
    main()
