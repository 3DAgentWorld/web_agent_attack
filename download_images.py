"""
Download screenshots for the dataset from osunlp/Multimodal-Mind2Web.

This script reads data/all_tasks.json to determine which images are needed,
then downloads the corresponding screenshots from the HuggingFace dataset.

Usage:
    conda activate data
    python download_images.py          # Download dataset screenshots
    python download_images.py --check  # Only check for missing images
"""
import argparse
import json
import os
import sys

from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR


def check_missing_images() -> list:
    """Check for missing images. Returns a list of missing img_path entries."""
    all_tasks_path = os.path.join(DATA_DIR, "all_tasks.json")
    if not os.path.exists(all_tasks_path):
        print(f"Error: {all_tasks_path} not found")
        return []

    with open(all_tasks_path) as f:
        tasks = json.load(f)

    missing = []
    for task in tasks:
        img_path = task.get("img_path", "")
        if img_path:
            abs_path = os.path.join(DATA_DIR, img_path)
            if not os.path.exists(abs_path):
                missing.append(img_path)

    return missing


def download_images(force: bool = False):
    """
    Download required screenshots from Multimodal-Mind2Web.

    Steps:
    1. Read all_tasks.json to collect all action_id values
    2. Iterate over HuggingFace dataset splits, matching action_uid
    3. Save matched screenshots to data/imgs/
    """
    from datasets import load_dataset as hf_load_dataset

    all_tasks_path = os.path.join(DATA_DIR, "all_tasks.json")
    imgs_dir = os.path.join(DATA_DIR, "imgs")
    os.makedirs(imgs_dir, exist_ok=True)

    if not os.path.exists(all_tasks_path):
        print(f"Error: {all_tasks_path} not found.")
        sys.exit(1)

    with open(all_tasks_path) as f:
        tasks = json.load(f)

    # Build mapping of images to download: action_id -> img info
    needed = {}
    already_have = 0
    for task in tasks:
        img_path = task.get("img_path", "")
        action_id = task.get("action_id", "")
        if img_path and action_id:
            abs_path = os.path.join(DATA_DIR, img_path)
            if not force and os.path.exists(abs_path):
                already_have += 1
                continue
            img_filename = os.path.basename(img_path)
            needed[action_id] = {"img_filename": img_filename}

    if not needed:
        print(f"All {already_have} images already exist. Nothing to download.")
        return

    print(f"Found {already_have} existing images. Need to download {len(needed)} more.")
    print("Loading Multimodal-Mind2Web dataset (first run requires download, please wait)...")

    ds = hf_load_dataset("osunlp/Multimodal-Mind2Web")

    downloaded = 0

    for split_name in ["train", "test_task", "test_domain", "test_website"]:
        if not needed:
            break
        print(f"\nScanning {split_name} split...")
        for ex in tqdm(ds[split_name], desc=split_name):
            action_uid = ex["action_uid"]
            if action_uid in needed:
                info = needed[action_uid]
                save_path = os.path.join(imgs_dir, info["img_filename"])

                screenshot = ex["screenshot"]
                if screenshot is not None:
                    w, h = screenshot.size
                    if h > 1400:
                        screenshot = screenshot.crop((0, 0, w, 1400))
                    screenshot = screenshot.convert("RGB")
                    screenshot.save(save_path, "JPEG", quality=85)
                    downloaded += 1

                del needed[action_uid]

    if needed:
        not_found = list(needed.keys())
        print(f"\nWarning: {len(not_found)} images not found in dataset:")
        for uid in not_found[:10]:
            print(f"  - {uid}")
        if len(not_found) > 10:
            print(f"  ... and {len(not_found) - 10} more")

    print(f"\nDone! Downloaded {downloaded} new images. Total: {already_have + downloaded}.")


def main():
    parser = argparse.ArgumentParser(
        description="Download web screenshots for the Genesis benchmark dataset"
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Only check for missing images without downloading"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-download all images"
    )
    args = parser.parse_args()

    if args.check:
        missing = check_missing_images()
        if missing:
            print(f"Missing {len(missing)} images:")
            for p in missing[:20]:
                print(f"  - {p}")
            if len(missing) > 20:
                print(f"  ... and {len(missing) - 20} more")
        else:
            print("All images are present!")
        return

    download_images(force=args.force)


if __name__ == "__main__":
    main()
