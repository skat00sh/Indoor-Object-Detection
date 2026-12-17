"""Download and verify the dataset, then print the train/val/test split.

    uv run scripts/download.py [--data-root DIR]
"""
import argparse

from indoor_object_detection.data import load_splits

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data-root", help="data folder (default: $INDOOR_DATA_ROOT, else ./data)")
args = parser.parse_args()

dataset, *_, paths = load_splits(args.data_root)
print(f"{len(dataset)} images in {paths['dataset_root']}")
