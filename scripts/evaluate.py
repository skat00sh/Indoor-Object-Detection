"""Score a fine-tuned model from the Hugging Face Hub and print its per-class AP tables.

    uv run scripts/evaluate.py fasterrcnn_ft [--split test] [--data-root DIR]
"""
import argparse

from indoor_object_detection.config import FINE_TUNED_RUNS
from indoor_object_detection.data import load_splits
from indoor_object_detection.evaluate import ap_tables, evaluate
from indoor_object_detection.hub import fetch_weights
from indoor_object_detection.models import FasterRCNNDetector, YoloDetector

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("model", choices=list(FINE_TUNED_RUNS))
parser.add_argument("--split", choices=["val", "test"], default="val")
parser.add_argument("--data-root", help="data folder (default: $INDOOR_DATA_ROOT, else ./data)")
args = parser.parse_args()

dataset, _, val_set, test_set, _ = load_splits(args.data_root)
weights = fetch_weights(args.model)
if args.model.startswith("fasterrcnn"):
    detector = FasterRCNNDetector(dataset.classes, weights)
else:
    detector = YoloDetector(weights)

subset = val_set if args.split == "val" else test_set
result = evaluate(detector, subset, dataset.classes)
for title, table in ap_tables({args.model: result}, dataset.classes).items():
    print(f"\n{args.split} {title}")
    print(table.to_string())
