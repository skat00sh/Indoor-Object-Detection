"""Save plots for a fine-tuned model from the Hub: examples per class, good and bad predictions, and one class's predictions.

    uv run scripts/visualize.py fasterrcnn_ft [--split test] [--cls screen] [--out DIR] [--data-root DIR]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt

from indoor_object_detection.config import FINE_TUNED_RUNS, SEED
from indoor_object_detection.data import load_splits
from indoor_object_detection.hub import fetch_weights
from indoor_object_detection.models import FasterRCNNDetector, YoloDetector
from indoor_object_detection.viz import show_class_predictions, show_good_and_bad, show_samples_per_class

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("model", choices=list(FINE_TUNED_RUNS))
parser.add_argument("--split", choices=["val", "test"], default="val")
parser.add_argument("--cls", default="screen", help="class for the per-class prediction plot (default: screen)")
parser.add_argument("--out", help="output folder (default: <data root>/plots)")
parser.add_argument("--data-root", help="data folder (default: $INDOOR_DATA_ROOT, else ./data)")
args = parser.parse_args()

dataset, _, val_set, test_set, paths = load_splits(args.data_root)
weights = fetch_weights(args.model)
if args.model.startswith("fasterrcnn"):
    detector = FasterRCNNDetector(dataset.classes, weights)
else:
    detector = YoloDetector(weights)
subset = val_set if args.split == "val" else test_set

out = Path(args.out) if args.out else paths["data_dir"] / "plots"
out.mkdir(parents=True, exist_ok=True)
figures = {
    "samples_per_class.png": show_samples_per_class(dataset, seed=SEED),
    f"{args.model}_{args.split}_good_and_bad.png": show_good_and_bad(detector, args.model, dataset, subset),
    f"{args.model}_{args.split}_{args.cls}.png": show_class_predictions(detector, args.model, dataset, subset, cls=args.cls),
}
for name, fig in figures.items():
    fig.savefig(out / name, dpi=80)
    plt.close(fig)
    print(f"saved {out / name}")
