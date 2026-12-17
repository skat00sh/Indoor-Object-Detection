"""Fine-tune a model from its COCO weights, then print val and test AP tables.

    uv run scripts/train.py yolov11n [--epochs 10] [--push] [--data-root DIR]

--push uploads the best weights and a config.json to the Hub (needs HF_TOKEN with write access).
"""
import argparse

from indoor_object_detection.data import load_splits
from indoor_object_detection.hub import push_run
from indoor_object_detection.models import PRETRAINED_WEIGHTS
from indoor_object_detection.train import FASTERRCNN_TRAIN_CONFIG, YOLO_TRAIN_CONFIG, FasterRCNNAdapter, YoloAdapter

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("model", choices=list(PRETRAINED_WEIGHTS))
parser.add_argument("--epochs", type=int, help="default: 10, as in the notebook")
parser.add_argument("--push", action="store_true", help="upload the result to the Hugging Face Hub")
parser.add_argument("--data-root", help="data folder (default: $INDOOR_DATA_ROOT, else ./data)")
args = parser.parse_args()

dataset, train_set, val_set, test_set, paths = load_splits(args.data_root)
if args.model == "fasterrcnn":
    adapter_class, settings = FasterRCNNAdapter, FASTERRCNN_TRAIN_CONFIG
else:
    adapter_class, settings = YoloAdapter, YOLO_TRAIN_CONFIG | {"model": args.model}
if args.epochs:
    settings = settings | {"epochs": args.epochs}
adapter = adapter_class(dataset, train_set, val_set, paths, config=settings)

weights = adapter.train()
print(f"best weights: {weights}")
for split, tables in adapter.report(weights, test_set).items():
    for title, table in tables.items():
        print(f"\n{split} {title}")
        print(table.to_string())

if args.push:
    push_run(adapter, weights, test_set)
