import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

# COCO class name -> dataset class name. COCO has no exit sign, fire extinguisher, printer or trash bin.
COCO_TO_DATASET = {"chair": "chair", "clock": "clock", "tv": "screen"}


def collate(batch):
    """DataLoader collate_fn: images differ in box count, so keep (images, targets) as tuples instead of stacking."""
    return tuple(zip(*batch))


def run_inference(detector, dataset, threshold=0.5, batch_size=4):
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)
    predictions = []
    for images, _ in loader:
        predictions += detector.predict(images, threshold)
    return predictions


def to_dataset_labels(predictions, class_names, classes):
    """Relabel predictions as indices into `classes`. COCO names go through COCO_TO_DATASET, names that already
    are dataset classes (the fine-tuned models') are kept, and predictions of any other class are dropped.
    """
    rename = {
        label: COCO_TO_DATASET.get(name, name) for label, name in class_names.items()
    }
    missing = set(COCO_TO_DATASET.values()) - set(rename.values())
    if missing:
        print(
            f"  warning: the model predicts none of {sorted(missing)}: check the names in COCO_TO_DATASET"
        )
    mapped = []
    for p in predictions:
        names = [rename[label] for label in p["labels"].tolist()]
        keep = torch.tensor([name in classes for name in names], dtype=torch.bool)
        labels = torch.tensor(
            [classes.index(name) for name in names if name in classes],
            dtype=torch.int64,
        )
        mapped.append(
            {"boxes": p["boxes"][keep], "scores": p["scores"][keep], "labels": labels}
        )
    return mapped


def per_class_ap(predictions, targets, classes, iou_thresholds=None):
    """COCO-style AP of each class: {class name: AP}. iou_thresholds=None means COCO's 0.50:0.05:0.95."""
    metric = MeanAveragePrecision(iou_thresholds=iou_thresholds, class_metrics=True)
    metric.warn_on_many_detections = (
        False  # like COCO, only the 100 best boxes per image count: intended
    )
    metric.update(predictions, targets)
    result = metric.compute()
    ap = {}
    for label, value in zip(
        result["classes"].tolist(), result["map_per_class"].tolist()
    ):
        if (
            value >= 0
        ):  # AP is -1 for a class with no true boxes in `targets`: leave it out
            ap[classes[label]] = value
    return ap


def mean_ap(ap, classes):
    """Mean of the per-class APs in `ap` over `classes`, skipping classes that had no ground truth."""
    values = [ap[c] for c in classes if c in ap]
    return sum(values) / len(values) if values else 0.0


def evaluate(detector, subset, classes):
    """{"AP": {class: AP@[.5:.95]}, "AP50": {class: AP@.5}} of `detector` on `subset`."""
    targets = [
        target for _, target in subset
    ]  # same order as run_inference's predictions
    predictions = run_inference(
        detector, subset, threshold=0.001
    )  # low threshold: mAP needs the full ranking
    predictions = to_dataset_labels(predictions, detector.class_names, classes)
    return {
        "AP": per_class_ap(predictions, targets, classes),
        "AP50": per_class_ap(predictions, targets, classes, iou_thresholds=[0.5]),
    }


def ap_tables(results, classes):
    """{"AP@[.5:.95]": DataFrame, "AP@.5": DataFrame}: a row per model, a column per class, then the mean over all
    classes ("mAP all") and over the classes COCO also has ("mAP COCO": chair, clock, screen).
    """
    coco_classes = sorted(set(COCO_TO_DATASET.values()))
    tables = {}
    for metric, title in [("AP", "AP@[.5:.95]"), ("AP50", "AP@.5")]:
        rows = {}
        for model_name, aps in results.items():
            row = {c: aps[metric].get(c) for c in classes}
            row["mAP all"] = mean_ap(aps[metric], classes)
            row["mAP COCO"] = mean_ap(aps[metric], coco_classes)
            rows[model_name] = row
        tables[title] = pd.DataFrame.from_dict(rows, orient="index").round(3)
    return tables
