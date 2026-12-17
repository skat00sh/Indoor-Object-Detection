import random

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from torch.utils.data import Subset
from torchvision.ops import box_iou

from .evaluate import run_inference, to_dataset_labels


def draw_boxes(ax, image, boxes, names=None, colour="magenta"):
    """Show `image` on `ax` with each box outlined; if `names` is given, each box is labelled with its name."""
    ax.imshow(image.permute(1, 2, 0))
    for n, box in enumerate(boxes):
        x0, y0, x1, y1 = box
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=colour, linewidth=2))
        if names is not None:
            ax.text(x0, y0 - 5, names[n], color=colour, fontsize=8)


def show_samples_per_class(dataset, n_per_class=3, seed=0):
    """Figure with `n_per_class` random images for each class, that class's boxes drawn."""
    random.seed(seed)
    n_classes = len(dataset.classes)
    fig, axes = plt.subplots(n_classes, n_per_class, figsize=(4 * n_per_class, 2.5 * n_classes), squeeze=False)
    for row, cls in enumerate(dataset.classes):
        indices = [i for i, (_, _, names) in enumerate(dataset.samples) if cls in names]
        for ax, idx in zip(axes[row], random.sample(indices, min(n_per_class, len(indices)))):
            image, target = dataset[idx]
            boxes = []
            for box, label in zip(target["boxes"].tolist(), target["labels"].tolist()):
                if dataset.classes[label] == cls:
                    boxes.append(box)
            draw_boxes(ax, image, boxes)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(cls, fontsize=12)
    plt.tight_layout()
    return fig


def show_class_predictions(detector, model_name, dataset, subset, cls="screen", threshold=0.3, n=8):
    """Figure with up to `n` images of `subset` containing `cls`, spread over the split: true `cls` boxes in green,
    every prediction of `detector` above `threshold` in magenta, labelled with its class and score."""
    indices = [i for i in subset.indices if cls in dataset.samples[i][2]]
    step = max(1, len(indices) // n)  # spread the picks: neighbouring frames look almost the same
    indices = indices[::step][:n]
    predictions = run_inference(detector, Subset(dataset, indices), threshold=threshold)
    predictions = to_dataset_labels(predictions, detector.class_names, dataset.classes)
    columns = 4
    rows_needed = (len(indices) + columns - 1) // columns
    fig, axes = plt.subplots(rows_needed, columns, figsize=(5 * columns, 3 * rows_needed), squeeze=False)
    for ax, idx, prediction in zip(axes.flat, indices, predictions):
        image, target = dataset[idx]
        is_cls = target["labels"] == dataset.classes.index(cls)
        draw_boxes(ax, image, target["boxes"][is_cls], colour="lime")
        names = []
        for label, score in zip(prediction["labels"].tolist(), prediction["scores"].tolist()):
            names.append(f"{dataset.classes[label]} {round(score, 2)}")
        draw_boxes(ax, image, prediction["boxes"], names, colour="magenta")
        sequence, frame = dataset.frame_id(idx)
        ax.set_title(f"{model_name}: sequence {sequence}, frame {frame}")
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    return fig


def count_errors(prediction, target, iou_threshold=0.5):
    """(missed, wrong) for one image. A prediction is right if it overlaps a not yet matched true box of its class
    with IoU >= iou_threshold; each true box can be matched once."""
    true_boxes = target["boxes"].float()
    matched = []
    wrong = 0
    for box, label in zip(prediction["boxes"], prediction["labels"]):
        found = None
        for j in range(len(true_boxes)):
            if j in matched or target["labels"][j] != label:
                continue
            if box_iou(box.reshape(1, 4), true_boxes[j].reshape(1, 4)).item() >= iou_threshold:
                found = j
                break
        if found is None:
            wrong += 1
        else:
            matched.append(found)
    missed = len(true_boxes) - len(matched)
    return missed, wrong


def pick_spread(rows, n, gap=20):
    """The first n rows whose frame is at least `gap` frames from every row already picked in the same sequence."""
    chosen = []
    for row in rows:
        too_close = False
        for other in chosen:
            if row["sequence"] == other["sequence"] and abs(row["frame"] - other["frame"]) < gap:
                too_close = True
        if not too_close:
            chosen.append(row)
        if len(chosen) == n:
            break
    return chosen


def show_good_and_bad(detector, model_name, dataset, subset, threshold=0.5, n=4):
    """Figure: top row the images of `subset` with the fewest errors and most objects, bottom row the most errors.
    True boxes in green, predictions above `threshold` in magenta."""
    predictions = run_inference(detector, subset, threshold=threshold)
    predictions = to_dataset_labels(predictions, detector.class_names, dataset.classes)

    rows = []
    for k, idx in enumerate(subset.indices):
        image, target = dataset[idx]
        missed, wrong = count_errors(predictions[k], target)
        sequence, frame = dataset.frame_id(idx)
        rows.append({"idx": idx, "prediction": predictions[k], "missed": missed, "wrong": wrong,
                     "errors": missed + wrong, "objects": len(target["boxes"]), "sequence": sequence, "frame": frame})

    good = pick_spread(sorted(rows, key=lambda row: (row["errors"], -row["objects"])), n)
    bad = pick_spread(sorted(rows, key=lambda row: -row["errors"]), n)

    fig, axes = plt.subplots(2, n, figsize=(5 * n, 6.5), squeeze=False)
    for row_axes, picked, kind in [(axes[0], good, "good"), (axes[1], bad, "bad")]:
        for ax, row in zip(row_axes, picked):
            image, target = dataset[row["idx"]]
            draw_boxes(ax, image, target["boxes"], colour="lime")
            names = []
            for label, score in zip(row["prediction"]["labels"].tolist(), row["prediction"]["scores"].tolist()):
                names.append(f"{dataset.classes[label]} {round(score, 2)}")
            draw_boxes(ax, image, row["prediction"]["boxes"], names, colour="magenta")
            ax.set_title(f"{kind}: s{row['sequence']} f{row['frame']}, missed {row['missed']}, wrong {row['wrong']}")
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    return fig
