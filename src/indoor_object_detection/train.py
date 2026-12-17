import random
import shutil
from abc import ABC, abstractmethod
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from . import config
from .evaluate import ap_tables, collate, evaluate, mean_ap
from .models import DEVICE, PRETRAINED_WEIGHTS, FasterRCNNDetector, YoloDetector

YOLO_TRAIN_CONFIG = {
    "model": "yolov11n",  # a key of PRETRAINED_WEIGHTS; the fine-tuned model is named "<model>_ft"
    "epochs": 10,
    "patience": 15,  # stop if val fitness hasn't improved for 15 epochs
    "batch": 32,
    "imgsz": 640,
    "optimizer": "AdamW",  # with the default "auto", Ultralytics picks the optimizer and ignores lr0
    "lr0": 0.001,  # starting learning rate
    "seed": config.SEED,
}

FASTERRCNN_TRAIN_CONFIG = {
    "model": "fasterrcnn",  # a key of PRETRAINED_WEIGHTS; the fine-tuned model is named "<model>_ft"
    "epochs": 10,
    "patience": 5,  # stop if val mAP hasn't improved for 5 epochs
    "val_every": 1,  # score val every this many epochs
    "batch": 8,
    "lr0": 1e-4,  # starting learning rate (AdamW)
    "weight_decay": 1e-4,
    "hflip": 0.5,  # chance of mirroring an image left-right
    "workers": 8,  # processes loading images
    "seed": config.SEED,
}


class Adapter(ABC):
    """Fine-tunes one model family on our split.

    name:   the fine-tuned model's name, used in the tables and the Hub folder.
    config: its training settings.
    train(): trains from the COCO weights and returns the path of the best weights.
    load(weights): returns those weights as a Detector.
    """

    name = None
    config = {}

    def __init__(self, config, dataset, train_set, val_set, paths):
        self.config = config
        self.name = config["model"] + "_ft"
        self.dataset, self.train_set, self.val_set = dataset, train_set, val_set
        self.paths = paths  # from config.data_config()

    @abstractmethod
    def train(self): ...

    @abstractmethod
    def load(self, weights): ...

    def report(self, weights, test_set, baselines=None):
        """{"val": tables, "test": tables} of per-class AP; val is shown next to `baselines` ({model: evaluate()})."""
        detector = self.load(weights)
        classes = self.dataset.classes
        val = (baselines or {}) | {self.name: evaluate(detector, self.val_set, classes)}
        return {
            "val": ap_tables(val, classes),
            "test": ap_tables(
                {self.name: evaluate(detector, test_set, classes)}, classes
            ),
        }


class YoloAdapter(Adapter):
    """YOLO11 from its COCO weights, fine-tuned with Ultralytics' own trainer on our train split, best epoch picked on val.

    config: "model" (a key of PRETRAINED_WEIGHTS) and Ultralytics training settings. The fine-tuned model is
            named "<model>_ft", and its checkpoints go to checkpoint_dir/<name>.
    """

    def __init__(self, dataset, train_set, val_set, paths, config=YOLO_TRAIN_CONFIG):
        super().__init__(config, dataset, train_set, val_set, paths)
        self.weights = PRETRAINED_WEIGHTS[config["model"]]
        self.data_dir = paths["data_dir"] / "yolo"

    def train(self):
        from ultralytics import YOLO

        settings = dict(self.config)
        del settings[
            "model"
        ]  # Ultralytics doesn't accept "model" key in our config dict, so remove it from a copy of the config
        model = YOLO(self.weights)
        model.train(
            data=str(self.convert_to_yolo_format()),
            project=str(self.paths["checkpoint_dir"]),
            name=self.name,
            **settings,
        )
        return Path(model.trainer.best)

    def load(self, weights):
        return YoloDetector(weights)

    def convert_to_yolo_format(self):
        """Convert train and val to the format Ultralytics' trainer reads: linked images, one label file per image, and data.yaml."""
        shutil.rmtree(
            self.data_dir, ignore_errors=True
        )  # start clean, so no image from an older split is left
        width, height = 1280, 720  # every frame
        for split, subset in [("train", self.train_set), ("val", self.val_set)]:
            (self.data_dir / split / "images").mkdir(parents=True)
            (self.data_dir / split / "labels").mkdir(parents=True)
            for i in subset.indices:
                path, boxes, names = self.dataset.samples[i]
                (self.data_dir / split / "images" / path.name).symlink_to(path)
                lines = []
                for (x0, y0, x1, y1), name in zip(boxes, names):
                    x0, x1 = max(x0, 0), min(
                        x1, width
                    )  # a few boxes run past the frame
                    y0, y1 = max(y0, 0), min(y1, height)
                    if (
                        x1 - x0 < 2 or y1 - y0 < 2
                    ):  # skip broken boxes, such as the 1x1 one
                        continue
                    # YOLO's format: class, then box centre and size as fractions of the image
                    cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
                    w, h = (x1 - x0) / width, (y1 - y0) / height
                    lines.append(
                        f"{self.dataset.classes.index(name)} {cx} {cy} {w} {h}"
                    )
                (self.data_dir / split / "labels" / (path.stem + ".txt")).write_text(
                    "\n".join(lines)
                )
        names = "\n".join(
            f"  {i}: {name}" for i, name in enumerate(self.dataset.classes)
        )
        data_yaml = self.data_dir / "data.yaml"
        data_yaml.write_text(
            f"path: {self.data_dir}\ntrain: train/images\nval: val/images\nnames:\n{names}\n"
        )
        return data_yaml


class FasterRCNNAdapter(Adapter):
    """Faster R-CNN from its COCO weights with a new box classifier for our classes, best epoch picked on val.

    config: "model" (a key of PRETRAINED_WEIGHTS) and the training settings. The fine-tuned model is named
            "<model>_ft", and its checkpoints and TensorBoard logs go to checkpoint_dir/<name>.
    """

    def __init__(
        self,
        dataset,
        train_set,
        val_set,
        paths,
        config=FASTERRCNN_TRAIN_CONFIG,
        device=DEVICE,
    ):
        super().__init__(config, dataset, train_set, val_set, paths)
        self.device = device
        self.out_dir = paths["checkpoint_dir"] / self.name

    def train(self):
        random.seed(self.config["seed"])
        torch.manual_seed(self.config["seed"])
        detector = FasterRCNNDetector(
            self.dataset.classes, device=self.device
        )  # COCO weights with a new classifier for our classes
        model = detector.model
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=self.config["lr0"], weight_decay=self.config["weight_decay"]
        )
        loader = DataLoader(
            self.train_set,
            batch_size=self.config["batch"],
            shuffle=True,
            num_workers=self.config["workers"],
            collate_fn=collate,
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(self.out_dir)
        best_path, best_map, best_epoch = self.out_dir / "best.pt", -1.0, 0
        epochs = self.config["epochs"]

        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.0
            bar = tqdm(loader, desc=f"epoch {epoch}/{epochs}")
            for images, targets in bar:
                images, targets = zip(
                    *[self.prepare(i, t) for i, t in zip(images, targets)]
                )
                loss = sum(
                    model(list(images), list(targets)).values()
                )  # in train mode the model returns its losses
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    params, max_norm=1.0
                )  # guards against loss spikes
                optimizer.step()
                total += loss.item()
                bar.set_postfix(loss=round(loss.item(), 3))
            train_loss = total / len(loader)
            writer.add_scalar("train/loss", train_loss, epoch)

            # Score val every val_every epochs, and always after the last one
            if epoch % self.config["val_every"] != 0 and epoch != epochs:
                print(f"epoch {epoch}: train loss {round(train_loss, 3)}")
                continue
            val_map = mean_ap(
                evaluate(detector, self.val_set, self.dataset.classes)["AP"],
                self.dataset.classes,
            )
            writer.add_scalar("val/mAP50-95", val_map, epoch)
            print(
                f"epoch {epoch}: train loss {round(train_loss, 3)}, val mAP@[.5:.95] {round(val_map, 3)}"
            )
            if val_map > best_map:
                best_map, best_epoch = val_map, epoch
                torch.save(model.state_dict(), best_path)
            elif epoch - best_epoch >= self.config["patience"]:
                print(f"No improvement since epoch {best_epoch}: stopping early")
                break

        writer.close()
        print(f"Best: epoch {best_epoch}, val mAP@[.5:.95] {round(best_map, 3)}")
        return best_path

    def load(self, weights):
        return FasterRCNNDetector(self.dataset.classes, weights, device=self.device)

    def prepare(self, image, target):
        """Clip boxes to the image, drop boxes under 2 px, mirror left-right with probability config["hflip"]."""
        h, w = image.shape[-2:]
        boxes = target["boxes"].clone()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(
            0, w
        )  # a few boxes run past the frame
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
        keep = (boxes[:, 2] - boxes[:, 0] >= 2) & (
            boxes[:, 3] - boxes[:, 1] >= 2
        )  # such as the 1x1 one
        boxes, labels = (
            boxes[keep],
            target["labels"][keep] + 1,
        )  # +1: torchvision keeps label 0 for background
        if random.random() < self.config["hflip"]:
            image = image.flip(-1)
            boxes = torch.stack(
                [w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], dim=1
            )
        return image.to(self.device), {
            "boxes": boxes.to(self.device),
            "labels": labels.to(self.device),
        }
