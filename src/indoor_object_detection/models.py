from abc import ABC, abstractmethod

import torch
from huggingface_hub import hf_hub_download
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_pil_image

from . import config
from .data import md5sum

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PRETRAINED_WEIGHTS = {
    "yolov11n": "yolo11n.pt",  # Ultralytics: downloaded by name from its GitHub releases
    "yolov11s": "yolo11s.pt",
    "fasterrcnn": (detection.fasterrcnn_resnet50_fpn_v2, detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),  # torchvision: builder, weights
}


class Detector(ABC):
    """Common interface of every model. A subclass loads its model in __init__.

    class_names: {label id: class name} for the labels the model predicts.
    predict(images, threshold): images is a list of (3, H, W) float tensors in [0, 1]; returns one
        {"boxes": (N, 4) xyxy pixels, "scores": (N,), "labels": (N,)} dict per image, keeping scores >= threshold.
    """

    class_names = {}

    @abstractmethod
    def predict(self, images, threshold):
        ...


class YoloDetector(Detector):
    """YOLO11 through Ultralytics.

    weights: a pretrained name such as "yolo11n.pt" or "yolo11s.pt" (downloaded on first use),
             or the path to our fine-tuned weights. class_names comes from the weights: COCO's or ours.
    """

    def __init__(self, weights, device=DEVICE):
        from ultralytics import YOLO

        self.device = device
        self.model = YOLO(weights)
        self.class_names = self.model.names

    def predict(self, images, threshold):
        results = self.model.predict([to_pil_image(image) for image in images], conf=threshold, device=self.device, verbose=False)

        return [{"boxes": r.boxes.xyxy.cpu(),
                 "scores": r.boxes.conf.cpu(),
                 "labels": r.boxes.cls.long().cpu()} for r in results]


class FasterRCNNDetector(Detector):
    """Faster R-CNN (ResNet-50 FPN v2) starting from its COCO weights.

    classes: our class names. If given, the COCO box classifier is replaced by a new one for these classes;
             if None, the model keeps COCO's classes (the baseline).
    weights: path to our fine-tuned weights, loaded on top. Needs `classes`.
    """

    def __init__(self, classes=None, weights=None, device=DEVICE):
        self.device = device
        builder, coco_weights = PRETRAINED_WEIGHTS["fasterrcnn"]
        self.model = builder(weights=coco_weights)
        if classes is None:
            self.class_names = dict(enumerate(coco_weights.meta["categories"]))
        else:
            in_features = self.model.roi_heads.box_predictor.cls_score.in_features
            self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(classes) + 1)  # +1: background
            self.class_names = {}  # torchvision keeps label 0 for "background", so our classes start at 1
            for i, name in enumerate(classes):
                self.class_names[i + 1] = name
        if weights is not None:
            self.model.load_state_dict(torch.load(weights, map_location=self.device))
        self.model.to(self.device)

    def predict(self, images, threshold):
        self.model.eval()  # training scores the model between epochs, so switch to eval mode every time
        with torch.no_grad():
            outputs = self.model([image.to(self.device) for image in images])
        return [{k: out[k][out["scores"] >= threshold].cpu() for k in ("boxes", "scores", "labels")} for out in outputs]


def fetch_weights(name):
    """Download the fine-tuned weights `name` (a key of config.FINE_TUNED_RUNS) from the Hub and check their MD5."""
    run = config.FINE_TUNED_RUNS[name]
    path = hf_hub_download(config.HUB_REPO_ID, f"{run['run']}/model.pt")
    if md5sum(path) != run["md5"]:
        raise RuntimeError(f"{path} is not the model in FINE_TUNED_RUNS: its MD5 differs")
    return path
