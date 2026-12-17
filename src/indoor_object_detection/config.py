import os
from pathlib import Path

SEED = 42

# TUT Indoor Object Detection Dataset, Zenodo record 2654485
DATASET_URL = "https://zenodo.org/records/2654485/files/Indoor%20Object%20Detection%20Dataset.zip?download=1"
DATASET_SIZE_BYTES = 411009245
DATASET_MD5 = "a6c008910749bc9392df6a3f049de29a"  # from the Zenodo record page

# Public Hugging Face repo: the same zip (Zenodo downloads at about 0.5 MB/s) and the fine-tuned weights
HUB_REPO_ID = "skat00sh/tut-indoor-detection"
FINE_TUNED_RUNS = {
    "yolov11n_ft": {
        "run": "fine-tuned/yolov11n_ft/12-13-2026/12-22-53",
        "md5": "7a1634f5916785893f62c6259bd696a6",
    },  # 10 epochs
    "yolov11s_ft": {
        "run": "fine-tuned/yolov11s_ft/12-12-2026/22-37-50",
        "md5": "ac9184d5a82c263688f5a9a28260a1bf",
    },  # 10 epochs
    "fasterrcnn_ft": {
        "run": "fine-tuned/fasterrcnn_ft/12-12-2026/17-09-15",
        "md5": "e4d66aa01012a34fa3d9232ca967d489",
    },  # 10 epochs
    "yolov11n_ft_100ep": {
        "run": "fine-tuned/yolov11n_ft/12-12-2026/23-19-14",
        "md5": "b348a098ddbb07d999945310cdb3c92c",
    },  # up to 100 epochs, patience 15
}


def data_config(root=None):
    """Every path the package uses, under `root`. Default: $INDOOR_DATA_ROOT, else ./data. On Colab pass /content/data."""
    root = Path(root or os.environ.get("INDOOR_DATA_ROOT", "data")).resolve()  # absolute: the YOLO adapter symlinks images
    return {
        "data_dir": root,
        "zip_path": root / "indoor_object_detection.zip",
        "dataset_root": root
        / "Indoor Object Detection Dataset",  # the folder the zip extracts to
        "checkpoint_dir": root / "checkpoints",
        "experiment_dir": root / "experiments",
        "hub_dir": root / "hub",  # files downloaded from the Hugging Face Hub
    }
