import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision
from huggingface_hub import HfApi, hf_hub_download

from . import config
from .data import md5sum
from .evaluate import evaluate, mean_ap


def fetch_weights(name):
    """Download the fine-tuned weights `name` (a key of config.FINE_TUNED_RUNS) from the Hub and check their MD5."""
    run = config.FINE_TUNED_RUNS[name]
    path = hf_hub_download(config.HUB_REPO_ID, f"{run['run']}/model.pt")
    if md5sum(path) != run["md5"]:
        raise RuntimeError(
            f"{path} is not the model in FINE_TUNED_RUNS: its MD5 differs"
        )
    return path


def image_names(dataset, subset):
    return [dataset.samples[i][0].name for i in subset.indices]


def push_run(adapter, weights, test_set):
    """Score `weights` on val and test, write config.json next to them, and upload both to
    fine-tuned/<model name>/<mm-dd-yyyy>/<hh-mm-ss>/ (UTC) on the Hub. Needs a write token. Returns the run folder.
    """
    import ultralytics

    weights = Path(weights)
    dataset = adapter.dataset
    detector = adapter.load(weights)
    scores = {
        "val": evaluate(detector, adapter.val_set, dataset.classes),
        "test": evaluate(detector, test_set, dataset.classes),
    }
    for split in scores:
        scores[split]["mAP all"] = mean_ap(scores[split]["AP"], dataset.classes)
        scores[split]["mAP50 all"] = mean_ap(scores[split]["AP50"], dataset.classes)
    run_config = {
        "model": adapter.name,
        "model_md5": md5sum(weights),
        "train_config": adapter.config,
        "seed": config.SEED,
        "classes": dataset.classes,
        "split": {
            "train": image_names(dataset, adapter.train_set),
            "val": image_names(dataset, adapter.val_set),
            "test": image_names(dataset, test_set),
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "scores": scores,
    }
    config_path = weights.parent / "config.json"
    config_path.write_text(json.dumps(run_config, indent=1))

    run = f"fine-tuned/{adapter.name}/" + datetime.now(timezone.utc).strftime(
        "%m-%d-%Y/%H-%M-%S"
    )
    api = (
        HfApi()
    )  # needs a write token: HF_TOKEN in the environment, or huggingface_hub.login()
    api.upload_file(
        path_or_fileobj=str(weights),
        path_in_repo=f"{run}/model.pt",
        repo_id=config.HUB_REPO_ID,
    )
    api.upload_file(
        path_or_fileobj=str(config_path),
        path_in_repo=f"{run}/config.json",
        repo_id=config.HUB_REPO_ID,
    )
    print(
        f"Uploaded. Add to config.FINE_TUNED_RUNS: name {adapter.name}, run {run}, md5 {run_config['model_md5']}"
    )
    return run
