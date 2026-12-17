import hashlib
import random
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import Dataset, Subset
from tqdm.auto import tqdm

from . import config


def md5sum(path, chunk_size=2**20):
    """MD5 of the file at `path`, read in 1 MB chunks."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_data(
    url, zip_path, extract_dir, dataset_root, expected_size, expected_md5
):
    """Make sure the zip at `url` is extracted to `extract_dir` and `dataset_root` exists.

    1. If an earlier run fully extracted this zip (a marker file in `extract_dir` holds its MD5), do nothing.
    2. Otherwise reuse `zip_path` if it has `expected_size` bytes and `expected_md5`, or download it and check both.
    3. Extract, then write the marker. An interrupted extraction leaves no marker, so the next run extracts again.
    """
    zip_path, extract_dir, dataset_root = (
        Path(zip_path),
        Path(extract_dir),
        Path(dataset_root),
    )
    marker = extract_dir / ".extracted_md5"
    if (
        dataset_root.is_dir()
        and marker.exists()
        and marker.read_text().strip() == expected_md5
    ):
        print(
            f"Dataset already extracted, skipping download and extraction: {dataset_root}"
        )
        return
    if (
        zip_path.exists()
        and zip_path.stat().st_size == expected_size
        and md5sum(zip_path) == expected_md5
    ):
        print("Zip already downloaded and verified, skipping download")
    else:
        if zip_path.exists():  # e.g. a download that was cut off or corrupted
            print(
                f"Zip at {zip_path} has the wrong size or MD5: deleting and re-downloading"
            )
            zip_path.unlink()
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with tqdm(
            total=expected_size, unit="B", unit_scale=True, desc="Downloading"
        ) as bar:

            def show_progress(
                blocks_done, block_size, total_size
            ):  # urlretrieve calls this after every block
                bar.n = min(blocks_done * block_size, expected_size)
                bar.refresh()

            urllib.request.urlretrieve(
                url, zip_path, reporthook=show_progress
            )  # no browser User-Agent: Zenodo answers it with 403
        if zip_path.stat().st_size != expected_size:
            raise RuntimeError(
                f"Downloaded {zip_path.stat().st_size} bytes, expected {expected_size}"
            )
        if (md5 := md5sum(zip_path)) != expected_md5:
            raise RuntimeError(f"Downloaded zip has MD5 {md5}, expected {expected_md5}")
    marker.unlink(missing_ok=True)
    zipfile.ZipFile(zip_path).extractall(extract_dir)
    if not dataset_root.is_dir():
        raise RuntimeError(
            f"Extracted {zip_path}, but {dataset_root} does not exist: check the folder name"
        )
    marker.write_text(expected_md5)
    print(f"Zip file:     {zip_path.resolve()} (size and MD5 verified)")
    print(f"Extracted to: {dataset_root}")


def download_data_from_hf(
    repo_id, url, zip_path, extract_dir, dataset_root, expected_size, expected_md5
):
    """Like download_data, but gets the zip from the Hugging Face dataset repo `repo_id` instead of Zenodo.
    The download resumes if it is cut off; download_data then checks the zip's size and MD5 and extracts it.
    `url` (Zenodo) is only used by download_data if the Hub copy fails its checks."""
    zip_path = Path(zip_path)
    hf_hub_download(
        repo_id, zip_path.name, repo_type="dataset", local_dir=zip_path.parent
    )
    download_data(url, zip_path, extract_dir, dataset_root, expected_size, expected_md5)


class IndoorObjectDataset(Dataset):
    """Returns (image, target): image is a (3, H, W) float tensor in [0, 1],
    target is {"boxes": (N, 4) xyxy pixels, "labels": (N,) indices into self.classes}.
    """

    def __init__(self, root):
        root = Path(root)
        self.samples = []  # (image_path, boxes, class_names)
        for xml_file in sorted((root / "annotation").glob("annotation_s*.xml")):
            image_dir = (
                root / f"sequence_{xml_file.stem[-1]}"
            )  # annotation_s3.xml -> sequence_3/
            for img in ET.parse(xml_file).getroot().iter("image"):
                boxes, names = [], []
                for box in img.iter("box"):
                    x, y = int(box.get("left")), int(box.get("top"))
                    boxes.append(
                        [x, y, x + int(box.get("width")), y + int(box.get("height"))]
                    )
                    names.append(box.find("label").text)
                self.samples.append((image_dir / img.get("file"), boxes, names))
        self.classes = sorted({name for _, _, names in self.samples for name in names})

    def frame_id(self, idx):
        """(sequence number, frame number) of image `idx`, read from its file name: frame_s3_0017.jpg -> (3, 17)."""
        match = re.match(r"frame_s(\d+)_(\d+)", self.samples[idx][0].stem)
        sequence, frame = match.groups()
        return int(sequence), int(frame)

    def images_per_class(self, indices=None):
        """{class name: number of images containing it}, over all images or only those at `indices`."""
        indices = range(len(self.samples)) if indices is None else indices
        return Counter(
            name for i in indices for name in set(self.samples[i][2])
        )  # set: an image counts once per class

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, boxes, names = self.samples[idx]
        image = (
            torch.from_numpy(np.array(Image.open(path).convert("RGB")))
            .permute(2, 0, 1)
            .float()
            / 255
        )
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(
                [self.classes.index(n) for n in names], dtype=torch.int64
            ),
        }
        return image, target


def make_blocks(dataset, block_size):
    """{(sequence, block number): dataset indices}: each sequence cut into blocks of `block_size` consecutive frames."""
    blocks = defaultdict(list)
    for i in range(len(dataset)):
        sequence, frame = dataset.frame_id(i)
        block = (
            frame - 1
        ) // block_size  # frames 1-75 are block 0, frames 76-150 block 1, and so on
        blocks[(sequence, block)].append(i)
    return blocks


def assign_blocks(blocks, seed, ratios, n_images):
    """{dataset index: split name}. The blocks are shuffled with `seed`; test, then val, take blocks until they
    hold their share of the images, and every remaining block goes to train."""
    keys = list(blocks)
    random.Random(seed).shuffle(keys)
    split_of = {}
    sizes = {"train": 0, "val": 0, "test": 0}
    for key in keys:
        if sizes["test"] < ratios[2] * n_images:
            name = "test"
        elif sizes["val"] < ratios[1] * n_images:
            name = "val"
        else:
            name = "train"
        sizes[name] += len(blocks[key])
        for i in blocks[key]:
            split_of[i] = name
    return split_of


def drop_gap_frames(dataset, split_of, gap):
    """{split name: dataset indices}, leaving out each frame that has a frame of a later split (in the order train,
    val, test) within `gap` frames: train frames next to val or test frames, and val frames next to test frames.
    """
    rank = {"train": 0, "val": 1, "test": 2}
    rank_at = {dataset.frame_id(i): rank[name] for i, name in split_of.items()}
    splits = {"train": [], "val": [], "test": []}
    for i, name in split_of.items():
        sequence, frame = dataset.frame_id(i)
        neighbours = [(sequence, f) for f in range(frame - gap, frame + gap + 1)]
        if all(
            rank_at.get(n, -1) <= rank[name] for n in neighbours
        ):  # -1: no frame there
            splits[name].append(i)
    return splits


def is_balanced(dataset, splits, ratios, tolerance):
    """True if every split holds at least `tolerance` x its share of the images of every class,
    e.g. test needs at least 0.5 x 10% of all printer images."""
    counts = {name: dataset.images_per_class(idx) for name, idx in splits.items()}
    for name, share in zip(["train", "val", "test"], ratios):
        for c in dataset.classes:
            total = counts["train"][c] + counts["val"][c] + counts["test"][c]
            if counts[name][c] < tolerance * share * total:
                return False
    return True


def split_dataset(
    dataset, ratios=(0.8, 0.1, 0.1), block_size=75, gap=10, tolerance=0.5, max_seeds=100
):
    """Split into train/val/test index lists without leaking near-duplicate video frames.
    Seeds 0, 1, 2, ... are tried until one gives a split in which every class is represented in every split.
    """
    blocks = make_blocks(dataset, block_size)
    for seed in range(max_seeds):
        split_of = assign_blocks(blocks, seed, ratios, len(dataset))
        splits = drop_gap_frames(dataset, split_of, gap)
        if is_balanced(dataset, splits, ratios, tolerance):
            kept = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
            print(
                f"seed {seed}: {len(dataset) - kept} frames dropped as gaps, {kept} kept"
            )
            for name, idx in splits.items():
                counts = dataset.images_per_class(idx)
                per_class = ", ".join(f"{c}={counts[c]}" for c in dataset.classes)
                percent = round(100 * len(idx) / kept)
                print(f"{name}: {len(idx)} images ({percent}%) | {per_class}")
            return splits["train"], splits["val"], splits["test"]
    raise RuntimeError(
        "No seed balanced the classes: try a smaller block_size or tolerance"
    )


def load_splits(root=None):
    """Download the dataset if needed, then return (dataset, train_set, val_set, test_set, paths).
    root: data folder, default $INDOOR_DATA_ROOT, else ./data (see config.data_config)."""
    paths = config.data_config(root)
    download_data_from_hf(
        config.HUB_REPO_ID,
        config.DATASET_URL,
        paths["zip_path"],
        paths["data_dir"],
        paths["dataset_root"],
        config.DATASET_SIZE_BYTES,
        config.DATASET_MD5,
    )
    dataset = IndoorObjectDataset(paths["dataset_root"])
    train_idx, val_idx, test_idx = split_dataset(dataset)
    return (
        dataset,
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        Subset(dataset, test_idx),
        paths,
    )
