# Indoor-Object-Detection

Fine-tuned YOLO11 and Faster R-CNN detectors for the [TUT Indoor Object Detection dataset](https://zenodo.org/records/2654485): chair, clock, exit sign, fire extinguisher, printer, screen and trash bin.

The analysis lives in [`notebooks/object_detection.ipynb`](notebooks/object_detection.ipynb), with an HTML snapshot including all outputs in [`notebooks/object_detection.html`](notebooks/object_detection.html). The `indoor_object_detection` package holds the same code as importable modules, so it can be run without the notebook.

## Results

Fine-tuned for 10 epochs from COCO weights, scored with COCO-style mAP. Weights are on the Hugging Face Hub at [`skat00sh/tut-indoor-detection`](https://huggingface.co/skat00sh/tut-indoor-detection); the dataset zip is mirrored in the [dataset repo of the same name](https://huggingface.co/datasets/skat00sh/tut-indoor-detection).

| model | parameters | val mAP@[.5:.95] | val mAP@.5 | test mAP@[.5:.95] | test mAP@.5 |
|---|---|---|---|---|---|
| `fasterrcnn_ft` | 43.3M | **0.636** | **0.859** | **0.701** | **0.908** |
| `yolov11s_ft` | 9.4M | 0.618 | 0.831 | 0.633 | 0.832 |
| `yolov11n_ft` | 2.6M | 0.609 | 0.824 | 0.671 | 0.906 |
| `yolov11n_ft_100ep` | 2.6M | 0.615 | 0.839 | 0.638 | 0.814 |

The model was picked on validation mAP. The weakest class is screen: the dataset has few physical screens, and those in sequence 2 never appear in train. Per-class tables and the COCO-pretrained baselines are in the notebook.

## Install

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # runtime dependencies + the Colab CLI (dev group)
cp .env.example .env         # optional: set INDOOR_DATA_ROOT, HF_TOKEN
```

Data, checkpoints and Hub downloads go under `INDOOR_DATA_ROOT`, default `./data`. Add `--env-file .env` after `uv run` to pick up `.env`.

## Usage

```bash
uv run scripts/download.py                              # download and verify the dataset, print the split
uv run scripts/evaluate.py fasterrcnn_ft --split test   # score a fine-tuned model from the Hub
uv run scripts/train.py yolov11n --epochs 10            # fine-tune from COCO weights, print val and test AP
uv run scripts/visualize.py fasterrcnn_ft               # save example, good/bad and per-class plots to <data root>/plots
```

Every script takes `--data-root` and `--help`. `evaluate.py` takes any model in the results table. `train.py` takes `yolov11n`, `yolov11s` or `fasterrcnn`, and `--push` uploads the best weights and a `config.json` with the settings, split and scores to the Hub; it needs a write token in `HF_TOKEN`.

The scripts are thin wrappers around the package, which can also be imported directly:

| module | contents |
|---|---|
| `config` | seed, dataset URL and checksum, Hub runs, `data_config()` paths |
| `data` | download, `IndoorObjectDataset`, `split_dataset`, `load_splits()` |
| `models` | `YoloDetector`, `FasterRCNNDetector` behind one `Detector` interface |
| `evaluate` | inference, per-class AP, result tables |
| `train` | `YoloAdapter`, `FasterRCNNAdapter` |
| `hub` | `fetch_weights`, `push_run` |
| `viz` | box drawing, examples per class, good and bad predictions, one class's predictions |

### The split must not change

The Hub weights were trained on the split `split_dataset` produces: seed 68, 1653 train / 224 val / 246 test images, 90 frames dropped as gaps. It depends on the loading order in `IndoorObjectDataset` and on the block logic in `data.py`, both copied unchanged from the notebook. Changing either moves training frames into val or test for the published weights, and their scores stop meaning anything.

## Running on a Colab GPU

The `Makefile` drives a Colab runtime through the [Colab CLI](https://github.com/googlecolab/google-colab-cli). Sign in once with `uv run colab sessions`.

```bash
make colab-up                                                 # new session "indoor" on an L4 (SESSION=..., GPU=T4 to change)
make colab-push                                               # upload and install the current code and scripts
make colab-script SCRIPT=evaluate ARGS="fasterrcnn_ft --split test"
make colab-script SCRIPT=train ARGS="fasterrcnn --epochs 10"
make colab-run FILE=my_script.py                              # any other local script; it can `import indoor_object_detection`
make colab-down                                               # stop the session
```

Run `make colab-push` again after changing code. Scripts run in `/content`, so the default data root is `/content/data`. A script that fails makes `make` fail.

Verified on a Colab L4: the split reproduces the notebook's exactly, `scripts/evaluate.py fasterrcnn_ft` reproduces the notebook's val mAP (0.636 / 0.859), and both adapters complete a one-epoch training run.

## What I'd do next

- **Tests.** A regression test that the split stays at seed 68 with the same image lists, and an AP test on a tiny fixture.
- **Full training check.** Only one-epoch smoke runs were done after the port. Re-train for 10 epochs and compare with the Hub scores. `push_run` has not been exercised.
- **Other GPU targets.** A Modal app for scripted runs with the HF token from Modal secrets, and generic SSH targets in the `Makefile`.
- **Configuration and logging.** Dataclasses instead of dicts, `logging` instead of `print`.
- **Prediction.** A function to run a model on an image or a folder.
- **Thin the notebook** to import the package instead of defining everything itself.
- **CI** running formatting checks and the tests.
- **Screen class.** More screen data, or a split that guarantees screens from every sequence in train.
