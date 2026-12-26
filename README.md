# YYUmich
About Few-Shot Learning
# Domain-Generalized X-Ray Anomaly Detection

Training, few-shot fine-tuning and evaluation scripts for the paper *Domain-Generalized X-Ray Anomaly Detection via Multi-Source Pretraining and Few-Shot Fine-Tuning*. The scripts wrap [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) to detect foreign objects in X-ray images of food and industrial products.

## Files

| File | Purpose |
|---|---|
| `train_and_evaluate.py` | Train a YOLO model on the source datasets (`yool.yaml`), then evaluate the best checkpoint |
| `train_and_evaluate1.py` | Fine-tune an existing `best.pt` on the target dataset (`yool1.yaml`), then evaluate it |
| `run_yolo.py` | Launcher that installs missing packages and calls `train_and_evaluate.py`; use it for evaluation only (see [Known limitations](#known-limitations)) |
| `compare_results.py` | Collect all result files into one Excel table |

## Installation

Use Python 3 and, for training, a CUDA-capable GPU.

```bash
pip install ultralytics pandas openpyxl "numpy<2.4"
```

NumPy must be older than 2.4. With newer versions the evaluation step stops at the F1 score, before the result file is written.

## Setup

**1. Dataset configuration.** Create one YAML file per experiment in the Ultralytics format. For example:

```yaml
path: /path/to/dataset
train:
  - sausage_a/images/train
  - graphite_powder/images/train
val:
  - duck_neck/images/val
names:
  0: foreign
```

Folder and class names here are placeholders. Labels must be in YOLO format, with a single class.

- **Leave-one-dataset-out:** list the seven source datasets under `train`. During training, `val` is used for early stopping and for choosing the best checkpoint, so it should hold source-domain validation images. To test on the unseen dataset, point `val` to it and run the evaluation-only command below.
- **Few-shot fine-tuning:** list the few labeled target images under `train`.

**2. Paths in the scripts.** The YAML paths are hard-coded. Replace them with your own:

| Script | What to change |
|---|---|
| `train_and_evaluate.py` | Path to `yool.yaml`, in `train_model()` and `evaluate_model()` |
| `train_and_evaluate1.py` | Path to `yool1.yaml`, in `train_model()` and `evaluate_model()`, and the default of `--model` |

**3. Pretrained weights.** Put the weight file, such as `yolo11l.pt`, in the same folder as the scripts.

## Usage

Run all commands from the folder that contains the scripts.

### Train on the source datasets

```bash
python train_and_evaluate.py --model yolo11l.pt --output-name yolo11l_source
```

The best checkpoint is saved to `runs/detect/yolo11l_source/weights/best.pt`, or to the location printed at the end of training.

### Evaluate without training

```bash
python train_and_evaluate.py --no-train --weights runs/detect/yolo11l_source/weights/best.pt
```

Evaluation uses the `val` entry of `yool.yaml`.

### Fine-tune on a new product

```bash
python train_and_evaluate1.py \
  --model runs/detect/yolo11l_source/weights/best.pt \
  --epochs 1 \
  --output-name yolo11lft_target
```

The paper fine-tunes for one epoch. The script default is 100, so set `--epochs 1` explicitly.

### Compare results

```bash
python compare_results.py --results-dir ../results --output model_comparison.xlsx
```

## Options

Both training scripts accept the same options:

| Option | Default | Description |
|---|---|---|
| `--model` | `n` / path to a `best.pt` | Path to an existing `.pt` file |
| `--epochs` | `100` | Maximum number of epochs |
| `--batch` | `16` | Batch size |
| `--imgsz` | `640` | Input image size |
| `--patience` | `50` | Early-stopping patience, in epochs |
| `--device` | `0` | GPU index, or `cpu` |
| `--workers` | `8` | Data-loading workers |
| `--output-name` | generated | Name of the run and of the result file |
| `--save-dir` | `../results` | Folder for the JSON result files |
| `--weights` | none | Checkpoint to evaluate; if the file exists, training is skipped |
| `--no-train` | off | Skip training; requires `--weights` |

## Output

Each evaluation writes `<output-name>_results_<timestamp>.json` to `--save-dir`:

| Key | Column in the Excel table | Meaning |
|---|---|---|
| `mAP50` | AP@0.5 | Average precision at IoU 0.5 |
| `mAP50-95` | AP@0.5-0.95 | Average precision averaged over IoU 0.5 to 0.95 |
| `precision` | Precision | Mean precision |
| `recall` | Recall (AR@0.5) | Mean recall reported by Ultralytics; this is not the COCO average recall |
| `f1_score` | F1 Score | F1 score |

`compare_results.py` reads the model and dataset from the file name. The model is the text before the first underscore. The dataset is recognized only if the name contains `frozenVegetable` or `duanyabo` (duck neck) between underscores, for example `--output-name yolo11l_frozenVegetable`. Other datasets appear as `unknown` until they are added to the list in `load_results()`.

## Known limitations

- **Fine-tuning evaluation:** according to the comments in `train_and_evaluate1.py`, the `val` set in `yool1.yaml` merges the training and validation images. Scores from that configuration include images seen during fine-tuning. For an independent result, point `val` to images used for neither training nor checkpoint selection.
- **`run_yolo.py` cannot start training:** it passes a model size such as `n`, but `train_and_evaluate.py` expects a file path and exits. Evaluation with `--no-train --weights <file>` works.
- **Weights in another folder:** when `--model` contains a folder, also set `--output-name`. Otherwise the generated file name contains a slash and saving fails.
- **Single class only:** saving the F1 score fails for datasets with more than one class.
