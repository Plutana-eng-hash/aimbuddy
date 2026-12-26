# AimBuddy Training Folder Guide

This folder contains the complete data, training, and NCNN export workflow used by AimBuddy.

The Fortnite fine-tuning path starts from `yolov8n.pt`; the default automatic build instead exports a generic COCO-person baseline (class 0) so the APK has a working detector before a licensed Fortnite dataset is supplied.

## Required Environment

- Python 3.10 to 3.12
- Windows 10 or 11 (64-bit)
- Installed dependencies from `requirements.txt`

Recommended hardware:

- CPU: 8+ cores
- RAM: 16 GB+
- Disk: 30 GB+ free
- GPU: NVIDIA with CUDA 12.1

Minimum supported hardware:

- CPU: 4 cores
- RAM: 8 GB
- Disk: 15 GB free
- GPU: optional

## Folder Structure

```text
training/
  config/
  dataset/
  outputs/
    reports/
    runs/
    export/
  raw_frames/
  scripts/
    01_setup_environment.bat
    02_extract_frames.bat
    03_validate_dataset.bat
    04_train_adaptive.bat
    05_train_manual.bat
    06_export_ncnn.bat
    07_run_full_pipeline.bat
    08_auto_label.bat          (teacher-driven auto-labelling)
    09_mine_negatives.bat      (empty-label samples to suppress FPs)
    10_active_learning.bat     (find frames worth labelling next)
    11_convert_onnx.bat        (turn an ONNX detector into the app's NCNN files)
  src/
  videos/
  requirements.txt
  yolov8n.pt
```

Python entrypoints auto-create missing required folders, including the output folders.

## Script Order

Run in this order when executing manually:

1. `scripts\01_setup_environment.bat` (creates `.venv`, installs deps, and ensures `yolov8n.pt`)
2. `scripts\02_extract_frames.bat` (optional if starting from videos)
3. `scripts\08_auto_label.bat` (optional but recommended - skip 90%+ of manual labelling)
4. `scripts\09_mine_negatives.bat` (optional - drop no-enemy frames in `raw_frames\negatives\` first)
5. `scripts\03_validate_dataset.bat`
6. `scripts\04_train_adaptive.bat` or `scripts\05_train_manual.bat`
7. `scripts\06_export_ncnn.bat`
8. `scripts\10_active_learning.bat` (after first training - surfaces frames worth labelling next)

One-command path:

```powershell
cd training
scripts\07_run_full_pipeline.bat
```

Pipeline flags (passed to `src/run_pipeline.py`):

- `--manual` or `--adaptive`
- `--skip-export`
- `--non-strict-preflight`
- `--config <path>`

Example:

```powershell
scripts\07_run_full_pipeline.bat --manual --skip-export
```

Preflight strictness behavior:

- `01_setup_environment.bat` uses non-strict preflight (`--non-strict`).
- `04_train_adaptive.bat` and `05_train_manual.bat` use strict preflight.
- `07_run_full_pipeline.bat` is strict by default, optional non-strict via `--non-strict-preflight`.

## Configuration

Config file: `training/config/config.ini`

- `[paths]`: model, dataset and output paths
- `[training]`: manual hyperparameters
- `[adaptive]`: dataset-size adaptive training rules
- `[export]`: NCNN export options

Adaptive dataset thresholds resolved in `src/training_config.py`:

- Small (`<300` train images): epochs around 260, batch constrained to 8-12
- Medium (`300 to <1200`): epochs around 180, batch constrained to 12-20
- Large (`>=1200`): epochs around 120, batch constrained to 16-32

Resolved values are written to `training/outputs/reports/selected_training_config.json`.

## Dataset Requirements

Required YOLO label format:

```text
class_id x_center y_center width height
```

Rules:

- values normalized to `[0,1]`
- class id must be `0`
- no cross-split leakage between train, valid, and test: the frames of one video stay in one split

Expected dataset paths:

- `training/dataset/data.yaml`
- `training/dataset/train/images`
- `training/dataset/train/labels`
- `training/dataset/valid/images`
- `training/dataset/valid/labels`
- `training/dataset/test/images`
- `training/dataset/test/labels`

## Output Paths

- Reports: `training/outputs/reports`
- Weights: `training/outputs/runs/detect/train/weights`
- Exported model: `training/outputs/export` (`model.param`, `model.bin` and `model.json`)

The export does not touch the app. Import the two NCNN files on the phone under Models, Import, or publish the model through the store (see `model/README.md`).

## Preflight and Error Reports

Preflight verifies Python version, CPU cores, RAM, disk space, and CUDA availability.

Review these files after each run:

- `training/outputs/reports/preflight_report.json`
- `training/outputs/reports/dataset_report.json`
- `training/outputs/reports/selected_training_config.json`
- `training/outputs/reports/pipeline_last_run.json`
- `training/outputs/reports/pipeline_last_run.log`

Model contract validation before export:

```powershell
cd training
python src\check_model_contract.py --weights outputs\runs\detect\train\weights\best.pt
```

## Troubleshooting

- NVIDIA GPU detected but no CUDA in torch: reinstall CUDA-enabled torch and verify Python 3.10 to 3.12.
- Validation errors: fix dataset labels before retraining.
- Export completes but the app says the detection model could not be loaded: check that `model.param` and `model.bin` come from the same export.

For end-to-end training context, see [docs/Training.md](../docs/Training.md).


## Fortnite-specific TFLite training

The repository now has a separate Fortnite player fine-tuning pipeline. It does not replace the existing NCNN workflow.

Read [FORTNITE_DATASETS.md](FORTNITE_DATASETS.md) before sourcing images. It lists public dataset leads, displayed licenses, Epic policy notes, annotation guidance, class-to-AimBuddy-role mapping and evaluation requirements.

Run it from GitHub Actions:

1. Open **Actions → Train Fortnite TFLite model → Run workflow**.
2. Supply an HTTPS ZIP URL for a YOLO dataset containing `data.yaml` and separate `train`, `valid/val`, and `test` image/label splits. For a private Roboflow URL containing an API key, use the `FORTNITE_DATASET_URL` Actions secret instead of a visible workflow input.
3. Confirm that you reviewed the dataset license and have rights to use the images and labels.
4. Select training epochs, training resolution and phone runtime resolution.

The workflow uses a CPU-only GitHub-hosted runner. On pushes it builds and validates a generic COCO-person YOLOv8n baseline; choose `training_mode=fortnite` to fine-tune from `yolov8n.pt` on a licensed Fortnite dataset, compare FP32 and INT8-weight / FP32-activation TFLite, and evaluate on the held-out test split.

The selected `fortnite-player.tflite` and `fortnite-player.json` are uploaded as an artifact. A successful training run automatically triggers **Build Signed Release APK**, which downloads that artifact and packages it into the APK. On first launch, AimBuddy checks the model's SHA-256 and byte count, then invokes the isolated native LiteRT 1.4.2 model checker before installing it. Existing active model selection is preserved.

Local entrypoints:

```bash
python training/src/prepare_fortnite_dataset.py --url "https://..." --destination training/dataset
python training/src/train_fortnite.py --data training/dataset/data.yaml --epochs 30 --imgsz 640 --fraction 0.25 --batch 4 --device cpu
python training/src/export_to_tflite_legacy.py --weights training/outputs/fortnite/best.pt --data training/dataset/data.yaml --roles training/outputs/fortnite/class_roles.json --size 416
```

### Why the workflow uses Ultralytics 8.4.82

AimBuddy currently uses LiteRT 1.4.2's legacy Interpreter C API and legacy GPU delegate. Ultralytics 8.4.83 and newer changed `format="tflite"` to the new `format="litert"` exporter. That new format changes input to NCHW `[1,3,S,S]`, returns raw output by default, and requires LiteRT 2.1.4 or newer. LiteRT 2.x no longer supports the legacy Interpreter GPU delegate.

The workflow therefore pins Ultralytics 8.4.82, the final version with the original ONNX → TensorFlow SavedModel → TFLite conversion. The baseline and YOLOv8 fine-tuned exports use NHWC `[1,S,S,3]` input and the raw YOLOv8 tensor `[1,84,A]` (80 COCO classes plus four box channels) or a dataset-specific equivalent. AimBuddy's decoder supports channel-first raw YOLO outputs; the model profile sets `endToEnd=false`. The export script deliberately chooses the INT8-weight / FP32-activation file and excludes the legacy converter's full-integer files, which can have severe box-coordinate quantization errors.

GitHub-hosted runners are CPU-only. The default 30 epochs and 25% training fraction are CPU-friendly starting points, not a guarantee of best accuracy. Increase the fraction and epochs for smaller datasets or when more runner time is available. Always test the resulting APK on the target phone and measure sustained latency, FPS, heat and accuracy on unseen matches.
