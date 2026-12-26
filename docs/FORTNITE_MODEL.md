# Fortnite player detection for AimBuddy

AimBuddy now has a training-to-APK pipeline for a Fortnite-specific YOLOv8 player detector. It builds from a dataset supplied to GitHub Actions; the model is not described as Fortnite-trained until that training workflow actually completes.

## Research and image sources

See [training/FORTNITE_DATASETS.md](../training/FORTNITE_DATASETS.md) for:
- Public Roboflow dataset leads and their displayed image counts/licenses.
- Epic Games fan-content and Terms of Service cautions.
- Recommended gameplay screenshot coverage and annotation classes.
- Train/validation/test splitting and model evaluation criteria.

The repo does not copy or redistribute third-party Fortnite screenshots. The workflow requires the dataset owner to confirm rights before downloading and training.

## Training-to-APK flow

1. Supply a YOLO-format dataset ZIP with `data.yaml` and separate train, validation and test splits.
2. GitHub Actions safely downloads/extracts the archive and validates labels and class IDs.
3. The compact YOLOv8n architecture is fine-tuned with the high-detail profile: 100 epochs by default, the full training split, and 768-pixel training resolution. The profile emphasizes small/distant player detail with bounded color, scale, translation, mosaic and mixup augmentation; the model remains nano-sized for mobile inference.
4. FP32 and INT8-weight / FP32-activation TFLite candidates are exported at 320, 416 or 512 phone input size (512 by default). The export compares actual held-out metrics and selects the smallest variant within 0.015 mAP50–95 of FP32.
5. The LiteRT 1.4.0 Python interpreter (close to the app's Android 1.4.2 runtime) checks the actual input/output tensor layout, invokes the model on a real test image and evaluates it on the held-out test split.
6. The smallest model within 0.015 mAP50–95 of FP32 is uploaded with a manifest and SHA-256.
7. The workflow uploads the validated model, manifest, comparison report, checksum and training checkpoint as an Actions artifact. A model is not described as Fortnite-trained until this dataset-specific workflow succeeds.
8. On first launch, AimBuddy verifies the file's byte count and SHA-256, then runs its isolated native model checker before installing the model. Existing active model selection is preserved.

## Why the workflow uses the older TFLite converter

The current app bundles LiteRT 1.4.2 and uses the legacy Interpreter C API plus the legacy GPU delegate. Ultralytics 8.4.83 and newer changed `format="tflite"` to the new `format="litert"` converter. That format changes the input to NCHW `[1,3,S,S]`, returns raw predictions by default and requires LiteRT 2.1.4 or newer. LiteRT 2.x no longer supports the legacy Interpreter GPU delegate.

To preserve the working runtime and its existing GPU path, this training workflow pins Ultralytics 8.4.82, the last release with the original ONNX → TensorFlow SavedModel → TFLite converter. The resulting YOLOv8 detection model uses NHWC `[1,S,S,3]` input and end-to-end `[1,300,6]` output, matching AimBuddy's existing TFLite input writer and end-to-end decoder. The profile sets `endToEnd=true`.

The old export's `quantize=8` option produces several files. The pipeline selects only the INT8-weight / FP32-activation `*_int8.tflite` model, and excludes the full-integer files. Ultralytics' published comparison found severe box-coordinate errors in those full-integer files for YOLOv8. The quantized candidate is deployed only when its held-out mAP50–95 is within 0.015 of FP32.

## Fortnite-specific dataset plan

A useful first target is 2,000–5,000 distinct, well-labelled frames. Cover distant and close players, movement, builds/occlusion, lighting, maps, different outfits, camera FOVs, crowds and negative frames. Split by whole match or recording session so adjacent frames cannot leak into test.

| AimBuddy role | Example classes |
|---|---|
| body | enemy_player, player, players, person, human, enemy, opponent, body, bot, skin |
| head | enemy_head, head, helmet |
| ignore | teammate, team, friendly, friend, ally, own_character, self, loot, weapon, chest, vehicle |

A generic one-class player detector finds visible players; it cannot infer enemy/team identity if the image provides no visual cue to distinguish them.

## Training improvements

The `high-detail` preset uses 768-pixel training images, 100 epochs by default, all available training images, AdamW with cosine decay and warmup, and a slightly stronger box-regression loss. Augmentation is designed to vary color, scale, position and multi-image context without extreme geometric warping. Validation and test images are never used for training. The training workflow also saves `training-report.json` with the selected preset, requested training budget, class mapping, and split counts.

These settings improve the training recipe, not the evidence quality of an unreviewed dataset. Clean labels, independent match/session splits, small-player examples and hard negatives remain the largest determinants of real-world accuracy.

## Runtime-size choices

| Input | Expected trade-off |
|---:|---|
| 320 px | Fastest starting point; can miss very distant players |
| 416 px | Middle ground |
| 512 px | More detail for small targets, with more compute and memory |

Start at 416 as a balance between distant-player detail and mobile compute. Drop to 320 if sustained latency is too high; try 512 only if the S23 maintains acceptable FPS. These are recommendations, not measured S23 performance claims. Test the APK on the actual phone and measure sustained latency, FPS, heat and battery.

## Important limitations

- Public dataset license labels do not automatically prove the uploader owns all Fortnite screenshots or can sublicense Epic's IP.
- Epic's Terms of Service explicitly prohibit using, developing, marketing, distributing or supporting cheats, and prohibit bot software that automates use of its games. A detector that only labels recorded frames is different from using detections to steer aim during live Fortnite; that full detector-plus-control behavior could be treated as a cheat. Do not use or distribute live-game automation unless Epic permits it. Epic's Terms contain a narrow carve-out for programs that solely generate tags to classify visual input, but that does not establish permission for the complete aim-control app. The Fan Content Policy is limited to personal, non-commercial fan content, requires a disclaimer and restricts links to cheat/hack sites.
- GitHub-hosted training runners are CPU-only. Longer runs and larger datasets take more time.
- A successful desktop export is not proof of real-time phone performance. The app's native LiteRT 1.4.2 checker is the final compatibility gate when the APK first installs the model.

## Sources

- [Ultralytics legacy TFLite export comparison (8.4.82 vs current LiteRT)](https://docs.ultralytics.com/integrations/tflite)
- [Ultralytics LiteRT export documentation](https://docs.ultralytics.com/integrations/litert)
- [Google LiteRT Android runtime and migration](https://developers.google.com/edge/litert/migration)
- [Qualcomm YOLOv8 model card](https://huggingface.co/qualcomm/YOLOv8-Detection)


## Qualcomm YOLOv8 model reference

The Qualcomm Hugging Face repository publishes a YOLOv8-N detector at 640×640 and labels the repository AGPL-3.0. Its README says pre-exported model assets cannot be redistributed from that repository because of licensing restrictions; therefore this project does not copy Qualcomm's pre-exported `.tflite` into the APK. A TFLite graph is also an inference artifact, not a training checkpoint: the Fortnite workflow fine-tunes the matching public YOLOv8n architecture from its upstream PyTorch checkpoint, then exports and validates a new model for AimBuddy's LiteRT 1.4.2 runtime. The default on-push artifact is explicitly marked as a generic COCO-person baseline until a licensed Fortnite dataset is supplied and the Fortnite fine-tune workflow is run.

Reference: [Qualcomm YOLOv8-Detection model card](https://huggingface.co/qualcomm/YOLOv8-Detection), [Qualcomm AI Hub YOLOv8-Detection](https://aihub.qualcomm.com/compute/models/yolov8_det).
