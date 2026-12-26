# Fortnite training data: sources, image collection and licensing

This is a research shortlist and a repeatable training route, not a blanket statement that every uploader owns every image. A dataset's displayed CC BY or MIT label does not automatically grant rights to Fortnite game artwork, character designs, or screenshots. Check the dataset page, version, attribution requirements, uploader rights, and Epic's current policies before using it. The training workflow therefore requires an explicit rights confirmation and never scrapes or bundles third-party images automatically.

## Public dataset leads

The following pages currently expose Fortnite player/object-detection datasets. Counts and licenses can change; re-check the live version before downloading.

| Dataset | Reported images | Displayed license | Notes |
|---|---:|---|---|
| [Fortnite Player Detection — Fortnite Player Detection](https://universe.roboflow.com/fortnite-player-detection-2dqrw/fortnite-player-detection-ezmk0) | 496 | CC BY 4.0 | One class; useful as an initial player-box source. |
| [Fortnite Player Detection — Yolo](https://universe.roboflow.com/yolo-1j5r7/fortnite-player-detection-hpiac-duneo) | 1,884 | MIT | One class; inspect annotation quality and provenance. |
| [Fortnite Player — RagedStudio](https://universe.roboflow.com/ragedstudio/fortnite-player) | 175 | CC BY 4.0 | One class named Players in the model preview. |
| [Fortnite Player Detection — y4qe3n](https://universe.roboflow.com/y4qe3n/fortnite-player-detection-g42ld) | 94 | CC BY 4.0 | Small set; not sufficient alone for a robust detector. |
| [Fortnite Player Detection — wwasd mirror](https://universe.roboflow.com/wwasd-znwwq/fortnite-player-detection-ezmk0-nkigx) | 496 | CC BY 4.0 | Appears to mirror the 496-image dataset above; do not count both as independent data. |

Sources: Roboflow dataset pages linked in the table. The 1,884-image page is a candidate, not a verified redistribution grant for Epic-owned game imagery.

### Image sources and rights

- Prefer screenshots from gameplay you personally recorded and are entitled to use. Keep the original capture and a record of where it came from.
- Roboflow dataset pages can be exported in YOLO format. Use the page's Download Dataset / Export Version workflow and select a YOLO detection format. The resulting ZIP should contain `data.yaml`, images, and YOLO text labels for `train`, `valid`, and `test`.
- Do not scrape YouTube/Twitch videos, Fortnite websites, social media, or image search results to build a training corpus without permission and a clear license.
- Epic's Fan Content Policy limits its permission to personal, non-commercial fan content and requires a disclaimer. Epic's Terms also discuss machine-learning training input and distinguish systems that solely classify visual input. Read the current terms and obtain legal advice if the project or its use is commercial or unclear.
- Dataset license labels apply to the dataset contributor's material only to the extent that contributor had rights to grant them. They do not supersede third-party copyright or trademark rights.

Relevant policies:
- [Epic Games Fan Content Policy](https://legal.epicgames.com/epicgames/fan-art-policy)
- [Epic Games Terms of Service](https://legal.epicgames.com/epicgames/tos)
- [Roboflow dataset versions and exports](https://docs.roboflow.com/datasets/versions/dataset-versions)

## What images a good Fortnite detector needs

A few hundred nearly identical screenshots will overfit. Aim for varied matches and recording sessions. A useful first target is 2,000–5,000 genuinely distinct, correctly labelled frames; more helps only when the labels and coverage remain good.

| Coverage group | What to capture | Why |
|---|---|---|
| Player scale | Very distant, distant, medium, close and partially off-screen players | Prevents only detecting large nearby bodies |
| Pose and motion | Standing, running, crouching, jumping, sliding, gliding, swimming, falling | Handles different silhouettes |
| Occlusion | Behind builds, windows, foliage, props, vehicles and other players | Reduces missed partial players |
| Scene conditions | Bright daylight, dusk, night, storm, shadows, effects, different biomes | Generalizes across lighting and maps |
| Appearance | Different outfits, body proportions, accessories and animations | Avoids learning a few skins |
| Camera | Different FOVs, aspect ratios, capture resolutions, zoom and spectator views | Handles different devices and capture paths |
| Negatives | Empty scenes, lobby, menus, HUD-only, distant non-player objects, loot and vehicles | Measures and reduces false positives |
| Crowds | Several players close together, overlapping and crossing | Tests box separation and duplicate suppression |

Record the match/session ID and split by whole match or recording session. Do not place adjacent frames from one clip in both train and test; that inflates validation scores. Deduplicate near-identical frames with perceptual hashes before labelling.

## Annotation contract

Use tight boxes around visible player bodies. Do not label a skin, weapon, backpack, or shadow as a separate player. Mark heavily occluded players consistently; if a player is too ambiguous to label, omit it rather than invent a box.

Suggested class mapping (class order in `data.yaml` determines the AimBuddy role list):

| Class name examples | AimBuddy role | Meaning |
|---|---|---|
| `enemy_player`, `player`, `players`, `enemy`, `opponent` | `body` | Main tracked player box |
| `enemy_head`, `head`, `helmet` | `head` | Optional head box for a more precise aim point |
| `teammate`, `team`, `friendly`, `own_character`, `self` | `ignore` | Context that must not be targeted |
| `loot`, `weapon`, `chest`, `vehicle`, `supply` | `ignore` | Non-player objects |

The training script preserves all dataset classes and creates the role list in the same order. Unknown classes are ignored by AimBuddy. At least one body class is required. A detector cannot reliably infer enemy/team identity when the image contains no visual cue that distinguishes them; a generic one-class player dataset detects all visible players.

## Train and export from GitHub Actions

Run **Actions → Train Fortnite TFLite model → Run workflow**.

1. Paste an HTTPS ZIP download URL for the YOLO dataset export, or add a repository Actions secret named `FORTNITE_DATASET_URL` (recommended for private Roboflow URLs containing an API key).
2. Confirm you reviewed the license and have rights to use the images and labels.
3. Choose training epochs, training size and phone runtime size.
4. The workflow safely extracts the archive (2 GiB download / 8 GiB expanded limits), validates all three splits and labels, and fine-tunes YOLO26n.
5. It exports FP32, weight-only INT8 (W8A32), and calibrated INT8 legacy-compatible TFLite variants.
6. Each model is checked with the LiteRT interpreter for the exact input/output shapes and a real image inference, then evaluated on the held-out test split.
7. The smallest model within 0.015 mAP50–95 of the FP32 baseline is selected. The validated model artifact triggers the signed APK workflow, which packages the TFLite file and manifest into the APK.
8. The app verifies the file size and SHA-256, then runs its isolated native LiteRT check before installing the bundled model. Existing model selection is preserved.

GitHub-hosted runners are CPU-only in this workflow. Training time depends on dataset size and selected epochs; the 60-epoch default is a practical starting point, not a promise of state-of-the-art accuracy. For larger datasets, a GPU runner can train faster, but it must be configured separately.

## Why this export is compatible with AimBuddy

The project uses Ultralytics' current `format="litert"` export, not the deprecated legacy TFLite converter. The exporter creates a single LiteRT `.tflite` model with NCHW RGB float input. The app's TFLite input writer supports `[1, 3, S, S]`, and its raw YOLO decoder supports channels-first outputs `[1, 4 + classes, anchors]`. The export intentionally leaves NMS outside the model (`nms=None`) because AimBuddy already applies its own class-role filtering and NMS.

| Variant | Quantization | Calibration | Expected app tensor I/O | Trade-off |
|---|---|---|---|---|
| FP32 | Full precision | None | FP32 NCHW input; FP32 raw detection output | Accuracy reference; usually largest |
| W8A32 | INT8 weights, FP32 activations | None | FP32 NCHW input; FP32 raw detection output | Smaller weights with less accuracy risk |
| INT8 | INT8 weights and activations | Held-out validation images | FP32 graph input/output in current legacy TFLite export | Potentially smaller/faster; validate accuracy carefully |

The export is pinned to Ultralytics 8.4.215 in the workflow because the current LiteRT API and tensor layout differ from older `format="tflite"` exports. The Android runtime reads tensor dimensions rather than assuming tensor names.

## Evaluation checklist

| Metric | Acceptance question |
|---|---|
| mAP50–95 | Does localization quality hold up on unseen matches? |
| Recall | Are small and partially occluded players missed? |
| Precision | Are builds, loot, shadows and effects mistaken for players? |
| False positives per minute | How often does the detector highlight a non-player in actual gameplay? |
| Per-size recall | Does it still detect distant players? |
| Per-condition recall | Does it work in low light, storm effects and crowded scenes? |
| Model load and tensor check | Does AimBuddy accept the exact TFLite file? |
| Sustained on-device latency/FPS | Does it stay responsive and cool after several minutes? |

A desktop GitHub Actions benchmark is not a substitute for measuring the actual APK on the Samsung S23. The phone test should record the selected LiteRT backend, input size, median and 95th-percentile inference time, end-to-end frame latency, FPS, thermal throttling and battery use. Compare 320, 416 and 512 on the same held-out clips before choosing a larger runtime size.
