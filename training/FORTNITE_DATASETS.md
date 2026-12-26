# Fortnite training data: sources, images, labels and licenses

This is a research shortlist and a repeatable training route, not a blanket statement that every uploader owns every image. A dataset's displayed CC BY or MIT label does not automatically grant rights to Fortnite game artwork, character designs or screenshots. Check the dataset version, attribution requirements, uploader rights and Epic's current policies before using it. The training workflow requires explicit confirmation and never scrapes or bundles third-party images automatically.

## Public dataset leads

Roboflow's current Fortnite object-detection search returns hundreds of results, but many are duplicated, merged, unrelated to player detection, or have no visible license. The most useful leads found in this research are below. Counts and licenses can change; re-check the exact version before downloading.

| Dataset | Reported images | Displayed license | Assessment |
|---|---:|---|---|
| [fortnite — gh2stware x aimhub](https://universe.roboflow.com/gh2stware-x-aimhub/fortnite-z7hzn) | 9,835 on dataset page; model page references 23,611 | CC BY 4.0 | Strong candidate to inspect first. One class, published model reports mAP50 87.6%, precision 95.4%, recall 82.8%; those are the uploader's model metrics, not independent validation. The class name is a skin-detector label, so confirm it is actually a player box before training. |
| [FortniteEnemyDetection — ML Aimbot](https://universe.roboflow.com/ml-aimbot/fortniteenemydetection) | 3,162 on page; model info references 5,987 for version 2 | CC BY 4.0 | Useful class structure: head, person, Fortnite, Enemy and Players. Check version-specific counts and whether boxes consistently represent visible players. |
| [Fortnite Aim Trainer — fe](https://universe.roboflow.com/fe-lfdlp/fortnite-aim-trainer) | 66,691 | CC BY 4.0 | Largest candidate found. It has 36 classes; its published model reports only 22.1% mAP50, 42.7% precision and 25.5% recall. Treat as noisy/imbalanced until audited; do not blindly train on all 66k. |
| [Fortnite Player Detection — Yolo](https://universe.roboflow.com/yolo-1j5r7/fortnite-player-detection-hpiac-duneo) | 1,884 | MIT | One-class player candidate; inspect provenance and annotation quality. |
| [Fortnite Player Detection — Fortnite Player Detection](https://universe.roboflow.com/fortnite-player-detection-2dqrw/fortnite-player-detection-ezmk0) | 496 | CC BY 4.0 | Small starter set. |
| [Fortnite Player — RagedStudio](https://universe.roboflow.com/ragedstudio/fortnite-player) | 175 | CC BY 4.0 | Small supplementary set. |
| [Fortnite Player Detection — y4qe3n](https://universe.roboflow.com/y4qe3n/fortnite-player-detection-g42ld) | 94 | CC BY 4.0 | Small reference set; not enough alone. |
| [fortnite — version 4 by fortnite-yxj5s](https://universe.roboflow.com/fortnite-yxj5s/fortnite-d3kzv/dataset/4) | 1,884 (v4); later versions show 958 and 3,269 | Not surfaced on the inspected page | Dataset split is 1,735 train / 100 validation / 49 test. Use only after checking the current license; its tiny test split is weak for model selection. |

### Larger leads with no license confirmed

These appear in Roboflow's Fortnite search results, but the inspected pages did not expose a clear dataset license. They are leads to investigate, not approved training sources:

| Dataset/workspace shown in search | Reported images | Caution |
|---|---:|---|
| [Fornite AI — Michael Rollf](https://universe.roboflow.com/michael-rollf-yy5y6) | 6,850 | Workspace page; license and project provenance not confirmed. |
| [F3H89 — no12345](https://universe.roboflow.com/search?q=class%3AFortnite) | 9,930 | Search listing includes head/body/player labels; license not confirmed. |
| [Final Fortnite — YOLO](https://universe.roboflow.com/search?q=class%3AFortnite) | 21,000 | Large count; license and annotation quality not confirmed. |
| [fndata](https://universe.roboflow.com/search?q=class%3AFortnite) | 9,780 | Player labels visible in search listing; license not confirmed. |
| [Fortnite — Fort1](https://universe.roboflow.com/search?q=class%3AFortnite) | 5,310 | Head/person/player labels visible; license not confirmed. |
| [FORT-Cuh — Cuh Workspace](https://universe.roboflow.com/search?q=class%3AFortnite) | 3,540 | Many mixed classes including ally, bots, enemy and player; license not confirmed. |
| [Fornite_yolov8 — FDS place](https://universe.roboflow.com/search?q=class%3AFortnite) | 1,340 | Head/person labels visible; license not confirmed. |
| [AI Aimbot — AI AimBot](https://universe.roboflow.com/search?q=class%3AFortnite) | 1,280 | License not confirmed. |

**Best starting shortlist:** inspect gh2stware x aimhub and FortniteEnemyDetection first; use the smaller one-class player sets only as supplemental data after deduplication. The 66.7k set is large but its published metrics are weak, so it needs label auditing and filtering. Do not combine duplicate mirrors or count a model's training-image count as a separate dataset version.

## Rights and image acquisition

- Prefer screenshots from gameplay you personally recorded and are entitled to use. Keep the source recording and a record of its origin.
- Roboflow dataset pages can be exported to YOLO detection format. Use the page's Download Dataset / Export Version action. The ZIP must contain `data.yaml` and separate `train`, `valid/val`, and `test` images and labels.
- Do not scrape YouTube/Twitch, Fortnite websites, social media or image-search results without permission and a clear license.
- Epic's Terms of Service explicitly prohibit using, developing, marketing, distributing or supporting cheats, and prohibit bot software that automates use of its games. A detector that only labels recorded frames is different from using detections to steer aim during live Fortnite; that full detector-plus-control behavior could be treated as a cheat. Do not use or distribute live-game automation unless Epic permits it. Epic's Terms separately exclude programs that solely generate tags to classify visual input from their Generative AI definition, but that narrow exception does not establish permission for the complete aim-control app. Epic's Fan Content Policy is limited to personal, non-commercial fan content, requires a disclaimer and restricts links to cheat/hack sites.
- Dataset license labels only cover material the contributor actually had rights to license. They do not supersede third-party copyright or trademark rights.

Policies and references:
- [Epic Games Fan Content Policy](https://legal.epicgames.com/epicgames/fan-art-policy)
- [Epic Games Terms of Service](https://legal.epicgames.com/epicgames/tos)
- [Roboflow dataset versions and exports](https://docs.roboflow.com/datasets/versions/dataset-versions)

## How many images and which scenes

A practical first target is 2,000–5,000 distinct, accurately labelled frames. More frames help only when they add real variation and clean annotations. The public leads above are a starting point; combine only datasets whose licenses and image provenance you have checked. Deduplicate near-identical frames before training.

| Coverage | Capture examples | Why it matters |
|---|---|---|
| Player scale | Tiny distant, distant, medium, close, partially off-screen | Reduces missed distant players |
| Motion | Running, crouching, jumping, sliding, gliding, swimming, falling | Covers changing silhouettes |
| Occlusion | Builds, windows, foliage, props, vehicles, overlapping players | Handles partial visibility |
| Scene conditions | Day, dusk, night, storm, shadows, effects, different maps | Reduces lighting bias |
| Appearance | Different outfits, body shapes, accessories, animations | Avoids memorizing a few skins |
| Camera | FOV, aspect ratio, capture resolution, zoom, spectator views | Generalizes to capture paths |
| Negative frames | Empty scenes, menus, HUD-only, loot, vehicles, shadows | Measures false positives |
| Crowds | Several players close together and crossing | Tests separation and duplicate boxes |

Record match/session IDs. Split by whole match or recording session, not adjacent frames from one clip; otherwise near-duplicate frames leak into test and inflate metrics. A reasonable starting split is 70% train, 20% validation and 10% test.

## Annotation contract

Use tight boxes around visible player bodies. Do not label a skin, weapon, backpack or shadow as a separate player. Mark occluded players consistently; omit ambiguous targets rather than inventing a box.

| Class-name examples | AimBuddy role | Meaning |
|---|---|---|
| `enemy_player`, `player`, `players`, `person`, `people`, `human`, `enemy`, `opponent`, `body`, `bot`, `skin` | `body` | Main player box |
| `enemy_head`, `head`, `helmet` | `head` | Optional head box |
| `teammate`, `team`, `friendly`, `friend`, `ally`, `own_character`, `self` | `ignore` | Context not to target |
| `loot`, `weapon`, `chest`, `vehicle`, `supply` | `ignore` | Non-player object |

The training script preserves class order and writes the matching AimBuddy roles. Unknown classes are ignored. At least one body class is required. A one-class player dataset detects all visible players; it cannot infer enemy versus teammate when the screenshot contains no visual cue distinguishing them.

## GitHub Actions training

Run **Actions → Train Fortnite TFLite model → Run workflow**.

1. Provide an HTTPS ZIP URL for a YOLO export, or store a private URL as the repository Actions secret `FORTNITE_DATASET_URL` (recommended if the URL contains a Roboflow API key).
2. Confirm you reviewed the dataset license and have rights to use the images and labels.
3. Choose 30, 60 or 100 epochs; a 10%, 25%, 50% or 100% training fraction; training size 512, 640 or 768; and phone runtime size 320, 416 or 512. The default is 30 epochs at 25% of the training split to keep large 10k–66k image sets practical on CPU.
4. The workflow safely extracts the ZIP (2 GiB download and 8 GiB expanded limits), checks the splits, YOLO labels and minimum positive player-box counts (30 train, 5 validation, 5 test), and fine-tunes YOLO26n.
5. It exports FP32 and INT8-weight / FP32-activation TFLite files using Ultralytics 8.4.82's legacy converter.
6. The LiteRT 1.4.0 Python interpreter (close to the app's Android 1.4.2 runtime) checks the exact NHWC input and end-to-end output shapes, runs a real test image, and evaluates each candidate on the held-out test split.
7. The smallest candidate within 0.015 mAP50–95 of FP32 is uploaded as `fortnite-player.tflite` with a SHA-256 manifest.
8. A successful training run automatically triggers the signed APK workflow. The APK bundles the model; first launch verifies its size/hash and invokes the app's native LiteRT 1.4.2 checker before installation.

The GitHub-hosted runner is CPU-only. Training can take substantial time; the 30-epoch / 25% default is a practical starting point. For a large 66k-image dataset, start with 10–25% and 30 epochs; for a smaller, clean 3k–10k set, try 50–100% and 60–100 epochs if the runner time permits. More data and epochs do not guarantee better accuracy if labels are noisy.

## TFLite compatibility with the current app

AimBuddy currently uses LiteRT 1.4.2's legacy Interpreter C API and legacy GPU delegate. The new Ultralytics LiteRT exporter (8.4.83+) requires LiteRT 2.1.4 or newer, changes input to NCHW `[1,3,S,S]`, and returns raw YOLO predictions by default. LiteRT 2.x removes the legacy Interpreter GPU delegate. This app has not yet been migrated to the newer CompiledModel API.

For that reason the training workflow pins Ultralytics 8.4.82, the final version with the old ONNX → TensorFlow SavedModel → TFLite converter. That export uses NHWC `[1,S,S,3]` and YOLO26's end-to-end `[1,300,6]` rows (normalized coordinates, score, class ID). AimBuddy's TFLite input writer supports NHWC, and its end-to-end decoder supports those rows. The model profile sets `endToEnd=true`.

The legacy INT8 export creates several files. The workflow selects only the INT8-weight / FP32-activation `*_int8.tflite` variant, not the `*_integer_quant` or `*_full_integer_quant` variants. Ultralytics' published comparison showed severe box-coordinate quantization errors in those full-integer files for the YOLO26 export. FP32 remains the accuracy baseline, and the quantized candidate is selected only if its held-out mAP50–95 is within 0.015.

## Evaluation checklist

| Metric | What it reveals |
|---|---|
| mAP50–95 | Localization quality on unseen matches |
| Precision | False boxes on builds, loot, shadows and effects |
| Recall | Missed players, especially small/occluded ones |
| Per-size recall | Detection at different player distances |
| Per-condition recall | Performance in low light, storms and crowded scenes |
| False positives per minute | Practical overlay noise |
| On-device p50/p95 latency | Real response time on the S23 |
| Sustained FPS and temperature | Throttling and heat after several minutes |

Desktop GitHub Actions metrics are not phone performance measurements. Benchmark the final APK on the actual Samsung S23, using the same held-out clips at 320, 416 and 512. Record backend selection, preprocessing/inference/postprocessing time, total frame latency, sustained FPS, temperature and battery use.
