# Fortnite detection research and model notes

## Bundled baseline

AimBuddy's release workflow downloads Qualcomm's pinned YOLOv8-Detection TFLite export and verifies its exact byte count and SHA-256 before Gradle packages it into the APK. On first launch, AimBuddy copies it to private app storage, verifies it again, and runs the existing isolated LiteRT model check before listing it.

| Property | Value |
|---|---|
| Model | Qualcomm YOLOv8-Detection (YOLOv8-N) |
| Source revision | `7069d2a3038a2dfed4f04d0407162e6c8792eb61` |
| File | `Yolo-v8-Detection.tflite` |
| Input | 640 × 640 RGB |
| Parameters | 3.18 million |
| Download size | 13,384,304 bytes |
| SHA-256 | `2a2106a011f194a1cba133cba7dbdba68cd48201c7b9aab6dd289e8034906e7b` |
| License shown by model repository | AGPL-3.0 |
| Target class in AimBuddy | COCO class 0: person |
| AimBuddy class role | body |

Source: [Qualcomm model card](https://huggingface.co/qualcomm/YOLOv8-Detection) and [the exact pinned TFLite file](https://huggingface.co/qualcomm/YOLOv8-Detection/blob/7069d2a3038a2dfed4f04d0407162e6c8792eb61/Yolo-v8-Detection.tflite).

**Important:** this is a general-purpose person detector, not a Fortnite-trained detector. It can detect person-like shapes in Fortnite frames, but it does not know Fortnite skins, teams, weapons, loot, chests, builds, or game-specific UI. It is a working baseline to validate the TFLite runtime and person detection; it is not a claim of Fortnite-specific accuracy.

## Fortnite image and dataset research

These public dataset pages are useful references for a later Fortnite-specific training set. The repository does not copy their images or labels into the APK.

| Resource | Published information | How to use it responsibly |
|---|---|---|
| [Fortnite Player Detection — Roboflow Universe](https://universe.roboflow.com/y4qe3n/fortnite-player-detection-g42ld/dataset/1) | Version 1 reports 94 images and a CC BY 4.0 license. | Small starter/reference set only; inspect its classes and annotations before training. |
| [Fortnite — Roboflow Universe](https://universe.roboflow.com/themikerprojecttrial/fortnite-zws94) | Page reports about 9,961 images and classes named Enemy and Team. | The page surfaced in research without a clear redistribution license; do not bundle or train on it until its current terms are confirmed. |
| [Qualcomm YOLOv8 model card](https://huggingface.co/qualcomm/YOLOv8-Detection) | General YOLOv8-N detector, 640 px input, AGPL-3.0. | Baseline weights only; not a Fortnite dataset. |

Dataset pages can change. Re-check their current license, attribution requirements, image rights, and annotation quality before downloading or redistributing anything. Prefer screenshots from gameplay you recorded and have rights to use.

## Recommended Fortnite label plan

For a dedicated model, collect varied, properly licensed gameplay screenshots and annotate boxes consistently. Keep train, validation, and test splits separated by match or recording session, not by adjacent video frames, to reduce near-duplicate leakage.

| Class ID | Suggested class | AimBuddy role | Purpose |
|---:|---|---|---|
| 0 | enemy_player | body | Main player target |
| 1 | enemy_head | head | Optional precise aim point; use only if head boxes are consistently annotated |
| 2 | teammate | ignore | Prevent teammate targeting |
| 3 | own_character | ignore | Prevent self-targeting in third-person views |
| 4 | loot_or_weapon | ignore | Context only; never a player target |
| 5 | chest_or_supply | ignore | Context only |
| 6 | vehicle | ignore | Context only |

AimBuddy's model profile supports the `body`, `head`, and `ignore` roles. The bundled Qualcomm model profile deliberately maps only COCO's person class to `body`; all other COCO classes are ignored.

### Screenshot coverage checklist

- Different Fortnite modes, maps, lighting, weather, and visual effects.
- Near, medium, and distant players; standing, crouching, jumping, gliding, and swimming.
- Partial cover, builds, foliage, motion blur, and crowded scenes.
- Different outfits and body silhouettes without treating a skin as a separate class.
- Teammates and the player's own character labelled separately where visible.
- Realistic HUD overlays, spectator views, and varied capture resolutions.
- Negative frames with no players, so false positives can be measured.

### Validation table

| Metric | What it tells us | Why it matters |
|---|---|---|
| Precision | Fraction of detections that are correct | Controls false target boxes |
| Recall | Fraction of visible players found | Measures missed players |
| mAP50 and mAP50–95 | Standard object-detection accuracy | Compares model versions |
| False positives per minute | Incorrect boxes during gameplay | Practical overlay quality |
| End-to-end latency | Capture + preprocessing + inference + tracking | Determines responsiveness |
| Sustained FPS and thermal behavior | Performance after several minutes | Prevents short benchmark results from misleading |

Qualcomm's historical AI Hub model documentation includes a Samsung Galaxy S23 Snapdragon 8 Gen 2 TFLite benchmark around 5.2 ms under Qualcomm's benchmark setup. That number is not an AimBuddy measurement and should not be assumed for this app's current LiteRT CPU/GPU backend. See the [Qualcomm model card's performance table](https://huggingface.co/qualcomm/YOLOv8-Detection).

## Current limitations and next training step

- The included model is class-generic and should be treated as a baseline.
- A Fortnite-specific detector requires a properly licensed, annotated Fortnite screenshot dataset and fine-tuning; the model cannot be made Fortnite-aware by changing its JSON profile.
- The existing TFLite backend reads the model's tensor dimensions and checks the output before accepting it. The app's first-launch model check rejects an incompatible model rather than silently marking it usable.
- The release workflow pins the model revision and verifies its SHA-256. It does not scrape Fortnite images or download an unlicensed dataset.
