# Image Lab

Image Lab is a separate, still-image analysis workspace. It accepts a photo explicitly selected by the user; it does not consume MediaProjection frames, inspect other apps, or send results to the aim-assist controller.

## Segmentation pipeline

- MediaPipe Tasks Vision Interactive Segmenter (MagicTouch) creates a foreground-confidence mask for the object under the user's tap.
- The pinned model is downloaded during Gradle pre-build and checked against SHA-256 before packaging.
- The segmentation result is a per-pixel confidence map. The preview renders three independent effects from that map: pixel glow, a threshold-derived boundary outline, and a translucent fill with adjustable opacity.
- The Full-screen control expands the selected still image to the activity window. It does not change the capture region or any live detector.

## Limitations

Interactive Segmenter isolates one selected object at a time from a still image. It is not a multi-class semantic labeler and does not automatically name every object. Tap another object to replace the current selection. For live video/category masks, Google's separate Image Segmenter task and a suitable model are needed; those are intentionally not wired to the live gameplay capture path.

## Upstream references

- [MediaPipe Interactive Segmenter Android guide](https://developers.google.com/edge/mediapipe/solutions/vision/interactive_segmenter?tab=Android+%28Kotlin%29)
- [Official Android sample](https://github.com/google-ai-edge/mediapipe-samples/tree/main/examples/interactive_segmentation/android)
- [Image Segmenter overview](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter?tab=Android+%28Kotlin%29)
