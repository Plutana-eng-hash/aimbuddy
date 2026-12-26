# AimBuddy Desktop — Vision Lab

Windows 10/11 x64 desktop companion for local screen-object detection and visualization.

## Build locally

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r desktop\requirements.txt
pyinstaller --noconfirm --clean --onefile --windowed --name AimBuddyDesktop --collect-all onnxruntime --collect-all ncnn desktop\aimbuddy_desktop.py
```

The executable is written to `dist\AimBuddyDesktop.exe`.

## Model formats

- **ONNX**: `.onnx`, using ONNX Runtime. DirectML is selected when available; CPU is the fallback.
- **NCNN**: `.param` with a matching `.bin` file. Uses the Python NCNN package and conventional `in0` / `out0` blob names.
- **TFLite**: `.tflite`, when `tflite-runtime` or TensorFlow is installed separately.

A same-basename JSON sidecar can provide `inputSize` and `names` (array or class-id map), e.g. `{"inputSize":640,"names":["object","person"]}`.

The decoder supports common YOLOv5/YOLOv8 raw tensor outputs and end-to-end six-value detections. Models with custom tensor layouts or non-standard blob names need a backend adapter; unsupported shapes are reported instead of presenting fake detections.

## Screen capture and visuals

The app captures the selected Windows display with MSS, runs inference locally, and draws a transparent click-through overlay. Options include confidence threshold, NMS IoU, capture rate, centered ROI, outline, fill, labels/confidence, and fill opacity.

This is a visual inspection tool: it does not inject input, steer a camera, or automate aiming. Screenshots and model files remain local.
