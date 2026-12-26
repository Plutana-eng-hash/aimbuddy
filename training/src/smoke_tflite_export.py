#!/usr/bin/env python3
"""Build a phone-compatible YOLOv8n COCO-person baseline TFLite model.

This is a generic person detector, not a Fortnite-fine-tuned model. It gives
fresh APK builds a working player/person baseline until a licensed Fortnite
dataset is supplied to the fine-tuning workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from ultralytics import YOLO

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_tflite(returned: object) -> Path:
    candidates = list(Path(".").rglob("*float32.tflite"))
    if returned:
        path = Path(str(returned))
        if path.is_file() and path.suffix == ".tflite":
            candidates.insert(0, path)
    candidates = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
    if not candidates:
        raise FileNotFoundError("Ultralytics did not produce a float32 legacy TFLite model")
    return max(candidates, key=lambda p: p.stat().st_mtime_ns)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=416, choices=(320, 416, 512, 640))
    parser.add_argument("--output", type=Path, default=Path("training/outputs/fortnite-release"))
    args = parser.parse_args()

    print("Loading the official Ultralytics YOLOv8n COCO checkpoint (person is class 0).")
    model = YOLO("yolov8n.pt")
    returned = model.export(format="tflite", imgsz=args.size, quantize=32)
    exported = find_tflite(returned)

    interpreter = Interpreter(model_path=str(exported), num_threads=2)
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f"Expected one input and one output; got {len(inputs)} and {len(outputs)}")
    input_info, output_info = inputs[0], outputs[0]
    input_shape = [int(v) for v in input_info["shape"]]
    output_shape = [int(v) for v in output_info["shape"]]
    if input_shape not in ([1, args.size, args.size, 3], [1, 3, args.size, args.size]):
        raise ValueError(f"Unsupported YOLOv8 input shape for AimBuddy: {input_shape}")
    if input_info["dtype"] != np.float32 or output_info["dtype"] != np.float32:
        raise ValueError(f"Expected float32 input/output; got {input_info['dtype']} / {output_info['dtype']}")
    if len(output_shape) != 3 or output_shape[0] != 1:
        raise ValueError(f"Expected one raw YOLO detection tensor [1, channels, anchors] or [1, anchors, channels], got {output_shape}")
    channels = min(output_shape[1], output_shape[2])
    anchors = max(output_shape[1], output_shape[2])
    if channels != 84 or anchors < 100:
        raise ValueError(f"Unexpected YOLOv8n COCO output {output_shape}; expected 84 channels and many anchors")

    blank = np.zeros(input_shape, dtype=np.float32)
    interpreter.set_tensor(input_info["index"], blank)
    interpreter.invoke()
    output = interpreter.get_tensor(output_info["index"])
    if not np.isfinite(output).all():
        raise ValueError("LiteRT returned non-finite output for a blank frame")

    # A deterministic non-blank smoke frame exercises the real input path too.
    sample = np.linspace(0.0, 1.0, num=np.prod(input_shape), dtype=np.float32).reshape(input_shape)
    interpreter.set_tensor(input_info["index"], sample)
    interpreter.invoke()
    output = interpreter.get_tensor(output_info["index"])
    if not np.isfinite(output).all():
        raise ValueError("LiteRT returned non-finite output for a sample frame")

    args.output.mkdir(parents=True, exist_ok=True)
    final_model = args.output / "fortnite-player.tflite"
    shutil.copy2(exported, final_model)
    # YOLOv8n COCO has 80 classes. Keep a role entry for every output class so\n    # the Android decoder never indexes a truncated class-role table.\n    roles = ["body"] + ["ignore"] * (len(COCO_NAMES) - 1)\n    if len(roles) != len(COCO_NAMES) or len(roles) != 80:\n        raise ValueError(f"COCO class-role map mismatch: {len(roles)} roles for {len(COCO_NAMES)} names")\n    manifest = {
        "title": "Fortnite Player Baseline (COCO person)",
        "description": "YOLOv8n COCO pretrained person-class baseline. Detects people in Fortnite frames but is not fine-tuned on Fortnite screenshots. Run the Fortnite training workflow to replace it with a dataset-specific model.",
        "author": "AimBuddy model workflow; Ultralytics YOLOv8n COCO checkpoint",
        "version": 1,
        "roles": roles,
        "endToEnd": False,
        "inputSize": args.size,
        "classNames": COCO_NAMES,
        "classCount": len(COCO_NAMES),
        "outputShape": output_shape,
        "selectedPrecision": "fp32",
        "bytes": final_model.stat().st_size,
        "sha256": sha256(final_model),
        "testMetrics": None,
        "baselineOnly": True,
    }
    (args.output / "fortnite-player.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "variant-comparison.json").write_text(json.dumps({"fp32": {"runtime": {"input_shape": input_shape, "output_shape": output_shape}, "metrics": None}}, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(Path("yolov8n.pt"), args.output / "best.pt")
    print(f"PASS: {final_model} | input={input_shape} | output={output_shape} | {final_model.stat().st_size:,} bytes")
    print("Baseline is generic COCO person detection, not Fortnite-fine-tuned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
