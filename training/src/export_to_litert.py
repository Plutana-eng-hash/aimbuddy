#!/usr/bin/env python3
"""Export and validate AimBuddy-compatible LiteRT/TFLite variants from a trained YOLO checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from ai_edge_litert.interpreter import Interpreter
from ultralytics import YOLO


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_export(checkpoint: Path, returned) -> Path:
    candidates = []
    if returned:
        candidate = Path(str(returned))
        if candidate.is_file() and candidate.suffix == ".tflite":
            candidates.append(candidate)
    candidates.extend(checkpoint.parent.glob("*.tflite"))
    candidates = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
    if not candidates:
        raise FileNotFoundError(f"Ultralytics did not produce a TFLite file beside {checkpoint}")
    return max(candidates, key=lambda item: item.stat().st_mtime_ns)


def validate_interpreter(path: Path, size: int, class_count: int, sample_image: Path | None) -> dict:
    interpreter = Interpreter(model_path=str(path), num_threads=4)
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f"AimBuddy requires one input and one detection output; found {len(inputs)} / {len(outputs)}")
    input_info = inputs[0]
    input_shape = [int(value) for value in input_info["shape"]]
    if input_shape != [1, 3, size, size]:
        raise ValueError(f"AimBuddy LiteRT input must be NCHW [1,3,{size},{size}], got {input_shape}")
    if input_info["dtype"] != np.float32:
        raise ValueError(f"AimBuddy LiteRT export requires float32 input, got {input_info['dtype']}")
    output_info = outputs[0]
    output_shape = [int(value) for value in output_info["shape"]]
    if len(output_shape) != 3 or output_shape[0] != 1:
        raise ValueError(f"Detection output must be [1,channels,anchors] or [1,anchors,channels], got {output_shape}")
    if output_info["dtype"] != np.float32:
        raise ValueError(f"AimBuddy LiteRT export requires float32 output, got {output_info['dtype']}")
    expected_channels = 4 + class_count
    if expected_channels not in output_shape[1:]:
        raise ValueError(f"Output {output_shape} does not contain 4 + {class_count} detection channels")

    image = np.zeros((1, 3, size, size), dtype=np.float32)
    interpreter.set_tensor(input_info["index"], image)
    interpreter.invoke()
    output = interpreter.get_tensor(output_info["index"])
    if not np.isfinite(output).all():
        raise ValueError("The exported model returned NaN or infinite values on a blank frame")

    if sample_image:
        import cv2
        frame = cv2.imread(str(sample_image), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read validation image: {sample_image}")
        frame = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
        tensor = np.transpose(frame.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        interpreter.set_tensor(input_info["index"], tensor)
        interpreter.invoke()
        sample_output = interpreter.get_tensor(output_info["index"])
        if not np.isfinite(sample_output).all():
            raise ValueError("The exported model returned NaN or infinite values on a real validation image")

    return {"input_shape": input_shape, "output_shape": output_shape, "input_dtype": str(input_info["dtype"]),
            "output_dtype": str(output_info["dtype"]), "file_bytes": path.stat().st_size}


def metric_value(metrics, key: str) -> float | None:
    box = getattr(metrics, "box", None)
    value = getattr(box, key, None)
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--output", type=Path, default=Path("training/outputs/fortnite-release"))
    args = parser.parse_args()

    if args.size not in (320, 416, 512, 640):
        parser.error("--size must be 320, 416, 512 or 640")
    class_info = json.loads(args.roles.read_text(encoding="utf-8"))
    names, roles = class_info["names"], class_info["roles"]
    if len(names) != len(roles) or "body" not in roles:
        raise ValueError("Class names and AimBuddy roles do not agree, or there is no body class")
    data_yaml = args.data.resolve()
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = Path(config.get("path", "."))
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    test_dir = Path(config["test"])
    if not test_dir.is_absolute():
        test_dir = (base / test_dir).resolve()
    sample = next((p for p in sorted(test_dir.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}), None)
    if sample is None:
        raise ValueError("No test image found for LiteRT smoke testing")

    args.output.mkdir(parents=True, exist_ok=True)
    variants = [
        ("fp32", 32),
        ("w8a32", "w8a32"),
        ("int8", 8),
    ]
    reports = {}
    exported_files = {}
    for name, quantize in variants:
        variant_dir = args.output / "variants" / name
        variant_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = variant_dir / "best.pt"
        shutil.copy2(args.weights, checkpoint)
        print(f"Exporting {name} LiteRT variant at {args.size}px...")
        model = YOLO(str(checkpoint))
        options = {"format": "litert", "imgsz": args.size, "quantize": quantize, "nms": None, "device": "cpu"}
        if quantize == 8:
            options["data"] = str(data_yaml)  # Calibrate using this dataset's validation images, not generic COCO.
        try:
            returned = model.export(**options)
            exported = find_export(checkpoint, returned)
            runtime = validate_interpreter(exported, args.size, len(names), sample)
            # Run the exported LiteRT model through Ultralytics on the held-out test split.
            evaluated = YOLO(str(exported)).val(
                data=str(data_yaml), split="test", imgsz=args.size, conf=0.001,
                iou=0.6, batch=1, workers=0, device="cpu", plots=False, verbose=False
            )
            metrics = {
                "map50": metric_value(evaluated, "map50"),
                "map50_95": metric_value(evaluated, "map"),
                "precision": metric_value(evaluated, "mp"),
                "recall": metric_value(evaluated, "mr"),
            }
            reports[name] = {"runtime": runtime, "metrics": metrics}
            exported_files[name] = exported
            print(f"{name}: {metrics}; {runtime}")
        except Exception as error:
            reports[name] = {"error": f"{type(error).__name__}: {error}"}
            print(f"WARNING: {name} export or validation failed: {error}")
            if name == "fp32":
                raise

    baseline = reports["fp32"]["metrics"]["map50_95"]
    viable = []
    for name, path in exported_files.items():
        score = reports[name]["metrics"]["map50_95"]
        if name == "fp32" or (score is not None and baseline is not None and score >= baseline - 0.015):
            viable.append((path.stat().st_size, name, path))
    if not viable:
        raise RuntimeError("No LiteRT variant passed validation")
    _, selected_name, selected_path = min(viable, key=lambda item: item[0])

    final_model = args.output / "fortnite-player.tflite"
    shutil.copy2(selected_path, final_model)
    manifest = {
        "title": "AimBuddy Fortnite Player Detector",
        "description": f"Fine-tuned YOLO26 player detector; selected LiteRT precision: {selected_name}.",
        "author": "AimBuddy training workflow",
        "version": 1,
        "roles": roles,
        "endToEnd": False,
        "inputSize": args.size,
        "classNames": names,
        "selectedPrecision": selected_name,
        "bytes": final_model.stat().st_size,
        "sha256": sha256(final_model),
        "testMetrics": reports[selected_name]["metrics"],
    }
    (args.output / "fortnite-player.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "variant-comparison.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    shutil.copy2(args.weights, args.output / "best.pt")
    print(f"Selected {selected_name}; final model {final_model} ({final_model.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
