#!/usr/bin/env python3
"""Export YOLO26 to the NHWC legacy-TFLite layout used by AimBuddy's LiteRT 1.4.x runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_export(checkpoint: Path, kind: str, returned) -> Path:
    candidates = list(checkpoint.parent.rglob("*.tflite"))
    if returned:
        returned_path = Path(str(returned))
        if returned_path.is_file() and returned_path.suffix == ".tflite":
            candidates.insert(0, returned_path)
    candidates = list(dict.fromkeys(path.resolve() for path in candidates if path.is_file()))
    if kind == "fp32":
        preferred = [path for path in candidates if "float32" in path.name.lower()]
    else:
        preferred = [
            path for path in candidates
            if path.name.lower().endswith("_int8.tflite")
            and "integer_quant" not in path.name.lower()
            and "full_integer" not in path.name.lower()
        ]
    if not preferred:
        raise FileNotFoundError(f"Could not find the legacy TFLite {kind} export beside {checkpoint}")
    return max(preferred, key=lambda path: path.stat().st_mtime_ns)


def validate_interpreter(path: Path, size: int, sample_image: Path) -> dict:
    from ai_edge_litert.interpreter import Interpreter
    import cv2

    # Pin this Python runtime to 1.4.0, close to the app's Android LiteRT 1.4.2.
    interpreter = Interpreter(model_path=str(path), num_threads=4)
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f"AimBuddy requires one image input and one detection output; found {len(inputs)} / {len(outputs)}")
    input_info, output_info = inputs[0], outputs[0]
    input_shape = [int(value) for value in input_info["shape"]]
    output_shape = [int(value) for value in output_info["shape"]]
    if input_shape != [1, size, size, 3]:
        raise ValueError(f"Expected legacy TFLite NHWC input [1,{size},{size},3], got {input_shape}")
    if input_info["dtype"] != np.float32:
        raise ValueError(f"AimBuddy-compatible legacy export must use float32 input, got {input_info['dtype']}")
    end_to_end = len(output_shape) == 3 and output_shape[0] == 1 and (
        output_shape[1:] == [300, 6] or output_shape[1:] == [6, 300]
    )
    if not end_to_end:
        if len(output_shape) != 3 or output_shape[0] != 1:
            raise ValueError(f"Expected raw YOLO output [1,channels,anchors] or [1,anchors,channels], got {output_shape}")
        small, large = sorted(output_shape[1:])
        if small < 5 or small > 256 or large <= small:
            raise ValueError(f"Unsupported raw YOLO output tensor {output_shape}")
    if output_info["dtype"] != np.float32:
        raise ValueError(f"AimBuddy-compatible output must be float32, got {output_info['dtype']}")

    blank = np.zeros((1, size, size, 3), dtype=np.float32)
    interpreter.set_tensor(input_info["index"], blank)
    interpreter.invoke()
    result = interpreter.get_tensor(output_info["index"])
    if not np.isfinite(result).all():
        raise ValueError("The TFLite model returned NaN or infinity on a blank frame")

    frame = cv2.imread(str(sample_image), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not read test image: {sample_image}")
    frame = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
    tensor = frame.astype(np.float32)[None, ...] / 255.0
    interpreter.set_tensor(input_info["index"], tensor)
    interpreter.invoke()
    result = interpreter.get_tensor(output_info["index"])
    if not np.isfinite(result).all():
        raise ValueError("The TFLite model returned NaN or infinity on a real test image")
    return {
        "input_shape": input_shape,
        "output_shape": output_shape,
        "input_dtype": str(input_info["dtype"]),
        "output_dtype": str(output_info["dtype"]),
        "bytes": path.stat().st_size,
        "end_to_end": end_to_end,
    }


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
    parser.add_argument("--size", type=int, default=416)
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
    sample = next(
        (p for p in sorted(test_dir.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}),
        None,
    )
    if sample is None:
        raise ValueError("No held-out test image found for TFLite smoke testing")

    from ultralytics import YOLO

    args.output.mkdir(parents=True, exist_ok=True)
    reports = {}
    exported_files = {}
    for kind in ("fp32", "int8_weights"):
        variant_dir = args.output / "variants" / kind
        variant_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = variant_dir / "best.pt"
        shutil.copy2(args.weights, checkpoint)
        model = YOLO(str(checkpoint))
        options = {
            "format": "tflite",
            "imgsz": args.size,
            "quantize": 8 if kind == "int8_weights" else 32,
        }
        if kind == "int8_weights":
            options["data"] = str(data_yaml)
        print(f"Exporting {kind} with the Ultralytics 8.4.82 legacy TFLite converter...")
        try:
            returned = model.export(**options)
            exported = locate_export(checkpoint, "fp32" if kind == "fp32" else "int8", returned)
            runtime = validate_interpreter(exported, args.size, sample)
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
            reports[kind] = {"runtime": runtime, "metrics": metrics}
            exported_files[kind] = exported
            print(f"{kind}: {metrics}; {runtime}")
        except Exception as error:
            reports[kind] = {"error": f"{type(error).__name__}: {error}"}
            print(f"WARNING: {kind} export or validation failed: {error}")
            if kind == "fp32":
                raise

    baseline = reports["fp32"]["metrics"]["map50_95"]
    viable = []
    for kind, path in exported_files.items():
        score = reports[kind]["metrics"]["map50_95"]
        if kind == "fp32" or (score is not None and baseline is not None and score >= baseline - 0.015):
            viable.append((path.stat().st_size, kind, path))
    if not viable:
        raise RuntimeError("No legacy TFLite variant passed validation")
    _, selected, selected_path = min(viable, key=lambda item: item[0])

    final_model = args.output / "fortnite-player.tflite"
    shutil.copy2(selected_path, final_model)
    manifest = {
        "title": "AimBuddy Fortnite Player Detector",
        "description": f"Fortnite player detector trained from YOLOv8n; legacy LiteRT TFLite; selected precision: {selected}.",
        "author": "AimBuddy training workflow",
        "version": 1,
        "roles": roles,
        "endToEnd": reports[selected]["runtime"]["end_to_end"],
        "inputSize": args.size,
        "classNames": names,
        "selectedPrecision": selected,
        "bytes": final_model.stat().st_size,
        "sha256": sha256(final_model),
        "testMetrics": reports[selected]["metrics"],
    }
    (args.output / "fortnite-player.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "variant-comparison.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    shutil.copy2(args.weights, args.output / "best.pt")
    print(f"Selected {selected}; final model {final_model} ({final_model.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
