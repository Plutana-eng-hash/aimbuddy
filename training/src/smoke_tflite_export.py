#!/usr/bin/env python3
"""Smoke-test the pinned legacy TFLite exporter and LiteRT 1.4.x interpreter."""

from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from ultralytics import YOLO


def main() -> int:
    print("Downloading/loading YOLO26n and smoke-exporting a 32px legacy TFLite model...")
    model = YOLO("yolo26n.pt")
    returned = model.export(format="tflite", imgsz=32)
    candidates = list(Path(".").rglob("*.tflite"))
    if returned:
        returned_path = Path(str(returned))
        if returned_path.is_file() and returned_path.suffix == ".tflite":
            candidates.insert(0, returned_path)
    candidates = list(dict.fromkeys(path.resolve() for path in candidates if path.is_file()))
    preferred = [path for path in candidates if "float32" in path.name.lower()]
    if not preferred:
        raise FileNotFoundError("The smoke export did not create a float32 TFLite file")
    path = max(preferred, key=lambda item: item.stat().st_mtime_ns)

    interpreter = Interpreter(model_path=str(path), num_threads=2)
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("The app-compatible YOLO26 model must have one input and one output")
    input_info, output_info = inputs[0], outputs[0]
    input_shape = [int(value) for value in input_info["shape"]]
    output_shape = [int(value) for value in output_info["shape"]]
    if input_shape != [1, 32, 32, 3] or input_info["dtype"] != np.float32:
        raise ValueError(f"Legacy app input mismatch: {input_shape}, {input_info['dtype']}")
    if output_shape != [1, 300, 6] or output_info["dtype"] != np.float32:
        raise ValueError(f"Legacy app output mismatch: {output_shape}, {output_info['dtype']}")
    interpreter.set_tensor(input_info["index"], np.zeros(input_shape, dtype=np.float32))
    interpreter.invoke()
    result = interpreter.get_tensor(output_info["index"])
    if not np.isfinite(result).all():
        raise ValueError("LiteRT 1.4.x returned non-finite values for a blank smoke-test frame")
    print(f"PASS: {path} | input={input_shape} | output={output_shape} | LiteRT 1.4.x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
