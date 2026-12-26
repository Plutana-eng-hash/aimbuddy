#!/usr/bin/env python3
"""Fine-tune a compact YOLOv8n detector on a licensed, annotated Fortnite dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BODY_WORDS = ("player", "person", "people", "human", "enemy", "opponent", "character", "target", "body", "bot", "npc", "skin")
HEAD_WORDS = ("head", "helmet")
IGNORE_WORDS = ("team", "teammate", "friendly", "friend", "ally", "own", "self", "loot", "weapon", "chest", "vehicle", "supply")


def class_names(raw) -> list[str]:
    if isinstance(raw, dict):
        return [str(raw[key]) for key in sorted(raw, key=lambda item: int(item))]
    if isinstance(raw, list):
        return [str(name) for name in raw]
    raise ValueError("data.yaml names must be a list or numeric-keyed mapping.")


def class_roles(names: list[str]) -> list[str]:
    roles = []
    for name in names:
        normalized = name.lower().replace("-", "_").replace(" ", "_")
        if any(word in normalized for word in HEAD_WORDS):
            roles.append("head")
        elif any(word in normalized for word in IGNORE_WORDS):
            roles.append("ignore")
        elif any(word in normalized for word in BODY_WORDS):
            roles.append("body")
        else:
            roles.append("ignore")
    if "body" not in roles:
        raise ValueError(f"No target-player class was identified in dataset names: {names}")
    return roles


def validate_dataset(data_yaml: Path) -> tuple[dict, list[str], list[str]]:
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = class_names(config.get("names"))
    declared_count = config.get("nc")
    if declared_count is not None and int(declared_count) != len(names):
        raise ValueError(f"data.yaml declares nc={declared_count}, but lists {len(names)} class names")
    roles = class_roles(names)
    base = Path(config.get("path", "."))
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    errors = []
    counts = {}
    body_box_counts = {}
    for split in ("train", "val", "test"):
        value = config.get(split)
        if not value:
            errors.append(f"Missing {split} split in data.yaml")
            continue
        image_dir = Path(value)
        if not image_dir.is_absolute():
            image_dir = (base / image_dir).resolve()
        if not image_dir.is_dir():
            errors.append(f"Missing {split} image directory: {image_dir}")
            continue
        images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        counts[split] = len(images)
        if not images:
            errors.append(f"The {split} split contains no images")
        label_dir = image_dir.parent / "labels"
        body_boxes = 0
        for image_path in images:
            label = label_dir / f"{image_path.stem}.txt"
            if not label.exists():
                continue  # Unlabelled images are valid background examples.
            for line_no, line in enumerate(label.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{split}/{label.name}:{line_no}: expected class cx cy w h")
                    continue
                try:
                    class_id = int(parts[0])
                    values = [float(value) for value in parts[1:]]
                except ValueError:
                    errors.append(f"{split}/{label.name}:{line_no}: non-numeric label")
                    continue
                if class_id < 0 or class_id >= len(names):
                    errors.append(f"{split}/{label.name}:{line_no}: class id {class_id} outside 0..{len(names)-1}")
                else:
                    if roles[class_id] == "body":
                        body_boxes += 1
                if (not all(0.0 <= value <= 1.0 for value in values) or values[2] <= 0 or values[3] <= 0
                        or values[0] - values[2] / 2 < 0 or values[0] + values[2] / 2 > 1
                        or values[1] - values[3] / 2 < 0 or values[1] + values[3] / 2 > 1):
                    errors.append(f"{split}/{label.name}:{line_no}: invalid normalized box or box outside image bounds")
        body_box_counts[split] = body_boxes
    if counts.get("train", 0) < 30:
        errors.append("At least 30 training images are required for a meaningful fine-tuning run.")
    if counts.get("val", 0) < 10 or counts.get("test", 0) < 10:
        errors.append("Use at least 10 separate validation and 10 test images.")
    if body_box_counts.get("train", 0) < 30:
        errors.append("At least 30 labelled body/player boxes are required in the training split.")
    if body_box_counts.get("val", 0) < 5 or body_box_counts.get("test", 0) < 5:
        errors.append("Validation and test splits must each contain at least 5 labelled body/player boxes.")
    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors[:40]))
    print(f"Dataset validated: images={counts}; body_boxes={body_box_counts}; classes={names}; AimBuddy roles={roles}")
    return config, names, roles, counts, body_box_counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of training images to use")
    parser.add_argument("--preset", choices=("balanced", "high-detail"), default="high-detail", help="Augmentation and loss profile")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("training/outputs/fortnite"))
    args = parser.parse_args()

    if args.epochs < 1 or args.epochs > 200:
        parser.error("--epochs must be between 1 and 200")
    if args.imgsz not in (512, 640, 768):
        parser.error("--imgsz must be 512, 640 or 768")
    if args.batch < 1 or args.batch > 16:
        parser.error("--batch must be between 1 and 16")
    if not 0.01 <= args.fraction <= 1.0:
        parser.error("--fraction must be between 0.01 and 1.0")

    data_yaml = args.data.resolve()
    config, names, roles, image_counts, body_box_counts = validate_dataset(data_yaml)
    effective_images = int(image_counts["train"] * args.fraction)
    effective_body_boxes = int(body_box_counts["train"] * args.fraction)
    if effective_images < 30 or effective_body_boxes < 30:
        raise ValueError(
            f"Training fraction {args.fraction:.2f} leaves only {effective_images} images and "
            f"{effective_body_boxes} player boxes; use a larger fraction."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "class_roles.json").write_text(
        json.dumps({"names": names, "roles": roles}, indent=2) + "\n", encoding="utf-8"
    )

    from ultralytics import YOLO

    model = YOLO(args.model)
    # High-detail profile focuses on small/distant player visibility and visual variation.
    # Keep the compact nano architecture for phone inference; spend the extra budget on
    # higher-resolution training, full data coverage, and stronger but bounded augmentation.
    preset = {
        "balanced": {
            "mosaic": 0.70, "mixup": 0.05, "copy_paste": 0.0,
            "hsv_s": 0.55, "hsv_v": 0.35, "degrees": 2.0,
            "translate": 0.10, "scale": 0.45, "shear": 1.0,
        },
        "high-detail": {
            "mosaic": 0.85, "mixup": 0.08, "copy_paste": 0.0,
            "hsv_s": 0.65, "hsv_v": 0.45, "degrees": 3.0,
            "translate": 0.12, "scale": 0.55, "shear": 1.2,
        },
    }[args.preset]
    training_settings = {
        "model": args.model,
        "epochs": args.epochs,
        "training_size": args.imgsz,
        "runtime_size_pending_export": "set by export workflow",
        "fraction": args.fraction,
        "batch": args.batch,
        "preset": args.preset,
        "augmentation": preset,
        "optimizer": "AdamW",
        "initial_learning_rate": 0.0015,
        "patience": 30,
        "close_mosaic": 12,
    }
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        fraction=args.fraction,
        device=args.device,
        project=str(args.output / "runs"),
        name="fortnite-player",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.0015,
        lrf=0.01,
        cos_lr=True,
        patience=30,
        warmup_epochs=3.0,
        weight_decay=0.0005,
        close_mosaic=12,
        box=8.0,
        cls=0.5,
        dfl=1.5,
        max_det=300,
        mosaic=preset["mosaic"],
        mixup=preset["mixup"],
        copy_paste=preset["copy_paste"],
        hsv_h=0.015,
        hsv_s=preset["hsv_s"],
        hsv_v=preset["hsv_v"],
        degrees=preset["degrees"],
        translate=preset["translate"],
        scale=preset["scale"],
        shear=preset["shear"],
        perspective=0.0005,
        fliplr=0.5,
        flipud=0.0,
        single_cls=False,
        amp=False,
        cache=False,
        plots=True,
        val=True,
        save_period=10,
        seed=42,
        deterministic=True,
        verbose=True,
    )

    best = args.output / "runs" / "fortnite-player" / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training finished without best.pt: {best}")
    shutil_target = args.output / "best.pt"
    shutil.copy2(best, shutil_target)
    report = {
        "model": args.model, "epochs_requested": args.epochs, "training_size": args.imgsz,
        "training_fraction": args.fraction, "preset": args.preset,
        "images": image_counts, "body_boxes": body_box_counts,
        "class_names": names, "class_roles": roles,
        "settings": training_settings,
        "best_checkpoint": str(shutil_target),
    }
    (args.output / "training-report.json").write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(f"Best checkpoint: {shutil_target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
