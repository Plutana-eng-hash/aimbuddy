#!/usr/bin/env python3
"""Download and safely prepare a YOLO-format dataset archive for Fortnite training."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import yaml

MAX_DOWNLOAD = 2 * 1024 * 1024 * 1024
MAX_UNPACKED = 8 * 1024 * 1024 * 1024
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download(url: str, destination: Path) -> None:
    if not url.startswith("https://"):
        raise ValueError("Dataset URL must use HTTPS.")
    request = urllib.request.Request(url, headers={"User-Agent": "AimBuddy-Fortnite-Training/1.0"})
    total = 0
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as output:
        declared = response.headers.get("Content-Length")
        if declared and int(declared) > MAX_DOWNLOAD:
            raise ValueError("Dataset archive exceeds the 2 GiB download limit.")
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_DOWNLOAD:
                raise ValueError("Dataset archive exceeds the 2 GiB download limit.")
            output.write(chunk)
    if total == 0:
        raise ValueError("Dataset download was empty.")


def safe_extract(archive: Path, destination: Path) -> None:
    total = 0
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            name = item.filename.replace("\\", "/")
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe path in dataset ZIP: {item.filename}")
            total += item.file_size
            if total > MAX_UNPACKED:
                raise ValueError("Dataset expands beyond the 8 GiB safety limit.")
            target = (root / Path(*path.parts)).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Dataset ZIP path escapes its destination: {item.filename}")
        zipped.extractall(destination)


def split_path(config: dict, yaml_path: Path, key: str, archive_root: Path) -> Path:
    value = config.get(key)
    if not value and key == "val":
        value = config.get("valid")
    if not value:
        raise ValueError(f"data.yaml must define a {key!r} image split.")
    base = Path(config.get("path", "."))
    if not base.is_absolute():
        base = (yaml_path.parent / base).resolve()
    raw_candidate = Path(value)
    candidates = [raw_candidate] if raw_candidate.is_absolute() else [base / raw_candidate, yaml_path.parent / raw_candidate]
    # Roboflow exports sometimes retain a leading ../ in data.yaml even though the ZIP root
    # already contains train/valid/test. Try the same relative path with leading ../ removed.
    if not raw_candidate.is_absolute():
        parts = list(raw_candidate.parts)
        while parts and parts[0] == "..":
            parts.pop(0)
        if parts:
            candidates.append(archive_root / Path(*parts))
    candidate = None
    for item in candidates:
        resolved = item.resolve()
        try:
            resolved.relative_to(archive_root.resolve())
        except ValueError:
            continue
        if resolved.is_dir():
            candidate = resolved
            break
    if candidate is None:
        raise ValueError(f"Dataset {key} directory does not exist or is outside the dataset archive: {value}")
    images = [p for p in candidate.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        raise ValueError(f"Dataset {key} split contains no supported images: {candidate}")
    return candidate


def prepare(url: str, destination: Path) -> Path:
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aimbuddy-fortnite-") as temporary:
        work = Path(temporary)
        archive = work / "dataset.zip"
        extracted = work / "extracted"
        extracted.mkdir()
        print("Downloading dataset archive...")
        download(url, archive)
        print(f"Downloaded {archive.stat().st_size:,} bytes.")
        safe_extract(archive, extracted)

        yamls = list(extracted.rglob("data.yaml")) + list(extracted.rglob("data.yml"))
        if len(yamls) != 1:
            raise ValueError(f"Expected exactly one data.yaml in the archive; found {len(yamls)}.")
        source_yaml = yamls[0]
        config = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
        if not isinstance(config, dict) or not config.get("names"):
            raise ValueError("data.yaml must define class names.")
        archive_root = extracted.resolve()
        split_dirs = {key: split_path(config, source_yaml, key, archive_root) for key in ("train", "val", "test")}
        shutil.rmtree(destination, ignore_errors=True)
        shutil.copytree(archive_root, destination)
        normalized = dict(config)
        normalized["path"] = "."
        for key, source_dir in split_dirs.items():
            normalized[key] = source_dir.relative_to(archive_root).as_posix()
        target_yaml = destination / "data.yaml"
        target_yaml.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding="utf-8")
        counts = {
            key: sum(1 for p in (destination / normalized[key]).rglob("*")
                     if p.suffix.lower() in IMAGE_EXTENSIONS)
            for key in ("train", "val", "test")
        }
        print(f"Prepared dataset at {destination}")
        print(f"Images: train={counts['train']}, val={counts['val']}, test={counts['test']}")
        return target_yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="HTTPS URL to a YOLO-format ZIP archive")
    parser.add_argument("--destination", type=Path, default=Path("training/dataset"))
    args = parser.parse_args()
    try:
        prepare(args.url, args.destination)
    except (OSError, ValueError, zipfile.BadZipFile, urllib.error.URLError, yaml.YAMLError) as error:
        print(f"ERROR: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
