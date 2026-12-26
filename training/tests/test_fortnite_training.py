"""Regression tests for Fortnite dataset preparation and AimBuddy class mapping."""

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prepare_fortnite_dataset import safe_extract, split_path
from train_fortnite import class_roles, validate_dataset


class FortniteRoleTests(unittest.TestCase):
    def test_maps_enemy_player_head_and_teammate_roles_in_class_order(self):
        self.assertEqual(
            class_roles(["enemy_player", "enemy_head", "person", "teammate", "loot", "vehicle", "ally"]),
            ["body", "head", "body", "ignore", "ignore", "ignore", "ignore"],
        )

    def test_single_fortnite_skin_class_maps_to_body_but_generic_object_does_not(self):
        self.assertEqual(class_roles(["fortnite_skin_detector"]), ["body"])
        with self.assertRaises(ValueError):
            class_roles(["objects"])

    def test_unknown_classes_are_ignored_but_a_body_class_is_required(self):
        self.assertEqual(class_roles(["enemy", "mystery", "object"]), ["body", "ignore", "ignore"])
        with self.assertRaises(ValueError):
            class_roles(["loot", "teammate"])


class FortniteDatasetTests(unittest.TestCase):
    def make_dataset(self, root: Path):
        for split, count in (("train", 30), ("valid", 10), ("test", 10)):
            images = root / split / "images"
            labels = root / split / "labels"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for index in range(count):
                stem = f"{split}_{index:03d}"
                (images / f"{stem}.jpg").write_bytes(b"not-decoded-by-validator")
                (labels / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
        (root / "data.yaml").write_text(
            yaml.safe_dump({
                "path": ".",
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "names": ["enemy_player", "teammate"],
            }),
            encoding="utf-8",
        )

    def test_validates_three_splits_and_preserves_role_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_dataset(root)
            _, names, roles, _, _ = validate_dataset(root / "data.yaml")
            self.assertEqual(names, ["enemy_player", "teammate"])
            self.assertEqual(roles, ["body", "ignore"])

    def test_rejects_dataset_with_no_positive_player_boxes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_dataset(root)
            for label in (root / "train" / "labels").glob("*.txt"):
                label.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "labelled body/player boxes"):
                validate_dataset(root / "data.yaml")

    def test_rejects_labels_outside_declared_class_range(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_dataset(root)
            label = root / "train" / "labels" / "train_000.txt"
            label.write_text("3 0.5 0.5 0.2 0.4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "class id 3 outside"):
                validate_dataset(root / "data.yaml")

    def test_resolves_valid_split_alias_and_requires_it_inside_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in ("train", "valid", "test"):
                folder = root / split / "images"
                folder.mkdir(parents=True)
                (folder / "frame.jpg").write_bytes(b"x")
            config = {"path": ".", "train": "train/images", "valid": "valid/images", "test": "test/images"}
            self.assertEqual(split_path(config, root / "data.yaml", "val", root), root / "valid" / "images")
            outside = root.parent / "outside"
            outside.mkdir(exist_ok=True)
            with self.assertRaisesRegex(ValueError, "outside the dataset archive"):
                split_path({"path": ".", "train": str(outside)}, root / "data.yaml", "train", root)

    def test_resolves_roboflow_paths_with_leading_parent_segments(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in ("train", "valid", "test"):
                folder = root / split / "images"
                folder.mkdir(parents=True)
                (folder / "frame.jpg").write_bytes(b"x")
            config = {
                "path": ".",
                "train": "../train/images",
                "val": "../valid/images",
                "test": "../test/images",
            }
            self.assertEqual(split_path(config, root / "data.yaml", "train", root), root / "train" / "images")

    def test_rejects_zip_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("../escape.txt", "bad")
            with self.assertRaisesRegex(ValueError, "Unsafe path"):
                safe_extract(archive, root / "out")


if __name__ == "__main__":
    unittest.main()
