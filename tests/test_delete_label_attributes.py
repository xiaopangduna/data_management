"""Delete detection attribute fields from a dataset."""
import importlib.util
import sys
from pathlib import Path

import fiftyone as fo
import pytest
from PIL import Image

ROOT = Path(__file__).parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


delete = load_script("delete_label_attributes")
FIELDS = ["eyeglasses", "male", "young"]


def test_parse_args_rejects_reserved_fields():
    args = delete.parse_args(
        ["--dataset", "BBM08S_head", "--fields", "eyeglasses,male,young", "--classes", "head", "--dry-run"]
    )
    assert args.fields == FIELDS
    assert args.classes == ["head"]
    assert args.dry_run is True
    with pytest.raises(SystemExit):
        delete.parse_args(["--dataset", "BBM08S_head", "--fields", "label"])
    with pytest.raises(SystemExit):
        delete.parse_args(["--dataset", "BBM08S_head", "--fields", " "])


def add_sample(dataset: fo.Dataset, directory: Path) -> str:
    path = directory / "a.jpg"
    Image.new("RGB", (8, 8)).save(path)
    head = fo.Detection(label="head", bounding_box=[0.1, 0.1, 0.2, 0.2])
    person = fo.Detection(label="person", bounding_box=[0.4, 0.4, 0.2, 0.2])
    head.set_attribute_value("eyeglasses", 0)
    head.set_attribute_value("male", 1)
    head.set_attribute_value("young", 1)
    head.set_attribute_value("age", 2)
    person.set_attribute_value("male", 0)
    person.set_attribute_value("age", 1)
    return str(
        dataset.add_sample(
            fo.Sample(
                filepath=str(path),
                ground_truth=fo.Detections(detections=[head, person]),
            )
        )
    )


def declare_fields(dataset: fo.Dataset, names: list[str]) -> None:
    for name in names:
        path = f"ground_truth.detections.{name}"
        if path not in dataset.get_field_schema(flat=True):
            dataset.add_sample_field(path, fo.IntField)


def test_apply_delete_drops_schema_on_every_box(tmp_path):
    dataset = fo.Dataset()
    try:
        sample_id = add_sample(dataset, tmp_path)
        declare_fields(dataset, FIELDS + ["age"])
        updated, dropped, dynamic, issues = delete.apply_delete(
            dataset, "ground_truth", FIELDS, None, dry_run=False
        )
        assert dropped == FIELDS
        assert dynamic == []
        assert issues == []
        assert updated == 0
        schema = dataset.get_field_schema(flat=True)
        for name in FIELDS:
            assert f"ground_truth.detections.{name}" not in schema
        assert "ground_truth.detections.age" in schema
        loaded = dataset[sample_id].ground_truth.detections
        assert loaded[0].has_attribute("eyeglasses") is False
        assert loaded[0].has_attribute("male") is False
        assert loaded[0].get_attribute_value("age") == 2
        assert loaded[1].has_attribute("male") is False
        assert loaded[1].get_attribute_value("age") == 1
    finally:
        dataset.delete()


def test_dry_run_does_not_delete_schema(tmp_path):
    dataset = fo.Dataset()
    try:
        sample_id = add_sample(dataset, tmp_path)
        declare_fields(dataset, FIELDS)
        updated, dropped, dynamic, issues = delete.apply_delete(
            dataset, "ground_truth", FIELDS, None, dry_run=True
        )
        assert dropped == FIELDS
        assert dynamic == []
        assert issues == []
        assert updated == 0
        schema = dataset.get_field_schema(flat=True)
        for name in FIELDS:
            assert f"ground_truth.detections.{name}" in schema
        loaded = dataset[sample_id].ground_truth.detections
        assert loaded[0].get_attribute_value("male") == 1
    finally:
        dataset.delete()


def test_classes_clears_only_matching_boxes(tmp_path):
    dataset = fo.Dataset()
    try:
        sample_id = add_sample(dataset, tmp_path)
        declare_fields(dataset, FIELDS)
        updated, dropped, dynamic, issues = delete.apply_delete(
            dataset, "ground_truth", FIELDS, {"head"}, dry_run=False
        )
        assert dropped == []
        assert dynamic == FIELDS
        assert issues == []
        assert updated == 1
        schema = dataset.get_field_schema(flat=True)
        assert "ground_truth.detections.male" in schema
        loaded = dataset[sample_id].ground_truth.detections
        assert loaded[0].has_attribute("male") is False
        assert loaded[0].has_attribute("eyeglasses") is False
        assert loaded[0].get_attribute_value("age") == 2
        assert loaded[1].get_attribute_value("male") == 0
    finally:
        dataset.delete()


def test_dynamic_fields_without_schema_are_scanned(tmp_path):
    dataset = fo.Dataset()
    try:
        sample_id = add_sample(dataset, tmp_path)
        updated, dropped, dynamic, issues = delete.apply_delete(
            dataset, "ground_truth", ["male"], None, dry_run=False
        )
        assert dropped == []
        assert dynamic == ["male"]
        assert issues[0]["issue"] == "missing_schema"
        assert updated == 2
        loaded = dataset[sample_id].ground_truth.detections
        assert loaded[0].has_attribute("male") is False
        assert loaded[1].has_attribute("male") is False
        assert loaded[0].get_attribute_value("eyeglasses") == 0
    finally:
        dataset.delete()
