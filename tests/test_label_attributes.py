"""Copy label tags onto fields, then write those fields back to tags."""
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


attributes = load_script("update_label_attributes_from_tags")
tags_from = load_script("update_tags_from_attributes")
FIELDS = ["age"]


def test_one_age_tag_plans_that_integer():
    detection = fo.Detection(label="head", tags=["ignore", "age_12"], bounding_box=[0.1, 0.1, 0.2, 0.2])
    writes, issues, overwrites, tags, changed = attributes.plan_detection(detection, {"head"}, FIELDS)
    assert writes == {"age": 12}
    assert issues == []
    assert overwrites == []
    assert tags == ["ignore", "age_12"]
    assert changed is False


def test_several_age_tags_plan_err_more_without_a_value():
    detection = fo.Detection(label="head", tags=["age_1", "age_3", "ignore"], bounding_box=[0.1, 0.1, 0.2, 0.2])
    writes, issues, overwrites, tags, changed = attributes.plan_detection(detection, {"head"}, FIELDS)
    assert writes == {}
    assert overwrites == []
    assert issues[0]["issue"] == "conflict"
    assert issues[0]["detail"] == "age_1,age_3"
    assert tags == ["age_1", "age_3", "ignore", "err_more_age"]
    assert changed is True


def test_no_age_tag_plans_err_miss():
    detection = fo.Detection(label="head", tags=["ignore"], bounding_box=[0.1, 0.1, 0.2, 0.2])
    writes, issues, _overwrites, tags, changed = attributes.plan_detection(detection, {"head"}, FIELDS)
    assert writes == {}
    assert issues[0]["issue"] == "missing_tag"
    assert issues[0]["detail"] == "missing tag: age"
    assert tags == ["ignore", "err_miss_age"]
    assert changed is True


def test_field_names_reject_a_range():
    args = attributes.parse_args(
        [
            "--dataset", "BBM08S_head",
            "--sample-tags", "pred_v121_bad",
            "--classes", "head",
            "--fields", "age,eye_open",
            "--fields", "occ",
            "--dry-run",
        ]
    )
    assert attributes.flatten_fields(args.fields) == ["age", "eye_open", "occ"]
    with pytest.raises(SystemExit):
        attributes.parse_args(
            ["--dataset", "BBM08S_head", "--sample-tags", "relabel", "--classes", "head", "--fields", "age:0-3"]
        )
    with pytest.raises(ValueError, match="Duplicate field"):
        attributes.flatten_fields([["age"], ["age"]])


def test_apply_attributes_writes_fields_and_keeps_tags(tmp_path):
    dataset = fo.Dataset()
    try:
        path = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(path)
        sample_id = str(dataset.add_sample(fo.Sample(
            filepath=str(path),
            tags=["pred_v121_bad"],
            ground_truth=fo.Detections(detections=[
                fo.Detection(label="head", tags=["age_2", "ignore"], bounding_box=[0.1, 0.1, 0.2, 0.2]),
                fo.Detection(label="head", tags=["age_1", "age_3"], bounding_box=[0.3, 0.3, 0.2, 0.2]),
                fo.Detection(label="head", tags=["ignore"], bounding_box=[0.4, 0.4, 0.2, 0.2]),
                fo.Detection(label="person", tags=["age_1"], bounding_box=[0.5, 0.5, 0.2, 0.2]),
            ]),
        )))
        updated, unchanged, issues, overwrites = attributes.apply_attributes(
            dataset, [sample_id], "ground_truth", {"head"}, FIELDS, dry_run=False,
        )
        assert (updated, unchanged) == (1, 2)
        assert overwrites == []
        assert [row["issue"] for row in issues] == ["conflict", "missing_tag"]
        assert issues[0]["detail"] == "age_1,age_3"
        assert issues[1]["detail"] == "missing tag: age"
        loaded = dataset[sample_id].ground_truth.detections
        assert loaded[0].get_attribute_value("age") == 2
        assert loaded[0].tags == ["age_2", "ignore"]
        assert loaded[1].has_attribute("age") is False
        assert loaded[1].tags == ["age_1", "age_3", "err_more_age"]
        assert loaded[2].has_attribute("age") is False
        assert loaded[2].tags == ["ignore", "err_miss_age"]
        assert loaded[3].has_attribute("age") is False
        assert dataset[sample_id].tags == ["pred_v121_bad", "err"]
    finally:
        dataset.delete()


def test_dry_run_does_not_write_fields(tmp_path):
    dataset = fo.Dataset()
    try:
        path = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(path)
        sample_id = str(dataset.add_sample(fo.Sample(
            filepath=str(path),
            tags=["relabel"],
            ground_truth=fo.Detections(detections=[
                fo.Detection(label="head", tags=["age_1"], bounding_box=[0.1, 0.1, 0.2, 0.2]),
            ]),
        )))
        updated, unchanged, issues, overwrites = attributes.apply_attributes(
            dataset, [sample_id], "ground_truth", {"head"}, FIELDS, dry_run=True,
        )
        assert (updated, unchanged, issues, overwrites) == (1, 0, [], [])
        assert dataset[sample_id].ground_truth.detections[0].has_attribute("age") is False
        assert dataset[sample_id].tags == ["relabel"]
    finally:
        dataset.delete()


def test_overwriting_a_stored_value_tags_the_sample(tmp_path):
    dataset = fo.Dataset()
    try:
        path = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(path)
        filled = fo.Detection(label="head", tags=["age_1"], bounding_box=[0.1, 0.1, 0.2, 0.2])
        replaced = fo.Detection(label="head", tags=["age_2", "ignore"], bounding_box=[0.3, 0.3, 0.2, 0.2])
        replaced.set_attribute_value("age", "0")
        same = fo.Detection(label="head", tags=["age_2"], bounding_box=[0.5, 0.5, 0.2, 0.2])
        same.set_attribute_value("age", "2")
        sample_id = str(dataset.add_sample(fo.Sample(
            filepath=str(path),
            tags=["train_v001_copy"],
            ground_truth=fo.Detections(detections=[filled, replaced, same]),
        )))
        updated, unchanged, issues, overwrites = attributes.apply_attributes(
            dataset, [sample_id], "ground_truth", {"head"}, FIELDS, dry_run=False,
        )
        assert (updated, unchanged, issues) == (2, 1, [])
        assert overwrites[0]["issue"] == "overwritten"
        assert overwrites[0]["old"] == "0"
        assert overwrites[0]["new"] == "2"
        assert overwrites[0]["field"] == "age"
        loaded = dataset[sample_id]
        boxes = loaded.ground_truth.detections
        assert boxes[0].get_attribute_value("age") == 1
        assert boxes[0].tags == ["age_1"]
        assert boxes[1].get_attribute_value("age") == 2
        assert boxes[1].tags == ["age_2", "ignore"]
        assert boxes[2].tags == ["age_2"]
        assert loaded.tags == ["train_v001_copy", "changed"]
    finally:
        dataset.delete()


def test_dry_run_reports_overwrites_without_tagging(tmp_path):
    dataset = fo.Dataset()
    try:
        path = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(path)
        replaced = fo.Detection(label="head", tags=["age_2"], bounding_box=[0.1, 0.1, 0.2, 0.2])
        replaced.set_attribute_value("age", "0")
        sample_id = str(dataset.add_sample(fo.Sample(
            filepath=str(path),
            tags=["train_v001_copy"],
            ground_truth=fo.Detections(detections=[replaced]),
        )))
        updated, unchanged, issues, overwrites = attributes.apply_attributes(
            dataset, [sample_id], "ground_truth", {"head"}, FIELDS, dry_run=True,
        )
        assert (updated, unchanged, issues) == (1, 0, [])
        assert overwrites[0]["old"] == "0"
        assert overwrites[0]["new"] == "2"
        loaded = dataset[sample_id]
        assert loaded.ground_truth.detections[0].get_attribute_value("age") == "0"
        assert loaded.tags == ["train_v001_copy"]
    finally:
        dataset.delete()


def test_a_single_tag_clears_the_error_tags(tmp_path):
    dataset = fo.Dataset()
    try:
        path = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(path)
        sample_id = str(dataset.add_sample(fo.Sample(
            filepath=str(path),
            tags=["train", "err"],
            ground_truth=fo.Detections(detections=[
                fo.Detection(label="head", tags=["age_4", "err_more_age", "err_miss_age"], bounding_box=[0.1, 0.1, 0.2, 0.2]),
            ]),
        )))
        updated, unchanged, issues, overwrites = attributes.apply_attributes(
            dataset, [sample_id], "ground_truth", {"head"}, FIELDS, dry_run=False,
        )
        assert (updated, unchanged, issues, overwrites) == (1, 0, [], [])
        loaded = dataset[sample_id]
        box = loaded.ground_truth.detections[0]
        assert box.get_attribute_value("age") == 4
        assert box.tags == ["age_4"]
        assert loaded.tags == ["train"]
    finally:
        dataset.delete()


def test_tags_for_value_replace_only_that_family():
    spec = tags_from.FieldSpec("age", 0, 2)
    assert tags_from.tags_for_value(["ignore", "age_0", "age_2"], spec, "1") == (["ignore", "age_1"], True)
    assert tags_from.tags_for_value(["age_2"], spec, "2") == (["age_2"], False)
    assert tags_from.tags_for_value(["ignore"], spec, "0") == (["ignore", "age_0"], True)
    assert tags_from.tags_for_value(None, spec, "0") == (["age_0"], True)


def test_apply_tag_sync_marks_only_disagreements(tmp_path):
    dataset = fo.Dataset()
    try:
        path = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(path)
        same = fo.Detection(label="head", tags=["age_2", "ignore"], bounding_box=[0.1, 0.1, 0.2, 0.2])
        same.set_attribute_value("age", "2")
        edited = fo.Detection(label="head", tags=["age_0"], bounding_box=[0.3, 0.3, 0.2, 0.2])
        edited.set_attribute_value("age", "1")
        created = fo.Detection(label="head", tags=[], bounding_box=[0.4, 0.4, 0.2, 0.2])
        created.set_attribute_value("age", "0")
        missing = fo.Detection(label="head", tags=["age_2"], bounding_box=[0.5, 0.5, 0.2, 0.2])
        other = fo.Detection(label="person", tags=["age_0"], bounding_box=[0.6, 0.6, 0.2, 0.2])
        other.set_attribute_value("age", "1")
        changed_id = str(dataset.add_sample(fo.Sample(
            filepath=str(path),
            tags=["cvat_cvat_head_261013"],
            ground_truth=fo.Detections(detections=[same, edited, created, missing, other]),
        )))
        still_path = tmp_path / "b.jpg"
        Image.new("RGB", (8, 8)).save(still_path)
        still = fo.Detection(label="head", tags=["age_0"], bounding_box=[0.1, 0.1, 0.2, 0.2])
        still.set_attribute_value("age", "0")
        still_id = str(dataset.add_sample(fo.Sample(
            filepath=str(still_path),
            tags=["cvat_cvat_head_261013"],
            ground_truth=fo.Detections(detections=[still]),
        )))
        changed, unchanged, issues = tags_from.apply_tag_sync(
            dataset,
            [changed_id, still_id],
            "ground_truth",
            {"head"},
            [tags_from.FieldSpec("age", 0, 2)],
            dry_run=False,
        )
        assert (changed, unchanged) == (1, 1)
        assert [row["issue"] for row in issues] == ["missing_attribute"]
        loaded = dataset[changed_id]
        boxes = loaded.ground_truth.detections
        assert boxes[0].tags == ["age_2", "ignore"]
        assert boxes[1].tags == ["age_1"]
        assert boxes[2].tags == ["age_0"]
        assert boxes[3].tags == ["age_2"]
        assert boxes[4].tags == ["age_0"]
        assert loaded.tags == ["cvat_cvat_head_261013", "changed"]
        assert dataset[still_id].tags == ["cvat_cvat_head_261013"]
    finally:
        dataset.delete()
