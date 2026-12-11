"""Frozen box CSV export: tags, geometry, and an unchanged dataset."""

from __future__ import annotations

import csv
import importlib.util
import json
import socket
import sys
from pathlib import Path

import fiftyone as fo
import pytest
from PIL import Image

ROOT = Path(__file__).parents[1] / "scripts"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "export_box_and_attrs_to_csv", ROOT / "export_box_and_attrs_to_csv.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


export = load_script()


def mongod_reachable() -> bool:
    """True when a database is already listening for FiftyOne."""
    probe = socket.socket()
    probe.settimeout(0.3)
    try:
        probe.connect(("127.0.0.1", 27017))
    except OSError:
        return False
    finally:
        probe.close()
    return True


needs_mongo = pytest.mark.skipif(
    not mongod_reachable(),
    reason="mongod is not listening on 127.0.0.1:27017",
)


def test_parse_args_requires_labels_and_keeps_fields_optional():
    args = export.parse_args(
        [
            "--dataset",
            "BBM08S_head",
            "--out-dir",
            "out",
            "--sample-tags",
            "test_v401,keep",
            "--labels",
            "head",
            "--fields",
            "age:0-3,eye_open:0-2",
            "--dry-run",
        ]
    )
    assert args.sample_tags == ["test_v401", "keep"]
    assert args.labels == ["head"]
    assert args.fields == [export.FieldSpec("age", 0, 3), export.FieldSpec("eye_open", 0, 2)]
    assert args.label_field == "ground_truth"
    assert args.dry_run is True
    with pytest.raises(SystemExit):
        export.parse_args(["--dataset", "BBM08S_head", "--out-dir", "out", "--sample-tags", "test_v401"])
    with pytest.raises(SystemExit):
        export.parse_args(
            ["--dataset", "BBM08S_head", "--out-dir", "out", "--sample-tags", "test_v401", "--labels", " "]
        )
    with pytest.raises(SystemExit):
        export.parse_args(
            [
                "--dataset",
                "BBM08S_head",
                "--out-dir",
                "out",
                "--sample-tags",
                "test_v401",
                "--labels",
                "head",
                "--fields",
                "age,eye_open",
            ]
        )
    with pytest.raises(SystemExit):
        export.parse_args(
            [
                "--dataset",
                "BBM08S_head",
                "--out-dir",
                "out",
                "--sample-tags",
                "test_v401",
                "--labels",
                "head",
                "--fields",
                "age:3-0",
            ]
        )


def test_snapshot_names_join_filters_and_drop_field_colons():
    csv_name, json_name = export.snapshot_names(
        "public_data",
        ["lfwa"],
        ["head"],
        [export.FieldSpec("age", 0, 3), export.FieldSpec("eye_open", 0, 2)],
    )
    assert csv_name == "public_data_lfwa_head_age0-3_eye_open0-2.csv"
    assert json_name == "public_data_lfwa_head_age0-3_eye_open0-2.json"
    bare_csv, bare_json = export.snapshot_names("public_data", ["lfwa", "keep"], ["head"], [])
    assert bare_csv == "public_data_lfwa_keep_head.csv"
    assert bare_json == "public_data_lfwa_keep_head.json"


def test_ground_truth_tags_sort_and_drop_eval_tags():
    tags = ["face_side", "eval_err", "pred_face_frontal", "changed", "face_side"]
    assert export.ground_truth_tags(tags) == "changed|face_side"
    assert export.ground_truth_tags([]) == ""
    assert export.ground_truth_tags(None) == ""
    with pytest.raises(ValueError, match="Illegal tag"):
        export.ground_truth_tags(["face-side"])
    with pytest.raises(ValueError, match="Illegal tag"):
        export.ground_truth_tags(["a|b"])


def test_attribute_cells_one_hot_the_integer_and_blank_when_missing():
    spec = export.FieldSpec("age", 0, 3)
    detection = fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0])
    assert export.attribute_cells(detection, spec) == {
        "attr_age_0": "",
        "attr_age_1": "",
        "attr_age_2": "",
        "attr_age_3": "",
    }
    detection.set_attribute_value("age", 0)
    assert export.attribute_cells(detection, spec) == {
        "attr_age_0": "1",
        "attr_age_1": "0",
        "attr_age_2": "0",
        "attr_age_3": "0",
    }
    detection.set_attribute_value("age", 2)
    assert export.attribute_cells(detection, spec)["attr_age_2"] == "1"
    assert export.attribute_cells(detection, spec)["attr_age_0"] == "0"
    detection.set_attribute_value("age", 1.5)
    with pytest.raises(ValueError, match="not an integer"):
        export.attribute_cells(detection, spec)
    detection.set_attribute_value("age", 4)
    with pytest.raises(ValueError, match="outside 0-3"):
        export.attribute_cells(detection, spec)


def test_yolo_center_uses_box_center():
    assert export.yolo_center([0.1, 0.2, 0.3, 0.4]) == pytest.approx((0.25, 0.4, 0.3, 0.4))
    assert export.yolo_center([0.0, 0.0, 1.0, 1.0]) == (0.5, 0.5, 1.0, 1.0)
    with pytest.raises(ValueError, match="positive"):
        export.yolo_center([0.0, 0.0, 0.0, 0.2])


class BoxSample:
    """Enough of a FiftyOne sample for ``collect_rows``."""

    def __init__(self, sample_id: str, filepath: Path, detections: list[fo.Detection], metadata=None):
        self.id = sample_id
        self.filepath = str(filepath)
        self.metadata = metadata
        self.ground_truth = fo.Detections(detections=detections)

    def __getitem__(self, key: str):
        return getattr(self, key)


class ImageSize:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height


def test_collect_rows_freezes_geometry_and_keeps_other_labels(tmp_path):
    image = tmp_path / "images" / "a.jpg"
    save_image(image)
    head = fo.Detection(
        label="head",
        bounding_box=[0.1, 0.2, 0.3, 0.4],
        tags=["face_side", "eval_err", "pred_face_frontal", "changed", "face_side"],
    )
    head.set_attribute_value("age", 0)
    bare = fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0], tags=["eval_skip"])
    person = fo.Detection(label="person", bounding_box=[0.0, 0.0, 0.0, 0.2], tags=["face-side"])
    sample = BoxSample("sample-a", image, [head, bare, person])
    out_dir = tmp_path / "snapshot"
    rows = export.collect_rows(
        [sample],
        label_field="ground_truth",
        labels={"head"},
        fields=[export.FieldSpec("age", 0, 3), export.FieldSpec("eye_open", 0, 2)],
        out_dir=out_dir,
    )
    by_tags = {row["tags"]: row for row in rows}
    assert set(by_tags) == {"", "changed|face_side"}
    tagged = by_tags["changed|face_side"]
    assert tagged["sample_id"] == "sample-a"
    assert tagged["detection_id"] == str(head.id)
    assert tagged["path_img"] == "../images/a.jpg"
    assert tagged["label"] == "head"
    assert float(tagged["cx"]) == pytest.approx(0.25)
    assert float(tagged["cy"]) == pytest.approx(0.4)
    assert tagged["img_w"] == "12"
    assert tagged["img_h"] == "8"
    assert tagged["attr_age_0"] == "1"
    assert tagged["attr_age_1"] == "0"
    assert tagged["attr_age_3"] == "0"
    assert tagged["attr_eye_open_0"] == ""
    assert tagged["attr_eye_open_2"] == ""
    assert by_tags[""]["cx"] == "0.5"
    assert by_tags[""]["attr_age_0"] == ""
    assert by_tags[""]["attr_age_2"] == ""
    assert head.tags == ["face_side", "eval_err", "pred_face_frontal", "changed", "face_side"]
    summary = {
        "dataset": "BBM08S_head",
        "label_field": "ground_truth",
        "sample_tags": ["test_v401"],
        "tag_matching": "union",
        "labels": ["head"],
        "fields": ["age:0-3", "eye_open:0-2"],
        "columns": export.columns_for([export.FieldSpec("age", 0, 3), export.FieldSpec("eye_open", 0, 2)]),
        "boxes": len(rows),
    }
    csv_name, json_name = export.snapshot_names("BBM08S_head", ["test_v401"], ["head"], [
        export.FieldSpec("age", 0, 3),
        export.FieldSpec("eye_open", 0, 2),
    ])
    export.ensure_output_available(out_dir, csv_name, json_name)
    export.write_snapshot(out_dir, rows, summary, csv_name, json_name)
    with (out_dir / csv_name).open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert [row["detection_id"] for row in written] == [row["detection_id"] for row in rows]
    assert "class_id" not in written[0]
    sidecar = json.loads((out_dir / json_name).read_text(encoding="utf-8"))
    assert sidecar["fields"] == ["age:0-3", "eye_open:0-2"]
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        export.ensure_output_available(out_dir, csv_name, json_name)

    broken = fo.Detection(label="head", bounding_box=[0.1, 0.1, 0.2, 0.2], tags=["face-side"])
    with pytest.raises(ValueError, match="Illegal tag"):
        export.collect_rows(
            [BoxSample("sample-b", image, [broken])],
            label_field="ground_truth",
            labels={"head"},
            fields=[],
            out_dir=out_dir,
        )
    missing = tmp_path / "images" / "gone.jpg"
    save_image(missing)
    gone = BoxSample("sample-c", missing, [fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0])])
    missing.unlink()
    with pytest.raises(ValueError, match="Missing image"):
        export.collect_rows(
            [gone],
            label_field="ground_truth",
            labels={"head"},
            fields=[],
            out_dir=out_dir,
        )
    mismatched = BoxSample(
        "sample-d",
        image,
        [fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0])],
        metadata=ImageSize(10, 8),
    )
    with pytest.raises(ValueError, match="metadata is 10x8"):
        export.collect_rows(
            [mismatched],
            label_field="ground_truth",
            labels={"head"},
            fields=[],
            out_dir=out_dir,
        )


def save_image(path: Path, size: tuple[int, int] = (12, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "red").save(path)


def add_image(dataset: fo.Dataset, path: Path, tags: list[str], detections: list[fo.Detection]) -> str:
    return str(
        dataset.add_sample(
            fo.Sample(
                filepath=str(path),
                tags=tags,
                ground_truth=fo.Detections(detections=detections),
            )
        )
    )


@needs_mongo
def test_export_freezes_boxes_and_leaves_the_dataset(tmp_path):
    dataset = fo.Dataset()
    try:
        image = tmp_path / "images" / "a.jpg"
        save_image(image)
        head = fo.Detection(
            label="head",
            bounding_box=[0.1, 0.2, 0.3, 0.4],
            tags=["face_side", "eval_err", "pred_face_frontal", "changed", "face_side"],
        )
        head.set_attribute_value("age", 0)
        bare = fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0], tags=["eval_skip"])
        person = fo.Detection(label="person", bounding_box=[0.0, 0.0, 0.0, 0.2], tags=["face-side"])
        sample_id = add_image(dataset, image, ["test_v401", "keep"], [head, bare, person])
        other = tmp_path / "images" / "b.jpg"
        save_image(other)
        add_image(
            dataset,
            other,
            ["test_v401"],
            [fo.Detection(label="head", bounding_box=[0.1, 0.1, 0.2, 0.2], tags=["face_frontal"])],
        )
        skipped = tmp_path / "images" / "c.jpg"
        save_image(skipped)
        add_image(
            dataset,
            skipped,
            ["other"],
            [fo.Detection(label="head", bounding_box=[0.2, 0.2, 0.2, 0.2], tags=["occluded"])],
        )
        out_dir = tmp_path / "snapshot"
        args = export.parse_args(
            [
                "--dataset",
                dataset.name,
                "--out-dir",
                str(out_dir),
                "--sample-tags",
                "test_v401,keep",
                "--labels",
                "head",
                "--fields",
                "age:0-3,eye_open:0-2",
            ]
        )
        summary = export.export_dataset(args, dataset)
        assert summary["boxes"] == 3
        assert summary["images"] == 2
        assert summary["samples"] == 2
        assert summary["tag_matching"] == "union"
        assert summary["columns"] == [
            "sample_id",
            "detection_id",
            "path_img",
            "label",
            "tags",
            "cx",
            "cy",
            "w",
            "h",
            "img_w",
            "img_h",
            "attr_age_0",
            "attr_age_1",
            "attr_age_2",
            "attr_age_3",
            "attr_eye_open_0",
            "attr_eye_open_1",
            "attr_eye_open_2",
        ]
        csv_name, json_name = export.snapshot_names(
            dataset.name,
            ["test_v401", "keep"],
            ["head"],
            [export.FieldSpec("age", 0, 3), export.FieldSpec("eye_open", 0, 2)],
        )
        assert summary["csv"] == csv_name
        with (out_dir / csv_name).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert sorted(row["tags"] for row in rows) == ["", "changed|face_side", "face_frontal"]
        by_tags = {row["tags"]: row for row in rows}
        tagged = by_tags["changed|face_side"]
        assert tagged["sample_id"] == sample_id
        assert tagged["path_img"] == "../images/a.jpg"
        assert tagged["label"] == "head"
        assert float(tagged["cx"]) == pytest.approx(0.25)
        assert float(tagged["cy"]) == pytest.approx(0.4)
        assert float(tagged["w"]) == pytest.approx(0.3)
        assert float(tagged["h"]) == pytest.approx(0.4)
        assert tagged["img_w"] == "12"
        assert tagged["img_h"] == "8"
        assert tagged["attr_age_0"] == "1"
        assert tagged["attr_age_1"] == "0"
        assert tagged["attr_age_2"] == "0"
        assert tagged["attr_age_3"] == "0"
        assert tagged["attr_eye_open_0"] == ""
        assert tagged["attr_eye_open_2"] == ""
        assert by_tags[""]["cx"] == "0.5"
        assert by_tags[""]["attr_age_0"] == ""
        assert by_tags[""]["attr_age_3"] == ""
        assert "face_frontal" in {row["tags"] for row in rows}
        assert "occluded" not in {row["tags"] for row in rows}
        assert "class_id" not in rows[0]
        stored_tags = [list(det.tags or []) for det in dataset[sample_id].ground_truth.detections]
        assert ["face_side", "eval_err", "pred_face_frontal", "changed", "face_side"] in stored_tags
        sidecar = json.loads((out_dir / json_name).read_text(encoding="utf-8"))
        assert sidecar["dataset"] == dataset.name
        assert sidecar["csv"] == csv_name
        assert sidecar["sample_tags"] == ["test_v401", "keep"]
        assert sidecar["labels"] == ["head"]
        assert sidecar["fields"] == ["age:0-3", "eye_open:0-2"]
        with pytest.raises(ValueError, match="Refusing to overwrite"):
            export.export_dataset(args, dataset)
    finally:
        dataset.delete()


@needs_mongo
def test_dry_run_writes_nothing(tmp_path):
    dataset = fo.Dataset()
    try:
        image = tmp_path / "images" / "a.jpg"
        save_image(image)
        add_image(
            dataset,
            image,
            ["test_v401"],
            [fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0], tags=["face_frontal"])],
        )
        out_dir = tmp_path / "snapshot"
        args = export.parse_args(
            [
                "--dataset",
                dataset.name,
                "--out-dir",
                str(out_dir),
                "--sample-tags",
                "test_v401",
                "--labels",
                "head",
                "--dry-run",
            ]
        )
        summary = export.export_dataset(args, dataset)
        assert summary["boxes"] == 1
        assert not out_dir.exists()
    finally:
        dataset.delete()


@needs_mongo
def test_export_rejects_bad_snapshot_inputs(tmp_path):
    dataset = fo.Dataset()
    try:
        image = tmp_path / "images" / "a.jpg"
        save_image(image)
        add_image(
            dataset,
            image,
            ["test_v401"],
            [fo.Detection(label="head", bounding_box=[0.1, 0.1, 0.2, 0.2], tags=["face-side"])],
        )
        out_dir = tmp_path / "snapshot"
        args = export.parse_args(
            [
                "--dataset",
                dataset.name,
                "--out-dir",
                str(out_dir),
                "--sample-tags",
                "test_v401",
                "--labels",
                "head",
            ]
        )
        with pytest.raises(ValueError, match="Illegal tag"):
            export.export_dataset(args, dataset)
        assert not out_dir.exists()

        missing = fo.Dataset()
        try:
            gone = tmp_path / "images" / "gone.jpg"
            save_image(gone)
            add_image(
                missing,
                gone,
                ["test_v401"],
                [fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0])],
            )
            gone.unlink()
            missing_args = export.parse_args(
                [
                    "--dataset",
                    missing.name,
                    "--out-dir",
                    str(tmp_path / "missing"),
                    "--sample-tags",
                    "test_v401",
                    "--labels",
                    "head",
                ]
            )
            with pytest.raises(ValueError, match="Missing image"):
                export.export_dataset(missing_args, missing)
        finally:
            missing.delete()
    finally:
        dataset.delete()


@needs_mongo
def test_metadata_must_match_the_image(tmp_path):
    dataset = fo.Dataset()
    try:
        image = tmp_path / "images" / "a.jpg"
        save_image(image, (12, 8))
        sample = fo.Sample(
            filepath=str(image),
            tags=["test_v401"],
            metadata=fo.ImageMetadata(width=10, height=8),
            ground_truth=fo.Detections(
                detections=[fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0])]
            ),
        )
        dataset.add_sample(sample)
        args = export.parse_args(
            [
                "--dataset",
                dataset.name,
                "--out-dir",
                str(tmp_path / "snapshot"),
                "--sample-tags",
                "test_v401",
                "--labels",
                "head",
            ]
        )
        with pytest.raises(ValueError, match="metadata is 10x8"):
            export.export_dataset(args, dataset)
    finally:
        dataset.delete()
