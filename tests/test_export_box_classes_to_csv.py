"""Classification CSV export: class ids, box geometry, and an unchanged dataset."""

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
        "export_box_classes_to_csv", ROOT / "export_box_classes_to_csv.py"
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


def test_parse_args_requires_classes_and_sample_tags():
    args = export.parse_args(
        [
            "--dataset",
            "BBM08S_head",
            "--out-dir",
            "out",
            "--sample-tags",
            "train_v302,keep",
            "--classes",
            "head-eye_open_0,head-eye_open_1,head-eye_open_2",
            "--dry-run",
        ]
    )
    assert args.sample_tags == ["train_v302", "keep"]
    assert args.classes == ["head-eye_open_0", "head-eye_open_1", "head-eye_open_2"]
    assert args.label_field == "ground_truth"
    assert args.dry_run is True
    assert export.output_stem(["train_v302"]) == "train_v302"
    assert export.output_stem(["train_v302", "keep"]) == "train_v302_keep"
    with pytest.raises(ValueError, match="single file name"):
        export.output_stem(["train/v302"])
    with pytest.raises(SystemExit):
        export.parse_args(
            [
                "--dataset",
                "BBM08S_head",
                "--out-dir",
                "out",
                "--split",
                "train_v302",
                "--sample-tags",
                "train_v302",
                "--classes",
                "head",
            ]
        )
    with pytest.raises(SystemExit):
        export.parse_args(["--dataset", "BBM08S_head", "--out-dir", "out", "--sample-tags", "train_v302"])
    with pytest.raises(SystemExit):
        export.parse_args(
            ["--dataset", "BBM08S_head", "--out-dir", "out", "--classes", "head", "--sample-tags", " "]
        )
    with pytest.raises(SystemExit):
        export.parse_args(
            [
                "--dataset",
                "BBM08S_head",
                "--out-dir",
                "out",
                "--sample-tags",
                "train_v302",
                "--classes",
                "head,head",
            ]
        )


def test_parse_classes_splits_on_the_first_hyphen_and_numbers_in_order():
    plain = export.parse_classes(["baby_head", "adult_head"])
    assert plain.rules == ()
    assert plain.plain_labels == frozenset({"baby_head", "adult_head"})
    assert plain.class_id("adult_head") == 1
    spec = export.parse_classes(["head-eye_open_0", "head-eye_open_2"])
    assert spec.rules == (
        ("head", "eye_open_0", "head-eye_open_0"),
        ("head", "eye_open_2", "head-eye_open_2"),
    )
    assert spec.tag_labels == frozenset({"head"})
    assert spec.class_id("head-eye_open_2") == 1
    mixed = export.parse_classes(["head-age_0", "baby_body"])
    assert mixed.plain_labels == frozenset({"baby_body"})
    with pytest.raises(ValueError, match="overlaps a tagged label"):
        export.parse_classes(["head", "head-age_0"])
    with pytest.raises(ValueError, match="label-tag"):
        export.parse_classes(["head-"])
    with pytest.raises(ValueError, match="label-tag"):
        export.parse_classes(["-age_0"])


def detection(label, *tags, box=(0.1, 0.2, 0.3, 0.4)):
    return fo.Detection(label=label, bounding_box=list(box), tags=list(tags))


def test_tag_match_keeps_one_exact_tag_and_counts_the_rest():
    spec = export.parse_classes(["head-eye_open_0", "head-eye_open_1", "head-eye_open_2"])
    assert export.tag_match_kind(detection("head", "eye_open_0"), spec) == ("keep", "head-eye_open_0")
    assert export.tag_match_kind(detection("head", "eye_open_1", "eye_open_2"), spec)[0] == "multi"
    assert export.tag_match_kind(detection("head"), spec)[0] == "omit"
    assert export.tag_match_kind(detection("head", "eye_1"), spec)[0] == "omit"
    assert export.tag_match_kind(detection("person", "eye_open_0"), spec)[0] == "skip"
    mixed = export.parse_classes(["head-age_0", "baby_body"])
    assert export.tag_match_kind(detection("baby_body", "age_2"), mixed) == ("keep", "baby_body")
    assert export.tag_match_kind(detection("head", "age_0"), mixed) == ("keep", "head-age_0")
    plain = export.parse_classes(["baby_head", "adult_head"])
    assert export.tag_match_kind(detection("adult_head"), plain) == ("keep", "adult_head")
    assert export.tag_match_kind(detection("head", "age_0"), plain)[0] == "skip"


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


def save_image(path: Path, size: tuple[int, int] = (12, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "red").save(path)


def test_collect_rows_writes_class_ids_and_skips_other_labels(tmp_path):
    image = tmp_path / "images" / "a.jpg"
    save_image(image)
    open_eye = detection("head", "eye_open_0", "eval_err")
    shut = detection("head", "eye_open_2", box=(0.0, 0.0, 1.0, 1.0))
    both = detection("head", "eye_open_0", "eye_open_1")
    bare = detection("head")
    person = detection("person", "eye_open_0", box=(0.0, 0.0, 0.0, 0.2))
    sample = BoxSample("sample-a", image, [open_eye, shut, both, bare, person])
    other = tmp_path / "images" / "b.jpg"
    save_image(other)
    empty = BoxSample("sample-b", other, [detection("face")])
    spec = export.parse_classes(["head-eye_open_0", "head-eye_open_1", "head-eye_open_2"])
    collected = export.collect_rows([sample, empty], label_field="ground_truth", spec=spec, out_dir=tmp_path / "out")
    by_name = {row["class_name"]: row for row in collected.rows}
    assert set(by_name) == {"head-eye_open_0", "head-eye_open_2"}
    assert by_name["head-eye_open_0"]["class_id"] == "0"
    assert by_name["head-eye_open_2"]["class_id"] == "2"
    assert by_name["head-eye_open_0"]["path_img"] == "../images/a.jpg"
    assert float(by_name["head-eye_open_0"]["cx"]) == pytest.approx(0.25)
    assert float(by_name["head-eye_open_0"]["cy"]) == pytest.approx(0.4)
    assert by_name["head-eye_open_0"]["w"] == "0.3"
    assert by_name["head-eye_open_0"]["h"] == "0.4"
    assert by_name["head-eye_open_0"]["img_w"] == "12"
    assert by_name["head-eye_open_0"]["img_h"] == "8"
    assert by_name["head-eye_open_0"]["sample_id"] == "sample-a"
    assert by_name["head-eye_open_0"]["detection_id"] == open_eye.id
    assert by_name["head-eye_open_2"]["sample_id"] == "sample-a"
    assert by_name["head-eye_open_2"]["detection_id"] == shut.id
    assert by_name["head-eye_open_2"]["cx"] == "0.5"
    assert collected.omitted_boxes == 1
    assert collected.multi_tag_boxes == 1
    assert collected.negative_images == 1
    assert open_eye.tags == ["eye_open_0", "eval_err"]
    assert set(by_name["head-eye_open_0"]) == set(export.COLUMNS)
    with pytest.raises(ValueError, match="No boxes matched"):
        export.require_boxes(export.Collected([], 1, 0, 1))


def test_collect_rows_rejects_bad_boxes_and_missing_images(tmp_path):
    image = tmp_path / "images" / "a.jpg"
    save_image(image)
    spec = export.parse_classes(["head"])
    out_dir = tmp_path / "out"
    broken = detection("head", box=(0.1, 0.1, 0.0, 0.2))
    with pytest.raises(ValueError, match="positive"):
        export.collect_rows(
            [BoxSample("sample-a", image, [broken])],
            label_field="ground_truth",
            spec=spec,
            out_dir=out_dir,
        )
    unlabeled = fo.Detection(label=" ", bounding_box=[0.0, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="Empty class label"):
        export.collect_rows(
            [BoxSample("sample-b", image, [unlabeled])],
            label_field="ground_truth",
            spec=spec,
            out_dir=out_dir,
        )
    missing = tmp_path / "images" / "gone.jpg"
    save_image(missing)
    gone = BoxSample("sample-c", missing, [detection("head", box=(0.0, 0.0, 1.0, 1.0))])
    missing.unlink()
    with pytest.raises(ValueError, match="Missing image"):
        export.collect_rows([gone], label_field="ground_truth", spec=spec, out_dir=out_dir)
    mismatched = BoxSample(
        "sample-d",
        image,
        [detection("head", box=(0.0, 0.0, 1.0, 1.0))],
        metadata=ImageSize(10, 8),
    )
    with pytest.raises(ValueError, match="metadata is 10x8"):
        export.collect_rows([mismatched], label_field="ground_truth", spec=spec, out_dir=out_dir)
    class Nameless:
        label = "head"
        tags: list[str] = []
        bounding_box = [0.0, 0.0, 1.0, 1.0]
        id = ""

    class NamelessSample:
        id = "sample-e"
        metadata = None

        def __init__(self, filepath: Path):
            self.filepath = str(filepath)
            self.ground_truth = type("Label", (), {"detections": [Nameless()]})()

        def __getitem__(self, key: str):
            return getattr(self, key)

    with pytest.raises(ValueError, match="detection has no id"):
        export.collect_rows(
            [NamelessSample(image)],
            label_field="ground_truth",
            spec=spec,
            out_dir=out_dir,
        )


def test_write_snapshot_refuses_to_overwrite(tmp_path):
    rows = [
        {
            "sample_id": "sample-a",
            "detection_id": "det-a",
            "path_img": "images/a.jpg",
            "class_name": "head-eye_open_0",
            "class_id": "0",
            "cx": "0.25",
            "cy": "0.4",
            "w": "0.3",
            "h": "0.4",
            "img_w": "12",
            "img_h": "8",
        }
    ]
    summary = {"split": "train_v302", "boxes": 1}
    csv_name, json_name = export.snapshot_names("train_v302")
    assert (csv_name, json_name) == ("train_v302.csv", "train_v302.json")
    export.ensure_output_available(tmp_path, csv_name, json_name)
    export.write_snapshot(tmp_path, rows, summary, csv_name, json_name)
    with (tmp_path / csv_name).open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert list(written[0]) == list(export.COLUMNS)
    assert written[0]["class_id"] == "0"
    sidecar = json.loads((tmp_path / json_name).read_text(encoding="utf-8"))
    assert sidecar["boxes"] == 1
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        export.ensure_output_available(tmp_path, csv_name, json_name)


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
def test_export_uses_tag_union_and_leaves_the_dataset(tmp_path):
    dataset = fo.Dataset()
    try:
        image = tmp_path / "images" / "a.jpg"
        save_image(image)
        open_eye = detection("head", "eye_open_0", "eval_err")
        sample_id = add_image(dataset, image, ["train_v302"], [open_eye, detection("head")])
        other = tmp_path / "images" / "b.jpg"
        save_image(other)
        add_image(dataset, other, ["extra"], [detection("head", "eye_open_2", box=(0.0, 0.0, 1.0, 1.0))])
        skipped = tmp_path / "images" / "c.jpg"
        save_image(skipped)
        add_image(dataset, skipped, ["hold"], [detection("head", "eye_open_1", box=(0.2, 0.2, 0.2, 0.2))])
        out_dir = tmp_path / "snapshot"
        args = export.parse_args(
            [
                "--dataset",
                dataset.name,
                "--out-dir",
                str(out_dir),
                "--sample-tags",
                "train_v302,extra",
                "--classes",
                "head-eye_open_0,head-eye_open_1,head-eye_open_2",
            ]
        )
        summary = export.export_dataset(args, dataset)
        assert summary["boxes"] == 2
        assert summary["images"] == 2
        assert summary["samples"] == 2
        assert summary["negative_images"] == 0
        assert summary["omitted_boxes"] == 1
        assert summary["multi_tag_boxes"] == 0
        assert summary["tag_matching"] == "union"
        assert summary["split"] == "train_v302_extra"
        assert summary["csv"] == "train_v302_extra.csv"
        with (out_dir / "train_v302_extra.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert sorted(row["class_id"] for row in rows) == ["0", "2"]
        stored = dataset[sample_id].ground_truth.detections
        assert stored[0].label == "head"
        assert list(stored[0].tags) == ["eye_open_0", "eval_err"]
        kept = next(row for row in rows if row["class_id"] == "0")
        assert kept["sample_id"] == sample_id
        assert kept["detection_id"] == stored[0].id
        assert all(row["sample_id"] and row["detection_id"] for row in rows)
        with pytest.raises(ValueError, match="Refusing to overwrite"):
            export.export_dataset(args, dataset)
    finally:
        dataset.delete()


@needs_mongo
def test_dry_run_and_empty_match_write_nothing(tmp_path):
    dataset = fo.Dataset()
    try:
        image = tmp_path / "images" / "a.jpg"
        save_image(image)
        add_image(dataset, image, ["train_v302"], [detection("head", "eye_open_0")])
        out_dir = tmp_path / "snapshot"
        args = export.parse_args(
            [
                "--dataset",
                dataset.name,
                "--out-dir",
                str(out_dir),
                "--sample-tags",
                "train_v302",
                "--classes",
                "head-eye_open_0",
                "--dry-run",
            ]
        )
        summary = export.export_dataset(args, dataset)
        assert summary["boxes"] == 1
        assert not out_dir.exists()
        empty_args = export.parse_args(
            [
                "--dataset",
                dataset.name,
                "--out-dir",
                str(out_dir),
                "--sample-tags",
                "train_v302",
                "--classes",
                "baby_head",
            ]
        )
        with pytest.raises(ValueError, match="No boxes matched"):
            export.export_dataset(empty_args, dataset)
        assert not out_dir.exists()
    finally:
        dataset.delete()
