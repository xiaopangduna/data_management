"""CSV detection import: field names, matching, and FiftyOne writes."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import sys
from pathlib import Path
import fiftyone as fo
import pytest
from PIL import Image

ROOT = Path(__file__).parents[1] / "scripts"


def load_script():
    spec = importlib.util.spec_from_file_location("update_box_and_attrs_from_csv", ROOT / "update_box_and_attrs_from_csv.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


csv_import = load_script()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]], extras: dict[str, str] | None = None) -> None:
    attrs = {
        "attr_Male": 1,
        "attr_Strong_Nose-Mouth_Lines": 0,
        "attr_5_o_Clock_Shadow": 2,
    }
    if extras:
        attrs.update(extras)
    fieldnames = ["path_img", "class_name", "class_id", "cx", "cy", "w", "h", "img_w", "img_h", *attrs]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            record = {
                "path_img": "lfw/a.jpg",
                "class_name": "head",
                "class_id": "0",
                "cx": "0.5",
                "cy": "0.5",
                "w": "1",
                "h": "1",
                "img_w": "8",
                "img_h": "8",
                **{key: str(value) for key, value in attrs.items()},
                **{key: str(value) for key, value in row.items()},
            }
            writer.writerow(record)


def test_attr_field_name_rules():
    assert csv_import.attr_field_name("attr_Male") == "male"
    assert csv_import.attr_field_name("attr_Middle_Aged") == "middle_aged"
    assert csv_import.attr_field_name("attr_Strong_Nose-Mouth_Lines") == "strong_nose_mouth_lines"
    assert csv_import.attr_field_name("attr_5_o_Clock_Shadow") == "n_5_o_clock_shadow"
    with pytest.raises(ValueError):
        csv_import.attr_field_name("Male")
    with pytest.raises(ValueError):
        csv_import.attr_field_name("attr_label")


def test_center_to_xywh_full_image():
    assert csv_import.center_to_xywh(0.5, 0.5, 1, 1) == [0.0, 0.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        csv_import.center_to_xywh(0.5, 0.5, 0, 1)


def test_parse_csv_and_reject_unknown_column(tmp_path):
    csv_path = tmp_path / "train.csv"
    image = tmp_path / "lfw" / "a.jpg"
    image.parent.mkdir()
    image.write_bytes(b"img")
    write_csv(csv_path, [{"path_img": "lfw/a.jpg"}])
    rows, mapping, issues = csv_import.parse_csv(csv_path)
    assert not issues
    assert mapping["attr_Male"] == "male"
    assert mapping["attr_5_o_Clock_Shadow"] == "n_5_o_clock_shadow"
    assert rows[0].attrs["n_5_o_clock_shadow"] == 2
    assert rows[0].class_name == "head"
    assert rows[0].class_id == 0
    assert rows[0].bbox == [0.0, 0.0, 1.0, 1.0]
    assert rows[0].filepath == image

    bad = tmp_path / "bad.csv"
    write_csv(bad, [{"path_img": "lfw/a.jpg"}])
    text = bad.read_text()
    bad.write_text(text.replace("attr_Male", "gender"))
    with pytest.raises(ValueError, match="Unexpected CSV columns"):
        csv_import.parse_csv(bad)


def test_parse_csv_keeps_requested_attrs(tmp_path):
    csv_path = tmp_path / "train.csv"
    write_csv(csv_path, [{"path_img": "lfw/a.jpg"}])
    rows, mapping, issues = csv_import.parse_csv(csv_path, ["Male", "n_5_o_clock_shadow"])
    assert not issues
    assert mapping == {"attr_Male": "male", "attr_5_o_Clock_Shadow": "n_5_o_clock_shadow"}
    assert rows[0].attrs == {"male": 1, "n_5_o_clock_shadow": 2}
    with pytest.raises(ValueError, match="Unknown attributes"):
        csv_import.parse_csv(csv_path, ["Beard"])


def test_parse_csv_no_attr_skips_attribute_columns(tmp_path):
    csv_path = tmp_path / "train.csv"
    write_csv(csv_path, [{"path_img": "lfw/a.jpg"}])
    rows, mapping, issues = csv_import.parse_csv(csv_path, [])
    assert not issues
    assert mapping == {}
    assert rows[0].attrs == {}
    assert rows[0].bbox == [0.0, 0.0, 1.0, 1.0]

    boxes = tmp_path / "boxes.csv"
    boxes.write_text(
        "path_img,class_name,cx,cy,w,h,img_w,img_h\n"
        "lfw/a.jpg,head,0.5,0.5,1,1,8,8\n",
        encoding="utf-8",
    )
    rows, mapping, issues = csv_import.parse_csv(boxes, [])
    assert not issues and mapping == {} and rows[0].class_name == "head"
    with pytest.raises(ValueError, match="CSV has no attr_"):
        csv_import.parse_csv(boxes)


def test_class_id_must_stay_consistent(tmp_path):
    csv_path = tmp_path / "train.csv"
    write_csv(
        csv_path,
        [
            {"path_img": "lfw/a.jpg", "class_name": "head", "class_id": "0"},
            {"path_img": "lfw/b.jpg", "class_name": "head", "class_id": "1"},
        ],
    )
    rows, _, issues = csv_import.parse_csv(csv_path)
    assert [row.path_img for row in rows] == ["lfw/a.jpg"]
    assert issues[0]["issue"] == "class_id_mismatch"
    assert issues[0]["old"] == "0" and issues[0]["new"] == "1"


def test_match_sha256_then_unique_phash(tmp_path):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"pixels")
    by_hash, by_phash = csv_import.index_hashes(
        ["1", "2", "3"],
        [sha(b"pixels"), sha(b"other"), ""],
        ["p1", "near", "near"],
    )
    sample_id, via, issue = csv_import.match_file(image, "lfw/a.jpg", by_hash, by_phash, lambda path: "nope")
    assert (sample_id, via, issue) == ("1", "sha256", None)

    miss = tmp_path / "b.jpg"
    miss.write_bytes(b"reencoded")
    sample_id, via, issue = csv_import.match_file(miss, "lfw/b.jpg", by_hash, by_phash, lambda path: "p1")
    assert (sample_id, via, issue) == ("1", "phash", None)

    sample_id, via, issue = csv_import.match_file(miss, "lfw/b.jpg", by_hash, by_phash, lambda path: "near")
    assert sample_id is None and issue["issue"] == "ambiguous_phash"


def add_image(dataset: fo.Dataset, directory: Path, name: str, data: bytes, digest: str, phash: str) -> str:
    path = directory / name
    Image.new("RGB", (8, 8)).save(path)
    path.write_bytes(data)
    sample = fo.Sample(filepath=str(path), tags=["imported"])
    sample["sha256"] = digest
    sample["phash"] = phash
    sample.metadata = fo.ImageMetadata(size_bytes=len(data), mime_type="image/jpeg", width=8, height=8)
    return str(dataset.add_sample(sample))


def test_apply_creates_box_and_int_fields(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dataset = fo.Dataset()
    try:
        dataset.add_sample_field("sha256", fo.StringField)
        dataset.add_sample_field("phash", fo.StringField)
        pixels = b"face-bytes"
        sample_id = add_image(dataset, tmp_path, "a.jpg", pixels, sha(pixels), "ph")
        csv_dir = tmp_path / "anno"
        csv_dir.mkdir()
        rel = csv_dir / "lfw"
        rel.mkdir()
        (rel / "a.jpg").write_bytes(pixels)
        csv_path = csv_dir / "train_73.csv"
        write_csv(csv_path, [{"path_img": "lfw/a.jpg"}])
        args = csv_import.parse_args(
            [
                "--dataset",
                dataset.name,
                "--csv",
                str(csv_path),
                "--sample-tags",
                "lfwa_train",
            ]
        )
        args.dataset = dataset.name

        class Fo:
            dataset_exists = staticmethod(lambda name: True)

            @staticmethod
            def load_dataset(name):
                return dataset

            Detection = fo.Detection
            Detections = fo.Detections
            EmbeddedDocumentField = fo.EmbeddedDocumentField
            IntField = fo.IntField

        assert csv_import.run(args, Fo, compute_phash=lambda path: "unused") == 0
        sample = dataset[sample_id]
        assert "lfwa_train" in sample.tags
        box = sample.ground_truth.detections[0]
        assert box.label == "head"
        assert box.bounding_box == [0.0, 0.0, 1.0, 1.0]
        assert box.male == 1
        assert box.strong_nose_mouth_lines == 0
        assert box["n_5_o_clock_shadow"] == 2
        assert csv_import.run(args, Fo, compute_phash=lambda path: "unused") == 0
        assert sample.ground_truth.detections[0].male == 1
        captured = capsys.readouterr().out
        assert "unchanged=1" in captured
        override = csv_import.parse_args(
            ["--dataset", dataset.name, "--csv", str(csv_path), "--label", "face"]
        )
        assert csv_import.run(override, Fo, compute_phash=lambda path: "unused") == 0
        labels = [item.label for item in dataset[sample_id].ground_truth.detections]
        assert labels == ["head", "face"]
    finally:
        dataset.delete()


def test_mismatch_without_replace_skips(tmp_path):
    dataset = fo.Dataset()
    try:
        path = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(path)
        det = fo.Detection(label="face", bounding_box=[0, 0, 1, 1])
        det.set_attribute_value("male", 0)
        sample = fo.Sample(
            filepath=str(path),
            ground_truth=fo.Detections(detections=[det]),
            metadata=fo.ImageMetadata(size_bytes=1, mime_type="image/jpeg", width=8, height=8),
        )
        sample_id = str(dataset.add_sample(sample))
        dataset.add_sample_field("ground_truth.detections.male", fo.IntField)
        row = csv_import.CsvRow(
            path_img="lfw/a.jpg",
            filepath=path,
            class_name="face",
            class_id=0,
            bbox=[0.0, 0.0, 1.0, 1.0],
            img_w=8,
            img_h=8,
            attrs={"male": 1},
            line=2,
        )
        match = csv_import.SampleMatch(row=row, sample_id=sample_id, via="sha256")
        created, updated, unchanged, issues = csv_import.apply_matches(
            dataset, fo, [match], "ground_truth", None, [], False, False
        )
        assert (created, updated, unchanged) == (0, 0, 0)
        assert issues[0]["issue"] == "field_mismatch"
        assert dataset[sample_id].ground_truth.detections[0].male == 0
        created, updated, unchanged, issues = csv_import.apply_matches(
            dataset, fo, [match], "ground_truth", None, ["lfwa_train"], True, False
        )
        assert updated == 1
        sample = dataset[sample_id]
        assert sample.ground_truth.detections[0].male == 1
        assert "changed" in sample.tags and "lfwa_train" in sample.tags
        assert any(row["issue"] == "replaced" for row in issues)
    finally:
        dataset.delete()


def test_cli_label_is_optional():
    args = csv_import.parse_args(["--dataset", "face", "--csv", "train.csv", "--label", "face"])
    assert args.label == "face" and args.label_field == "ground_truth"
    assert args.sample_tags == [] and not args.replace
    omitted = csv_import.parse_args(["--dataset", "face", "--csv", "train.csv"])
    assert omitted.label is None and omitted.attrs is None
    selected = csv_import.parse_args(
        ["--dataset", "face", "--csv", "train.csv", "--attrs", "Male, attr_Asian, male"]
    )
    assert selected.attrs == ["Male", "attr_Asian", "male"]
    skipped = csv_import.parse_args(["--dataset", "face", "--csv", "train.csv", "--attrs", "no_attr"])
    assert skipped.attrs == []
    with pytest.raises(SystemExit):
        csv_import.parse_args(["--dataset", "face", "--csv", "train.csv", "--attrs", " , "])
    with pytest.raises(SystemExit):
        csv_import.parse_args(["--dataset", "face", "--csv", "train.csv", "--attrs", "no_attr,Male"])
