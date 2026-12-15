"""Write selected prediction tags from an expanded CSV without moving boxes."""

from __future__ import annotations

import csv
import importlib.util
import socket
import sys
from pathlib import Path

import fiftyone as fo
import pytest
from PIL import Image

ROOT = Path(__file__).parents[1] / "scripts"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "update_detection_pred_and_eval_tags_from_box_attr_prediction_csv",
        ROOT / "update_detection_pred_and_eval_tags_from_box_attr_prediction_csv.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = load_script()
ATTRS = ["age_2", "age_3"]
BOX = [0.1, 0.2, 0.3, 0.4]
MOVED = [0.16, 0.2, 0.3, 0.4]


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


def test_parse_args_requires_attrs():
    args = script.parse_args(
        ["--dataset", "BBM08S_head", "--csv", "preds.csv", "--attrs", "age_2, age_3", "--dry-run"]
    )
    assert args.attrs == ["age_2", "age_3"]
    assert args.label_field == "ground_truth"
    assert args.dry_run is True
    with pytest.raises(SystemExit):
        script.parse_args(["--dataset", "BBM08S_head", "--csv", "preds.csv"])
    with pytest.raises(SystemExit):
        script.parse_args(["--dataset", "BBM08S_head", "--csv", "preds.csv", "--attrs", "age-2"])
    with pytest.raises(SystemExit):
        script.parse_args(["--dataset", "BBM08S_head", "--csv", "preds.csv", "--attrs", " "])


def test_boxes_match_allows_float_noise_and_rejects_a_moved_box():
    current = script.yolo_center(BOX)
    assert script.boxes_match(current, tuple(value + 1e-8 for value in current))
    moved = script.yolo_center(MOVED)
    assert script.boxes_match(current, moved) is False


def test_decide_tags_keeps_unselected_tags_and_is_stable():
    tags = ["age_2", "has_glasses_0", "pred_age_0", "pred_age_2", "eval_err", "err_attr_sex"]
    row = prediction_row(pred=("0.99", "0.10"), threshold=("0.39", ""), truth=("1", "0"))
    decision = script.decide_tags(tags, row, ATTRS)
    assert decision.issue is None
    assert decision.tags == ["age_2", "has_glasses_0", "pred_age_0", "eval_err", "err_attr_sex", "pred_age_2"]
    assert decision.err_families == ()
    assert decision.written == ("age_2",)
    assert decision.changed is True
    again = script.decide_tags(decision.tags, row, ATTRS)
    assert again.changed is False
    assert again.tags == decision.tags


def test_decide_tags_flags_disagreement_and_blank_scores():
    false_calls = prediction_row(pred=("0.10", "0.80"), threshold=("0.39", "0.38"), truth=("1", "0"))
    decision = script.decide_tags(["age_3", "err_attr_sex"], false_calls, ATTRS)
    assert decision.tags == ["age_3", "err_attr_sex", "pred_age_3", "err_attr_age"]
    assert decision.err_families == ("age",)
    assert decision.written == ("age_3",)

    blank = prediction_row(pred=("", ""), threshold=("0.39", "0.38"), truth=("1", "0"))
    cleared = script.decide_tags(
        ["age_2", "pred_age_2", "pred_age_3", "eval_err", "err_attr_age", "err_attr_sex", "changed"],
        blank,
        ATTRS,
    )
    assert cleared.empty_pred is True
    assert cleared.tags == ["age_2", "eval_err", "err_attr_sex", "changed"]
    assert cleared.err_families == ()

    partial = prediction_row(pred=("0.90", ""), threshold=("0.39", "0.38"), truth=("1", "0"))
    rejected = script.decide_tags(["age_2"], partial, ATTRS)
    assert rejected.issue == "bad_pred"
    assert rejected.changed is False
    assert rejected.tags == ["age_2"]

    unlabeled = prediction_row(pred=("0.90", "0.10"), threshold=("0.39", "0.38"), truth=("", ""))
    missing_truth = script.decide_tags(["pred_age_0", "eval_err"], unlabeled, ATTRS)
    assert missing_truth.issue is None
    assert missing_truth.tags == ["pred_age_0", "eval_err", "pred_age_2"]
    assert missing_truth.err_families == ()
    assert missing_truth.written == ("age_2",)

    mixed = prediction_row(pred=("0.90", "0.80"), threshold=("0.39", "0.38"), truth=("", "0"))
    compared = script.decide_tags(["age_2"], mixed, ATTRS)
    assert compared.tags == ["age_2", "pred_age_2", "pred_age_3", "err_attr_age"]
    assert compared.err_families == ("age",)
    assert compared.written == ("age_2", "age_3")

    invalid = prediction_row(pred=("0.90", "0.10"), threshold=("0.39", "0.38"), truth=("x", "0"))
    assert script.decide_tags(["age_2"], invalid, ATTRS).issue == "bad_label"

    at_default = prediction_row(pred=("0.50", "0.49"), threshold=("", ""), truth=("1", "0"))
    defaulted = script.decide_tags([], at_default, ATTRS)
    assert defaulted.written == ("age_2",)
    assert defaulted.err_families == ()


def test_decide_tags_flags_only_the_family_that_disagrees():
    names = ["age_2", "has_glasses_0"]
    values = {
        "pred_attr_age_2": "0.99",
        "threshold_attr_age_2": "0.39",
        "attr_age_2": "1",
        "pred_attr_has_glasses_0": "0.10",
        "threshold_attr_has_glasses_0": "0.39",
        "attr_has_glasses_0": "1",
    }
    row = script.CsvRow(2, "sample", "detection", script.yolo_center(BOX), values)
    decision = script.decide_tags(["age_2", "err_attr_age", "err_attr_sex"], row, names)
    assert decision.tags == ["age_2", "err_attr_sex", "pred_age_2", "err_attr_has_glasses"]
    assert decision.err_families == ("has_glasses",)
    assert decision.written == ("age_2",)
    assert script.attr_family("eye_open_0") == "eye_open"
    assert script.attr_family("has_glasses") == "has_glasses"


def test_read_prediction_csv_rejects_a_missing_column_and_a_duplicate(tmp_path):
    missing = tmp_path / "missing.csv"
    write_csv(missing, [csv_record("s" * 24, "d" * 24, BOX)], include_pred=False)
    with pytest.raises(ValueError, match="pred_attr_age_2"):
        script.read_prediction_csv(missing, ATTRS)

    duplicate = tmp_path / "duplicate.csv"
    sample_id = "a" * 24
    detection_id = "b" * 24
    write_csv(
        duplicate,
        [
            csv_record(sample_id, detection_id, BOX),
            csv_record(sample_id, detection_id, BOX),
        ],
    )
    with pytest.raises(ValueError, match="Duplicate sample_id,detection_id"):
        script.read_prediction_csv(duplicate, ATTRS)

    absent = tmp_path / "absent.csv"
    args = script.parse_args(["--dataset", "BBM08S_head", "--csv", str(absent), "--attrs", "age_2"])
    with pytest.raises(ValueError, match="CSV does not exist"):
        script.run(args, dataset=object())

    no_truth = tmp_path / "no_truth.csv"
    write_csv(no_truth, [csv_record("a" * 24, "b" * 24, BOX)], include_truth=False)
    loaded = script.read_prediction_csv(no_truth, ATTRS)
    assert loaded[0].values["pred_attr_age_2"] == "0.90"
    assert loaded[0].values["attr_age_2"] == ""
    assert loaded[0].values["attr_age_3"] == ""


@needs_mongo
def test_update_writes_only_selected_tags_and_dry_run_leaves_the_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dataset = fo.Dataset()
    try:
        image = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(image)
        agreed = fo.Detection(
            label="head",
            bounding_box=list(BOX),
            tags=["age_2", "has_glasses_0", "pred_age_0", "eval_err"],
        )
        agreed.set_attribute_value("age", 2)
        sibling = fo.Detection(
            label="head",
            bounding_box=[0.5, 0.5, 0.2, 0.2],
            tags=["age_0", "pred_age_2", "eval_err"],
        )
        cleared = fo.Detection(
            label="head",
            bounding_box=[0.0, 0.0, 0.2, 0.2],
            tags=["age_2", "pred_age_2", "pred_age_3", "eval_err", "changed"],
        )
        moved = fo.Detection(label="head", bounding_box=list(MOVED), tags=["age_2", "pred_age_2"])
        unlabeled = fo.Detection(label="head", bounding_box=[0.6, 0.1, 0.2, 0.2], tags=["age_2"])
        mistaken = fo.Detection(label="head", bounding_box=[0.0, 0.6, 0.2, 0.2], tags=["age_3"])
        sample_id = str(
            dataset.add_sample(
                fo.Sample(
                    filepath=str(image),
                    tags=["keep"],
                    ground_truth=fo.Detections(
                        detections=[agreed, sibling, cleared, moved, unlabeled, mistaken]
                    ),
                )
            )
        )
        other = tmp_path / "b.jpg"
        Image.new("RGB", (8, 8)).save(other)
        untouched = fo.Detection(label="head", bounding_box=list(BOX), tags=["age_0"])
        other_id = str(
            dataset.add_sample(fo.Sample(filepath=str(other), tags=["keep"], ground_truth=fo.Detections(detections=[untouched])))
        )
        loaded = dataset[sample_id].ground_truth.detections
        ids = [str(detection.id) for detection in loaded]
        rows = [
            csv_record(sample_id, ids[0], BOX, pred=("0.99", "0.10"), threshold=("0.39", ""), truth=("1", "0")),
            csv_record(sample_id, ids[2], [0.0, 0.0, 0.2, 0.2], pred=("", ""), truth=("1", "0")),
            csv_record(sample_id, ids[3], BOX, pred=("0.99", "0.10"), truth=("1", "0")),
            csv_record(sample_id, ids[4], [0.6, 0.1, 0.2, 0.2], pred=("0.90", "0.10"), truth=("x", "0")),
            csv_record(sample_id, ids[5], [0.0, 0.6, 0.2, 0.2], pred=("0.10", "0.80"), truth=("1", "0")),
            csv_record(sample_id, "c" * 24, BOX),
            csv_record("d" * 24, "e" * 24, BOX),
            csv_record("", ids[0], BOX),
        ]
        table = tmp_path / "predictions.csv"
        write_csv(table, rows)
        dry_args = script.parse_args(
            ["--dataset", dataset.name, "--csv", str(table), "--attrs", "age_2,age_3", "--dry-run"]
        )
        assert script.run(dry_args, dataset=dataset) == 0
        dry_report = capsys.readouterr().out
        assert "mode=dry-run" in dry_report
        assert "attrs=age_2,age_3" in dry_report
        assert "updated=3" in dry_report
        assert "empty_pred=1" in dry_report
        assert "err_attr_age=1" in dry_report
        assert "pred_age_2=1" in dry_report
        assert "pred_age_3=1" in dry_report
        assert "skipped_geometry=1" in dry_report
        assert "skipped_value=1" in dry_report
        assert "missing_detection=1" in dry_report
        assert "missing_sample=1" in dry_report
        assert "missing_key=1" in dry_report
        assert dataset[sample_id].ground_truth.detections[0].tags == [
            "age_2",
            "has_glasses_0",
            "pred_age_0",
            "eval_err",
        ]

        update_args = script.parse_args(
            ["--dataset", dataset.name, "--csv", str(table), "--attrs", "age_2,age_3"]
        )
        assert script.run(update_args, dataset=dataset) == 0
        capsys.readouterr()
        dataset.reload()
        detections = dataset[sample_id].ground_truth.detections
        assert detections[0].tags == ["age_2", "has_glasses_0", "pred_age_0", "eval_err", "pred_age_2"]
        assert detections[0].bounding_box == BOX
        assert detections[0].label == "head"
        assert detections[0].get_attribute_value("age") == 2
        assert detections[1].tags == ["age_0", "pred_age_2", "eval_err"]
        assert detections[2].tags == ["age_2", "eval_err", "changed"]
        assert detections[3].tags == ["age_2", "pred_age_2"]
        assert detections[4].tags == ["age_2"]
        assert detections[5].tags == ["age_3", "pred_age_3", "err_attr_age"]
        assert dataset[sample_id].tags == ["keep"]
        assert dataset[other_id].ground_truth.detections[0].tags == ["age_0"]

        issues = list(
            csv.DictReader(
                (
                    tmp_path
                    / "tmp"
                    / f"update_detection_pred_and_eval_tags_from_box_attr_prediction_csv_{dataset.name}.csv"
                ).open()
            )
        )
        assert {row["issue"] for row in issues} == {
            "geometry_mismatch",
            "bad_label",
            "missing_detection",
            "missing_sample",
            "missing_key",
        }

        assert script.run(update_args, dataset=dataset) == 0
        second = capsys.readouterr().out
        assert "mode=update" in second
        assert "updated=0" in second
        assert "unchanged=3" in second
    finally:
        dataset.delete()


def prediction_row(
    pred: tuple[str, str],
    threshold: tuple[str, str] = ("0.39", "0.38"),
    truth: tuple[str, str] = ("1", "0"),
) -> script.CsvRow:
    values = {}
    for name, score, cut, label in zip(ATTRS, pred, threshold, truth, strict=True):
        values[f"pred_attr_{name}"] = score
        values[f"threshold_attr_{name}"] = cut
        values[f"attr_{name}"] = label
    return script.CsvRow(2, "sample", "detection", script.yolo_center(BOX), values)


def csv_record(
    sample_id: str,
    detection_id: str,
    box: list[float],
    pred: tuple[str, str] = ("0.90", "0.10"),
    threshold: tuple[str, str] = ("0.39", "0.38"),
    truth: tuple[str, str] = ("1", "0"),
) -> dict[str, str]:
    center = script.yolo_center(box)
    row = {
        "sample_id": sample_id,
        "detection_id": detection_id,
        "cx": str(center[0]),
        "cy": str(center[1]),
        "w": str(center[2]),
        "h": str(center[3]),
    }
    for name, score, cut, label in zip(ATTRS, pred, threshold, truth, strict=True):
        row[f"pred_attr_{name}"] = score
        row[f"threshold_attr_{name}"] = cut
        row[f"attr_{name}"] = label
    return row


def write_csv(
    path: Path,
    rows: list[dict[str, str]],
    include_pred: bool = True,
    include_truth: bool = True,
) -> None:
    base = ["sample_id", "detection_id", "cx", "cy", "w", "h"]
    if include_pred:
        columns = script.prediction_columns(ATTRS) if include_truth else script.score_columns(ATTRS)
        base.extend(columns)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=base, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
