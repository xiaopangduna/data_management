"""Write one class prediction onto detection tags without moving boxes."""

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
        "update_detection_pred_and_eval_tags_from_box_class_prediction_csv",
        ROOT / "update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = load_script()
CLASSES = ["head-sex_0", "head-sex_2"]
TRUTH_MAPPING = {"0": "0", "1": "1"}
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


def test_parse_args_requires_classes():
    args = script.parse_args(
        ["--dataset", "BBM08S_head", "--csv", "preds.csv", "--classes", "head-sex_0:0, head-sex_2:1", "--dry-run"]
    )
    assert args.classes == ["head-sex_0", "head-sex_2"]
    assert args.truth_mapping == TRUTH_MAPPING
    mapped = script.parse_args(
        ["--dataset", "BBM08S_head", "--csv", "preds.csv", "--classes", "head-sex_0:0,head-sex_2:2"]
    )
    assert mapped.classes == args.classes
    assert mapped.truth_mapping == {"0": "0", "2": "1"}
    assert args.label_field == "ground_truth"
    assert args.sample_tag is None
    assert args.dry_run is True
    tagged = script.parse_args(
        ["--dataset", "BBM08S_head", "--csv", "preds.csv", "--classes", "head-sex_0:0", "--sample-tag", "sex_lfwa"]
    )
    assert tagged.sample_tag == "sex_lfwa"
    with pytest.raises(SystemExit):
        script.parse_args(
            ["--dataset", "BBM08S_head", "--csv", "preds.csv", "--classes", "head-sex_0:0", "--sample-tag", "bad tag"]
        )
    with pytest.raises(SystemExit):
        script.parse_args(["--dataset", "BBM08S_head", "--csv", "preds.csv"])
    with pytest.raises(SystemExit):
        script.parse_args(["--dataset", "BBM08S_head", "--csv", "preds.csv", "--classes", "head-"])
    with pytest.raises(SystemExit):
        script.parse_args(["--dataset", "BBM08S_head", "--csv", "preds.csv", "--classes", "head-sex_0:0,body-sex_0:1"])


def test_decide_tags_appends_class_prediction_without_removing_tags():
    tags = ["sex_2", "eval_err", "pred_sex_0", "eval_err_class", "pred_age_2", "pred_skip"]
    row = prediction_row("head-sex_2", "1", "head-sex_2", "1")
    decision = script.decide_tags(tags, row, CLASSES, TRUTH_MAPPING)
    assert decision.issue is None
    assert decision.tags == [*tags, "pred_sex_2"]
    assert decision.eval_err is False
    assert decision.written == ("sex_2",)
    assert decision.changed is True
    again = script.decide_tags(decision.tags, row, CLASSES, TRUTH_MAPPING)
    assert again.changed is False
    assert again.tags == decision.tags


def test_decide_tags_flags_disagreement_and_blank_scores():
    wrong = prediction_row("head-sex_2", "1", "head-sex_0", "0")
    decision = script.decide_tags(["sex_2", "eval_err"], wrong, CLASSES, TRUTH_MAPPING)
    assert decision.tags == ["sex_2", "eval_err", "pred_sex_0", "err_class"]
    assert decision.eval_err is True
    assert decision.written == ("sex_0",)

    blank = prediction_row("", "", "", "", confidence="")
    cleared = script.decide_tags(["sex_2", "pred_sex_2", "eval_err_class", "eval_err"], blank, CLASSES, TRUTH_MAPPING)
    assert cleared.empty_pred is True
    assert cleared.tags == ["sex_2", "pred_sex_2", "eval_err_class", "eval_err", "skip_no_truth_and_pred"]
    assert cleared.eval_err is False
    assert script.decide_tags(cleared.tags, blank, CLASSES, TRUTH_MAPPING).changed is False

    no_pred = prediction_row("head-sex_2", "1", "", "", confidence="")
    assert script.decide_tags([], no_pred, CLASSES, TRUTH_MAPPING).tags == ["skip_no_pred"]

    partial = prediction_row("head-sex_2", "1", "head-sex_0", "")
    rejected = script.decide_tags(["sex_2"], partial, CLASSES, TRUTH_MAPPING)
    assert rejected.issue == "bad_pred"
    assert rejected.changed is False

    inferred = prediction_row("head-sex_2", "1", "", "1")
    assert script.decide_tags([], inferred, CLASSES, TRUTH_MAPPING).tags == ["pred_sex_2"]
    prefixed = prediction_row("head-sex_2", "1", "head-sex_2", "1")
    assert script.decide_tags([], prefixed, ["sex_0", "sex_2"], TRUTH_MAPPING).tags == ["pred_sex_2"]

    unlabeled = prediction_row("", "", "head-sex_0", "0")
    missing_truth = script.decide_tags(["pred_sex_2", "eval_err_class"], unlabeled, CLASSES, TRUTH_MAPPING)
    assert missing_truth.issue is None
    assert missing_truth.tags == ["pred_sex_2", "eval_err_class", "pred_sex_0", "skip_no_truth"]
    assert missing_truth.eval_err is False

    outside = prediction_row("head-eye_open_0", "0", "head-sex_2", "1")
    assert script.decide_tags(["sex_2"], outside, CLASSES, {"1": "1"}).skipped_class

    mismatched_name = prediction_row("head-sex_2", "1", "head-sex_2", "0")
    decision = script.decide_tags(["sex_2"], mismatched_name, CLASSES, TRUTH_MAPPING)
    assert decision.issue is None
    assert decision.tags == ["sex_2", "pred_sex_0", "err_class"]

    unknown_pred = prediction_row("head-sex_2", "1", "head-sex_9", "2")
    assert script.decide_tags(["sex_2"], unknown_pred, CLASSES, TRUTH_MAPPING).issue == "bad_pred"


def test_read_prediction_csv_rejects_a_missing_column_and_a_duplicate(tmp_path):
    missing = tmp_path / "missing.csv"
    write_csv(missing, [csv_record("s" * 24, "d" * 24, BOX)], include_pred=False)
    with pytest.raises(ValueError, match="pred_class_id"):
        script.read_prediction_csv(missing, CLASSES)

    optional_name = tmp_path / "optional_name.csv"
    record = csv_record("a" * 24, "b" * 24, BOX)
    del record["pred_class_name"]
    del record["class_name"]
    with optional_name.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record))
        writer.writeheader()
        writer.writerow(record)
    row, = script.read_prediction_csv(optional_name, CLASSES)
    assert script.decide_tags([], row, CLASSES, TRUTH_MAPPING).tags == ["pred_sex_2"]

    duplicate = tmp_path / "duplicate.csv"
    sample_id = "a" * 24
    detection_id = "b" * 24
    write_csv(duplicate, [csv_record(sample_id, detection_id, BOX), csv_record(sample_id, detection_id, BOX)])
    with pytest.raises(ValueError, match="Duplicate sample_id,detection_id"):
        script.read_prediction_csv(duplicate, CLASSES)

    absent = tmp_path / "absent.csv"
    args = script.parse_args(["--dataset", "BBM08S_head", "--csv", str(absent), "--classes", "head-sex_0:0"])
    with pytest.raises(ValueError, match="CSV does not exist"):
        script.run(args, dataset=object())


@needs_mongo
def test_update_writes_only_the_class_tags_and_dry_run_leaves_the_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dataset = fo.Dataset()
    try:
        image = tmp_path / "a.jpg"
        Image.new("RGB", (8, 8)).save(image)
        agreed = fo.Detection(
            label="head",
            bounding_box=list(BOX),
            tags=["sex_2", "eval_err", "pred_sex_0", "eval_err_class", "pred_age_2"],
        )
        sibling = fo.Detection(
            label="head",
            bounding_box=[0.5, 0.5, 0.2, 0.2],
            tags=["sex_0", "pred_sex_2", "eval_err"],
        )
        cleared = fo.Detection(
            label="head",
            bounding_box=[0.0, 0.0, 0.2, 0.2],
            tags=["sex_2", "pred_sex_2", "eval_err_class", "eval_err"],
        )
        moved = fo.Detection(label="head", bounding_box=list(MOVED), tags=["sex_2", "pred_sex_2"])
        outside = fo.Detection(label="head", bounding_box=[0.6, 0.1, 0.2, 0.2], tags=["sex_2"])
        mistaken = fo.Detection(label="head", bounding_box=[0.0, 0.6, 0.2, 0.2], tags=["sex_2", "eval_err"])
        sample_id = str(
            dataset.add_sample(
                fo.Sample(
                    filepath=str(image),
                    tags=["keep"],
                    ground_truth=fo.Detections(detections=[agreed, sibling, cleared, moved, outside, mistaken]),
                )
            )
        )
        other = tmp_path / "b.jpg"
        Image.new("RGB", (8, 8)).save(other)
        untouched = fo.Detection(label="head", bounding_box=list(BOX), tags=["sex_0"])
        other_id = str(
            dataset.add_sample(
                fo.Sample(filepath=str(other), tags=["keep"], ground_truth=fo.Detections(detections=[untouched]))
            )
        )
        loaded = dataset[sample_id].ground_truth.detections
        ids = [str(detection.id) for detection in loaded]
        rows = [
            csv_record(sample_id, ids[0], BOX, truth_name="head-sex_2", truth_id="1", pred_name="head-sex_2", pred_id="1"),
            csv_record(sample_id, ids[2], [0.0, 0.0, 0.2, 0.2], truth_name="head-sex_2", truth_id="1", pred_name="", pred_id="", confidence=""),
            csv_record(sample_id, ids[3], BOX, truth_name="head-sex_2", truth_id="1", pred_name="head-sex_2", pred_id="1"),
            csv_record(sample_id, ids[4], [0.6, 0.1, 0.2, 0.2], truth_name="head-eye_open_0", truth_id="invalid", pred_name="head-sex_2", pred_id="1"),
            csv_record(sample_id, ids[5], [0.0, 0.6, 0.2, 0.2], truth_name="head-sex_2", truth_id="1", pred_name="head-sex_0", pred_id="0"),
            csv_record(sample_id, "c" * 24, BOX),
            csv_record("d" * 24, "e" * 24, BOX),
            csv_record("", ids[0], BOX),
        ]
        table = tmp_path / "predictions.csv"
        write_csv(table, rows)
        dry_args = script.parse_args(
            [
                "--dataset",
                dataset.name,
                "--csv",
                str(table),
                "--classes",
                "head-sex_0:0,head-sex_2:1",
                "--sample-tag",
                "sex_lfwa",
                "--dry-run",
            ]
        )
        assert script.run(dry_args, dataset=dataset) == 0
        dry_report = capsys.readouterr().out
        assert "mode=dry-run" in dry_report
        assert "classes=head-sex_0,head-sex_2" in dry_report
        assert "updated=3" in dry_report
        assert "empty_pred=1" in dry_report
        assert "err_class=1" in dry_report
        assert "pred_sex_2=1" in dry_report
        assert "pred_sex_0=1" in dry_report
        assert "skipped_geometry=1" in dry_report
        assert "skipped_value=1" in dry_report
        assert "missing_detection=1" in dry_report
        assert "missing_sample=1" in dry_report
        assert "missing_key=1" in dry_report
        assert "sample_tag=sex_lfwa" in dry_report
        assert "tagged_samples=1" in dry_report
        assert dataset[sample_id].tags == ["keep"]
        assert dataset[sample_id].ground_truth.detections[0].tags == [
            "sex_2",
            "eval_err",
            "pred_sex_0",
            "eval_err_class",
            "pred_age_2",
        ]

        update_args = script.parse_args(
            [
                "--dataset",
                dataset.name,
                "--csv",
                str(table),
                "--classes",
                "head-sex_0:0,head-sex_2:1",
                "--sample-tag",
                "sex_lfwa",
            ]
        )
        assert script.run(update_args, dataset=dataset) == 0
        capsys.readouterr()
        dataset.reload()
        detections = dataset[sample_id].ground_truth.detections
        assert detections[0].tags == ["sex_2", "eval_err", "pred_sex_0", "eval_err_class", "pred_age_2", "pred_sex_2"]
        assert detections[0].bounding_box == BOX
        assert detections[0].label == "head"
        assert detections[1].tags == ["sex_0", "pred_sex_2", "eval_err"]
        assert detections[2].tags == ["sex_2", "pred_sex_2", "eval_err_class", "eval_err", "skip_no_pred"]
        assert detections[3].tags == ["sex_2", "pred_sex_2"]
        assert detections[4].tags == ["sex_2"]
        assert detections[5].tags == ["sex_2", "eval_err", "pred_sex_0", "err_class"]
        assert dataset[sample_id].tags == ["keep", "sex_lfwa"]
        assert dataset[other_id].tags == ["keep"]
        assert dataset[other_id].ground_truth.detections[0].tags == ["sex_0"]

        issues = list(
            csv.DictReader(
                (
                    tmp_path
                    / "tmp"
                    / f"update_detection_pred_and_eval_tags_from_box_class_prediction_csv_{dataset.name}.csv"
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
        assert "tagged_samples=1" in second
        assert dataset[sample_id].tags == ["keep", "sex_lfwa"]
    finally:
        dataset.delete()


def prediction_row(truth_name: str, truth_id: str, pred_name: str, pred_id: str, confidence: str = "0.9") -> script.CsvRow:
    return script.CsvRow(
        2,
        "sample",
        "detection",
        script.yolo_center(BOX),
        {
            "class_name": truth_name,
            "class_id": truth_id,
            "pred_class_id": pred_id,
            "pred_class_name": pred_name,
            "pred_confidence": confidence,
        },
    )


def csv_record(
    sample_id: str,
    detection_id: str,
    box: list[float],
    truth_name: str = "head-sex_2",
    truth_id: str = "1",
    pred_name: str = "head-sex_2",
    pred_id: str = "1",
    confidence: str = "0.9",
) -> dict[str, str]:
    center = script.yolo_center(box)
    return {
        "sample_id": sample_id,
        "detection_id": detection_id,
        "class_name": truth_name,
        "class_id": truth_id,
        "cx": str(center[0]),
        "cy": str(center[1]),
        "w": str(center[2]),
        "h": str(center[3]),
        "pred_class_id": pred_id,
        "pred_class_name": pred_name,
        "pred_confidence": confidence,
    }


def write_csv(path: Path, rows: list[dict[str, str]], include_pred: bool = True) -> None:
    columns = ["sample_id", "detection_id", "class_name", "class_id", "cx", "cy", "w", "h"]
    if include_pred:
        columns.extend(["pred_class_id", "pred_class_name", "pred_confidence"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
