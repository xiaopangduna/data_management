"""Write detection predictions and rematch them against FiftyOne boxes."""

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
        "update_detection_eval_from_detect_boxes_csv",
        ROOT / "update_detection_eval_from_detect_boxes_csv.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = load_script()
GT_BOX = [0.1, 0.2, 0.3, 0.4]
MATCHED_BOX = [0.6, 0.1, 0.2, 0.2]
MOVED_GT_BOX = [0.61, 0.11, 0.2, 0.2]
TP_PRED_BOX = [0.61, 0.11, 0.19, 0.19]
FP_BOX = [0.05, 0.7, 0.15, 0.15]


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


def yolo_from_fo(box: list[float]) -> tuple[float, float, float, float]:
    x, y, width, height = box
    return x + width / 2.0, y + height / 2.0, width, height


def csv_record(
    sample_id: str,
    kind: str,
    source: str,
    box: list[float],
    class_name: str = "head",
    class_id: str = "0",
    confidence: str = "",
) -> dict[str, str]:
    cx, cy, width, height = yolo_from_fo(box)
    return {
        "sample_id": sample_id,
        "kind": kind,
        "source": source,
        "class_id": class_id,
        "class_name": class_name,
        "cx": str(cx),
        "cy": str(cy),
        "w": str(width),
        "h": str(height),
        "confidence": confidence,
        "iou": "",
        "img_w": "100",
        "img_h": "80",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    columns = [
        "sample_id",
        "kind",
        "source",
        "class_id",
        "class_name",
        "cx",
        "cy",
        "w",
        "h",
        "confidence",
        "iou",
        "img_w",
        "img_h",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_parse_args_requires_classes():
    with pytest.raises(SystemExit):
        script.parse_args(["--dataset", "public_data", "--csv", "boxes.csv", "--dry-run"])
    args = script.parse_args(
        ["--dataset", "public_data", "--csv", "boxes.csv", "--classes", "head", "--dry-run"]
    )
    assert args.label_field == "ground_truth"
    assert args.pred_field == "predictions"
    assert args.classes == ["head"]
    assert args.match_iou == 0.5
    assert args.bg_iou == 0.1
    mapped = script.parse_args(
        ["--dataset", "public_data", "--csv", "boxes.csv", "--classes", "head,face"]
    )
    assert mapped.classes == ["head", "face"]
    tagged = script.parse_args(
        [
            "--dataset",
            "public_data",
            "--csv",
            "boxes.csv",
            "--classes",
            "head",
            "--sample-tag",
            "head_261224",
        ]
    )
    assert tagged.sample_tag == "head_261224"
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "--dataset",
                "public_data",
                "--csv",
                "boxes.csv",
                "--classes",
                "head",
                "--sample-tag",
                "bad tag",
            ]
        )


def test_read_rows_requires_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("sample_id,kind\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        script.read_rows(path)


@needs_mongo
def test_writeback_rematches_against_fiftyone_boxes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = fo.Dataset()
    image = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(image)
    missed = fo.Detection(label="head", bounding_box=list(GT_BOX), tags=["keep", "err_fn"])
    matched = fo.Detection(label="head", bounding_box=list(MOVED_GT_BOX), tags=["tp"])
    other = fo.Detection(label="person", bounding_box=[0.0, 0.0, 0.1, 0.1])
    sample = fo.Sample(
        filepath=str(image),
        tags=["keep", "eval_fn", "eval_fp"],
        ground_truth=fo.Detections(detections=[missed, matched, other]),
    )
    sample["eval_fp"] = fo.Detections(
        detections=[fo.Detection(label="head", bounding_box=list(FP_BOX), confidence=0.5)]
    )
    sample_id = str(dataset.add_sample(sample))
    table = tmp_path / "test_detect_boxes.csv"
    write_csv(
        table,
        [
            csv_record(sample_id, "fn", "gt", GT_BOX),
            csv_record(sample_id, "tp", "gt", MATCHED_BOX),
            csv_record(sample_id, "fp", "pred", TP_PRED_BOX, confidence="0.93"),
            csv_record(sample_id, "tp", "pred", FP_BOX, confidence="0.81"),
            csv_record("d" * 24, "fp", "pred", FP_BOX, confidence="0.5"),
        ],
    )
    args = script.parse_args(
        [
            "--dataset",
            dataset.name,
            "--csv",
            str(table),
            "--classes",
            "head",
            "--sample-tag",
            "det_eval",
            "--dry-run",
        ]
    )
    assert script.run(args, dataset) == 0
    loaded = dataset[sample_id]
    assert loaded.ground_truth.detections[0].tags == ["keep", "err_fn"]
    assert loaded.tags == ["keep", "eval_fn", "eval_fp"]
    assert "predictions" not in loaded

    args = script.parse_args(
        [
            "--dataset",
            dataset.name,
            "--csv",
            str(table),
            "--classes",
            "head",
            "--sample-tag",
            "det_eval",
        ]
    )
    assert script.run(args, dataset) == 0
    loaded = dataset[sample_id]
    assert loaded.ground_truth.detections[0].tags == ["keep", "err_fn"]
    assert loaded.ground_truth.detections[0].bounding_box == GT_BOX
    assert loaded.ground_truth.detections[1].tags == ["tp"]
    assert loaded.ground_truth.detections[1].bounding_box == MOVED_GT_BOX
    assert loaded.ground_truth.detections[2].tags == []
    assert loaded.tags == ["keep", "det_eval"]
    preds = {tuple(item.tags): item for item in loaded.predictions.detections}
    assert set(preds) == {("eval_tp",), ("eval_fp_bg",), ("eval_fn",)}
    assert preds[("eval_tp",)].label == "head"
    assert preds[("eval_tp",)].confidence == pytest.approx(0.93)
    assert preds[("eval_tp",)].bounding_box == pytest.approx(TP_PRED_BOX)
    assert preds[("eval_fp_bg",)].confidence == pytest.approx(0.81)
    assert preds[("eval_fp_bg",)].bounding_box == pytest.approx(FP_BOX)
    assert preds[("eval_fn",)].label == "head"
    assert preds[("eval_fn",)].confidence is None
    assert preds[("eval_fn",)].bounding_box == pytest.approx(GT_BOX)
    assert loaded.eval_fp.detections == []
    dataset.delete()


@needs_mongo
def test_writeback_splits_fp_subtypes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = fo.Dataset()
    image = tmp_path / "b.jpg"
    Image.new("RGB", (8, 8)).save(image)
    sample_id = str(
        dataset.add_sample(
            fo.Sample(
                filepath=str(image),
                ground_truth=fo.Detections(
                    detections=[
                        fo.Detection(label="head", bounding_box=list(GT_BOX)),
                        fo.Detection(label="head", bounding_box=list(MOVED_GT_BOX)),
                    ]
                ),
            )
        )
    )
    loc_box = [0.28, 0.2, 0.25, 0.35]
    dup_box = [0.62, 0.12, 0.18, 0.18]
    table = tmp_path / "test_detect_boxes.csv"
    write_csv(
        table,
        [
            csv_record(sample_id, "tp", "pred", TP_PRED_BOX, confidence="0.93"),
            csv_record(sample_id, "fp", "pred", dup_box, confidence="0.70"),
            csv_record(sample_id, "fp", "pred", loc_box, confidence="0.66"),
            csv_record(sample_id, "fp", "pred", FP_BOX, confidence="0.55"),
        ],
    )
    args = script.parse_args(["--dataset", dataset.name, "--csv", str(table), "--classes", "head"])
    assert script.run(args, dataset) == 0
    loaded = dataset[sample_id]
    tags = {tuple(item.tags) for item in loaded.predictions.detections}
    assert tags == {("eval_tp",), ("eval_fp_dup",), ("eval_fp_loc",), ("eval_fp_bg",), ("eval_fn",)}
    missed = next(item for item in loaded.predictions.detections if item.tags == ["eval_fn"])
    assert missed.bounding_box == pytest.approx(GT_BOX)
    assert loaded.ground_truth.detections[0].tags == []
    assert loaded.ground_truth.detections[1].tags == []
    assert loaded.tags == []
    dataset.delete()
