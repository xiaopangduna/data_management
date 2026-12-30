"""Move ground-truth boxes from tagged source detections."""

from __future__ import annotations

import importlib.util
import socket
import sys
from pathlib import Path

import fiftyone as fo
import pytest
from PIL import Image

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def load_script():
    spec = importlib.util.spec_from_file_location(
        "update_ground_truth_from_detections",
        SCRIPTS / "update_ground_truth_from_detections.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script = load_script()
GT_BOX = [0.10, 0.30, 0.40, 0.40]
TP_BOX = [0.10, 0.22, 0.40, 0.40]
DUP_BOX = [0.11, 0.28, 0.40, 0.40]


def detection(box, tags, label="head"):
    return fo.Detection(label=label, bounding_box=list(box), tags=list(tags))


def test_source_tags_keep_tp_and_ignore_higher_iou_duplicate():
    target = fo.Detections(detections=[detection(GT_BOX, ["sex_2"])])
    source = fo.Detections(
        detections=[
            detection(TP_BOX, ["eval_tp"]),
            detection(DUP_BOX, ["eval_fp_dup"]),
            detection(GT_BOX, ["eval_fn"]),
        ]
    )
    rows, updates = script.plan_sample(
        "sample",
        source,
        target,
        {"head"},
        0.5,
        ["eval_tp"],
    )
    statuses = [row["status"] for row in rows]
    assert statuses == ["move"]
    assert len(updates) == 1
    assert updates[0]["value"] == TP_BOX
    assert updates[0]["label_id"] == target.detections[0].id


def test_source_tags_leave_unmatched_truth_when_only_false_negative_remains():
    target = fo.Detections(detections=[detection(GT_BOX, [])])
    source = fo.Detections(detections=[detection(GT_BOX, ["eval_fn"])])
    rows, updates = script.plan_sample(
        "sample",
        source,
        target,
        {"head"},
        0.5,
        ["eval_tp"],
    )
    assert [row["status"] for row in rows] == ["empty_source", "unmatched_target"]
    assert updates == []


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


def test_parse_args_uses_dry_run_and_rejects_apply():
    args = script.parse_args(
        [
            "--dataset", "public_data",
            "--source-field", "pred_owlv2_large",
            "--sample-tags", "celeba_train",
            "--labels", "head",
            "--dry-run",
        ]
    )
    assert args.dry_run is True
    assert not hasattr(args, "apply")
    written = script.parse_args(
        [
            "--dataset", "public_data",
            "--source-field", "pred_owlv2_large",
            "--sample-tags", "celeba_train",
            "--labels", "head",
        ]
    )
    assert written.dry_run is False
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "--dataset", "public_data",
                "--source-field", "pred_owlv2_large",
                "--sample-tags", "celeba_train",
                "--labels", "head",
                "--apply",
            ]
        )


@needs_mongo
def test_dry_run_skips_write_and_report_can_be_overwritten(tmp_path):
    dataset = fo.Dataset()
    image = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(image)
    sample = fo.Sample(
        filepath=str(image),
        tags=["celeba_train"],
        ground_truth=fo.Detections(detections=[detection(GT_BOX, ["sex_2"])]),
    )
    sample["pred_owlv2_large"] = fo.Detections(detections=[detection(TP_BOX, ["eval_tp"])])
    sample_id = str(dataset.add_sample(sample))
    report = tmp_path / "update_gt.csv"
    report.write_text("stale\n", encoding="utf-8")
    common = [
        "--dataset", dataset.name,
        "--source-field", "pred_owlv2_large",
        "--sample-tags", "celeba_train",
        "--labels", "head",
        "--source-tags", "eval_tp",
        "--report", str(report),
    ]
    try:
        args = script.parse_args([*common, "--dry-run"])
        assert script.run(args, dataset) == 0
        dataset.reload()
        assert dataset[sample_id].ground_truth.detections[0].bounding_box == GT_BOX
        preview = report.read_text(encoding="utf-8")
        assert preview.startswith("sample_id,status,")
        assert "move" in preview

        report.write_text("stale-again\n", encoding="utf-8")
        args = script.parse_args(common)
        assert script.run(args, dataset) == 0
        dataset.reload()
        assert dataset[sample_id].ground_truth.detections[0].bounding_box == TP_BOX
        assert dataset[sample_id].ground_truth.detections[0].tags == ["sex_2"]
        written = report.read_text(encoding="utf-8")
        assert written.startswith("sample_id,status,")
        assert "stale-again" not in written
    finally:
        dataset.delete()


@needs_mongo
def test_sample_tags_match_any_listed_tag(tmp_path):
    dataset = fo.Dataset()
    sample_ids = []
    for index, tag in enumerate(("lfwa", "utkface", "celeba_train")):
        image = tmp_path / f"{tag}.jpg"
        Image.new("RGB", (8, 8)).save(image)
        sample = fo.Sample(
            filepath=str(image),
            tags=[tag],
            ground_truth=fo.Detections(detections=[detection(GT_BOX, [])]),
        )
        sample["pred_owlv2_large"] = fo.Detections(detections=[detection(TP_BOX, ["eval_tp"])])
        sample_ids.append(str(dataset.add_sample(sample)))
    report = tmp_path / "update_gt_union.csv"
    try:
        args = script.parse_args(
            [
                "--dataset", dataset.name,
                "--source-field", "pred_owlv2_large",
                "--sample-tags", "lfwa,utkface",
                "--labels", "head",
                "--source-tags", "eval_tp",
                "--report", str(report),
                "--dry-run",
            ]
        )
        assert script.run(args, dataset) == 0
        dataset.reload()
        rows = report.read_text(encoding="utf-8").splitlines()[1:]
        matched = {row.split(",", 1)[0] for row in rows if row}
        assert matched == set(sample_ids[:2])
        assert sample_ids[2] not in matched
        for sample_id in sample_ids:
            assert dataset[sample_id].ground_truth.detections[0].bounding_box == GT_BOX
    finally:
        dataset.delete()
