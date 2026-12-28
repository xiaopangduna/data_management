"""Move ground-truth boxes from tagged source detections."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import fiftyone as fo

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
