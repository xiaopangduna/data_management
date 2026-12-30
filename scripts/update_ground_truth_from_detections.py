"""Move existing FiftyOne boxes using matched boxes from another detection field.

A sample is included when it has any requested sample tag. Match same-label
boxes one-to-one, highest IoU first. ``--source-tags`` keeps only source
boxes that carry every listed label tag, for example ``eval_tp``. Pass
``--dry-run`` to preview without writing coordinates. An existing ``--report``
file is overwritten.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from data_management.prediction_writeback import load_dataset, require_detections_field
from check_box_bounds import box_iou, parse_box


REPORT_COLUMNS = (
    "sample_id", "status", "label", "target_id", "source_id", "old_box", "new_box", "iou",
)


def names(value: str) -> list[str]:
    items = [part.strip() for part in value.split(",")]
    if not all(items):
        raise argparse.ArgumentTypeError("Provide nonempty comma-separated names")
    return list(dict.fromkeys(items))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--source-field", required=True)
    parser.add_argument("--target-field", default="ground_truth")
    parser.add_argument(
        "--sample-tags",
        required=True,
        type=names,
        help="Comma-separated sample tags. A sample matches when it has any tag (union).",
    )
    parser.add_argument("--labels", required=True, type=names)
    parser.add_argument(
        "--source-tags",
        type=names,
        default=[],
        help="Use only source boxes that contain every listed label tag.",
    )
    parser.add_argument("--mode", choices=["move"], default="move")
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--report", type=Path, default=Path("tmp/update_ground_truth_from_detections.csv"))
    parser.add_argument("--dry-run", action="store_true", help="Preview only; do not write coordinates.")
    args = parser.parse_args(argv)
    if not 0 < args.match_iou <= 1:
        parser.error("--match-iou must be greater than 0 and at most 1")
    if args.source_field == args.target_field:
        parser.error("--source-field and --target-field must differ")
    return args


def plan_sample(sample_id, source, target, labels, threshold, source_tags=()):
    """Return report rows and coordinate-only updates for one sample."""
    required_tags = set(source_tags)
    rows = []
    updates = []

    def report(status, label="", old=None, new=None, score=None):
        rows.append({
            "sample_id": sample_id,
            "status": status,
            "label": label,
            "target_id": old[0] if old else "",
            "source_id": new[0] if new else "",
            "old_box": json.dumps(old[2]) if old else "",
            "new_box": json.dumps(new[2]) if new else "",
            "iou": score,
        })

    def boxes(container, side):
        valid = []
        for detection in getattr(container, "detections", None) or []:
            if detection.label not in labels:
                continue
            if side == "source" and required_tags and not required_tags.issubset(detection.tags or []):
                continue
            box = parse_box(detection.bounding_box)
            item = (str(detection.id or ""), detection.label, box)
            if not item[0] or box is None or min(box[2:]) <= 0:
                report(f"invalid_{side}", detection.label, **{"new" if side == "source" else "old": item})
            else:
                valid.append(item)
        return valid

    if source is None:
        report("missing_source")
    elif not any(
        detection.label in labels
        and (not required_tags or required_tags.issubset(detection.tags or []))
        for detection in source.detections or []
    ):
        report("empty_source")
    incoming = boxes(source, "source")
    existing = boxes(target, "target")
    candidates = []
    for old_index, old in enumerate(existing):
        for new_index, new in enumerate(incoming):
            if old[1] == new[1]:
                score = box_iou(old[2], new[2])
                if score >= threshold:
                    candidates.append((-score, old_index, new_index))

    used_old = set()
    used_new = set()
    for negative_score, old_index, new_index in sorted(candidates):
        if old_index in used_old or new_index in used_new:
            continue
        used_old.add(old_index)
        used_new.add(new_index)
        old, new = existing[old_index], incoming[new_index]
        changed = old[2] != new[2]
        report("move" if changed else "unchanged", old[1], old, new, -negative_score)
        if changed:
            updates.append({"sample_id": sample_id, "label_id": old[0], "value": list(new[2])})

    for index, old in enumerate(existing):
        if index not in used_old:
            report("unmatched_target", old[1], old=old)
    for index, new in enumerate(incoming):
        if index not in used_new:
            report("unmatched_source", new[1], new=new)
    return rows, updates


def run(args, dataset=None):
    if dataset is None:
        dataset = load_dataset(args.dataset)
    if dataset.media_type != "image":
        raise ValueError("Only image datasets are supported")
    require_detections_field(dataset, args.source_field)
    require_detections_field(dataset, args.target_field)
    view = dataset.match_tags(args.sample_tags, bool=True, all=False)
    labels = set(args.labels)
    rows = []
    updates = []
    sample_count = 0
    for sample in view.select_fields([args.source_field, args.target_field]).iter_samples():
        sample_count += 1
        detail, planned = plan_sample(
            str(sample.id),
            sample[args.source_field],
            sample[args.target_field],
            labels,
            args.match_iou,
            args.source_tags,
        )
        rows.extend(detail)
        updates.extend(planned)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    if not args.dry_run and updates:
        dataset.set_label_values(f"{args.target_field}.detections.bounding_box", updates)

    counts = Counter(row["status"] for row in rows)
    print(json.dumps({
        "mode": "dry-run" if args.dry_run else "update",
        "samples": sample_count,
        "source_tags": list(args.source_tags),
        "moves": len(updates),
        "unchanged": counts["unchanged"],
        "unmatched_source": counts["unmatched_source"],
        "unmatched_target": counts["unmatched_target"],
        "missing_source": counts["missing_source"],
        "empty_source": counts["empty_source"],
        "invalid_source": counts["invalid_source"],
        "invalid_target": counts["invalid_target"],
        "report": str(args.report.absolute()),
    }, ensure_ascii=False))
    return 0


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, ValueError) as error:
        print(f"Update failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
