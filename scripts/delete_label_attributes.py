"""Delete detection attribute fields from a FiftyOne dataset.

``--fields eyeglasses,male,young`` drops those paths under
``--label-field.detections``. Declared schema fields are removed from every
box. Names only stored as dynamic attributes are cleared by scanning. With
``--classes head``, only those labels lose the values; the schema stays so
other classes keep the fields. Existing label tags are not changed.

先用 --dry-run 核对范围。全库删除后可重启 FiftyOne App 以刷新字段列表。

示例（在 data_management 目录运行）::

    uv run python scripts/delete_label_attributes.py \\
      --dataset BBM08S_head \\
      --fields eyeglasses,male,young \\
      --dry-run
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

import fiftyone as fo

logger = logging.getLogger(__name__)

FIELD_NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
RESERVED_DETECTION_FIELDS = frozenset(
    {
        "id",
        "attributes",
        "tags",
        "label",
        "bounding_box",
        "mask",
        "mask_path",
        "confidence",
        "index",
    }
)
ISSUE_COLUMNS = ("issue", "field", "path", "detail")
DEFAULT_LABEL_FIELD = "ground_truth"


def nonempty(value: str) -> str:
    """Reject blank CLI strings."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def name_list(value: str) -> list[str]:
    """Parse a comma-separated list, preserving first-seen order."""
    names = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not names:
        raise argparse.ArgumentTypeError("provide at least one name")
    return names


def field_name(value: str) -> str:
    """Accept a detection attribute name."""
    name = nonempty(value)
    if FIELD_NAME_PATTERN.fullmatch(name) is None:
        raise argparse.ArgumentTypeError("use a letter followed by letters, digits, or underscores")
    if name in RESERVED_DETECTION_FIELDS:
        raise argparse.ArgumentTypeError(f"{name} is reserved")
    return name


def field_list(value: str) -> list[str]:
    """Parse comma-separated detection attribute names."""
    names = name_list(value)
    return [field_name(name) for name in names]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for deleting detection attribute fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument(
        "--fields",
        required=True,
        type=field_list,
        help="Detection attributes to delete, comma-separated.",
    )
    parser.add_argument(
        "--label-field",
        default=DEFAULT_LABEL_FIELD,
        type=nonempty,
        help=f"Detections field (default: {DEFAULT_LABEL_FIELD}).",
    )
    parser.add_argument(
        "--classes",
        type=name_list,
        default=None,
        help="Only clear these detection labels. Schema is not deleted.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and write the CSV without changing the dataset.",
    )
    return parser.parse_args(argv)


def field_path(label_field: str, name: str) -> str:
    """Schema path for one detection attribute."""
    return f"{label_field}.detections.{name}"


def declared_names(dataset: fo.Dataset, label_field: str, names: list[str]) -> tuple[list[str], list[str]]:
    """Split names into those in the flat schema and those that are not."""
    schema = dataset.get_field_schema(flat=True)
    present = []
    missing = []
    for name in names:
        if field_path(label_field, name) in schema:
            present.append(name)
        else:
            missing.append(name)
    return present, missing


def detection_has_field(detection: fo.Detection, name: str) -> bool:
    """True when the attribute exists on this box."""
    return detection.has_attribute(name)


def drop_detection_field(detection: fo.Detection, name: str) -> bool:
    """Remove one attribute from a box. Return whether it was present."""
    if not detection_has_field(detection, name):
        return False
    detection.delete_attribute(name)
    return True


def strip_dynamic(
    dataset: fo.Dataset,
    label_field: str,
    names: list[str],
    classes: set[str] | None,
    dry_run: bool,
) -> int:
    """Clear dynamic attributes on matching boxes. Return boxes that had a value."""
    if not names:
        return 0
    updated = 0
    for sample in dataset.iter_samples(autosave=not dry_run):
        label = sample[label_field] if dataset.has_field(label_field) else None
        detections = list(getattr(label, "detections", None) or [])
        sample_changed = False
        for detection in detections:
            if classes is not None and str(detection.label) not in classes:
                continue
            box_changed = False
            for name in names:
                if dry_run:
                    box_changed = box_changed or detection_has_field(detection, name)
                    continue
                box_changed = drop_detection_field(detection, name) or box_changed
            if box_changed:
                updated += 1
                sample_changed = True
        if sample_changed and not dry_run:
            sample[label_field] = label
    return updated


def delete_declared(dataset: fo.Dataset, label_field: str, names: list[str], dry_run: bool) -> None:
    """Drop declared nested fields from the dataset schema."""
    if dry_run:
        return
    for name in names:
        dataset.delete_sample_field(field_path(label_field, name))


def apply_delete(
    dataset: fo.Dataset,
    label_field: str,
    names: list[str],
    classes: set[str] | None,
    dry_run: bool,
) -> tuple[int, list[str], list[str], list[dict[str, str]]]:
    """Delete or plan deletion of detection attributes.

    Return stripped box count, names dropped from schema, names only cleared
    as dynamic attributes, and issue rows.
    """
    present, missing = declared_names(dataset, label_field, names)
    issues = [
        {
            "issue": "missing_schema",
            "field": name,
            "path": field_path(label_field, name),
            "detail": "not in dataset schema; will scan boxes for dynamic values",
        }
        for name in missing
    ]
    if classes is not None:
        updated = strip_dynamic(dataset, label_field, names, classes, dry_run)
        return updated, [], names, issues
    delete_declared(dataset, label_field, present, dry_run)
    updated = strip_dynamic(dataset, label_field, missing, None, dry_run)
    return updated, present, missing, issues


def write_issues(dataset_name: str, issues: list[dict[str, str]]) -> Path:
    """Write issue rows under ``tmp/``."""
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"delete_label_attributes_{safe_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ISSUE_COLUMNS))
        writer.writeheader()
        writer.writerows(issues)
    return output


def print_report(values: dict[str, object]) -> None:
    """Print key=value lines in insertion order."""
    for key, value in values.items():
        print(f"{key}={value}")


def run(args: argparse.Namespace) -> int:
    """Delete detection attribute fields."""
    if not fo.dataset_exists(args.dataset):
        raise ValueError(f"Dataset does not exist: {args.dataset}")
    dataset = fo.load_dataset(args.dataset)
    if args.label_field not in dataset.get_field_schema():
        raise ValueError(f"Dataset has no field: {args.label_field}")
    field = dataset.get_field(args.label_field)
    if not issubclass(field.document_type, fo.Detections):
        raise ValueError(f"Field '{args.label_field}' is not Detections")
    classes = set(args.classes) if args.classes else None
    updated, dropped_schema, dynamic_names, issues = apply_delete(
        dataset,
        args.label_field,
        args.fields,
        classes,
        args.dry_run,
    )
    if not args.dry_run:
        dataset.reload()
    report = write_issues(args.dataset, issues)
    print_report(
        {
            "mode": "dry-run" if args.dry_run else "delete",
            "dataset": args.dataset,
            "label_field": args.label_field,
            "fields": ",".join(args.fields),
            "classes": ",".join(args.classes) if args.classes else "",
            "dropped_schema": ",".join(dropped_schema),
            "scanned_dynamic": ",".join(dynamic_names),
            "updated_boxes": updated,
            "issues": len(issues),
            "csv_path": report,
        }
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Delete detection attribute fields."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
