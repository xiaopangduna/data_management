"""Common CSV parsing and FiftyOne write-back for box predictions."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import fiftyone as fo

GEOMETRY_TOLERANCE = 1e-6
DEFAULT_LABEL_FIELD = "ground_truth"
SAMPLE_ID = re.compile(r"[0-9a-fA-F]{24}")
BOX_COLUMNS = ("cx", "cy", "w", "h")
ISSUE_FIELDS = ("issue", "sample_id", "detection_id", "detail")


@dataclass(frozen=True)
class CsvRow:
    """One prediction row, with the cells this run is allowed to read."""

    line_no: int
    sample_id: str
    detection_id: str
    box: tuple[float, float, float, float] | None
    values: dict[str, str]


class TagDecision(Protocol):
    """The fields used by both tag write-back workflows."""

    tags: list[str]
    changed: bool
    empty_pred: bool
    written: tuple[str, ...]
    issue: str | None
    detail: str


@dataclass
class WriteResult:
    """Counts and issue rows from one write."""

    csv_rows: int = 0
    matched: int = 0
    updated: int = 0
    unchanged: int = 0
    skipped_geometry: int = 0
    missing_sample: int = 0
    missing_detection: int = 0
    missing_key: int = 0
    skipped_value: int = 0
    skipped_class: int = 0
    empty_pred: int = 0
    written: dict[str, int] = field(default_factory=dict)
    issues: list[dict[str, str]] = field(default_factory=list)


def nonempty(value: str) -> str:
    """Reject a blank CLI string."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def read_rows(
    path: Path,
    required_columns: list[str],
    value_columns: list[str],
    *,
    optional_columns: tuple[str, ...] = (),
) -> list[CsvRow]:
    """Read one row per box and reject duplicate nonempty keys."""
    csv_path = path.expanduser()
    if not csv_path.is_file():
        raise ValueError(f"CSV does not exist: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        required = ["sample_id", "detection_id", *BOX_COLUMNS, *required_columns]
        missing = [column for column in required if column not in fieldnames]
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
        columns = [*value_columns, *(name for name in optional_columns if name in fieldnames)]
        rows = []
        seen: dict[tuple[str, str], int] = {}
        for line_no, raw in enumerate(reader, start=2):
            sample_id = (raw.get("sample_id") or "").strip()
            detection_id = (raw.get("detection_id") or "").strip()
            key = (sample_id, detection_id)
            if sample_id and detection_id:
                previous = seen.get(key)
                if previous is not None:
                    raise ValueError(
                        f"Duplicate sample_id,detection_id at rows {previous} and {line_no}: "
                        f"{sample_id},{detection_id}"
                    )
                seen[key] = line_no
            rows.append(
                CsvRow(
                    line_no=line_no,
                    sample_id=sample_id,
                    detection_id=detection_id,
                    box=parse_box(raw),
                    values={column: (raw.get(column) or "").strip() for column in columns},
                )
            )
    return rows


def parse_box(raw: dict[str, str]) -> tuple[float, float, float, float] | None:
    """Return ``cx,cy,w,h`` when every cell is a finite float."""
    try:
        values = tuple(float(raw[column]) for column in BOX_COLUMNS)
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    return values


def yolo_center(box: object) -> tuple[float, float, float, float]:
    """Convert a FiftyOne ``[x, y, w, h]`` box to YOLO ``cx, cy, w, h``."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("Box must have 4 values")
    x, y, width, height = (float(value) for value in box)
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError("Box values must be finite")
    if width <= 0 or height <= 0:
        raise ValueError("Box width and height must be positive")
    return x + width / 2.0, y + height / 2.0, width, height


def boxes_match(current: tuple[float, float, float, float], expected: tuple[float, float, float, float]) -> bool:
    """True when two normalized boxes still describe the same pixels."""
    return all(abs(left - right) <= GEOMETRY_TOLERANCE for left, right in zip(current, expected, strict=True))


def issue_row(kind: str, sample_id: str, detection_id: str, detail: str) -> dict[str, str]:
    """One CSV row for a box that was not updated."""
    return {"issue": kind, "sample_id": sample_id, "detection_id": detection_id, "detail": detail}


def box_text(values: tuple[float, float, float, float]) -> str:
    """Short text for a geometry mismatch."""
    return ",".join(format(value, ".8f").rstrip("0").rstrip(".") or "0" for value in values)


def detections_by_id(label: object) -> tuple[dict[str, fo.Detection], set[str]]:
    """Index detections by id. Ids that occur twice are returned separately."""
    found: dict[str, fo.Detection] = {}
    ambiguous: set[str] = set()
    for detection in list(getattr(label, "detections", None) or []):
        detection_id = str(getattr(detection, "id", "") or "")
        if detection_id in found:
            ambiguous.add(detection_id)
        else:
            found[detection_id] = detection
    return found, ambiguous


def record_issue(result: WriteResult, kind: str, row: CsvRow, detail: str) -> None:
    """Store one skipped row."""
    result.issues.append(issue_row(kind, row.sample_id, row.detection_id, detail))


def write_predictions(
    dataset: fo.Dataset,
    rows: list[CsvRow],
    label_field: str,
    dry_run: bool,
    result: WriteResult,
    decide: Callable[[object, CsvRow], TagDecision],
) -> set[str]:
    """Match rows, apply tag decisions and return the samples present in the CSV."""
    result.csv_rows = len(rows)
    pending: list[CsvRow] = []
    for row in rows:
        if not row.sample_id or not row.detection_id:
            result.missing_key += 1
            record_issue(result, "missing_key", row, "sample_id and detection_id are required")
            continue
        pending.append(row)

    labels = load_labels(dataset, [row.sample_id for row in pending], label_field)
    indexes: dict[str, tuple[dict[str, fo.Detection], set[str]]] = {}
    updates: dict[str, fo.Detections] = {}

    for row in pending:
        if row.sample_id not in labels:
            result.missing_sample += 1
            record_issue(result, "missing_sample", row, "sample is not in the dataset")
            continue
        label = labels[row.sample_id]
        indexed = indexes.get(row.sample_id)
        if indexed is None:
            indexed = detections_by_id(label)
            indexes[row.sample_id] = indexed
        by_id, ambiguous = indexed
        if row.detection_id in ambiguous:
            result.skipped_value += 1
            record_issue(result, "ambiguous_detection", row, "detection id occurs more than once")
            continue
        detection = by_id.get(row.detection_id)
        if detection is None:
            result.missing_detection += 1
            record_issue(result, "missing_detection", row, f"detection is not in {label_field}")
            continue
        if row.box is None:
            result.skipped_geometry += 1
            record_issue(result, "bad_geometry", row, "csv box is invalid")
            continue
        try:
            current = yolo_center(getattr(detection, "bounding_box", None))
        except ValueError as error:
            result.skipped_geometry += 1
            record_issue(result, "bad_box", row, str(error))
            continue
        if not boxes_match(current, row.box):
            result.skipped_geometry += 1
            record_issue(
                result,
                "geometry_mismatch",
                row,
                f"csv={box_text(row.box)} current={box_text(current)}",
            )
            continue

        decision = decide(detection.tags, row)
        if getattr(decision, "skipped_class", False):
            result.skipped_class += 1
            continue
        if decision.issue is not None:
            result.skipped_value += 1
            record_issue(result, decision.issue, row, decision.detail)
            continue

        result.matched += 1
        if decision.empty_pred:
            result.empty_pred += 1
        for name in decision.written:
            result.written[name] += 1
        if decision.changed:
            result.updated += 1
            if not dry_run and label is not None:
                detection.tags = decision.tags
                updates[row.sample_id] = label
        else:
            result.unchanged += 1

    if updates and not dry_run:
        dataset.set_values(label_field, updates, key_field="id")
    return {row.sample_id for row in pending if row.sample_id in labels}


def load_labels(
    dataset: fo.Dataset,
    sample_ids: list[str],
    label_field: str,
) -> dict[str, fo.Detections | None]:
    """Load ``label_field`` for the requested ids. Malformed ids count as absent."""
    valid = list(dict.fromkeys(sample_id for sample_id in sample_ids if SAMPLE_ID.fullmatch(sample_id)))
    if not valid:
        return {}
    loaded: dict[str, fo.Detections | None] = {}
    found_ids, found_labels = dataset.select(valid).values(["id", label_field])
    for sample_id, label in zip(found_ids, found_labels, strict=True):
        loaded[str(sample_id)] = label
    return loaded


def require_detections_field(dataset: fo.Dataset, label_field: str) -> None:
    """Fail before a write when the label field is missing or not detections."""
    if label_field not in dataset.get_field_schema():
        raise ValueError(f"Dataset has no field: {label_field}")
    field = dataset.get_field(label_field)
    if not issubclass(field.document_type, fo.Detections):
        raise ValueError(f"Field '{label_field}' is not Detections")


def load_dataset(name: str) -> fo.Dataset:
    """Open an existing FiftyOne dataset."""
    if not fo.dataset_exists(name):
        raise ValueError(f"Dataset does not exist: {name}")
    return fo.load_dataset(name)


def write_issues(script_name: str, dataset_name: str, issues: list[dict[str, str]]) -> Path:
    """Write skipped rows under ``tmp/``."""
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"{script_name}_{safe_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ISSUE_FIELDS))
        writer.writeheader()
        writer.writerows(issues)
    return output


def report_counts(args: argparse.Namespace, result: WriteResult, selection: str) -> dict[str, object]:
    """Build shared counters in CLI display order."""
    return {
        "mode": "dry-run" if args.dry_run else "update",
        "dataset": args.dataset,
        "label_field": args.label_field,
        selection: ",".join(getattr(args, selection)),
        "csv_rows": result.csv_rows,
        "matched": result.matched,
        "updated": result.updated,
        "unchanged": result.unchanged,
        "skipped_geometry": result.skipped_geometry,
        "missing_sample": result.missing_sample,
        "missing_detection": result.missing_detection,
        "missing_key": result.missing_key,
        "skipped_value": result.skipped_value,
        "empty_pred": result.empty_pred,
    }


def print_report(values: dict[str, object]) -> None:
    """Print key=value lines in insertion order."""
    for key, value in values.items():
        print(f"{key}={value}")


def check_accounting(result: WriteResult) -> None:
    """Verify that each CSV row has a recorded outcome."""
    accounted = (
        result.matched
        + result.skipped_geometry
        + result.missing_sample
        + result.missing_detection
        + result.missing_key
        + result.skipped_value
        + result.skipped_class
    )
    if accounted != result.csv_rows:
        raise RuntimeError(f"Row accounting failed: {accounted} != {result.csv_rows}")
