"""Write selected prediction tags from an expanded box CSV onto FiftyOne.

``--attrs age_2,age_3`` reads ``pred_attr_age_2`` and ``threshold_attr_age_2``.
``attr_age_2`` is read when that column is present. A probability at or above
that row's threshold becomes the tag ``pred_age_2``. An empty threshold uses
0.5. An empty or missing ground-truth cell writes the prediction tag and skips
comparison. A name ending in ``_<digits>`` belongs to the family before that
suffix, so ``age_2`` and ``age_3`` are family ``age``. When any selected
attribute in a family has a 0/1 label and the prediction disagrees, the box
gets ``err_attr_<family>``, for example ``err_attr_age``. Any other
ground-truth cell leaves the box unchanged. The box, label, attribute fields,
and every other tag stay as they are, including an existing ``eval_err`` and
``err_attr_*`` tags for families not listed in ``--attrs``. Running again
refreshes only the selected ``pred_*`` tags and the ``err_attr_*`` tags of
those families.

Rows are matched on ``sample_id`` and ``detection_id``. A box whose
``cx,cy,w,h`` no longer matches is left unchanged and reported. A row with no
probabilities clears the selected prediction tags and those families'
``err_attr_*`` tags for that box.

输入为模型生成的属性预测 CSV，每次处理一张表。建议先预览::

    uv run python scripts/update_detection_pred_and_eval_tags_from_box_attr_prediction_csv.py \\
      --dataset public_data \\
      --csv /path/to/attribute_predictions.csv \\
      --attrs age_0,age_1,age_2,age_3,eye_open_0,eye_open_2 \\
      --dry-run
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import fiftyone as fo

logger = logging.getLogger(__name__)

ERR_PREFIX = "err_attr_"
DEFAULT_THRESHOLD = 0.5
GEOMETRY_TOLERANCE = 1e-6
DEFAULT_LABEL_FIELD = "ground_truth"
ATTR_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
ATTR_FAMILY = re.compile(r"^(?P<family>.+)_\d+$")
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


@dataclass(frozen=True)
class Decision:
    """Tag rewrite for one matched box. An issue means the box is left as it is."""

    tags: list[str]
    changed: bool
    empty_pred: bool
    err_families: tuple[str, ...]
    written: tuple[str, ...]
    issue: str | None = None
    detail: str = ""


@dataclass
class ApplyResult:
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
    empty_pred: int = 0
    err_attr: dict[str, int] = field(default_factory=dict)
    written: dict[str, int] = field(default_factory=dict)
    issues: list[dict[str, str]] = field(default_factory=list)


def nonempty(value: str) -> str:
    """Reject a blank CLI string."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def attr_list(value: str) -> list[str]:
    """Parse ``age_2,age_3`` into unique names, keeping the first-seen order."""
    names = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not names:
        raise argparse.ArgumentTypeError("provide at least one attribute")
    illegal = [name for name in names if ATTR_NAME.fullmatch(name) is None]
    if illegal:
        raise argparse.ArgumentTypeError(f"illegal attribute name: {illegal[0]}")
    return names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the prediction write-back arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--csv", required=True, type=Path, help="Expanded prediction CSV from test.")
    parser.add_argument(
        "--attrs",
        required=True,
        type=attr_list,
        help="Attributes allowed into FiftyOne, for example age_2,age_3.",
    )
    parser.add_argument(
        "--label-field",
        default=DEFAULT_LABEL_FIELD,
        type=nonempty,
        help=f"Detections field to update (default: {DEFAULT_LABEL_FIELD}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and write the issue CSV without changing tags.",
    )
    return parser.parse_args(argv)


def attr_family(name: str) -> str:
    """Family for ``age_2`` is ``age``. A name with no trailing index is its own family."""
    match = ATTR_FAMILY.fullmatch(name)
    if match is None:
        return name
    return match.group("family")


def attr_families(names: list[str]) -> list[str]:
    """Unique families in first-seen order."""
    return list(dict.fromkeys(attr_family(name) for name in names))


def score_columns(names: list[str]) -> list[str]:
    """Prediction and threshold columns one selected attribute must have."""
    columns = []
    for name in names:
        columns.extend((f"pred_attr_{name}", f"threshold_attr_{name}"))
    return columns


def prediction_columns(names: list[str]) -> list[str]:
    """Score columns plus the optional ground-truth column for each attribute."""
    columns = []
    for name in names:
        columns.extend((f"pred_attr_{name}", f"threshold_attr_{name}", f"attr_{name}"))
    return columns


def read_prediction_csv(path: Path, names: list[str]) -> list[CsvRow]:
    """Load the prediction table. Duplicate boxes and unknown attributes fail first."""
    csv_path = path.expanduser()
    if not csv_path.is_file():
        raise ValueError(f"CSV does not exist: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        required = ["sample_id", "detection_id", *BOX_COLUMNS, *score_columns(names)]
        missing = [column for column in required if column not in fieldnames]
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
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
                    values={column: (raw.get(column) or "").strip() for column in prediction_columns(names)},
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


def parse_probability(text: str) -> float:
    """Parse a filled probability cell."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"probability is not finite: {text}")
    return value


def parse_threshold(text: str) -> float:
    """Parse a threshold cell. A blank cell means 0.5."""
    if text == "":
        return DEFAULT_THRESHOLD
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"threshold is not finite: {text}")
    return value


def decide_tags(tags: object, row: CsvRow, names: list[str]) -> Decision:
    """Return the tags this box should carry for the selected attributes."""
    original = [tag for tag in list(tags or [])]
    families = attr_families(names)
    managed = {f"pred_{name}" for name in names}
    managed.update(f"{ERR_PREFIX}{family}" for family in families)
    kept = [tag for tag in original if tag not in managed]
    predictions = [row.values[f"pred_attr_{name}"] for name in names]
    if all(value == "" for value in predictions):
        return Decision(
            tags=kept,
            changed=kept != original,
            empty_pred=True,
            err_families=(),
            written=(),
        )
    if any(value == "" for value in predictions):
        return Decision(original, False, False, (), (), "bad_pred", "partial scores")

    chosen: list[str] = []
    written: list[str] = []
    mismatched: list[str] = []
    for name in names:
        try:
            probability = parse_probability(row.values[f"pred_attr_{name}"])
            threshold = parse_threshold(row.values[f"threshold_attr_{name}"])
        except ValueError as error:
            return Decision(original, False, False, (), (), "bad_pred", f"{name}: {error}")
        truth = row.values[f"attr_{name}"]
        if truth not in {"", "0", "1"}:
            return Decision(original, False, False, (), (), "bad_label", f"{name}={truth}")
        positive = probability >= threshold
        if positive:
            chosen.append(f"pred_{name}")
            written.append(name)
        family = attr_family(name)
        if truth != "" and positive != (truth == "1") and family not in mismatched:
            mismatched.append(family)
    new_tags = [*kept, *chosen, *(f"{ERR_PREFIX}{family}" for family in mismatched)]
    return Decision(
        tags=new_tags,
        changed=new_tags != original,
        empty_pred=False,
        err_families=tuple(mismatched),
        written=tuple(written),
    )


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


def record_issue(result: ApplyResult, kind: str, row: CsvRow, detail: str) -> None:
    """Store one skipped row."""
    result.issues.append(issue_row(kind, row.sample_id, row.detection_id, detail))


def apply_predictions(
    dataset: fo.Dataset,
    rows: list[CsvRow],
    names: list[str],
    label_field: str,
    dry_run: bool,
) -> ApplyResult:
    """Update detection tags. Returns counts; the dataset changes only when ``dry_run`` is false."""
    result = ApplyResult(
        csv_rows=len(rows),
        err_attr={family: 0 for family in attr_families(names)},
        written={name: 0 for name in names},
    )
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

        decision = decide_tags(detection.tags, row, names)
        if decision.issue is not None:
            result.skipped_value += 1
            record_issue(result, decision.issue, row, decision.detail)
            continue

        result.matched += 1
        if decision.empty_pred:
            result.empty_pred += 1
        for family in decision.err_families:
            result.err_attr[family] += 1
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
    return result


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


def write_issues(dataset_name: str, issues: list[dict[str, str]]) -> Path:
    """Write skipped rows under ``tmp/``."""
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"update_detection_pred_and_eval_tags_from_box_attr_prediction_csv_{safe_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ISSUE_FIELDS))
        writer.writeheader()
        writer.writerows(issues)
    return output


def report_values(args: argparse.Namespace, result: ApplyResult, report: Path) -> dict[str, object]:
    """Stdout fields, in print order."""
    values: dict[str, object] = {
        "mode": "dry-run" if args.dry_run else "update",
        "dataset": args.dataset,
        "label_field": args.label_field,
        "attrs": ",".join(args.attrs),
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
    for family in attr_families(args.attrs):
        values[f"{ERR_PREFIX}{family}"] = result.err_attr[family]
    for name in args.attrs:
        values[f"pred_{name}"] = result.written[name]
    values["issues"] = len(result.issues)
    values["csv_path"] = report
    return values


def print_report(values: dict[str, object]) -> None:
    """Print key=value lines in insertion order."""
    for key, value in values.items():
        print(f"{key}={value}")


def run(args: argparse.Namespace, dataset: fo.Dataset | None = None) -> int:
    """Write the selected prediction tags, or only report them during a dry run."""
    rows = read_prediction_csv(args.csv, args.attrs)
    if dataset is None:
        dataset = load_dataset(args.dataset)
    require_detections_field(dataset, args.label_field)
    result = apply_predictions(dataset, rows, args.attrs, args.label_field, args.dry_run)
    report = write_issues(args.dataset, result.issues)
    print_report(report_values(args, result, report))
    accounted = (
        result.matched
        + result.skipped_geometry
        + result.missing_sample
        + result.missing_detection
        + result.missing_key
        + result.skipped_value
    )
    if accounted != result.csv_rows:
        raise RuntimeError(f"Row accounting failed: {accounted} != {result.csv_rows}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Write selected prediction tags from a CSV into FiftyOne."""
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
