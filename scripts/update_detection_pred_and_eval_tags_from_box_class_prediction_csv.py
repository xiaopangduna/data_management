"""Write one exclusive class prediction onto FiftyOne detection tags.

``--classes head-sex_0,head-sex_2`` manages ``pred_sex_0`` and ``pred_sex_2``.
The text after the first ``-`` is the tag stem. A name without ``-`` uses the
whole name. ``detection.label`` is not changed. ``pred_class_name`` selects the
one tag to write. ``pred_class_id`` must be that name's index in ``--classes``.
An empty ``class_name`` writes the prediction and skips comparison. A different
``class_name`` from the selected list sets ``eval_err_class``. Any other
ground-truth cell leaves the box unchanged. The box, label, attribute fields,
and every other tag stay as they are, including ``eval_err`` and ``err_attr_*``.
Running again refreshes only the selected class ``pred_*`` tags, ``pred_skip``,
and ``eval_err_class``.

Rows are matched on ``sample_id`` and ``detection_id``. A box whose
``cx,cy,w,h`` no longer matches is left unchanged and reported. A row with no
prediction clears the selected class tags and ``eval_err_class``, then sets
``pred_skip``. A scored row clears ``pred_skip``. ``--sample-tag`` appends that
tag to every sample listed in the CSV and present in the dataset, including
samples whose detection tags do not change. A sample that already has the tag
is not tagged twice. A dry run does not write it.

输入为框级分类导出的扩展预测 CSV，每次处理一张表。--classes 顺序须与
导出一致。匹配失败和几何不一致的行会报告到 tmp/，对应框保持原样。

示例（在 data_management 目录运行）::

    uv run python scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py \\
      --dataset BBM08S_head \\
      --csv /path/to/test_lfwa.csv \\
      --classes head-sex_0,head-sex_2 \\
      --sample-tag sex_lfwa \\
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

EVAL_TAG = "eval_err_class"
SKIP_TAG = "pred_skip"
GEOMETRY_TOLERANCE = 1e-6
DEFAULT_LABEL_FIELD = "ground_truth"
CLASS_PART = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
SAMPLE_TAG = re.compile(r"[A-Za-z0-9_]+")
SAMPLE_ID = re.compile(r"[0-9a-fA-F]{24}")
BOX_COLUMNS = ("cx", "cy", "w", "h")
PRED_COLUMNS = ("pred_class_id", "pred_class_name", "pred_confidence")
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
    eval_err: bool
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
    eval_err: int = 0
    tagged_samples: int = 0
    written: dict[str, int] = field(default_factory=dict)
    issues: list[dict[str, str]] = field(default_factory=list)


def nonempty(value: str) -> str:
    """Reject a blank CLI string."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def class_stem(name: str) -> str:
    """Tag stem for one class. ``head-sex_2`` becomes ``sex_2``."""
    if "-" not in name:
        return name
    _label, stem = name.split("-", 1)
    return stem


def pred_tag(name: str) -> str:
    """Prediction tag managed for one class."""
    return f"pred_{class_stem(name)}"


def sample_tag(value: str) -> str:
    """Parse one sample tag made of letters, digits, and underscores."""
    stripped = value.strip()
    if SAMPLE_TAG.fullmatch(stripped) is None:
        raise argparse.ArgumentTypeError("sample tag must use letters, digits, and underscores")
    return stripped


def class_list(value: str) -> list[str]:
    """Parse ``head-sex_0,head-sex_2`` into unique names, keeping first-seen order."""
    names = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not names:
        raise argparse.ArgumentTypeError("provide at least one class")
    stems: list[str] = []
    for name in names:
        if "-" in name:
            label, stem = name.split("-", 1)
            if CLASS_PART.fullmatch(label) is None or CLASS_PART.fullmatch(stem) is None:
                raise argparse.ArgumentTypeError(f"illegal class name: {name}")
        elif CLASS_PART.fullmatch(name) is None:
            raise argparse.ArgumentTypeError(f"illegal class name: {name}")
        stem = class_stem(name)
        if stem in stems:
            raise argparse.ArgumentTypeError(f"duplicate prediction tag: pred_{stem}")
        stems.append(stem)
    return names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the class prediction write-back arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--csv", required=True, type=Path, help="Expanded class prediction CSV from test.")
    parser.add_argument(
        "--classes",
        required=True,
        type=class_list,
        help="Classes in class ID order, for example head-sex_0,head-sex_2.",
    )
    parser.add_argument(
        "--label-field",
        default=DEFAULT_LABEL_FIELD,
        type=nonempty,
        help=f"Detections field to update (default: {DEFAULT_LABEL_FIELD}).",
    )
    parser.add_argument(
        "--sample-tag",
        default=None,
        type=sample_tag,
        help="Append this tag to every sample listed in the CSV.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and write the issue CSV without changing tags.",
    )
    return parser.parse_args(argv)


def read_prediction_csv(path: Path, classes: list[str]) -> list[CsvRow]:
    """Load the prediction table. Duplicate boxes fail first."""
    _ = classes
    csv_path = path.expanduser()
    if not csv_path.is_file():
        raise ValueError(f"CSV does not exist: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        required = ["sample_id", "detection_id", *BOX_COLUMNS, "class_name", *PRED_COLUMNS]
        missing = [column for column in required if column not in fieldnames]
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
        optional = ["class_id"] if "class_id" in fieldnames else []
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
            columns = ["class_name", *optional, *PRED_COLUMNS]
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


def decide_tags(tags: object, row: CsvRow, classes: list[str]) -> Decision:
    """Return the tags this box should carry for the selected classes."""
    original = [tag for tag in list(tags or [])]
    managed = {pred_tag(name) for name in classes}
    kept = [tag for tag in original if tag not in managed and tag not in {EVAL_TAG, SKIP_TAG}]
    predictions = [row.values[column] for column in PRED_COLUMNS]
    if all(value == "" for value in predictions):
        truth_issue = _ground_truth_issue(row, classes)
        if truth_issue is not None:
            return Decision(original, False, False, False, (), *truth_issue)
        skipped = [*kept, SKIP_TAG]
        return Decision(
            tags=skipped,
            changed=skipped != original,
            empty_pred=True,
            eval_err=False,
            written=(),
        )
    if any(value == "" for value in predictions):
        return Decision(original, False, False, False, (), "bad_pred", "partial scores")

    pred_id, pred_name, confidence = predictions
    try:
        number = float(confidence)
    except ValueError:
        return Decision(original, False, False, False, (), "bad_pred", f"pred_confidence={confidence}")
    if not math.isfinite(number):
        return Decision(original, False, False, False, (), "bad_pred", f"pred_confidence={confidence}")
    if pred_name not in classes:
        return Decision(original, False, False, False, (), "bad_pred", f"pred_class_name={pred_name}")
    if pred_id != str(classes.index(pred_name)):
        return Decision(
            original,
            False,
            False,
            False,
            (),
            "bad_pred",
            f"pred_class_id={pred_id} pred_class_name={pred_name}",
        )
    truth_issue = _ground_truth_issue(row, classes)
    if truth_issue is not None:
        return Decision(original, False, False, False, (), *truth_issue)

    truth = row.values["class_name"]
    chosen = pred_tag(pred_name)
    new_tags = [*kept, chosen]
    mismatched = truth != "" and truth != pred_name
    if mismatched:
        new_tags.append(EVAL_TAG)
    return Decision(
        tags=new_tags,
        changed=new_tags != original,
        empty_pred=False,
        eval_err=mismatched,
        written=(class_stem(pred_name),),
    )


def _ground_truth_issue(row: CsvRow, classes: list[str]) -> tuple[str, str] | None:
    """Reject a ground-truth cell this run cannot compare."""
    truth = row.values["class_name"]
    class_id = row.values.get("class_id", "")
    if truth == "":
        if class_id != "":
            return "bad_label", f"class_id={class_id}"
        return None
    if truth not in classes:
        return "bad_label", f"class_name={truth}"
    if class_id != "" and class_id != str(classes.index(truth)):
        return "bad_label", f"class_id={class_id} class_name={truth}"
    return None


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
    classes: list[str],
    label_field: str,
    dry_run: bool,
    *,
    sample_tag: str | None = None,
) -> ApplyResult:
    """Update detection tags. Returns counts; the dataset changes only when ``dry_run`` is false."""
    result = ApplyResult(csv_rows=len(rows), written={class_stem(name): 0 for name in classes})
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

        decision = decide_tags(detection.tags, row, classes)
        if decision.issue is not None:
            result.skipped_value += 1
            record_issue(result, decision.issue, row, decision.detail)
            continue

        result.matched += 1
        if decision.empty_pred:
            result.empty_pred += 1
        if decision.eval_err:
            result.eval_err += 1
        for name in decision.written:
            result.written[name] += 1
        if decision.changed:
            result.updated += 1
            if not dry_run and label is not None:
                detection.tags = decision.tags
                updates[row.sample_id] = label
        else:
            result.unchanged += 1

    csv_samples = {row.sample_id for row in pending if row.sample_id in labels}
    result.tagged_samples = len(csv_samples) if sample_tag else 0
    if updates and not dry_run:
        dataset.set_values(label_field, updates, key_field="id")
    if sample_tag and csv_samples and not dry_run:
        append_sample_tag(dataset, csv_samples, sample_tag)
    return result


def append_sample_tag(dataset: fo.Dataset, sample_ids: set[str], tag: str) -> None:
    """Append ``tag`` to samples that do not already carry it."""
    valid = [sample_id for sample_id in sample_ids if SAMPLE_ID.fullmatch(sample_id)]
    if not valid:
        return
    found_ids, found_tags = dataset.select(valid).values(["id", "tags"])
    updates: dict[str, list[str]] = {}
    for sample_id, tags in zip(found_ids, found_tags, strict=True):
        current = [str(item) for item in (tags or [])]
        if tag not in current:
            updates[str(sample_id)] = [*current, tag]
    if updates:
        dataset.set_values("tags", updates, key_field="id")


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
    output = Path.cwd() / "tmp" / f"update_detection_pred_and_eval_tags_from_box_class_prediction_csv_{safe_name}.csv"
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
        "classes": ",".join(args.classes),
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
        "eval_err_class": result.eval_err,
    }
    for name in args.classes:
        values[pred_tag(name)] = result.written[class_stem(name)]
    if args.sample_tag:
        values["sample_tag"] = args.sample_tag
        values["tagged_samples"] = result.tagged_samples
    values["issues"] = len(result.issues)
    values["csv_path"] = report
    return values


def print_report(values: dict[str, object]) -> None:
    """Print key=value lines in insertion order."""
    for key, value in values.items():
        print(f"{key}={value}")


def run(args: argparse.Namespace, dataset: fo.Dataset | None = None) -> int:
    """Write the selected class tags, or only report them during a dry run."""
    rows = read_prediction_csv(args.csv, args.classes)
    if dataset is None:
        dataset = load_dataset(args.dataset)
    require_detections_field(dataset, args.label_field)
    result = apply_predictions(
        dataset,
        rows,
        args.classes,
        args.label_field,
        args.dry_run,
        sample_tag=args.sample_tag,
    )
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
    """Write one class prediction from a CSV into FiftyOne."""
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
