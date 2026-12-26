"""将检测测试 CSV 中的预测框写回 FiftyOne，并按库内真值框重算评估标签。

输入是训练仓库测试写出的 ``test_detect_boxes.csv``。一行一个框。
写回使用 ``source=pred`` 的预测框，``source=no_boxes`` 表示明确的零框
结果。未出现在 CSV 中的样本不参与评估。CSV 的 ``kind`` 和真值框坐标
不参与匹配。

写回规则：

- ``--classes`` 必填，按 class id 顺序对应 FiftyOne 的 ``detection.label``。
- 优先匹配现有 ``sample_id``，再尝试唯一 SHA-256 和唯一精确 pHash。
  可提供 ``sha256``、``phash`` 或相对 CSV 的 ``path_img`` 供计算。
  哈希匹配有歧义时记录问题并跳过。按匹配到的样本汇总预测框，
  写入 ``--pred-field``，默认 ``predictions``。
- 同一张图内，同类预测框按置信度从高到低，和 ``--label-field`` 里当前
  真值框按 IoU 贪心匹配。默认 IoU 阈值为 0.5。未提供置信度的框
  排在有置信度的框之后，按 CSV 行号排序。
- 配对成功的预测框打 ``eval_tp``，未配对真值框打 ``eval_fn``。
  传入 ``--eval-suffix`` 时，真值框改为 ``eval_tp_<suffix>`` 和 ``eval_fn_<suffix>``，
  只替换这一组后缀，其他模型留下的后缀标签保留，便于多个模型并存。
  预测框上的标签不加后缀，因为它们写在各自的 ``--pred-field`` 里。
- 未配对预测框按误检类型打 ``eval_fp_dup``、``eval_fp_loc`` 或 ``eval_fp_bg``。
  与同类真值 IoU 达到匹配阈值但真值已被占用为 ``eval_fp_dup``，
  IoU 达到 ``--bg-iou`` 但低于匹配阈值打 ``eval_fp_loc``，否则打 ``eval_fp_bg``。
  默认 ``--bg-iou`` 为 0.1。
- 真值框坐标、``detection.label`` 和其他原有框标签保持原样。
- 只评估 ``--classes`` 中的类别。其他类别的真值框不打评估标签。
- 样本标签只在传入 ``--sample-tag`` 时追加，用来标记这一波写回覆盖的样本。
- 对不上样本、类别无法映射、坐标不合法的行记入 ``tmp/`` 问题表。

测试 CSV 里的预测框已经过模型后处理 NMS，这里不再做第二次 NMS。

建议先预览::

    uv run python scripts/update_detection_eval_from_detect_boxes_csv.py \\
      --dataset public_data \\
      --csv /path/to/test_detect_boxes.csv \\
      --classes head \\
      --sample-tag head_v008 \\
      --dry-run
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import fiftyone as fo

from data_management.media_hash import compute_phash_hex, compute_sha256_hex
from data_management.utils.phash import normalize_hash

from data_management.prediction_writeback import (
    DEFAULT_LABEL_FIELD,
    SAMPLE_ID,
    load_dataset,
    load_labels,
    nonempty,
    require_detections_field,
    yolo_center,
)

logger = logging.getLogger(__name__)

TP_TAG = "eval_tp"
FN_TAG = "eval_fn"
FP_DUP_TAG = "eval_fp_dup"
FP_LOC_TAG = "eval_fp_loc"
FP_BG_TAG = "eval_fp_bg"
PRED_FIELD = "predictions"
LEGACY_FP_FIELD = "eval_fp"
GT_EVAL_TAGS = {
    TP_TAG,
    FN_TAG,
    FP_DUP_TAG,
    FP_LOC_TAG,
    FP_BG_TAG,
    "eval_fp",
    "tp",
    "fp",
    "fn",
    "fp_dup",
    "fp_loc",
    "fp_bg",
    "err_fn",
}
LEGACY_SAMPLE_EVAL_TAGS = {
    "eval_fn",
    "eval_fp",
    "eval_fp_dup",
    "eval_fp_loc",
    "eval_fp_bg",
}
SAMPLE_TAG = re.compile(r"[A-Za-z0-9_]+")
ISSUE_FIELDS = ("issue", "sample_id", "kind", "detail")
REQUIRED_COLUMNS = ("source", "class_id", "class_name", "cx", "cy", "w", "h")
DEFAULT_MATCH_IOU = 0.5
DEFAULT_BG_IOU = 0.1


@dataclass(frozen=True)
class BoxRow:
    """One detection box from the review CSV."""

    line_no: int
    sample_id: str
    source: str
    class_id: str
    class_name: str
    box: tuple[float, float, float, float] | None
    confidence: float | None
    path_img: Path | None = None
    sha256: str = ""
    phash: str = ""
    bad_confidence: bool = False


@dataclass(frozen=True)
class PredBox:
    """One prediction ready to match against FiftyOne ground truth."""

    row: BoxRow
    label: str
    box: tuple[float, float, float, float]
    confidence: float | None


@dataclass
class WriteResult:
    """Counts and issue rows from one write."""

    csv_rows: int = 0
    pred_rows: int = 0
    ignored_gt: int = 0
    tagged_tp: int = 0
    tagged_fn: int = 0
    written_tp: int = 0
    written_fp: int = 0
    written_fp_dup: int = 0
    written_fp_loc: int = 0
    written_fp_bg: int = 0
    missing_sample: int = 0
    missing_key: int = 0
    skipped_geometry: int = 0
    skipped_value: int = 0
    tagged_samples: int = 0
    issues: list[dict[str, str]] = field(default_factory=list)


def sample_tag(value: str) -> str:
    """Reject a sample tag that FiftyOne filters cannot use."""
    text = nonempty(value)
    if SAMPLE_TAG.fullmatch(text) is None:
        raise argparse.ArgumentTypeError("sample tag must use letters, digits, or underscore")
    return text


def class_names(value: str) -> list[str]:
    """Parse class labels in model class-id order."""
    names = [part.strip() for part in value.split(",")]
    if not names or any(not name for name in names):
        raise argparse.ArgumentTypeError("classes must be a comma-separated list of labels")
    return names


def match_iou(value: str) -> float:
    """Parse an IoU threshold in (0, 1]."""
    try:
        threshold = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("match IoU must be a number") from error
    if not 0.0 < threshold <= 1.0:
        raise argparse.ArgumentTypeError("match IoU must be in (0, 1]")
    return threshold


def bg_iou(value: str) -> float:
    """Parse a background IoU cutoff in [0, 1)."""
    try:
        threshold = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("background IoU must be a number") from error
    if not 0.0 <= threshold < 1.0:
        raise argparse.ArgumentTypeError("background IoU must be in [0, 1)")
    return threshold


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the detection evaluation write-back arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--csv", required=True, type=Path, help="Box review CSV from detection test.")
    parser.add_argument(
        "--classes",
        required=True,
        type=class_names,
        help="FiftyOne labels in class-id order, for example head or person,bicycle.",
    )
    parser.add_argument(
        "--label-field",
        default=DEFAULT_LABEL_FIELD,
        type=nonempty,
        help=f"Ground-truth detections field (default: {DEFAULT_LABEL_FIELD}).",
    )
    parser.add_argument(
        "--pred-field",
        default=PRED_FIELD,
        type=nonempty,
        help=f"Detections field for prediction boxes (default: {PRED_FIELD}).",
    )
    parser.add_argument(
        "--match-iou",
        default=DEFAULT_MATCH_IOU,
        type=match_iou,
        help=f"IoU threshold for a true positive (default: {DEFAULT_MATCH_IOU}).",
    )
    parser.add_argument(
        "--bg-iou",
        default=DEFAULT_BG_IOU,
        type=bg_iou,
        help=f"IoU below this is background FP (default: {DEFAULT_BG_IOU}).",
    )
    parser.add_argument(
        "--sample-tag",
        default=None,
        type=sample_tag,
        help="Append this tag to every sample listed in the CSV.",
    )
    parser.add_argument(
        "--eval-suffix",
        default=None,
        type=sample_tag,
        help="Write eval_tp_<suffix> and eval_fn_<suffix> on ground-truth boxes. "
        "Only this suffix is replaced. Omit to keep the unsuffixed tags.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and write the issue CSV without changing the dataset.",
    )
    return parser.parse_args(argv)


def parse_box(raw: dict[str, str]) -> tuple[float, float, float, float] | None:
    """Return ``cx,cy,w,h`` when every cell is a finite float."""
    try:
        values = tuple(float(raw[column]) for column in ("cx", "cy", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    if values[2] <= 0 or values[3] <= 0:
        return None
    return values


def parse_confidence(raw: str) -> float | None:
    """Return a finite confidence, or empty when the cell is blank."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def read_rows(path: Path) -> list[BoxRow]:
    """Load the detection review table."""
    csv_path = path.expanduser()
    if not csv_path.is_file():
        raise ValueError(f"CSV does not exist: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
        rows = []
        for line_no, raw in enumerate(reader, start=2):
            path_img = (raw.get("path_img") or "").strip()
            confidence_text = (raw.get("confidence") or "").strip()
            confidence = parse_confidence(confidence_text)
            rows.append(
                BoxRow(
                    line_no=line_no,
                    sample_id=(raw.get("sample_id") or "").strip(),
                    source=(raw.get("source") or "").strip(),
                    class_id=(raw.get("class_id") or "").strip(),
                    class_name=(raw.get("class_name") or "").strip(),
                    box=parse_box(raw),
                    confidence=confidence,
                    path_img=csv_path.parent / path_img if path_img else None,
                    sha256=normalize_hash(raw.get("sha256")),
                    phash=normalize_hash(raw.get("phash")),
                    bad_confidence=bool(confidence_text) and confidence is None,
                )
            )
        return rows


def issue_row(kind: str, sample_id: str, box_kind: str, detail: str) -> dict[str, str]:
    """One CSV row for a box that was not updated."""
    return {"issue": kind, "sample_id": sample_id, "kind": box_kind, "detail": detail}


def record_issue(result: WriteResult, issue: str, row: BoxRow, detail: str) -> None:
    """Store one skipped row."""
    result.issues.append(issue_row(issue, row.sample_id, row.source, detail))


def yolo_to_fiftyone(box: tuple[float, float, float, float]) -> list[float]:
    """Convert YOLO ``cx,cy,w,h`` to FiftyOne ``[x, y, w, h]``."""
    cx, cy, width, height = box
    return [cx - width / 2.0, cy - height / 2.0, width, height]


def yolo_iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    """IoU of two YOLO ``cx,cy,w,h`` boxes."""
    lx, ly, lw, lh = left
    rx, ry, rw, rh = right
    left_x1, left_y1, left_x2, left_y2 = lx - lw / 2.0, ly - lh / 2.0, lx + lw / 2.0, ly + lh / 2.0
    right_x1, right_y1, right_x2, right_y2 = rx - rw / 2.0, ry - rh / 2.0, rx + rw / 2.0, ry + rh / 2.0
    inter_w = max(0.0, min(left_x2, right_x2) - max(left_x1, right_x1))
    inter_h = max(0.0, min(left_y2, right_y2) - max(left_y1, right_y1))
    inter = inter_w * inter_h
    union = lw * lh + rw * rh - inter
    if union <= 0:
        return 0.0
    return inter / union


def resolve_label(row: BoxRow, class_map: dict[int, str]) -> str | None:
    """Map one CSV class id to a FiftyOne label."""
    try:
        class_id = int(row.class_id)
    except ValueError:
        return None
    return class_map.get(class_id)


def ensure_pred_field(dataset: fo.Dataset, pred_field: str, dry_run: bool) -> None:
    """Create the prediction detections field when it is missing."""
    schema = dataset.get_field_schema()
    if pred_field in schema:
        field = dataset.get_field(pred_field)
        if not issubclass(field.document_type, fo.Detections):
            raise ValueError(f"Field '{pred_field}' is not Detections")
        return
    if not dry_run:
        dataset.add_sample_field(pred_field, fo.EmbeddedDocumentField, embedded_doc_type=fo.Detections)


def resolve_sample_rows(dataset, rows, label_field, result):
    """Resolve existing IDs first, then unique content hashes for remaining rows."""
    present = load_labels(dataset, [row.sample_id for row in rows], label_field)
    resolved = []

    @lru_cache(maxsize=2)
    def index(field_name):
        matches = defaultdict(list)
        if field_name in dataset.get_field_schema():
            ids, values = dataset.values(["id", field_name])
            for sample_id, value in zip(ids, values, strict=True):
                if digest := normalize_hash(value):
                    matches[digest].append(str(sample_id))
        return matches

    @lru_cache(maxsize=4096)
    def image_hash(path, field_name):
        compute = compute_sha256_hex if field_name == "sha256" else compute_phash_hex
        return normalize_hash(compute(path))

    for row in rows:
        if row.sample_id in present:
            resolved.append(row)
            continue
        detail = "sample is not in the dataset and no unique hash matched"
        issue = "missing_sample" if SAMPLE_ID.fullmatch(row.sample_id) else "missing_key"
        for field_name in ("sha256", "phash"):
            digest = getattr(row, field_name)
            if not digest and row.path_img is None:
                continue
            matches = index(field_name)
            if not matches:
                continue
            if not digest:
                try:
                    digest = image_hash(row.path_img, field_name)
                except (OSError, ValueError) as error:
                    detail = f"could not compute {field_name}: {error}"
                    continue
            candidates = matches.get(digest, [])
            if len(candidates) == 1:
                resolved.append(replace(row, sample_id=candidates[0]))
                break
            if len(candidates) > 1:
                issue = f"ambiguous_{field_name}"
                detail = f"{field_name} matched {len(candidates)} samples"
                break
        else:
            candidates = []
        if len(candidates) != 1:
            if issue == "missing_key":
                result.missing_key += 1
            else:
                result.missing_sample += 1
            record_issue(result, issue, row, detail)
    fallback_ids = {row.sample_id for row in resolved}.difference(present)
    if fallback_ids:
        present.update(load_labels(dataset, sorted(fallback_ids), label_field))
    return resolved, present


def ground_truth_eval_tags(suffix: str | None) -> tuple[str, str, set[str]]:
    """Return the TP tag, FN tag, and the ground-truth tags this run may replace."""
    if not suffix:
        return TP_TAG, FN_TAG, set(GT_EVAL_TAGS)
    tp_tag = f"{TP_TAG}_{suffix}"
    fn_tag = f"{FN_TAG}_{suffix}"
    return tp_tag, fn_tag, {tp_tag, fn_tag}


def apply_rows(
    dataset: fo.Dataset,
    rows: list[BoxRow],
    label_field: str,
    pred_field: str,
    class_map: dict[int, str],
    iou_threshold: float,
    bg_iou_threshold: float,
    dry_run: bool,
    sample_tag_value: str | None,
    eval_suffix: str | None = None,
) -> WriteResult:
    """Match CSV predictions to current FiftyOne boxes and write evaluation tags."""
    result = WriteResult(csv_rows=len(rows))
    preds_by_sample: dict[str, list[PredBox]] = defaultdict(list)
    eval_labels = set(class_map.values())
    gt_tp_tag, gt_fn_tag, replaceable_gt_tags = ground_truth_eval_tags(eval_suffix)

    rows, present = resolve_sample_rows(dataset, rows, label_field, result)
    for row in rows:
        if row.source == "no_boxes":
            continue
        if row.source == "gt":
            result.ignored_gt += 1
            continue
        if row.source != "pred":
            result.skipped_value += 1
            record_issue(result, "bad_source", row, f"source={row.source}")
            continue
        result.pred_rows += 1
        if row.box is None:
            result.skipped_geometry += 1
            record_issue(result, "bad_geometry", row, "csv box is invalid")
            continue
        if row.bad_confidence:
            result.skipped_value += 1
            record_issue(result, "bad_pred", row, "prediction confidence is invalid")
            continue
        label = resolve_label(row, class_map)
        if not label:
            result.skipped_value += 1
            record_issue(result, "bad_class", row, f"class_id={row.class_id}")
            continue
        preds_by_sample[row.sample_id].append(
            PredBox(row=row, label=label, box=row.box, confidence=row.confidence)
        )

    csv_samples = set(present)

    gt_updates: dict[str, fo.Detections] = {}
    pred_updates: dict[str, list[fo.Detection]] = {}

    for sample_id, label in present.items():
        detections = list(getattr(label, "detections", None) or [])
        gt_items: list[tuple[int, str, tuple[float, float, float, float]]] = []
        for index, detection in enumerate(detections):
            name = str(getattr(detection, "label", "") or "")
            if name not in eval_labels:
                continue
            try:
                gt_items.append((index, name, yolo_center(getattr(detection, "bounding_box", None))))
            except ValueError:
                continue
        preds = sorted(
            preds_by_sample.get(sample_id, []),
            key=lambda item: (item.confidence is None, -(item.confidence or 0), item.row.line_no),
        )
        pred_hit, gt_hit = match_predictions(preds, gt_items, iou_threshold)
        written: list[fo.Detection] = []
        for pred, matched in zip(preds, pred_hit, strict=True):
            if matched:
                tags = [TP_TAG]
                result.written_tp += 1
            else:
                subtype = fp_subtype(best_same_label_iou(pred, gt_items), iou_threshold, bg_iou_threshold)
                tags = [subtype]
                result.written_fp += 1
                if subtype == FP_DUP_TAG:
                    result.written_fp_dup += 1
                elif subtype == FP_LOC_TAG:
                    result.written_fp_loc += 1
                else:
                    result.written_fp_bg += 1
            written.append(
                fo.Detection(
                    label=pred.label,
                    bounding_box=yolo_to_fiftyone(pred.box),
                    confidence=pred.confidence,
                    tags=tags,
                )
            )
        pred_updates[sample_id] = written

        if label is None:
            continue
        changed = False
        matched_indexes = {gt_items[index][0] for index, hit in enumerate(gt_hit) if hit}
        in_scope = {item[0] for item in gt_items}
        for index, detection in enumerate(detections):
            current = [str(item) for item in (detection.tags or [])]
            kept = [tag for tag in current if tag not in replaceable_gt_tags]
            if index in in_scope:
                kind = gt_tp_tag if index in matched_indexes else gt_fn_tag
                desired = [*kept, kind]
                if kind == gt_tp_tag:
                    result.tagged_tp += 1
                else:
                    result.tagged_fn += 1
            else:
                desired = kept
            if desired != current:
                changed = True
                if not dry_run:
                    detection.tags = desired
        if changed and not dry_run:
            gt_updates[sample_id] = label

    if not dry_run:
        if gt_updates:
            dataset.set_values(label_field, gt_updates, key_field="id")
        dataset.set_values(
            pred_field,
            {sample_id: fo.Detections(detections=boxes) for sample_id, boxes in pred_updates.items()},
            key_field="id",
        )
        _clear_legacy_fp_field(dataset, pred_field, csv_samples)
        _clear_legacy_sample_eval_tags(dataset, csv_samples)
        if sample_tag_value:
            _append_sample_tags(dataset, csv_samples, sample_tag_value)
    result.tagged_samples = len(csv_samples) if sample_tag_value else 0
    return result


def match_predictions(
    preds: list[PredBox],
    gt_items: list[tuple[int, str, tuple[float, float, float, float]]],
    iou_threshold: float,
) -> tuple[list[bool], list[bool]]:
    """Greedy same-label matching. Predictions are already sorted by confidence."""
    pred_hit = [False] * len(preds)
    gt_hit = [False] * len(gt_items)
    for pred_index, pred in enumerate(preds):
        best_index = -1
        best_iou = -1.0
        for gt_index, (_det_index, label, box) in enumerate(gt_items):
            if gt_hit[gt_index] or label != pred.label:
                continue
            iou = yolo_iou(pred.box, box)
            if iou > best_iou:
                best_iou = iou
                best_index = gt_index
        if best_index >= 0 and best_iou >= iou_threshold:
            pred_hit[pred_index] = True
            gt_hit[best_index] = True
    return pred_hit, gt_hit


def best_same_label_iou(
    pred: PredBox,
    gt_items: list[tuple[int, str, tuple[float, float, float, float]]],
) -> float:
    """Best IoU between one prediction and any same-label ground-truth box."""
    best = 0.0
    for _index, label, box in gt_items:
        if label != pred.label:
            continue
        best = max(best, yolo_iou(pred.box, box))
    return best


def fp_subtype(best_iou: float, match_iou_threshold: float, bg_iou_threshold: float) -> str:
    """Classify one unmatched prediction as duplicate, localization, or background."""
    if best_iou >= match_iou_threshold:
        return FP_DUP_TAG
    if best_iou >= bg_iou_threshold:
        return FP_LOC_TAG
    return FP_BG_TAG


def _clear_legacy_fp_field(dataset: fo.Dataset, pred_field: str, sample_ids: set[str]) -> None:
    """Empty the previous false-positive field on samples rewritten by this run."""
    if pred_field == LEGACY_FP_FIELD or LEGACY_FP_FIELD not in dataset.get_field_schema():
        return
    valid = [sample_id for sample_id in sample_ids if SAMPLE_ID.fullmatch(sample_id)]
    if not valid:
        return
    dataset.set_values(
        LEGACY_FP_FIELD,
        {sample_id: fo.Detections(detections=[]) for sample_id in valid},
        key_field="id",
    )


def _clear_legacy_sample_eval_tags(dataset: fo.Dataset, sample_ids: set[str]) -> None:
    """Remove sample tags that earlier versions of this script wrote automatically."""
    valid = [sample_id for sample_id in sample_ids if SAMPLE_ID.fullmatch(sample_id)]
    if not valid:
        return
    found_ids, found_tags = dataset.select(valid).values(["id", "tags"])
    updates: dict[str, list[str]] = {}
    for sample_id, tags in zip(found_ids, found_tags, strict=True):
        current = [str(item) for item in (tags or [])]
        kept = [tag for tag in current if tag not in LEGACY_SAMPLE_EVAL_TAGS]
        if kept != current:
            updates[str(sample_id)] = kept
    if updates:
        dataset.set_values("tags", updates, key_field="id")


def _append_sample_tags(dataset: fo.Dataset, sample_ids: set[str], tag: str) -> None:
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


def write_issues(dataset_name: str, issues: list[dict[str, str]]) -> Path:
    """Write skipped rows under ``tmp/``."""
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"update_detection_eval_from_detect_boxes_csv_{safe_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ISSUE_FIELDS))
        writer.writeheader()
        writer.writerows(issues)
    return output


def print_report(args: argparse.Namespace, result: WriteResult, report: Path) -> None:
    """Print key=value lines for this run."""
    values = {
        "mode": "dry-run" if args.dry_run else "update",
        "dataset": args.dataset,
        "label_field": args.label_field,
        "pred_field": args.pred_field,
        "classes": ",".join(args.classes),
        "match_iou": args.match_iou,
        "bg_iou": args.bg_iou,
        "csv_rows": result.csv_rows,
        "pred_rows": result.pred_rows,
        "ignored_gt": result.ignored_gt,
        "tagged_tp": result.tagged_tp,
        "tagged_fn": result.tagged_fn,
        "written_tp": result.written_tp,
        "written_fp": result.written_fp,
        "written_fp_dup": result.written_fp_dup,
        "written_fp_loc": result.written_fp_loc,
        "written_fp_bg": result.written_fp_bg,
        "missing_sample": result.missing_sample,
        "missing_key": result.missing_key,
        "skipped_geometry": result.skipped_geometry,
        "skipped_value": result.skipped_value,
        "issues": len(result.issues),
        "csv_path": report,
    }
    if args.eval_suffix:
        values["eval_suffix"] = args.eval_suffix
    if args.sample_tag:
        values["sample_tag"] = args.sample_tag
        values["tagged_samples"] = result.tagged_samples
    for key, value in values.items():
        print(f"{key}={value}")


def class_map_from_args(names: list[str]) -> dict[int, str]:
    """Build ``class_id -> FiftyOne label`` from ``--classes``."""
    return {index: name for index, name in enumerate(names)}


def run(args: argparse.Namespace, dataset: fo.Dataset | None = None) -> int:
    """Write predictions and rematch them against current FiftyOne boxes."""
    if args.label_field == args.pred_field:
        raise ValueError("label field and prediction field must be different")
    if args.bg_iou >= args.match_iou:
        raise ValueError("background IoU must be lower than match IoU")
    rows = read_rows(args.csv)
    if dataset is None:
        dataset = load_dataset(args.dataset)
    require_detections_field(dataset, args.label_field)
    ensure_pred_field(dataset, args.pred_field, args.dry_run)
    result = apply_rows(
        dataset,
        rows,
        args.label_field,
        args.pred_field,
        class_map_from_args(args.classes),
        float(args.match_iou),
        float(args.bg_iou),
        args.dry_run,
        args.sample_tag,
        args.eval_suffix,
    )
    report = write_issues(args.dataset, result.issues)
    print_report(args, result, report)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Write one detection review CSV into FiftyOne."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        return run(args)
    except ValueError as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
