"""将互斥的单类别预测写入 FiftyOne 检测框标签。

`--classes head-sex_0,head-sex_2` 管理 `pred_sex_0` 和 `pred_sex_2`。
标签后缀取类别名中首个 `-` 后的部分，无 `-` 时取完整名称。
`pred_class_name` 指定写入的预测标签，`pred_class_id` 须等于该
类别在 `--classes` 中的索引。`class_name` 为空时写入预测但跳过
比较；真值在指定类别中但与预测不同时打 `eval_err_class`；其他真值
使该框保持原样。框的位置、`detection.label`、属性字段及其他标签
均保留，包括 `eval_err` 和 `err_attr_*`。重复运行只刷新选定类别
的 `pred_*`、`pred_skip` 和 `eval_err_class`。

按 `sample_id` 和 `detection_id` 匹配行。`cx,cy,w,h` 不一致的
框保持原样并记入报告。无预测的行清除指定类别的预测标签和
`eval_err_class`，并添加 `pred_skip`；有预测的行清除 `pred_skip`。
`--sample-tag` 给 CSV 中已入库的样本追加标签，包括检测框标签
未变化的样本。已有标签不会重复添加，预览时不会写入标签。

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
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import fiftyone as fo

from data_management import prediction_writeback as common
from data_management.prediction_writeback import (
    DEFAULT_LABEL_FIELD,
    SAMPLE_ID,
    CsvRow,
    boxes_match,
    nonempty,
    yolo_center,
)

logger = logging.getLogger(__name__)

EVAL_TAG = "eval_err_class"
SKIP_TAG = "pred_skip"
CLASS_PART = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
SAMPLE_TAG = re.compile(r"[A-Za-z0-9_]+")
PRED_COLUMNS = ("pred_class_id", "pred_class_name", "pred_confidence")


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
class ApplyResult(common.WriteResult):
    eval_err: int = 0
    tagged_samples: int = 0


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
    """Load the class prediction table."""
    columns = ["class_name", *PRED_COLUMNS]
    return common.read_rows(path, columns, columns, optional_columns=("class_id",))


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
    result = ApplyResult(written={class_stem(name): 0 for name in classes})

    def decide(tags: object, row: CsvRow) -> Decision:
        decision = decide_tags(tags, row, classes)
        if decision.eval_err:
            result.eval_err += 1
        return decision

    csv_samples = common.write_predictions(dataset, rows, label_field, dry_run, result, decide)
    result.tagged_samples = len(csv_samples) if sample_tag else 0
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


def report_values(args: argparse.Namespace, result: ApplyResult, report: Path) -> dict[str, object]:
    """Stdout fields, in print order."""
    values = common.report_counts(args, result, "classes")
    values["eval_err_class"] = result.eval_err
    for name in args.classes:
        values[pred_tag(name)] = result.written[class_stem(name)]
    if args.sample_tag:
        values["sample_tag"] = args.sample_tag
        values["tagged_samples"] = result.tagged_samples
    values["issues"] = len(result.issues)
    values["csv_path"] = report
    return values


def run(args: argparse.Namespace, dataset: fo.Dataset | None = None) -> int:
    """Write the selected class tags, or only report them during a dry run."""
    rows = read_prediction_csv(args.csv, args.classes)
    if dataset is None:
        dataset = common.load_dataset(args.dataset)
    common.require_detections_field(dataset, args.label_field)
    result = apply_predictions(
        dataset,
        rows,
        args.classes,
        args.label_field,
        args.dry_run,
        sample_tag=args.sample_tag,
    )
    report = common.write_issues(Path(__file__).stem, args.dataset, result.issues)
    common.print_report(report_values(args, result, report))
    common.check_accounting(result)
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
