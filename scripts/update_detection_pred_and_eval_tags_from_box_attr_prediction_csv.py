"""将扩展 CSV 中选定属性的预测标签写回 FiftyOne 检测框。

`--attrs age_2,age_3` 会读取对应预测列和阈值列，例如
`pred_attr_age_2` 和 `threshold_attr_age_2`，并在有 `attr_age_2` 列时
读取真值。概率达到或超过该行阈值时打 `pred_age_2`，阈值为空时用 0.5。
真值为空或缺失时写入预测标签并跳过比较。以 `_<digits>` 结尾的
属性归到去掉该后缀后的属性组，例如 `age_2` 和 `age_3` 都属于 `age`。
组内任一指定属性的 0/1 真值与预测不一致时，框添加
`err_attr_<family>`，例如 `err_attr_age`。遇到其他真值时保留原框。
重复运行只刷新选定的 `pred_*` 和对应组的 `err_attr_*`。框的位置、
类别、属性字段及其他标签均保留，包括 `eval_err` 和未选组的
`err_attr_*`。

按 `sample_id` 和 `detection_id` 匹配行。`cx,cy,w,h` 不一致的框
保持原样并记入报告。某行没有预测概率时，清除对应框上本次选定的
预测标签和这些属性组的 `err_attr_*`。

输入为模型生成的属性预测 CSV，每次处理一张表。建议先预览::

    uv run python scripts/update_detection_pred_and_eval_tags_from_box_attr_prediction_csv.py \\
      --dataset public_data \\
      --csv /path/to/attribute_predictions.csv \\
      --attrs age_0,age_1,age_2,age_3,eye_open_0,eye_open_2 \\
      --dry-run
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import fiftyone as fo

from data_management import prediction_writeback as common
from data_management.prediction_writeback import (
    DEFAULT_LABEL_FIELD,
    CsvRow,
    boxes_match,
    nonempty,
    yolo_center,
)

logger = logging.getLogger(__name__)

ERR_PREFIX = "err_attr_"
DEFAULT_THRESHOLD = 0.5
ATTR_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
ATTR_FAMILY = re.compile(r"^(?P<family>.+)_\d+$")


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
class ApplyResult(common.WriteResult):
    err_attr: dict[str, int] = field(default_factory=dict)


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
    """Load predictions for the requested attributes."""
    return common.read_rows(path, score_columns(names), prediction_columns(names))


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


def apply_predictions(
    dataset: fo.Dataset,
    rows: list[CsvRow],
    names: list[str],
    label_field: str,
    dry_run: bool,
) -> ApplyResult:
    """Update detection tags. Returns counts; the dataset changes only when ``dry_run`` is false."""
    result = ApplyResult(
        err_attr={family: 0 for family in attr_families(names)},
        written={name: 0 for name in names},
    )

    def decide(tags: object, row: CsvRow) -> Decision:
        decision = decide_tags(tags, row, names)
        for family in decision.err_families:
            result.err_attr[family] += 1
        return decision

    common.write_predictions(dataset, rows, label_field, dry_run, result, decide)
    return result


def report_values(args: argparse.Namespace, result: ApplyResult, report: Path) -> dict[str, object]:
    """Stdout fields, in print order."""
    values = common.report_counts(args, result, "attrs")
    for family in attr_families(args.attrs):
        values[f"{ERR_PREFIX}{family}"] = result.err_attr[family]
    for name in args.attrs:
        values[f"pred_{name}"] = result.written[name]
    values["issues"] = len(result.issues)
    values["csv_path"] = report
    return values


def run(args: argparse.Namespace, dataset: fo.Dataset | None = None) -> int:
    """Write the selected prediction tags, or only report them during a dry run."""
    rows = read_prediction_csv(args.csv, args.attrs)
    if dataset is None:
        dataset = common.load_dataset(args.dataset)
    common.require_detections_field(dataset, args.label_field)
    result = apply_predictions(dataset, rows, args.attrs, args.label_field, args.dry_run)
    report = common.write_issues(Path(__file__).stem, args.dataset, result.issues)
    common.print_report(report_values(args, result, report))
    common.check_accounting(result)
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
