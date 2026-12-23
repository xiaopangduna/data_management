r"""将互斥的单类别预测写入 FiftyOne 检测框标签。

参数：

- `--dataset`（必填）：现有的 FiftyOne 数据集名称，例如 `BBM08S_head`。
- `--csv`（必填）：框级分类测试导出的扩展 CSV 路径，每次处理一张表。
  必需列为 `sample_id`、`detection_id`、`cx,cy,w,h`、`class_id`、
  `pred_class_id`、`pred_confidence`。无真值的行将 `class_id` 留空。
- `--classes`（必填）：按模型输出 ID 从 0 开始排列的逗号分隔列表。
  每项格式为 `预测类名:CSV真值ID`。例如 `eye_open_0:0,eye_open_2:2`
  将真值 ID 0 映射到模型输出 ID 0，将真值 ID 2 映射到模型输出 ID 1。
  未列出的有效真值 ID（如 1）计入 `skipped_class`，对应框标签保持原样。
  可省略类名中的检测对象前缀，如用 `eye_open_2` 表示 `head-eye_open_2`；
  两种写法都生成 `pred_eye_open_2`。
- `--label-field`（可选，默认 `ground_truth`）：匹配和写回检测框的
  FiftyOne 字段，字段类型须为 `Detections`。
- `--sample-tag`（可选）：给 CSV 中匹配到的样本追加样本级标签，包括
  框标签未更新的样本。标签只能使用英文字母、数字和下划线，已有标签不会重复追加。
- `--dry-run`（可选）：读取数据集、执行匹配和校验、输出预计更新统计，
  并在 `tmp/` 下生成问题 CSV。预览不会修改检测框或样本标签。

写回规则：

- 按 `sample_id` 和 `detection_id` 匹配检测框。匹配失败、`cx,cy,w,h`
  不一致或值校验失败的行会记入问题 CSV，对应框标签保持原样。
- 有有效预测时，根据 `pred_class_id` 从 `--classes` 取类名并追加预测标签。
  有真值时按映射后的 ID 比较，结果不一致则追加 `err_class`。
- 每行最多产生一个跳过标签：有预测但缺真值用 `skip_no_truth`，
  有真值但预测字段全空用 `skip_no_pred`，
  真值与预测都为空用 `skip_no_truth_and_pred`。
  有预测内容但缺少 ID 或置信度时记为 `bad_pred`。
- 标签只追加，已有的同名标签不重复追加。历史标签由人工清理。
  框坐标、`detection.label` 和属性保留。

示例（在 data_management 目录复制下面整段命令，预览眼睛开闭预测标签）::

    uv run python \
      scripts/update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py \
      --dataset BBM08S_head \
      --csv "/home/huangwenhua/project/2026_09_baby_monitor_08S/src/deep_learning/src/train/logs/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2/version_1/test_v302.csv" \
      --classes eye_open_0:0,eye_open_2:2 \
      --sample-tag 261223 \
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

EVAL_TAG = "err_class"
SKIP_NO_TRUTH = "skip_no_truth"
SKIP_NO_PRED = "skip_no_pred"
SKIP_NO_TRUTH_AND_PRED = "skip_no_truth_and_pred"
CLASS_PART = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
SAMPLE_TAG = re.compile(r"[A-Za-z0-9_]+")
TruthIdMap = dict[str, str]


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
    skipped_class: bool = False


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


def class_spec(value: str) -> tuple[list[str], TruthIdMap]:
    """Parse output-ordered classes and their explicit truth IDs."""
    names: list[str] = []
    mapping: TruthIdMap = {}
    for pred_id, entry in enumerate(value.split(",")):
        name, _, truth_id = entry.strip().partition(":")
        if not name or re.fullmatch(r"0|[1-9][0-9]*", truth_id) is None:
            raise argparse.ArgumentTypeError("expected prediction_class:truth_id for every class")
        if name in names:
            raise argparse.ArgumentTypeError(f"duplicate prediction class: {name}")
        if truth_id in mapping:
            raise argparse.ArgumentTypeError(f"duplicate truth ID: {truth_id}")
        names.append(name)
        mapping[truth_id] = str(pred_id)
    return class_list(",".join(names)), mapping


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the class prediction write-back arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--csv", required=True, type=Path, help="Expanded class prediction CSV from test.")
    parser.add_argument(
        "--classes",
        required=True,
        type=class_spec,
        help="Prediction classes in model output order, e.g. eye_open_0:0,eye_open_2:2 (name:truth_id).",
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
    args = parser.parse_args(argv)
    args.classes, args.truth_mapping = args.classes
    return args


def read_prediction_csv(path: Path, classes: list[str]) -> list[CsvRow]:
    """Load the class prediction table."""
    columns = ["class_id", "pred_class_id", "pred_confidence"]
    return common.read_rows(path, columns, columns, optional_columns=("pred_class_name",))


def decide_tags(
    tags: object, row: CsvRow, classes: list[str], mapping: TruthIdMap
) -> Decision:
    """Return the tags this box should carry for the selected classes."""
    original = [tag for tag in list(tags or [])]
    pred_id = row.values["pred_class_id"]
    confidence = row.values["pred_confidence"]
    csv_pred_name = row.values.get("pred_class_name", "")
    class_id = row.values["class_id"]
    mapped_id = None
    if class_id:
        if re.fullmatch(r"0|[1-9][0-9]*", class_id) is None:
            return Decision(original, False, False, False, (), "bad_label", f"class_id={class_id}")
        mapped_id = mapping.get(class_id)
        if mapped_id is None:
            return Decision(original, False, False, False, (), skipped_class=True)
    if not (pred_id or confidence or csv_pred_name):
        skip_tag = SKIP_NO_PRED if class_id else SKIP_NO_TRUTH_AND_PRED
        skipped = original if skip_tag in original else [*original, skip_tag]
        return Decision(
            tags=skipped,
            changed=skipped != original,
            empty_pred=True,
            eval_err=False,
            written=(),
        )
    if not pred_id or not confidence:
        return Decision(original, False, False, False, (), "bad_pred", "partial scores")

    try:
        number = float(confidence)
    except ValueError:
        return Decision(original, False, False, False, (), "bad_pred", f"pred_confidence={confidence}")
    if not math.isfinite(number):
        return Decision(original, False, False, False, (), "bad_pred", f"pred_confidence={confidence}")
    pred_name = next((name for index, name in enumerate(classes) if pred_id == str(index)), None)
    if pred_name is None or (
        csv_pred_name
        and csv_pred_name != pred_name
        and ("-" in pred_name or class_stem(csv_pred_name) != pred_name)
    ):
        return Decision(
            original,
            False,
            False,
            False,
            (),
            "bad_pred",
            f"pred_class_id={pred_id} pred_class_name={csv_pred_name}",
        )
    additions = [pred_tag(pred_name)]
    mismatched = mapped_id is not None and mapped_id != pred_id
    if mismatched:
        additions.append(EVAL_TAG)
    elif not class_id:
        additions.append(SKIP_NO_TRUTH)
    new_tags = [*original, *(tag for tag in additions if tag not in original)]
    return Decision(
        tags=new_tags,
        changed=new_tags != original,
        empty_pred=False,
        eval_err=mismatched,
        written=(class_stem(pred_name),),
    )


def apply_predictions(
    dataset: fo.Dataset,
    rows: list[CsvRow],
    classes: list[str],
    label_field: str,
    dry_run: bool,
    *,
    sample_tag: str | None = None,
    mapping: TruthIdMap,
) -> ApplyResult:
    """Update detection tags. Returns counts; the dataset changes only when ``dry_run`` is false."""
    result = ApplyResult(written={class_stem(name): 0 for name in classes})

    def decide(tags: object, row: CsvRow) -> Decision:
        decision = decide_tags(tags, row, classes, mapping)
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
    values["skipped_class"] = result.skipped_class
    values[EVAL_TAG] = result.eval_err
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
        mapping=args.truth_mapping,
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
