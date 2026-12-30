"""删除 FiftyOne 数据集中的样本字段。

`--fields pred_owlv2_large,eval_fp` 删除样本级字段及其取值。省略
`--sample-tags` 时从数据集结构中去掉这些字段。传入 `--sample-tags` 时，
只清空同时带有所列全部标签的样本上的取值，字段结构保留。

拒绝删除 `id`、`filepath`、`tags`、`metadata`、哈希和 `ground_truth`。
检测框上的属性请用 `delete_label_attributes.py`。嵌套路径不在这里处理。

先用 --dry-run 核对每个字段的样本数和框数。全库删除后可重启 FiftyOne
App 以刷新字段列表。

示例（在 data_management 目录运行）::

    uv run python scripts/delete_sample_fields.py \\
      --dataset public_data \\
      --fields pred_owlv2_large,eval_fp \\
      --dry-run
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import fiftyone as fo

logger = logging.getLogger(__name__)

FIELD_NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
RESERVED_FIELDS = frozenset(
    {
        "id",
        "filepath",
        "tags",
        "metadata",
        "created_at",
        "last_modified_at",
        "filename",
        "sha256",
        "phash",
        "phash_algorithm",
        "ground_truth",
    }
)
ISSUE_COLUMNS = ("issue", "field", "detail")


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
    """Accept a sample field name that this script is allowed to delete."""
    name = nonempty(value)
    if "." in name:
        raise argparse.ArgumentTypeError("use a sample field name, not a nested path")
    if FIELD_NAME_PATTERN.fullmatch(name) is None:
        raise argparse.ArgumentTypeError("use a letter followed by letters, digits, or underscores")
    if name in RESERVED_FIELDS:
        raise argparse.ArgumentTypeError(f"{name} is reserved")
    return name


def field_list(value: str) -> list[str]:
    """Parse comma-separated sample field names."""
    return [field_name(name) for name in name_list(value)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for deleting sample fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument(
        "--fields",
        required=True,
        type=field_list,
        help="Sample fields to delete, comma-separated.",
    )
    parser.add_argument(
        "--sample-tags",
        type=name_list,
        default=[],
        help="Clear values only on samples that contain every listed tag. Schema stays.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and write the CSV without changing the dataset.",
    )
    return parser.parse_args(argv)


@dataclass(frozen=True)
class FieldPlan:
    """One requested field and the samples that currently hold it."""

    name: str
    present: bool
    samples_with_field: int
    boxes: int
    detections: bool


def matching_view(dataset: fo.Dataset, sample_tags: list[str]):
    """Return the samples in scope. Empty tags mean the whole dataset."""
    if not sample_tags:
        return dataset
    return dataset.match_tags(sample_tags, all=True)


def is_detections_field(dataset: fo.Dataset, name: str) -> bool:
    """True when the sample field stores Detections."""
    field = dataset.get_field(name)
    document_type = getattr(field, "document_type", None)
    return document_type is not None and issubclass(document_type, fo.Detections)


def plan_fields(dataset: fo.Dataset, fields: list[str], sample_tags: list[str]) -> tuple[list[FieldPlan], list[dict[str, str]]]:
    """Describe each requested field and collect missing-field issues."""
    schema = dataset.get_field_schema()
    view = matching_view(dataset, sample_tags)
    plans: list[FieldPlan] = []
    issues: list[dict[str, str]] = []
    for name in fields:
        if name not in schema:
            issues.append({"issue": "missing_field", "field": name, "detail": "not in dataset schema"})
            plans.append(FieldPlan(name, False, 0, 0, False))
            continue
        detections = is_detections_field(dataset, name)
        samples_with_field = view.exists(name).count()
        boxes = view.count(f"{name}.detections") if detections else 0
        plans.append(FieldPlan(name, True, samples_with_field, boxes, detections))
    return plans, issues


def apply_delete(
    dataset: fo.Dataset,
    plans: list[FieldPlan],
    sample_tags: list[str],
    dry_run: bool,
) -> tuple[list[str], list[str]]:
    """Delete schema fields or clear tagged sample values.

    Return names dropped from schema and names whose values were cleared.
    """
    dropped: list[str] = []
    cleared: list[str] = []
    view = matching_view(dataset, sample_tags)
    for plan in plans:
        if not plan.present:
            continue
        if sample_tags:
            cleared.append(plan.name)
            if dry_run or plan.samples_with_field == 0:
                continue
            sample_ids = [str(sample_id) for sample_id in view.exists(plan.name).values("id")]
            dataset.set_values(plan.name, {sample_id: None for sample_id in sample_ids}, key_field="id")
            continue
        dropped.append(plan.name)
        if not dry_run:
            dataset.delete_sample_field(plan.name)
    return dropped, cleared


def write_issues(dataset_name: str, issues: list[dict[str, str]]) -> Path:
    """Write issue rows under ``tmp/``."""
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"delete_sample_fields_{safe_name}.csv"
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


def run(args: argparse.Namespace, dataset: fo.Dataset | None = None) -> int:
    """Delete sample fields or preview the deletion."""
    if dataset is None:
        if not fo.dataset_exists(args.dataset):
            raise ValueError(f"Dataset does not exist: {args.dataset}")
        dataset = fo.load_dataset(args.dataset)
    plans, issues = plan_fields(dataset, args.fields, args.sample_tags)
    dropped, cleared = apply_delete(dataset, plans, args.sample_tags, args.dry_run)
    if not args.dry_run:
        dataset.reload()
    report = write_issues(args.dataset, issues)
    print_report(
        {
            "mode": "dry-run" if args.dry_run else "delete",
            "dataset": args.dataset,
            "fields": ",".join(args.fields),
            "sample_tags": ",".join(args.sample_tags),
            "samples": matching_view(dataset, args.sample_tags).count() if args.sample_tags else len(dataset),
            "dropped_schema": ",".join(dropped),
            "cleared_values": ",".join(cleared),
            "samples_with_field": ",".join(f"{plan.name}:{plan.samples_with_field}" for plan in plans),
            "boxes": ",".join(f"{plan.name}:{plan.boxes}" for plan in plans if plan.detections),
            "issues": len(issues),
            "csv_path": report,
        }
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Delete sample fields from a FiftyOne dataset."""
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
