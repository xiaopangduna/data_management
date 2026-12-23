"""Export FiftyOne boxes to a classification CSV.

One row per detection that matches ``--classes``. ``class_id`` is that name's
index in ``--classes``, starting at 0. ``class_name`` is the name itself, for
example ``head-eye_open_0``. A name containing ``-`` is label-tag: the text
before the first ``-`` is ``detection.label``, and the rest must appear in that
box's tags. A box without a requested tag is omitted. A box with several
requested tags is omitted and counted as ``multi_tag_boxes``. Plain names match
``detection.label``. A plain name that is also a tagged label is rejected.
Sample tags match as a union: a sample is kept when it has any requested tag.
Each row keeps ``sample_id`` and ``detection_id`` so a later prediction table
can match the same box. A kept box with no id is an error. ``path_img`` is
relative to the CSV directory and points at the original image. The dataset is
not modified. One command writes ``<name>.csv`` and ``<name>.json``. The name
is the ``--sample-tags`` values joined by ``_`` in the order given.

供 ImageClassifierFromDetectBox 训练或评估使用。CSV 列依次为
sample_id,detection_id,path_img,class_name,class_id,cx,cy,w,h,img_w,img_h。
框坐标为归一化中心点和宽高，img_w/img_h 为像素尺寸。没有匹配框的图
不写行，计入 negative_images。没有匹配框、缺少框 ID 或产物已存在时
停止，避免产生空表或覆盖文件。--dry-run 只预览。预测可交给
update_detection_pred_and_eval_tags_from_box_class_prediction_csv.py，
保持 --classes 的顺序一致。

Example::

    uv run python scripts/export_box_classes_to_csv.py \\
        --dataset BBM08S_head \\
        --out-dir /path/to/eye/v302_eye \\
        --sample-tags train_v302 \\
        --classes head-eye_open_0,head-eye_open_1,head-eye_open_2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = (
    "sample_id",
    "detection_id",
    "path_img",
    "class_name",
    "class_id",
    "cx",
    "cy",
    "w",
    "h",
    "img_w",
    "img_h",
)


def nonempty(value: str) -> str:
    """Reject blank CLI strings."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def names(value: str) -> list[str]:
    """Parse a comma-separated list of nonempty, unique names."""
    items = [part.strip() for part in value.split(",")]
    if not all(items):
        raise argparse.ArgumentTypeError("provide comma-separated nonempty names")
    if len(set(items)) != len(items):
        raise argparse.ArgumentTypeError("duplicate names are not allowed")
    return items


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for a classification CSV export."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--label-field", default="ground_truth", type=nonempty)
    parser.add_argument(
        "--sample-tags",
        required=True,
        type=names,
        help="Comma-separated sample tags. A sample matches when it has any tag (union).",
    )
    parser.add_argument(
        "--classes",
        required=True,
        type=names,
        help=(
            "Classes in class ID order. Plain names match detection.label. "
            "A name containing '-' is label-tag: the text before the first '-' is "
            "detection.label, and the rest must appear in that box's tags."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the plan without writing files.",
    )
    return parser.parse_args(argv)


@dataclass(frozen=True)
class ClassSpec:
    """Export classes in ``--classes`` order, plus label-tag rules when present."""

    classes: tuple[str, ...]
    rules: tuple[tuple[str, str, str], ...]
    tag_labels: frozenset[str]
    plain_labels: frozenset[str]

    def class_id(self, class_name: str) -> int:
        """Index of ``class_name`` in ``--classes``."""
        return self.classes.index(class_name)


def parse_classes(classes: list[str]) -> ClassSpec:
    """Split label-tag names. Plain-only lists have no tag rules.

    A plain name that repeats a tagged label, or a ``-`` with an empty side,
    raises ``ValueError``.
    """
    rules: list[tuple[str, str, str]] = []
    plain: list[str] = []
    for name in classes:
        if "-" not in name:
            plain.append(name)
            continue
        label, tag = name.split("-", 1)
        if not label or not tag:
            raise ValueError(f"--classes entry must be label-tag: {name}")
        rules.append((label, tag, name))
    tag_labels = frozenset(label for label, _tag, _name in rules)
    overlap = sorted(set(plain) & tag_labels)
    if overlap:
        raise ValueError(f"--classes plain name overlaps a tagged label: {', '.join(overlap)}")
    plain_labels = frozenset(plain) if rules else frozenset(classes)
    return ClassSpec(
        classes=tuple(classes),
        rules=tuple(rules),
        tag_labels=tag_labels,
        plain_labels=plain_labels,
    )


def tag_match_kind(detection: object, spec: ClassSpec) -> tuple[str, str]:
    """Classify one box as ``keep``, ``skip``, ``omit``, or ``multi``.

    ``keep`` includes the class name. ``skip`` is a label that was not requested.
    ``omit`` and ``multi`` are in-scope boxes that are not written.
    """
    label = detection.label
    if label in spec.plain_labels:
        return "keep", str(label)
    if label not in spec.tag_labels:
        return "skip", ""
    present = {tag for tag in (getattr(detection, "tags", None) or []) if isinstance(tag, str)}
    matched = [
        name
        for label_name, tag, name in spec.rules
        if label == label_name and tag in present
    ]
    if not matched:
        return "omit", ""
    if len(matched) > 1:
        return "multi", ""
    return "keep", matched[0]


def yolo_center(box: object) -> tuple[float, float, float, float]:
    """Convert a FiftyOne ``[x, y, w, h]`` box to YOLO ``cx, cy, w, h``."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("Box must have 4 values")
    x, y, width, height = (float(value) for value in box)
    if width <= 0 or height <= 0:
        raise ValueError("Box width and height must be positive")
    return x + width / 2.0, y + height / 2.0, width, height


def format_float(value: float) -> str:
    """Format a normalized coordinate without scientific notation."""
    text = format(float(value), ".10f").rstrip("0").rstrip(".")
    return text if text not in {"", "-"} else "0"


def image_size(sample: object) -> tuple[int, int]:
    """Pixel size of the image file. Metadata must agree when it is present."""
    from PIL import Image

    path = Path(os.path.abspath(str(sample.filepath)))
    if not path.is_file():
        raise ValueError(f"Missing image for sample {sample.id}: {sample.filepath}")
    with Image.open(path) as image:
        width, height = (int(image.size[0]), int(image.size[1]))
    meta = getattr(sample, "metadata", None)
    meta_w = getattr(meta, "width", None) if meta is not None else None
    meta_h = getattr(meta, "height", None) if meta is not None else None
    if meta_w is not None and meta_h is not None and (int(meta_w), int(meta_h)) != (width, height):
        raise ValueError(
            f"sample {sample.id}: metadata is {int(meta_w)}x{int(meta_h)} but image is {width}x{height}"
        )
    return width, height


def path_img(filepath: str, out_dir: Path) -> str:
    """Image path relative to the CSV directory."""
    return Path(os.path.relpath(os.path.abspath(filepath), out_dir)).as_posix()


def output_stem(sample_tags: list[str]) -> str:
    """File stem: ``--sample-tags`` joined by ``_`` in command-line order."""
    stem = "_".join(sample_tags)
    if stem in {".", ".."} or "/" in stem or "\\" in stem:
        raise ValueError("--sample-tags must form a single file name")
    return stem


def snapshot_names(split: str) -> tuple[str, str]:
    """CSV and JSON names for one split."""
    return f"{split}.csv", f"{split}.json"


@dataclass(frozen=True)
class Collected:
    """Rows plus the box counts that do not appear as CSV lines."""

    rows: list[dict[str, str]]
    omitted_boxes: int
    multi_tag_boxes: int
    negative_images: int


def collect_rows(samples: object, *, label_field: str, spec: ClassSpec, out_dir: Path) -> Collected:
    """Read matching boxes. Other labels are skipped. Invalid kept boxes raise."""
    rows: list[dict[str, str]] = []
    omitted_boxes = 0
    multi_tag_boxes = 0
    negative_images = 0
    for sample in samples:
        sample_id = str(sample.id)
        width, height = image_size(sample)
        label = sample[label_field]
        detections = list(getattr(label, "detections", None) or [])
        kept = 0
        for detection in detections:
            det_label = getattr(detection, "label", None)
            if not isinstance(det_label, str) or not det_label.strip():
                raise ValueError(f"Empty class label for sample {sample_id}")
            kind, class_name = tag_match_kind(detection, spec)
            if kind == "skip":
                continue
            if kind == "omit":
                omitted_boxes += 1
                continue
            if kind == "multi":
                multi_tag_boxes += 1
                continue
            detection_id = str(getattr(detection, "id", "") or "")
            if not detection_id:
                raise ValueError(f"sample {sample_id}: detection has no id")
            try:
                cx, cy, box_w, box_h = yolo_center(getattr(detection, "bounding_box", None))
            except ValueError as error:
                raise ValueError(f"sample {sample_id} detection {detection_id}: {error}") from error
            rows.append(
                {
                    "sample_id": sample_id,
                    "detection_id": detection_id,
                    "path_img": path_img(str(sample.filepath), out_dir),
                    "class_name": class_name,
                    "class_id": str(spec.class_id(class_name)),
                    "cx": format_float(cx),
                    "cy": format_float(cy),
                    "w": format_float(box_w),
                    "h": format_float(box_h),
                    "img_w": str(width),
                    "img_h": str(height),
                }
            )
            kept += 1
        if kept == 0:
            negative_images += 1
    rows.sort(key=lambda row: (row["path_img"], row["sample_id"], row["detection_id"]))
    public = [{name: row[name] for name in COLUMNS} for row in rows]
    return Collected(public, omitted_boxes, multi_tag_boxes, negative_images)


def matching_view(dataset, sample_tags: list[str], label_field: str):
    """Samples that contain any requested tag, with the detections field checked."""
    import fiftyone as fo

    if dataset.media_type != "image":
        raise ValueError("Only image datasets are supported")
    field = dataset.get_field_schema().get(label_field)
    if not isinstance(field, fo.EmbeddedDocumentField) or field.document_type != fo.Detections:
        raise ValueError(f"Label field must be fo.Detections: {label_field}")
    missing = sorted(set(sample_tags) - set(dataset.distinct("tags")))
    if missing:
        raise ValueError(f"Unknown sample tags: {', '.join(missing)}")
    view = dataset.match_tags(sample_tags, all=False)
    if len(view) == 0:
        raise ValueError("No samples match the requested tags")
    return view


def ensure_output_available(out_dir: Path, csv_name: str, json_name: str) -> None:
    """Refuse a symlink, a non-directory, or an existing snapshot."""
    if out_dir.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"Output path must be a directory: {out_dir}")
    for name in (csv_name, json_name):
        path = out_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"Refusing to overwrite {path}")


def write_snapshot(
    out_dir: Path,
    rows: list[dict[str, str]],
    summary: dict[str, object],
    csv_name: str,
    json_name: str,
) -> None:
    """Write the CSV and sidecar JSON. Call only after ``ensure_output_available``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / csv_name
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    (out_dir / json_name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def require_boxes(collected: Collected) -> Collected:
    """Reject an export that would write a header and no rows."""
    if not collected.rows:
        raise ValueError("No boxes matched --classes")
    return collected


def export_dataset(args: argparse.Namespace, dataset=None) -> dict[str, object]:
    """Read the dataset view and write the CSV. Pass ``dataset`` in tests."""
    import fiftyone as fo

    if dataset is None:
        if not fo.dataset_exists(args.dataset):
            raise ValueError(f"Dataset does not exist: {args.dataset}")
        dataset = fo.load_dataset(args.dataset)
    spec = parse_classes(list(args.classes))
    out_dir = args.out_dir.expanduser().absolute()
    view = matching_view(dataset, list(args.sample_tags), args.label_field)
    collected = collect_rows(
        view.iter_samples(progress=True, autosave=False),
        label_field=args.label_field,
        spec=spec,
        out_dir=out_dir,
    )
    require_boxes(collected)
    stem = output_stem(list(args.sample_tags))
    csv_name, json_name = snapshot_names(stem)
    summary: dict[str, object] = {
        "dataset": args.dataset,
        "label_field": args.label_field,
        "sample_tags": list(args.sample_tags),
        "tag_matching": "union",
        "split": stem,
        "classes": list(args.classes),
        "columns": list(COLUMNS),
        "samples": len(view),
        "images": len(view) - collected.negative_images,
        "boxes": len(collected.rows),
        "negative_images": collected.negative_images,
        "omitted_boxes": collected.omitted_boxes,
        "multi_tag_boxes": collected.multi_tag_boxes,
        "out_dir": str(out_dir),
        "csv": csv_name,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run: no files written.")
        return summary
    ensure_output_available(out_dir, csv_name, json_name)
    write_snapshot(out_dir, collected.rows, summary, csv_name, json_name)
    print(f"Export complete: {out_dir / csv_name}")
    return summary


def main(argv: list[str] | None = None) -> int:
    """Export classification rows from a FiftyOne dataset."""
    args = parse_args(argv)
    try:
        export_dataset(args)
    except Exception as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
