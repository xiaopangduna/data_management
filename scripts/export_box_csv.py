"""Export FiftyOne boxes and tags to a frozen CSV.

One row per detection whose label is listed in ``--labels``. A sample is included
only when it has every ``--sample-tags`` value. Geometry is written once as
YOLO ``cx,cy,w,h``. Ground-truth detection tags are joined with ``|`` after
dropping ``eval_*`` and ``pred_*``. ``--fields`` adds integer ``attr_*`` columns.
Writes ``boxes.csv`` and ``boxes.json`` in ``--out-dir`` and does not modify the
dataset.

Example::

    uv run python scripts/export_box_csv.py \\
        --dataset BBM08S_head \\
        --out-dir /path/to/face_v402 \\
        --sample-tags test_v401 \\
        --labels head \\
        --fields age,eye_open
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = (
    "sample_id",
    "detection_id",
    "path_img",
    "label",
    "tags",
    "cx",
    "cy",
    "w",
    "h",
    "img_w",
    "img_h",
)
CSV_NAME = "boxes.csv"
SUMMARY_NAME = "boxes.json"
DEFAULT_LABEL_FIELD = "ground_truth"
TAG_PATTERN = re.compile(r"[A-Za-z0-9_]+")
FIELD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
DROPPED_TAG_PREFIXES = ("eval_", "pred_")


def nonempty(value: str) -> str:
    """Reject blank CLI strings."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def token_list(value: str, pattern: re.Pattern[str], detail: str) -> list[str]:
    """Parse a comma-separated list and require every item to match ``pattern``."""
    names = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not names:
        raise argparse.ArgumentTypeError("provide at least one name")
    rejected = [name for name in names if pattern.fullmatch(name) is None]
    if rejected:
        raise argparse.ArgumentTypeError(f"{', '.join(rejected)} must be {detail}")
    return names


def name_list(value: str) -> list[str]:
    """Parse sample tags or detection labels."""
    return token_list(value, TAG_PATTERN, "letters, digits, and underscores")


def field_list(value: str) -> list[str]:
    """Parse detection attribute names."""
    return token_list(value, FIELD_PATTERN, "a letter followed by letters, digits, or underscores")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for a box CSV export."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--label-field",
        default=DEFAULT_LABEL_FIELD,
        type=nonempty,
        help=f"Detections field to read (default: {DEFAULT_LABEL_FIELD}).",
    )
    parser.add_argument(
        "--sample-tags",
        required=True,
        type=name_list,
        help="Sample must have every tag.",
    )
    parser.add_argument(
        "--labels",
        required=True,
        type=name_list,
        help="Detection labels to export, for example head.",
    )
    parser.add_argument(
        "--fields",
        type=field_list,
        default=[],
        help="Integer detection fields to write as attr_<name> columns.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the plan without writing files.",
    )
    return parser.parse_args(argv)


def ground_truth_tags(tags: object) -> str:
    """Join kept tags with ``|``, sorted and unique.

    ``eval_*`` and ``pred_*`` are omitted. Any other tag must match
    ``[A-Za-z0-9_]+``.
    """
    if not tags:
        return ""
    kept: list[str] = []
    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError(f"Tag is not text: {tag!r}")
        if tag.startswith(DROPPED_TAG_PREFIXES):
            continue
        if TAG_PATTERN.fullmatch(tag) is None:
            raise ValueError(f"Illegal tag: {tag}")
        kept.append(tag)
    return "|".join(sorted(set(kept)))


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


def attribute_cell(detection: object, name: str) -> str:
    """Return one integer attribute, or blank when the box has none."""
    current = detection.get_attribute_value(name, None)
    if current is None or current == "":
        return ""
    if isinstance(current, bool) or not isinstance(current, int):
        raise ValueError(f"Attribute {name} is not an integer: {current!r}")
    return str(current)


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


def attr_column(name: str) -> str:
    """CSV header for one detection attribute."""
    return f"attr_{name}"


def columns_for(fields: list[str]) -> list[str]:
    """Fixed columns followed by the requested attribute columns."""
    return [*COLUMNS, *[attr_column(name) for name in fields]]


def collect_rows(
    samples: object,
    *,
    label_field: str,
    labels: set[str],
    fields: list[str],
    out_dir: Path,
) -> list[dict[str, str]]:
    """Read matching boxes. Other labels are skipped. Invalid kept boxes raise."""
    rows: list[dict[str, str]] = []
    header = columns_for(fields)
    for sample in samples:
        sample_id = str(sample.id)
        width, height = image_size(sample)
        label = sample[label_field]
        for detection in list(getattr(label, "detections", None) or []):
            det_label = str(getattr(detection, "label", "") or "")
            if det_label not in labels:
                continue
            detection_id = str(getattr(detection, "id", "") or "")
            if not detection_id:
                raise ValueError(f"sample {sample_id}: detection has no id")
            try:
                tags = ground_truth_tags(getattr(detection, "tags", None))
                cx, cy, box_w, box_h = yolo_center(getattr(detection, "bounding_box", None))
                attrs = {attr_column(name): attribute_cell(detection, name) for name in fields}
            except ValueError as error:
                raise ValueError(f"sample {sample_id} detection {detection_id}: {error}") from error
            row = {
                "sample_id": sample_id,
                "detection_id": detection_id,
                "path_img": path_img(str(sample.filepath), out_dir),
                "label": det_label,
                "tags": tags,
                "cx": format_float(cx),
                "cy": format_float(cy),
                "w": format_float(box_w),
                "h": format_float(box_h),
                "img_w": str(width),
                "img_h": str(height),
                **attrs,
            }
            rows.append({name: row.get(name, "") for name in header})
    rows.sort(key=lambda row: (row["sample_id"], row["detection_id"]))
    return rows


def matching_view(dataset, sample_tags: list[str], label_field: str):
    """Samples that contain every requested tag, with the detections field checked."""
    import fiftyone as fo

    if dataset.media_type != "image":
        raise ValueError("Only image datasets are supported")
    field = dataset.get_field_schema().get(label_field)
    if not isinstance(field, fo.EmbeddedDocumentField) or field.document_type != fo.Detections:
        raise ValueError(f"Label field must be fo.Detections: {label_field}")
    missing = sorted(set(sample_tags) - set(dataset.distinct("tags")))
    if missing:
        raise ValueError(f"Unknown sample tags: {', '.join(missing)}")
    view = dataset.match_tags(sample_tags, bool=True, all=True)
    if len(view) == 0:
        raise ValueError("No samples match the requested tags")
    return view


def ensure_output_available(out_dir: Path) -> None:
    """Refuse a symlink, a non-directory, or an existing snapshot."""
    if out_dir.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"Output path must be a directory: {out_dir}")
    for name in (CSV_NAME, SUMMARY_NAME):
        path = out_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"Refusing to overwrite {path}")


def write_snapshot(out_dir: Path, rows: list[dict[str, str]], summary: dict[str, object]) -> None:
    """Write the CSV and sidecar JSON. Call only after ``ensure_output_available``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    header = list(rows[0]) if rows else columns_for([])
    csv_path = out_dir / CSV_NAME
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    (out_dir / SUMMARY_NAME).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def export_dataset(args: argparse.Namespace, dataset=None) -> dict[str, object]:
    """Read the dataset view and write the snapshot. Pass ``dataset`` in tests."""
    import fiftyone as fo

    if dataset is None:
        if not fo.dataset_exists(args.dataset):
            raise ValueError(f"Dataset does not exist: {args.dataset}")
        dataset = fo.load_dataset(args.dataset)
    out_dir = args.out_dir.expanduser().absolute()
    view = matching_view(dataset, args.sample_tags, args.label_field)
    rows = collect_rows(
        view.iter_samples(progress=True, autosave=False),
        label_field=args.label_field,
        labels=set(args.labels),
        fields=list(args.fields),
        out_dir=out_dir,
    )
    if not rows:
        raise ValueError("No boxes matched --labels")
    summary: dict[str, object] = {
        "dataset": args.dataset,
        "label_field": args.label_field,
        "sample_tags": list(args.sample_tags),
        "tag_matching": "all",
        "labels": list(args.labels),
        "fields": list(args.fields),
        "columns": columns_for(list(args.fields)),
        "samples": len(view),
        "images": len({row["sample_id"] for row in rows}),
        "boxes": len(rows),
        "out_dir": str(out_dir),
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run: no files written.")
        return summary
    ensure_output_available(out_dir)
    write_snapshot(out_dir, rows, summary)
    print(f"Export complete: {out_dir}")
    return summary


def main(argv: list[str] | None = None) -> int:
    """Export boxes and tags from a FiftyOne dataset."""
    args = parse_args(argv)
    try:
        export_dataset(args)
    except Exception as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
