"""Export FiftyOne boxes and tags to a frozen CSV.

One row per detection whose label is listed in ``--labels``. A sample is included
when it has any ``--sample-tags`` value. Geometry is written once as
YOLO ``cx,cy,w,h``. Ground-truth detection tags are joined with ``|`` after
dropping ``eval_*`` and ``pred_*``. ``--fields age:0-3`` writes one 0/1 column
per value, ``attr_age_0`` through ``attr_age_3``. A stored integer sets that
column to 1 and the other values of the same field to 0. A missing attribute
leaves those columns blank. The files in ``--out-dir`` are named from the
dataset, sample tags, labels, and field ranges, for example
``public_data_lfwa_head_age0-3_eye_open0-2.csv`` and the matching ``.json``.
The dataset is not modified.

Example::

    uv run python scripts/export_box_and_attrs_to_csv.py \\
        --dataset BBM08S_head \\
        --out-dir /path/to/face_v402 \\
        --sample-tags test_v401 \\
        --labels head \\
        --fields age:0-3,eye_open:0-2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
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
DEFAULT_LABEL_FIELD = "ground_truth"
TAG_PATTERN = re.compile(r"[A-Za-z0-9_]+")
FIELD_SPEC_PATTERN = re.compile(r"([A-Za-z][A-Za-z0-9_]*):(\d+)-(\d+)")
DROPPED_TAG_PREFIXES = ("eval_", "pred_")


@dataclass(frozen=True)
class FieldSpec:
    """One detection field and the inclusive integer values exported as 0/1 columns."""

    name: str
    low: int
    high: int

    def columns(self) -> list[str]:
        """CSV headers, one per value from ``low`` through ``high``."""
        return [f"attr_{self.name}_{value}" for value in range(self.low, self.high + 1)]

    def text(self) -> str:
        """Spec as written on the command line, for example ``age:0-3``."""
        return f"{self.name}:{self.low}-{self.high}"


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


def field_specs(value: str) -> list[FieldSpec]:
    """Parse ``name:low-high`` items, for example ``age:0-3,eye_open:0-2``."""
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("provide at least one field")
    specs: list[FieldSpec] = []
    seen: set[str] = set()
    for part in parts:
        match = FIELD_SPEC_PATTERN.fullmatch(part)
        if match is None:
            raise argparse.ArgumentTypeError("use name:low-high, for example age:0-3")
        low = int(match.group(2))
        high = int(match.group(3))
        if low > high:
            raise argparse.ArgumentTypeError("range start must be <= end")
        name = match.group(1)
        if name in seen:
            raise argparse.ArgumentTypeError(f"duplicate field: {name}")
        seen.add(name)
        specs.append(FieldSpec(name, low, high))
    return specs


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
        help="Comma-separated sample tags. A sample matches when it has any tag (union).",
    )
    parser.add_argument(
        "--labels",
        required=True,
        type=name_list,
        help="Detection labels to export, for example head.",
    )
    parser.add_argument(
        "--fields",
        type=field_specs,
        default=[],
        help="Integer fields as name:low-high. Each value becomes an attr_<name>_<value> 0/1 column.",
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


def attribute_cells(detection: object, spec: FieldSpec) -> dict[str, str]:
    """One-hot ``spec`` into 0/1 cells. A missing value leaves every cell blank."""
    columns = spec.columns()
    current = detection.get_attribute_value(spec.name, None)
    if current is None or current == "":
        return {column: "" for column in columns}
    if isinstance(current, bool) or not isinstance(current, int):
        raise ValueError(f"Attribute {spec.name} is not an integer: {current!r}")
    if current < spec.low or current > spec.high:
        raise ValueError(f"Attribute {spec.name} is outside {spec.low}-{spec.high}: {current}")
    chosen = f"attr_{spec.name}_{current}"
    return {column: "1" if column == chosen else "0" for column in columns}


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


def snapshot_names(
    dataset: str,
    sample_tags: list[str],
    labels: list[str],
    fields: list[FieldSpec],
) -> tuple[str, str]:
    """CSV and JSON names: dataset, tags, labels, then each ``nameLow-high``."""
    field_parts = [f"{spec.name}{spec.low}-{spec.high}" for spec in fields]
    stem = "_".join([dataset, *sample_tags, *labels, *field_parts])
    return f"{stem}.csv", f"{stem}.json"


def columns_for(fields: list[FieldSpec]) -> list[str]:
    """Fixed columns followed by one 0/1 column per field value."""
    columns = list(COLUMNS)
    for spec in fields:
        columns.extend(spec.columns())
    return columns


def collect_rows(
    samples: object,
    *,
    label_field: str,
    labels: set[str],
    fields: list[FieldSpec],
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
                attrs: dict[str, str] = {}
                for spec in fields:
                    attrs.update(attribute_cells(detection, spec))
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
    view = dataset.match_tags(sample_tags, bool=True, all=False)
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
    header = list(rows[0]) if rows else columns_for([])
    csv_path = out_dir / csv_name
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    (out_dir / json_name).write_text(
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
    csv_name, json_name = snapshot_names(args.dataset, list(args.sample_tags), list(args.labels), list(args.fields))
    summary: dict[str, object] = {
        "dataset": args.dataset,
        "label_field": args.label_field,
        "sample_tags": list(args.sample_tags),
        "tag_matching": "union",
        "labels": list(args.labels),
        "fields": [spec.text() for spec in args.fields],
        "columns": columns_for(list(args.fields)),
        "samples": len(view),
        "images": len({row["sample_id"] for row in rows}),
        "boxes": len(rows),
        "out_dir": str(out_dir),
        "csv": csv_name,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run: no files written.")
        return summary
    ensure_output_available(out_dir, csv_name, json_name)
    write_snapshot(out_dir, rows, summary, csv_name, json_name)
    print(f"Export complete: {out_dir / csv_name}")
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
