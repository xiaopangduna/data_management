"""Export FiftyOne detection boxes, label tags, and attributes in one CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from export_box_and_attrs_to_csv import (
    attribute_cells,
    ensure_output_available,
    field_specs,
    format_float,
    ground_truth_tags,
    image_size,
    matching_view,
    path_img,
    yolo_center,
)
from export_box_classes_to_csv import names, parse_classes, tag_match_kind

SAMPLE_COLUMNS = ("sample_id", "path_img", "img_w", "img_h")
COLUMNS = (
    "sample_id", "detection_id", "path_img", "img_w", "img_h",
    "cx", "cy", "w", "h", "label", "tags", "label_tag", "class_id",
)


def label_tags(value: str) -> list[str]:
    entries = names(value)
    for entry in entries:
        label, _, tag = entry.partition("-")
        if not label or not tag:
            raise argparse.ArgumentTypeError(f"Expected label-tag: {entry}")
    return entries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--name", help="Override the output filename stem.")
    parser.add_argument("--label-field", default="ground_truth")
    parser.add_argument("--sample-tags", required=True, type=names, help="Match any listed sample tag.")
    parser.add_argument("--labels", type=names, default=[], help="Filter by original detection label.")
    parser.add_argument("--label-tags", type=label_tags, default=[], help="Filter by ordered label-tag combinations.")
    parser.add_argument("--fields", type=field_specs, default=[], help="Expand integer fields, e.g. age:0-3.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def output_stem(args) -> str:
    if args.name is not None:
        if args.name in {"", ".", ".."} or re.search(r'[/\\\x00]', args.name):
            raise ValueError("--name must be a filename stem")
        return args.name
    tag_names = [re.sub(r"_\d+$", "", item.split("-", 1)[1]) for item in args.label_tags]
    task_names = dict.fromkeys([*tag_names, *(field.name for field in args.fields)])
    parts = [args.dataset, *args.sample_tags, *(args.labels or ["all_labels"]), *task_names]
    return "__".join(re.sub(r"[^\w.-]+", "_", part) for part in parts)


def collect_rows(samples, args, out_dir: Path):
    spec = parse_classes(args.label_tags) if args.label_tags else None
    labels = set(args.labels)
    sample_rows = []
    box_rows = []
    counts = Counter(unmatched_label_tags=0, multi_match_label_tags=0)
    for sample in samples:
        width, height = image_size(sample)
        image = {
            "sample_id": str(sample.id),
            "path_img": path_img(str(sample.filepath), out_dir),
            "img_w": width,
            "img_h": height,
        }
        sample_rows.append(image)
        for detection in getattr(sample[args.label_field], "detections", None) or []:
            if labels and detection.label not in labels:
                continue
            combination = ""
            if spec is not None:
                kind, combination = tag_match_kind(detection, spec)
                if kind != "keep":
                    counts["multi_match_label_tags" if kind == "multi" else "unmatched_label_tags"] += 1
                    continue
            detection_id = str(detection.id or "")
            try:
                if not detection_id:
                    raise ValueError("detection has no ID")
                geometry = dict(zip(("cx", "cy", "w", "h"), map(format_float, yolo_center(detection.bounding_box))))
                attrs = {}
                for field in args.fields:
                    attrs.update(attribute_cells(detection, field))
                tags = ground_truth_tags(detection.tags)
            except ValueError as error:
                raise ValueError(f"Sample {sample.id}, detection {detection_id}: {error}") from error
            box_rows.append({
                **image, "detection_id": detection_id, **geometry,
                "label": detection.label, "tags": tags, "label_tag": combination, **attrs,
            })
    classes = args.label_tags or args.labels or sorted({row["label"] for row in box_rows})
    class_ids = {name: index for index, name in enumerate(classes)}
    for row in box_rows:
        row["class_id"] = class_ids[row["label_tag"] or row["label"]]
    box_rows.sort(key=lambda row: (row["sample_id"], row["detection_id"]))
    sample_rows.sort(key=lambda row: row["sample_id"])
    return box_rows, sample_rows, class_ids, counts


def write_csv(handle, columns, rows):
    writer = csv.DictWriter(handle, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)


def export_dataset(args, dataset=None):
    if dataset is None:
        import fiftyone as fo

        if not fo.dataset_exists(args.dataset):
            raise ValueError(f"Dataset does not exist: {args.dataset}")
        dataset = fo.load_dataset(args.dataset)
    out_dir = args.out_dir.expanduser().absolute()
    stem = output_stem(args)
    csv_name, samples_name, json_name = f"{stem}.csv", f"{stem}.samples.csv", f"{stem}.json"
    ensure_output_available(out_dir, csv_name, json_name)
    ensure_output_available(out_dir, samples_name, json_name)
    view = matching_view(dataset, args.sample_tags, args.label_field)
    boxes, samples, class_ids, counts = collect_rows(
        view.iter_samples(progress=True, autosave=False), args, out_dir,
    )
    columns = [*COLUMNS, *(column for field in args.fields for column in field.columns())]
    summary = {
        "format_version": 1,
        "dataset": args.dataset,
        "label_field": args.label_field,
        "sample_tags": args.sample_tags,
        "sample_tag_matching": "any",
        "labels": args.labels,
        "label_tags": args.label_tags,
        "fields": [field.text() for field in args.fields],
        "class_ids": class_ids,
        "name": args.name,
        "out_dir": str(out_dir),
        "columns": columns,
        "csv": csv_name,
        "samples_csv": samples_name,
        "samples": len(samples),
        "samples_without_exported_boxes": len(samples) - len({row["sample_id"] for row in boxes}),
        "boxes": len(boxes),
        **counts,
    }
    encoded = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            for name, header, rows in ((csv_name, columns, boxes), (samples_name, SAMPLE_COLUMNS, samples)):
                with (out_dir / name).open("x", newline="", encoding="utf-8") as handle:
                    created.append(out_dir / name)
                    write_csv(handle, header, rows)
            with (out_dir / json_name).open("x", encoding="utf-8") as handle:
                created.append(out_dir / json_name)
                handle.write(encoded)
        except BaseException:
            for path in created:
                path.unlink()
            raise
    print(encoded, end="")
    return summary


def main(argv=None) -> int:
    parser_args = parse_args(argv)
    try:
        export_dataset(parser_args)
    except (ValueError, OSError) as error:
        import sys

        print(f"Export failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
