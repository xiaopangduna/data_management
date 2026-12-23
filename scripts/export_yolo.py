"""Export YOLO images, labels, and CSVs per tag, plus a combined CSV.

--sample-tags 中每个标签分别导出 images/<tag>/、labels/<tag>/ 和
<tag>.csv，并按标签顺序拼成 merged_<tags>.csv。CSV 含相对路径
path_img、path_label_detect_yolo 以及 sample_id。默认软链接原图；
无框图保留空 txt。各 split 共用类别顺序，样本可出现在多个 split。
--classes 接受普通类别和 类别-tag，例如 head-age_0。缺少目标 tag
或同时命中多个目标 tag 的框会省略；同一类别不能混用普通和带 tag 的写法。
输出图片及标签目录须为空或不存在，CSV 须不存在。已有 dataset.yaml
的其他导出项会保留。图片和标签共用名称主体，由实际类别前缀及批内序号
组成，无框图用 negative。默认仅按 sample tags 选图，不自动排除去重标签。

示例（在 data_management 目录运行）::

    uv run python scripts/export_yolo.py \\
      --dataset BBM08S_head \\
      --out-dir /path/to/BBM08S_head_yolo \\
      --sample-tags train \\
      --classes head-age_0
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path


def nonempty(value: str) -> str:
    value = value.strip()
    if not value:
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def names(value: str) -> list[str]:
    items = [part.strip() for part in value.split(",")]
    if not all(items):
        raise argparse.ArgumentTypeError("provide comma-separated nonempty names")
    if len(set(items)) != len(items):
        raise argparse.ArgumentTypeError("duplicate names are not allowed")
    return items


def sample_tags(value: str) -> list[str]:
    tags = names(value)
    if any(tag in {".", ".."} or "/" in tag or "\\" in tag or "\x00" in tag for tag in tags):
        raise argparse.ArgumentTypeError("sample tags must be safe as folder names")
    return tags


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--label-field", default="ground_truth", type=nonempty)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--sample-tags", required=True, type=sample_tags,
                        help="Export each comma-separated tag separately and combine the CSV rows.")
    parser.add_argument(
        "--classes", type=names,
        help=(
            "Classes in class ID order. Plain names match detection.label. "
            "A name containing '-' is label-tag: the text before the first '-' is "
            "detection.label, and the rest must appear in that box's tags. "
            "head-face_frontal and head-age_0 both use this rule. "
            "A box without a requested tag is omitted. "
            "A box with several requested tags is omitted and counted as multi_tag_boxes. "
            "Plain names may share an export when they are not one of those labels. "
            "Omit to export every class, sorted."
        ),
    )
    parser.add_argument("--export-media", choices=("symlink", "copy"), default="symlink")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate and print the plan without writing files.")
    return parser.parse_args(argv)


@dataclass(frozen=True)
class TagExport:
    """YOLO classes expanded from a detection label plus one required tag."""

    rules: tuple[tuple[str, str, str], ...]
    labels: frozenset[str]
    plain_labels: frozenset[str]


def parse_tag_classes(classes: list[str] | None) -> TagExport | None:
    """Return label-tag rules, or None when ``--classes`` are plain labels."""
    if not classes:
        return None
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
    if not rules:
        return None
    labels = frozenset(label for label, _tag, _name in rules)
    overlap = sorted(set(plain) & labels)
    if overlap:
        joined = ", ".join(overlap)
        raise ValueError(f"--classes plain name overlaps a tagged label: {joined}")
    return TagExport(rules=tuple(rules), labels=labels, plain_labels=frozenset(plain))


def apply_tag_labels(label, spec: TagExport):
    """Copy in-scope boxes to YOLO class names. The input label is left unchanged.

    A box with no requested tag is omitted. A box with several requested tags is
    not written. Counts are ``(omitted, multi)``.
    """
    import fiftyone as fo

    if label is None:
        return None, 0, 0
    detections = getattr(label, "detections", None)
    if not detections:
        return label, 0, 0
    kept = []
    omitted = 0
    multi = 0
    for detection in detections:
        if detection.label in spec.plain_labels:
            kept.append(fo.Detection(
                label=detection.label, bounding_box=list(detection.bounding_box),
            ))
            continue
        if detection.label not in spec.labels:
            continue
        present = {tag for tag in (getattr(detection, "tags", None) or []) if isinstance(tag, str)}
        matched = [
            name for label_name, tag, name in spec.rules
            if detection.label == label_name and tag in present
        ]
        if not matched:
            omitted += 1
            continue
        if len(matched) > 1:
            multi += 1
            continue
        kept.append(fo.Detection(label=matched[0], bounding_box=list(detection.bounding_box)))
    return fo.Detections(detections=kept), omitted, multi


def inspect_samples(samples, label_field: str, tag_export: TagExport | None) -> dict:
    """Count exportable boxes. Tag rules read label tags and do not modify samples."""
    detected_classes: set[str] = set()
    boxes = negatives = omitted_boxes = multi_tag_boxes = 0
    for sample in samples:
        if not Path(sample.filepath).is_file():
            raise ValueError(f"Missing image for sample {sample.id}: {sample.filepath}")
        labels = sample[label_field]
        detections = labels.detections if labels is not None else []
        for detection in detections:
            if not isinstance(detection.label, str) or not detection.label.strip():
                raise ValueError(f"Empty class label for sample {sample.id}")
        if tag_export is not None:
            labels, omitted, multi = apply_tag_labels(labels, tag_export)
            omitted_boxes += omitted
            multi_tag_boxes += multi
            detections = labels.detections if labels is not None else []
        negatives += not detections
        boxes += len(detections)
        for detection in detections:
            detected_classes.add(detection.label)
    return {
        "detected_classes": detected_classes,
        "boxes": boxes,
        "negative_images": negatives,
        "omitted_boxes": omitted_boxes,
        "multi_tag_boxes": multi_tag_boxes,
    }


def check_output(path: Path, split: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {path}")
    if path.exists() and not path.is_dir():
        raise ValueError(f"Output path must be a directory: {path}")
    csv_path = path / f"{split}.csv"
    if csv_path.is_symlink() or csv_path.exists():
        raise ValueError(f"Split CSV already exists: {csv_path}")
    for subdir in (path / "images" / split, path / "labels" / split):
        if subdir.is_symlink():
            raise ValueError(f"Split directory must not be a symlink: {subdir}")
        if subdir.exists() and (not subdir.is_dir() or any(subdir.iterdir())):
            raise ValueError(f"Split directory must be empty or absent: {subdir}")



def export_stem(label, classes: list[str], index: int) -> str:
    """Name a sample using its exported classes and a global sequence number."""
    present = {d.label for d in label.detections} if label is not None else set()
    ordered = [name for name in classes if name in present]
    # Bound components while preserving Unicode class names and avoiding paths.
    parts = [re.sub(r"[^\w-]+", "_", name).strip("_")[:20] or "class"
             for name in ordered[:6]]
    # Cap UTF-8 bytes as well, for filesystems with a 255-byte name limit.
    parts = [part.encode("utf-8")[:30].decode("utf-8", errors="ignore") for part in parts]
    if len(ordered) > 6:
        parts.append("more")
    prefix = "__".join(parts) if parts else "negative"
    return f"{prefix}_{index:06d}"


def make_exporter(
    output: Path,
    classes: list[str],
    export_media: str,
    split: str = "train",
    tag_export: TagExport | None = None,
):
    from fiftyone.utils.yolo import YOLOv5DatasetExporter

    class NamedYOLOExporter(YOLOv5DatasetExporter):
        _sample_index = 0

        def export_sample(self, image_or_path, label, metadata=None):
            self._sample_index += 1
            if tag_export is not None:
                label, _omitted, _multi = apply_tag_labels(label, tag_export)
            stem = export_stem(label, classes, self._sample_index)
            image_path = Path(self.data_path) / (stem + Path(image_or_path).suffix)
            self._media_exporter.export(image_or_path, outpath=str(image_path))
            labels_path = Path(self.labels_path) / (stem + ".txt")
            if label is None:
                labels_path.parent.mkdir(parents=True, exist_ok=True)
                labels_path.write_text("", encoding="utf-8")
            else:
                self._writer.write(
                    label, str(labels_path), self._labels_map_rev,
                    dynamic_classes=self._dynamic_classes,
                    include_confidence=self.include_confidence,
                    use_masks=self.use_masks, tolerance=self.tolerance,
                )
            return image_path, labels_path

    return NamedYOLOExporter(
        export_dir=str(output), split=split, classes=classes,
        export_media=True if export_media == "copy" else export_media,
    )


def write_split_csv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path_img", "path_label_detect_yolo", "sample_id"))
        writer.writerows(rows)


def export_dataset(args: argparse.Namespace) -> dict:
    import fiftyone as fo

    tag_export = parse_tag_classes(args.classes)
    output = args.out_dir.expanduser().absolute()
    csv_path = output / f"merged_{'_'.join(args.sample_tags)}.csv"
    if csv_path.stem in args.sample_tags or csv_path.is_symlink() or csv_path.exists():
        raise ValueError(f"Merged CSV path conflicts with an existing or planned CSV: {csv_path}")
    for tag in args.sample_tags:
        check_output(output, tag)
    dataset = fo.load_dataset(args.dataset)
    if dataset.media_type != "image":
        raise ValueError("Only image datasets are supported")
    field = dataset.get_field_schema().get(args.label_field)
    if not isinstance(field, fo.EmbeddedDocumentField) or field.document_type != fo.Detections:
        raise ValueError(f"Label field must be fo.Detections: {args.label_field}")
    missing_tags = sorted(set(args.sample_tags) - set(dataset.distinct("tags")))
    if missing_tags:
        raise ValueError(f"Unknown sample tags: {', '.join(missing_tags)}")
    views = {}
    splits = {}
    detected_classes: set[str] = set()
    for tag in args.sample_tags:
        view = dataset.match_tags([tag], all=False)
        if args.classes is not None and tag_export is None:
            view = view.filter_labels(
                args.label_field, fo.ViewField("label").is_in(args.classes),
                only_matches=False,
            )
        inspected = inspect_samples(view.iter_samples(), args.label_field, tag_export)
        detected_classes.update(inspected.pop("detected_classes"))
        views[tag] = view
        splits[tag] = {"images": len(view), "csv_path": str(output / f"{tag}.csv"), **inspected}

    classes = args.classes if args.classes is not None else sorted(detected_classes)
    summary = {
        "dataset": args.dataset,
        "label_field": args.label_field,
        "tags": args.sample_tags,
        "tag_matching": "per_tag",
        "splits": splits,
        "output_dir": str(output),
        "csv_path": str(csv_path),
        "export_media": args.export_media,
        "filename_scheme": "class_prefix_global_sequence",
        "classes": classes,
        **{key: sum(split[key] for split in splits.values())
           for key in ("images", "boxes", "negative_images")},
    }
    if tag_export is not None:
        for key in ("omitted_boxes", "multi_tag_boxes"):
            summary[key] = sum(split[key] for split in splits.values())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("Dry run: no files written.")
        return summary

    merged_rows = []
    for tag, view in views.items():
        rows = []
        with make_exporter(output, classes, args.export_media, tag, tag_export) as exporter:
            for sample in view.iter_samples():
                image_path, labels_path = exporter.export_sample(sample.filepath, sample[args.label_field])
                rows.append((
                    image_path.relative_to(output).as_posix(),
                    labels_path.relative_to(output).as_posix(),
                    str(sample.id),
                ))
        write_split_csv(output / f"{tag}.csv", rows)
        merged_rows.extend(rows)
    write_split_csv(csv_path, merged_rows)
    (output / "export_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Export complete: {output}")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        export_dataset(args)
    except Exception as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
