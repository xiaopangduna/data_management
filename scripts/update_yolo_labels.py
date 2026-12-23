"""Write YOLO txt boxes onto samples already in a FiftyOne dataset.

Pairs ``--images-dir`` with ``--label-dir`` by filename stem. Those files are
only used to pair a txt with an image and to hash that image. Samples are
matched by SHA-256, then by a unique pHash. For labels in ``--classes``, a
txt box pairs with a stored detection of the same label when IoU is at least
0.5, or when at least 90% of the smaller box lies inside the larger one. The
txt position keeps that detection's tags and attributes. Several txt boxes
may inherit one stored box. An unpaired txt box is created. An unpaired
stored detection of those classes is removed. Other labels stay. An empty
txt clears those classes.
The value ``coco`` uses the 80 COCO names in class-id order. Does not create
samples or change filepaths, sha256, or phash.

空 txt 清掉对应类别；缺少 txt 的样本保持原样。多个 split 各跑一次。

示例（在 data_management 目录运行）::

    uv run python scripts/update_yolo_labels.py \\
      --dataset BBM08S_head \\
      --images-dir /path/to/images/train \\
      --label-dir /path/to/labels/train \\
      --classes baby_head,adult_head \\
      --sample-tags head,train \\
      --dry-run
"""

from __future__ import annotations

import argparse
import copy
import csv
import logging
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import fiftyone as fo

from data_management.media_hash import compute_phash_hex, compute_sha256_hex
from data_management.yolo_import import (
    COCO_80_CLASSES,
    REPORT_SUBDIR,
    index_labels,
    nonempty,
    parse_yolo_txt_many,
    scan_images,
    tag_list,
)

logger = logging.getLogger(__name__)

COCO_CLASSES_TOKEN = "coco"
CHANGED_TAG = "changed"
DEFAULT_LABEL_FIELD = "ground_truth"
MATCH_IOU = 0.5
CONTAIN_FRACTION = 0.9
LABEL_FILEPATH_FIELD = "label_filepath"
SHA256_FIELD = "sha256"
PHASH_FIELD = "phash"
HASH_LOG_INTERVAL = 2000
ISSUE_COLUMNS = (
    "issue",
    "filepath",
    "filename",
    "label_filepath",
    "sample_id",
    "sha256",
    "phash",
    "detail",
)
BoxRow = tuple[str, tuple[float, ...]]
BoxesFor = Callable[[list[str]], dict[str, list[BoxRow]]]
Sha256Of = Callable[[Path], str]
PhashOf = Callable[[Path], str]


@dataclass(frozen=True)
class PlannedWrite:
    """Boxes that will replace ``--classes`` on one sample."""

    boxes: tuple[BoxRow, ...]
    label_filepath: str


@dataclass
class UpdatePlan:
    """Match counts and the samples whose class boxes change."""

    scanned: int = 0
    sha256_hits: int = 0
    phash_hits: int = 0
    to_write: dict[str, PlannedWrite] = field(default_factory=dict)
    unchanged: int = 0
    missing_label: int = 0
    unmatched: int = 0
    ambiguous_sha256: int = 0
    ambiguous_phash: int = 0
    parse_errors: int = 0
    stem_collisions: int = 0
    orphan_labels: int = 0
    duplicate_samples: int = 0
    phash_errors: int = 0
    read_errors: int = 0
    issues: list[dict[str, str]] = field(default_factory=list)


def class_names(value: str) -> list[str]:
    """Parse class names in YOLO id order. ``coco`` selects the 80 COCO names."""
    stripped = value.strip()
    if stripped == COCO_CLASSES_TOKEN:
        return list(COCO_80_CLASSES)
    names = [part.strip() for part in stripped.split(",") if part.strip()]
    if not names:
        raise argparse.ArgumentTypeError("provide at least one class name")
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("class names must be unique")
    return names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for a YOLO label update."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--label-dir", required=True, type=Path)
    parser.add_argument(
        "--classes",
        required=True,
        type=class_names,
        help="Comma-separated class names in YOLO id order, or coco for the 80 COCO names.",
    )
    parser.add_argument(
        "--sample-tags",
        required=True,
        type=tag_list,
        help="Tags added to samples whose boxes change. Changed samples also get tag changed.",
    )
    parser.add_argument(
        "--label-field",
        default=DEFAULT_LABEL_FIELD,
        type=nonempty,
        help=f"FiftyOne Detections field to update (default: {DEFAULT_LABEL_FIELD}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Match and write the issue CSV only; do not change the dataset.",
    )
    return parser.parse_args(argv)


def issue_row(
    issue: str,
    filepath: str = "",
    filename: str = "",
    label_filepath: str = "",
    sample_id: str = "",
    sha256: str = "",
    phash: str = "",
    detail: str = "",
) -> dict[str, str]:
    """One CSV row. Every column is present."""
    return {
        "issue": issue,
        "filepath": filepath,
        "filename": filename,
        "label_filepath": label_filepath,
        "sample_id": sample_id,
        "sha256": sha256,
        "phash": phash,
        "detail": detail,
    }


def issue_csv_path(dataset_name: str) -> Path:
    """Return ``tmp/update_yolo_labels_<dataset>.csv``."""
    directory = Path.cwd() / REPORT_SUBDIR
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"update_yolo_labels_{dataset_name}.csv"


def write_issue_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write issue rows sorted by issue, label path, and image path."""
    rows = sorted(
        rows,
        key=lambda row: (row["issue"], row["label_filepath"], row["filepath"], row["sha256"], row["sample_id"]),
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ISSUE_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def detection_rows(label: object) -> list[BoxRow]:
    """Return ``(label, xywh)`` for every detection, rounded to 6 decimals."""
    rows: list[BoxRow] = []
    for detection in getattr(label, "detections", None) or []:
        bbox = getattr(detection, "bounding_box", None) or []
        if len(bbox) != 4:
            rows.append((str(detection.label), ()))
            continue
        rows.append((str(detection.label), tuple(round(float(value), 6) for value in bbox)))
    return rows


def class_rows(rows: list[BoxRow], names: set[str]) -> tuple[BoxRow, ...]:
    """Keep rows whose label is one of ``names``, in their stored order."""
    return tuple(row for row in rows if row[0] in names)


def parsed_rows(boxes: list[tuple[str, list[float]]] | None) -> tuple[BoxRow, ...]:
    """Normalize parser output. ``None`` is an empty txt and clears the classes."""
    if not boxes:
        return ()
    return tuple((label, tuple(bbox)) for label, bbox in boxes)


def _ignored_subdir(issues: list[dict[str, str]], directory: Path, subdirs: int) -> None:
    if subdirs:
        issues.append(
            issue_row(
                "ignored_subdir",
                filepath=str(directory),
                detail=f"{subdirs} subdirectory(ies) ignored",
            )
        )


def normalize_hash(value: object) -> str:
    """Lowercase hex digest, or empty when missing."""
    if value is None:
        return ""
    return str(value).strip().lower()


def index_hashes(
    sample_ids: list,
    digests: list,
    phashes: list,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Map stored hashes to sample ids. Empty hashes are omitted."""
    by_sha256: dict[str, list[str]] = defaultdict(list)
    by_phash: dict[str, list[str]] = defaultdict(list)
    for sample_id, digest, phash in zip(sample_ids, digests, phashes, strict=True):
        sample_id = str(sample_id)
        digest = normalize_hash(digest)
        phash = normalize_hash(phash)
        if digest:
            by_sha256[digest].append(sample_id)
        if phash:
            by_phash[phash].append(sample_id)
    return by_sha256, by_phash


def missing_hash_fields(dataset: fo.Dataset) -> str:
    """Return an error when the dataset has no sha256 or phash field."""
    schema = dataset.get_field_schema()
    missing = [name for name in (SHA256_FIELD, PHASH_FIELD) if name not in schema]
    if not missing:
        return ""
    return f"Dataset missing {', '.join(missing)}; import with scripts/import_images.py"


@dataclass(frozen=True)
class LabeledImage:
    """One image whose txt parsed, including an empty txt."""

    filepath: str
    filename: str
    label_filepath: str
    boxes: tuple[BoxRow, ...]


@dataclass(frozen=True)
class HashMatch:
    """An image bound to one sample by sha256 or phash."""

    sample_id: str
    via: str
    sha256: str
    phash: str
    image: LabeledImage


def build_plan(
    images_dir: Path,
    labels_dir: Path,
    names: list[str],
    by_sha256: dict[str, list[str]],
    by_phash: dict[str, list[str]],
    boxes_for: BoxesFor,
    sha256_of: Sha256Of = compute_sha256_hex,
    phash_of: PhashOf = compute_phash_hex,
) -> UpdatePlan:
    """Pair labels by stem, then match images to samples by hash.

    Images with no txt, a bad txt, or a shared stem are not hashed. ``boxes_for``
    is called with the sample ids that still need a box comparison.
    """
    items, image_subdirs = scan_images(images_dir)
    plan = UpdatePlan(scanned=len(items))
    _ignored_subdir(plan.issues, images_dir, image_subdirs)
    label_by_stem, label_subdirs = index_labels(labels_dir)
    _ignored_subdir(plan.issues, labels_dir, label_subdirs)
    image_stems = {stem for _, _, stem in items}
    for stem, label_path in label_by_stem.items():
        if stem not in image_stems:
            plan.orphan_labels += 1
            plan.issues.append(
                issue_row(
                    "orphan_label",
                    label_filepath=label_path,
                    detail=f"no image for stem {stem}",
                )
            )
    if not items:
        return plan

    collisions = {stem for stem, count in Counter(stem for _, _, stem in items).items() if count > 1}
    jobs: list[tuple[str, str, str]] = []
    for filepath, filename, stem in items:
        if stem in collisions:
            plan.stem_collisions += 1
            plan.issues.append(
                issue_row(
                    "stem_collision",
                    filepath=filepath,
                    filename=filename,
                    detail=f"multiple images share stem {stem}",
                )
            )
            continue
        label_path = label_by_stem.get(stem)
        if label_path is None:
            plan.missing_label += 1
            plan.issues.append(
                issue_row(
                    "missing_label",
                    filepath=filepath,
                    filename=filename,
                    detail="no label file",
                )
            )
            continue
        jobs.append((filepath, filename, label_path))

    parsed = parse_yolo_txt_many([label_path for _, _, label_path in jobs], names)
    ready: list[LabeledImage] = []
    for (filepath, filename, label_path), (boxes, error) in zip(jobs, parsed, strict=True):
        if error:
            plan.parse_errors += 1
            plan.issues.append(
                issue_row(
                    "parse_error",
                    filepath=filepath,
                    filename=filename,
                    label_filepath=label_path,
                    detail=error,
                )
            )
            continue
        ready.append(LabeledImage(filepath, filename, label_path, parsed_rows(boxes)))

    matched = _match_labeled_images(plan, ready, by_sha256, by_phash, sha256_of, phash_of)
    survivors = _drop_duplicate_samples(plan, matched)
    current = boxes_for([item.sample_id for item in survivors]) if survivors else {}
    selected = set(names)
    for item in survivors:
        if item.via == "sha256":
            plan.sha256_hits += 1
        else:
            plan.phash_hits += 1
        old_boxes = class_rows(current.get(item.sample_id, []), selected)
        if old_boxes == item.image.boxes:
            plan.unchanged += 1
            continue
        plan.to_write[item.sample_id] = PlannedWrite(item.image.boxes, item.image.label_filepath)
    return plan


def _match_labeled_images(
    plan: UpdatePlan,
    ready: list[LabeledImage],
    by_sha256: dict[str, list[str]],
    by_phash: dict[str, list[str]],
    sha256_of: Sha256Of,
    phash_of: PhashOf,
) -> list[HashMatch]:
    """Hash images that have a usable txt and bind each one to a sample."""
    matched: list[HashMatch] = []
    total = len(ready)
    for index, image in enumerate(ready, start=1):
        path = Path(image.filepath)
        try:
            digest = normalize_hash(sha256_of(path))
        except OSError as error:
            plan.read_errors += 1
            plan.issues.append(
                issue_row(
                    "read_error",
                    filepath=image.filepath,
                    filename=image.filename,
                    label_filepath=image.label_filepath,
                    detail=str(error),
                )
            )
            continue
        if not digest:
            plan.read_errors += 1
            plan.issues.append(
                issue_row(
                    "read_error",
                    filepath=image.filepath,
                    filename=image.filename,
                    label_filepath=image.label_filepath,
                    detail="empty sha256",
                )
            )
            continue
        found = _match_one_hash(plan, image, digest, by_sha256, by_phash, phash_of)
        if found is not None:
            matched.append(found)
        if index % HASH_LOG_INTERVAL == 0 or index == total:
            logger.info("Hashed images %s/%s", index, total)
    return matched


def _match_one_hash(
    plan: UpdatePlan,
    image: LabeledImage,
    digest: str,
    by_sha256: dict[str, list[str]],
    by_phash: dict[str, list[str]],
    phash_of: PhashOf,
) -> HashMatch | None:
    """Return a unique sample for one digest, falling back to pHash."""
    candidates = by_sha256.get(digest, [])
    if len(candidates) > 1:
        plan.ambiguous_sha256 += 1
        plan.issues.append(
            issue_row(
                "ambiguous_sha256",
                filepath=image.filepath,
                filename=image.filename,
                label_filepath=image.label_filepath,
                sample_id=",".join(candidates),
                sha256=digest,
                detail=f"{len(candidates)} samples share this sha256",
            )
        )
        return None
    if len(candidates) == 1:
        return HashMatch(candidates[0], "sha256", digest, "", image)
    try:
        phash = normalize_hash(phash_of(Path(image.filepath)))
    except Exception as error:
        plan.phash_errors += 1
        plan.issues.append(
            issue_row(
                "phash_error",
                filepath=image.filepath,
                filename=image.filename,
                label_filepath=image.label_filepath,
                sha256=digest,
                detail=str(error),
            )
        )
        return None
    if not phash:
        plan.phash_errors += 1
        plan.issues.append(
            issue_row(
                "phash_error",
                filepath=image.filepath,
                filename=image.filename,
                label_filepath=image.label_filepath,
                sha256=digest,
                detail="empty phash",
            )
        )
        return None
    candidates = by_phash.get(phash, [])
    if len(candidates) > 1:
        plan.ambiguous_phash += 1
        plan.issues.append(
            issue_row(
                "ambiguous_phash",
                filepath=image.filepath,
                filename=image.filename,
                label_filepath=image.label_filepath,
                sample_id=",".join(candidates),
                sha256=digest,
                phash=phash,
                detail=f"{len(candidates)} samples share this phash",
            )
        )
        return None
    if not candidates:
        plan.unmatched += 1
        plan.issues.append(
            issue_row(
                "unmatched",
                filepath=image.filepath,
                filename=image.filename,
                label_filepath=image.label_filepath,
                sha256=digest,
                phash=phash,
            )
        )
        return None
    return HashMatch(candidates[0], "phash", digest, phash, image)


def _drop_duplicate_samples(plan: UpdatePlan, matched: list[HashMatch]) -> list[HashMatch]:
    """Drop every image when more than one image matches the same sample."""
    grouped: dict[str, list[HashMatch]] = defaultdict(list)
    for item in matched:
        grouped[item.sample_id].append(item)
    survivors: list[HashMatch] = []
    for sample_id, group in grouped.items():
        if len(group) == 1:
            survivors.append(group[0])
            continue
        plan.duplicate_samples += len(group)
        for item in group:
            plan.issues.append(
                issue_row(
                    "duplicate_sample",
                    filepath=item.image.filepath,
                    filename=item.image.filename,
                    label_filepath=item.image.label_filepath,
                    sample_id=sample_id,
                    sha256=item.sha256,
                    phash=item.phash,
                    detail=f"{len(group)} images match this sample",
                )
            )
    return survivors


def load_boxes(dataset: fo.Dataset, sample_ids: list[str], label_field: str) -> dict[str, list[BoxRow]]:
    """Load detections for ``sample_ids``. Missing labels are empty lists."""
    found = {sample_id: [] for sample_id in sample_ids}
    if not sample_ids or not dataset.has_field(label_field):
        return found
    view = dataset.select(sample_ids)
    for sample_id, label in zip(view.values("id"), view.values(label_field), strict=True):
        found[str(sample_id)] = detection_rows(label)
    return found


def box_overlap(
    left: tuple[float, ...] | list[float],
    right: tuple[float, ...] | list[float],
) -> tuple[float, float, float]:
    """Return intersection, left area, and right area for two ``xywh`` boxes."""
    if len(left) != 4 or len(right) != 4:
        return 0.0, 0.0, 0.0
    lx, ly, lw, lh = (float(value) for value in left)
    rx, ry, rw, rh = (float(value) for value in right)
    if min(lw, lh, rw, rh) <= 0:
        return 0.0, 0.0, 0.0
    overlap_w = min(lx + lw, rx + rw) - max(lx, rx)
    overlap_h = min(ly + lh, ry + rh) - max(ly, ry)
    intersection = 0.0
    if overlap_w > 0 and overlap_h > 0:
        intersection = overlap_w * overlap_h
    return intersection, lw * lh, rw * rh


def box_iou(left: tuple[float, ...] | list[float], right: tuple[float, ...] | list[float]) -> float:
    """Intersection over union for two ``xywh`` boxes. Non-overlapping boxes score 0."""
    intersection, left_area, right_area = box_overlap(left, right)
    union = left_area + right_area - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def contain_fraction(
    left: tuple[float, ...] | list[float],
    right: tuple[float, ...] | list[float],
) -> float:
    """Fraction of the smaller box that lies inside the larger one."""
    intersection, left_area, right_area = box_overlap(left, right)
    smaller = min(left_area, right_area)
    if smaller <= 0 or intersection <= 0:
        return 0.0
    return intersection / smaller


def _inherit_box(detection: fo.Detection, bbox: tuple[float, ...], *, reuse: bool) -> fo.Detection:
    """Move ``detection`` onto ``bbox``. Further boxes copy its tags and attributes."""
    if reuse:
        detection.bounding_box = list(bbox)
        return detection
    cloned = copy.deepcopy(detection)
    cloned.bounding_box = list(bbox)
    return cloned


def _paired_detections(
    existing: list[fo.Detection],
    new_boxes: tuple[BoxRow, ...],
) -> list[fo.Detection]:
    """Move inherited detections onto txt boxes and create the rest.

    A txt box inherits one stored detection of the same label. IoU of at least
    ``MATCH_IOU`` qualifies, and so does a smaller box that is at least
    ``CONTAIN_FRACTION`` inside the larger one. The higher IoU wins. Several
    txt boxes may inherit the same stored detection: the first reuses it, and
    the others copy its tags and attributes.
    """
    assigned: list[int | None] = [None] * len(new_boxes)
    for new_index, (label, bbox) in enumerate(new_boxes):
        best: tuple[tuple[float, float, float, int], int] | None = None
        for old_index, detection in enumerate(existing):
            if str(detection.label) != label:
                continue
            stored = getattr(detection, "bounding_box", None) or []
            score = box_iou(stored, bbox)
            covered = contain_fraction(stored, bbox)
            if score < MATCH_IOU and covered < CONTAIN_FRACTION:
                continue
            stored_area = box_overlap(stored, stored)[1]
            rank = (score, covered, -stored_area, -old_index)
            if best is None or rank > best[0]:
                best = (rank, old_index)
        if best is not None:
            assigned[new_index] = best[1]
    reused: set[int] = set()
    chosen: list[fo.Detection] = []
    for new_index, (label, bbox) in enumerate(new_boxes):
        old_index = assigned[new_index]
        if old_index is None:
            chosen.append(fo.Detection(label=label, bounding_box=list(bbox)))
            continue
        chosen.append(_inherit_box(existing[old_index], bbox, reuse=old_index not in reused))
        reused.add(old_index)
    return chosen


def update_class_detections(
    existing: object,
    new_boxes: tuple[BoxRow, ...],
    names: set[str],
) -> fo.Detections:
    """Keep other labels, move inherited boxes, and create boxes that do not pair.

    A txt box inherits a stored detection of the same label when IoU is at
    least ``MATCH_IOU``, or when the smaller box is at least
    ``CONTAIN_FRACTION`` inside the larger one. The detection keeps its tags
    and attributes; ``bounding_box`` becomes the txt box. Several txt boxes
    may inherit one stored detection. A txt box without a pair is new. A
    stored detection of these classes without a pair is removed.
    """
    kept = []
    pool: list[fo.Detection] = []
    for detection in getattr(existing, "detections", None) or []:
        if str(detection.label) not in names:
            kept.append(detection)
        else:
            pool.append(detection)
    kept.extend(_paired_detections(pool, new_boxes))
    return fo.Detections(detections=kept)


def merge_tags(existing: object, extra: list[str]) -> list[str]:
    """Append batch tags and ``changed`` once, keeping every other tag."""
    tags = [str(tag) for tag in (existing or [])]
    for tag in [*extra, CHANGED_TAG]:
        if tag not in tags:
            tags.append(tag)
    return tags


def apply_writes(
    dataset: fo.Dataset,
    plan: UpdatePlan,
    names: list[str],
    extra_tags: list[str],
    label_field: str,
) -> int:
    """Update paired class boxes, record the txt path, and tag changed samples."""
    if not plan.to_write:
        return 0
    view = dataset.select(list(plan.to_write))
    sample_ids = [str(value) for value in view.values("id")]
    if not sample_ids:
        return 0
    if dataset.has_field(label_field):
        current_labels = list(view.values(label_field))
    else:
        current_labels = [None] * len(sample_ids)
    current_tags = list(view.values("tags"))
    selected = set(names)
    new_labels = []
    new_paths = []
    new_tags = []
    for sample_id, label, tags in zip(sample_ids, current_labels, current_tags, strict=True):
        planned = plan.to_write[sample_id]
        new_labels.append(update_class_detections(label, planned.boxes, selected))
        new_paths.append(planned.label_filepath)
        new_tags.append(merge_tags(tags, extra_tags))
    view.set_values(label_field, new_labels)
    view.set_values(LABEL_FILEPATH_FIELD, new_paths)
    view.set_values("tags", new_tags)
    return len(sample_ids)


def _summary(plan: UpdatePlan, csv_path: str) -> str:
    text = (
        f"scanned={plan.scanned} sha256_hits={plan.sha256_hits} phash_hits={plan.phash_hits} "
        f"to_write={len(plan.to_write)} unchanged={plan.unchanged} "
        f"missing_label={plan.missing_label} unmatched={plan.unmatched} "
        f"ambiguous_sha256={plan.ambiguous_sha256} ambiguous_phash={plan.ambiguous_phash} "
        f"parse_errors={plan.parse_errors} stem_collisions={plan.stem_collisions} "
        f"orphan_labels={plan.orphan_labels} duplicate_samples={plan.duplicate_samples} "
        f"phash_errors={plan.phash_errors} read_errors={plan.read_errors} issues={len(plan.issues)}"
    )
    if csv_path:
        text += f" csv_path={csv_path}"
    return text


def _write_issues(dataset_name: str, issues: list[dict[str, str]]) -> str:
    if not issues:
        return ""
    path = issue_csv_path(dataset_name)
    write_issue_csv(path, issues)
    logger.info("Wrote issue CSV %s rows=%s", path, len(issues))
    return str(path)


def run_update(
    dataset: fo.Dataset,
    images_dir: Path,
    labels_dir: Path,
    names: list[str],
    extra_tags: list[str],
    dry_run: bool,
    label_field: str = DEFAULT_LABEL_FIELD,
) -> int:
    """Plan the update, write the issue CSV, and apply box changes."""
    print(f"mode={'dry-run' if dry_run else 'update'} dataset_name={dataset.name}", flush=True)
    problem = missing_hash_fields(dataset)
    if problem:
        logger.error("%s", problem)
        return 1
    by_sha256, by_phash = index_hashes(
        dataset.values("id"),
        dataset.values(SHA256_FIELD),
        dataset.values(PHASH_FIELD),
    )

    def boxes_for(sample_ids: list[str]) -> dict[str, list[BoxRow]]:
        return load_boxes(dataset, sample_ids, label_field)

    plan = build_plan(images_dir, labels_dir, names, by_sha256, by_phash, boxes_for)
    csv_path = _write_issues(dataset.name, plan.issues)
    print(_summary(plan, csv_path), flush=True)
    if plan.scanned == 0:
        logger.error("No images in directory: %s", images_dir)
        return 1
    if dry_run:
        return 0
    written = apply_writes(dataset, plan, names, extra_tags, label_field)
    dataset.save()
    print(f"written_samples={written} update_done=true", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Update YOLO boxes on an existing dataset."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)7s] %(name)s:%(lineno)d - %(message)s",
    )
    args = parse_args(argv)
    try:
        images_dir = args.images_dir.expanduser().resolve(strict=True)
        labels_dir = args.label_dir.expanduser().resolve(strict=True)
        if not images_dir.is_dir():
            raise ValueError(f"Not a directory: {images_dir}")
        if not labels_dir.is_dir():
            raise ValueError(f"Not a directory: {labels_dir}")
        if not fo.dataset_exists(args.dataset):
            logger.error("Dataset does not exist: %s", args.dataset)
            return 1
        dataset = fo.load_dataset(args.dataset)
        return run_update(
            dataset,
            images_dir,
            labels_dir,
            args.classes,
            args.sample_tags,
            args.dry_run,
            args.label_field,
        )
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
