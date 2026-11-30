"""Write CSV boxes and integer attributes onto existing FiftyOne samples.

Resolves ``path_img`` relative to the CSV directory. Matches the file by
SHA-256, then by unique pHash. Detection labels come from ``class_name``.
``--label`` overrides that name when set. ``class_id`` is checked, not stored.
Columns ``attr_*`` become detection integer fields after stripping the prefix,
lowercasing, replacing ``-`` with ``_``, and prefixing ``n_`` when the name
starts with a digit. ``--attrs`` limits which of those fields are written.
``--attrs no_attr`` writes boxes only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

ATTR_PREFIX = "attr_"
NO_ATTR = "no_attr"
CHANGED_TAG = "changed"
DEFAULT_LABEL_FIELD = "ground_truth"
DIGIT_PREFIX = "n_"
GEOMETRY_COLUMNS = ("path_img", "cx", "cy", "w", "h", "img_w", "img_h")
REQUIRED_COLUMNS = (*GEOMETRY_COLUMNS, "class_name")
OPTIONAL_COLUMNS = ("class_id",)
KNOWN_COLUMNS = (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS)
INTEGER_PATTERN = re.compile(r"-?\d+")
ISSUE_COLUMNS = (
    "issue",
    "path_img",
    "filepath",
    "sha256",
    "phash",
    "sample_ids",
    "field",
    "old",
    "new",
    "detail",
)
RESERVED_DETECTION_FIELDS = frozenset(
    {
        "id",
        "attributes",
        "tags",
        "label",
        "bounding_box",
        "mask",
        "mask_path",
        "confidence",
        "index",
    }
)
SHA256_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class CsvRow:
    """One CSV record after parsing geometry and attribute columns."""

    path_img: str
    filepath: Path
    class_name: str
    class_id: int | None
    bbox: list[float]
    img_w: int
    img_h: int
    attrs: dict[str, int]
    line: int


@dataclass
class SampleMatch:
    """A CSV row uniquely matched to one dataset sample."""

    row: CsvRow
    sample_id: str
    via: str


def nonempty(value: str) -> str:
    """Reject blank CLI strings."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def tag_list(value: str) -> list[str]:
    """Parse a comma-separated list of sample tags."""
    tags = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not tags:
        raise argparse.ArgumentTypeError("provide at least one tag")
    return tags


def attr_list(value: str) -> list[str]:
    """Parse attributes to update. ``no_attr`` alone selects none."""
    names = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    if not names:
        raise argparse.ArgumentTypeError("provide at least one attribute")
    if NO_ATTR in names and names != [NO_ATTR]:
        raise argparse.ArgumentTypeError("no_attr cannot be combined with attribute names")
    if names == [NO_ATTR]:
        return []
    return names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for CSV detection import."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--csv", required=True, type=Path, help="LFWA-style CSV of boxes, class_name, and attr_* columns.")
    parser.add_argument(
        "--label",
        default=None,
        type=nonempty,
        help="Optional detection label. Overrides CSV class_name when set.",
    )
    parser.add_argument("--label-field", default=DEFAULT_LABEL_FIELD, type=nonempty)
    parser.add_argument(
        "--sample-tags",
        type=tag_list,
        default=[],
        help="Optional sample tags to append on matched samples, for example lfwa_train.",
    )
    parser.add_argument(
        "--attrs",
        type=attr_list,
        default=None,
        help="Attributes to update, comma-separated. Accepts CSV columns (attr_Male or Male) or stored fields (male). no_attr writes boxes only. Default: every attr_* column.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Overwrite attribute values that already differ.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def attr_field_name(column: str) -> str:
    """Turn an ``attr_*`` CSV header into a detection field name."""
    if not column.startswith(ATTR_PREFIX) or column == ATTR_PREFIX:
        raise ValueError(f"Not an attribute column: {column}")
    name = column[len(ATTR_PREFIX) :].strip().lower().replace("-", "_")
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        raise ValueError(f"Empty attribute name: {column}")
    if name[0].isdigit():
        name = f"{DIGIT_PREFIX}{name}"
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError(f"Illegal attribute field name from {column}: {name}")
    if name in RESERVED_DETECTION_FIELDS:
        raise ValueError(f"Attribute column maps to a reserved detection field: {column}")
    return name


def parse_int(value: str, column: str) -> int:
    """Parse a required integer cell."""
    text = value.strip()
    if INTEGER_PATTERN.fullmatch(text) is None:
        raise ValueError(f"Not an integer in {column}: {value}")
    return int(text)


def parse_class_id(value: str, present: bool) -> int | None:
    """Parse ``class_id`` when the column exists. Absent columns stay unset."""
    if not present:
        return None
    class_id = parse_int(value, "class_id")
    if class_id < 0:
        raise ValueError(f"class_id must be non-negative: {value}")
    return class_id


def parse_float(value: str, column: str) -> float:
    """Parse a required float cell."""
    try:
        return float(value.strip())
    except ValueError as error:
        raise ValueError(f"Not a number in {column}: {value}") from error


def center_to_xywh(cx: float, cy: float, width: float, height: float) -> list[float]:
    """Convert center-normalized YOLO box to FiftyOne ``[x, y, w, h]``."""
    x = cx - width / 2
    y = cy - height / 2
    if width <= 0 or height <= 0:
        raise ValueError("Box width and height must be positive")
    if min(x, y, width, height) < -1e-6 or max(x + width, y + height) > 1 + 1e-6:
        raise ValueError(f"Box is outside the image: cx={cx} cy={cy} w={width} h={height}")
    return [
        min(max(x, 0.0), 1.0),
        min(max(y, 0.0), 1.0),
        min(max(width, 0.0), 1.0),
        min(max(height, 0.0), 1.0),
    ]


def issue_row(
    kind: str,
    *,
    path_img: str = "",
    filepath: str = "",
    digest: str = "",
    phash: str = "",
    sample_ids: str = "",
    field_name: str = "",
    old: str = "",
    new: str = "",
    detail: str = "",
) -> dict[str, str]:
    """Build one issue CSV row."""
    return {
        "issue": kind,
        "path_img": path_img,
        "filepath": filepath,
        "sha256": digest,
        "phash": phash,
        "sample_ids": sample_ids,
        "field": field_name,
        "old": old,
        "new": new,
        "detail": detail,
    }


def map_attr_columns(fieldnames: list[str], *, require_attrs: bool = True) -> dict[str, str]:
    """Return CSV column → detection field for ``attr_*`` headers."""
    unknown = [name for name in fieldnames if name not in KNOWN_COLUMNS and not name.startswith(ATTR_PREFIX)]
    if unknown:
        raise ValueError(f"Unexpected CSV columns: {','.join(unknown)}")
    missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
    if missing:
        raise ValueError(f"Missing CSV columns: {','.join(missing)}")
    if not require_attrs:
        return {}
    mapping: dict[str, str] = {}
    used: dict[str, str] = {}
    for column in fieldnames:
        if not column.startswith(ATTR_PREFIX):
            continue
        name = attr_field_name(column)
        previous = used.get(name)
        if previous is not None:
            raise ValueError(f"Attribute columns {previous} and {column} both map to {name}")
        used[name] = column
        mapping[column] = name
    if not mapping:
        raise ValueError("CSV has no attr_* columns")
    return mapping


def select_attr_columns(mapping: dict[str, str], requested: list[str] | None) -> dict[str, str]:
    """Keep the requested attributes. ``None`` keeps every column; empty keeps none."""
    if requested is None:
        return mapping
    if not requested:
        return {}
    by_field = {field: column for column, field in mapping.items()}
    by_column = {column.lower(): column for column in mapping}
    chosen: dict[str, str] = {}
    missing: list[str] = []
    for name in requested:
        column = by_column.get(name.lower())
        if column is None and name in by_field:
            column = by_field[name]
        if column is None:
            token = name[len(ATTR_PREFIX) :] if name.lower().startswith(ATTR_PREFIX) else name
            try:
                field = attr_field_name(f"{ATTR_PREFIX}{token}")
            except ValueError:
                field = ""
            column = by_field.get(field)
        if column is None:
            missing.append(name)
            continue
        chosen[column] = mapping[column]
    if missing:
        known = ", ".join(mapping.values())
        raise ValueError(f"Unknown attributes: {', '.join(missing)}. Known fields: {known}")
    return chosen


def parse_csv(
    path: Path,
    attrs: list[str] | None = None,
) -> tuple[list[CsvRow], dict[str, str], list[dict[str, str]]]:
    """Read rows from ``path``. Attribute columns must start with ``attr_``."""
    csv_path = path.expanduser().resolve(strict=True)
    root = csv_path.parent
    issues: list[dict[str, str]] = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        fieldnames = list(reader.fieldnames)
        skip_attrs = attrs is not None and not attrs
        mapping = map_attr_columns(fieldnames, require_attrs=not skip_attrs)
        if not skip_attrs:
            mapping = select_attr_columns(mapping, attrs)
        has_class_id = "class_id" in fieldnames
        rows: list[CsvRow] = []
        seen_paths: dict[str, int] = {}
        class_ids: dict[str, int] = {}
        for line, raw in enumerate(reader, start=2):
            path_img = (raw.get("path_img") or "").strip()
            if not path_img:
                issues.append(issue_row("empty_path", detail=f"line {line}"))
                continue
            if path_img in seen_paths:
                issues.append(
                    issue_row(
                        "duplicate_csv_path",
                        path_img=path_img,
                        detail=f"line {line} duplicates line {seen_paths[path_img]}",
                    )
                )
                continue
            seen_paths[path_img] = line
            class_name = (raw.get("class_name") or "").strip()
            if not class_name:
                issues.append(issue_row("parse_error", path_img=path_img, detail=f"line {line}: empty class_name"))
                continue
            try:
                class_id = parse_class_id(raw.get("class_id", ""), has_class_id)
                bbox = center_to_xywh(
                    parse_float(raw["cx"], "cx"),
                    parse_float(raw["cy"], "cy"),
                    parse_float(raw["w"], "w"),
                    parse_float(raw["h"], "h"),
                )
                img_w = parse_int(raw["img_w"], "img_w")
                img_h = parse_int(raw["img_h"], "img_h")
                attrs = {mapping[column]: parse_int(raw[column], column) for column in mapping}
            except ValueError as error:
                issues.append(issue_row("parse_error", path_img=path_img, detail=str(error)))
                continue
            if class_id is not None:
                previous = class_ids.get(class_name)
                if previous is None:
                    class_ids[class_name] = class_id
                elif previous != class_id:
                    issues.append(
                        issue_row(
                            "class_id_mismatch",
                            path_img=path_img,
                            field_name="class_id",
                            old=str(previous),
                            new=str(class_id),
                            detail=f"line {line}: {class_name}",
                        )
                    )
                    continue
            rows.append(
                CsvRow(
                    path_img=path_img,
                    filepath=(root / path_img),
                    class_name=class_name,
                    class_id=class_id,
                    bbox=bbox,
                    img_w=img_w,
                    img_h=img_h,
                    attrs=attrs,
                    line=line,
                )
            )
    return rows, mapping, issues


def normalize_hash(value: object) -> str:
    """Lowercase hex digest, or empty when missing."""
    if value is None:
        return ""
    return str(value).strip().lower()


def file_sha256(path: Path) -> str:
    """SHA-256 of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_compute_phash():
    """Load the pHash used by ``update_media.py``."""
    path = Path(__file__).resolve().parent / "update_media.py"
    spec = importlib.util.spec_from_file_location("update_media_for_csv", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_phash_hex


def index_hashes(ids: list, digests: list, phashes: list) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Map unique hashes onto sample ids. Empty hashes are omitted."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    by_phash: dict[str, list[str]] = defaultdict(list)
    for sample_id, digest, phash in zip(ids, digests, phashes, strict=True):
        sample_id = str(sample_id)
        digest = normalize_hash(digest)
        phash = normalize_hash(phash)
        if digest:
            by_hash[digest].append(sample_id)
        if phash:
            by_phash[phash].append(sample_id)
    return by_hash, by_phash


def match_file(
    path: Path,
    path_img: str,
    by_hash: dict[str, list[str]],
    by_phash: dict[str, list[str]],
    compute_phash,
) -> tuple[str | None, str, dict[str, str] | None]:
    """Return ``(sample_id, via, issue)`` for one image file."""
    resolved = str(path)
    if not path.is_file():
        return None, "", issue_row("missing_file", path_img=path_img, filepath=resolved)
    try:
        digest = file_sha256(path)
    except OSError as error:
        return None, "", issue_row("read_error", path_img=path_img, filepath=resolved, detail=str(error))
    candidates = by_hash.get(digest, [])
    if len(candidates) > 1:
        return None, "", issue_row(
            "ambiguous_sha256",
            path_img=path_img,
            filepath=resolved,
            digest=digest,
            sample_ids=",".join(candidates),
        )
    if len(candidates) == 1:
        return candidates[0], "sha256", None
    try:
        phash = normalize_hash(compute_phash(path))
    except Exception as error:
        return None, "", issue_row(
            "phash_error",
            path_img=path_img,
            filepath=resolved,
            digest=digest,
            detail=str(error),
        )
    if not phash:
        return None, "", issue_row(
            "phash_error",
            path_img=path_img,
            filepath=resolved,
            digest=digest,
            detail="empty phash",
        )
    candidates = by_phash.get(phash, [])
    if len(candidates) > 1:
        return None, "", issue_row(
            "ambiguous_phash",
            path_img=path_img,
            filepath=resolved,
            digest=digest,
            phash=phash,
            sample_ids=",".join(candidates),
        )
    if len(candidates) == 1:
        return candidates[0], "phash", None
    return None, "", issue_row(
        "unmatched",
        path_img=path_img,
        filepath=resolved,
        digest=digest,
        phash=phash,
    )


def match_rows(
    rows: list[CsvRow],
    by_hash: dict[str, list[str]],
    by_phash: dict[str, list[str]],
    compute_phash,
) -> tuple[list[SampleMatch], list[dict[str, str]], int, int]:
    """Match CSV image files to samples. One sample may only bind to one row."""
    matches: list[SampleMatch] = []
    issues: list[dict[str, str]] = []
    claimed: dict[str, str] = {}
    sha256_hits = 0
    phash_hits = 0
    for index, row in enumerate(rows, start=1):
        sample_id, via, issue = match_file(row.filepath, row.path_img, by_hash, by_phash, compute_phash)
        if issue is not None:
            issues.append(issue)
        elif sample_id in claimed:
            issues.append(
                issue_row(
                    "duplicate_sample",
                    path_img=row.path_img,
                    filepath=str(row.filepath),
                    sample_ids=sample_id,
                    detail=claimed[sample_id],
                )
            )
        else:
            claimed[sample_id] = row.path_img
            matches.append(SampleMatch(row=row, sample_id=sample_id, via=via))
            if via == "sha256":
                sha256_hits += 1
            else:
                phash_hits += 1
        if index % 1000 == 0:
            logger.info("Hashed CSV images %s/%s", index, len(rows))
    return matches, issues, sha256_hits, phash_hits


def metadata_size(metadata: object) -> tuple[int, int] | None:
    """Return ``(width, height)`` when both are present."""
    if metadata is None:
        return None
    width = getattr(metadata, "width", None)
    height = getattr(metadata, "height", None)
    if width is None or height is None:
        return None
    return int(width), int(height)


def same_int(current: object, value: int) -> bool:
    """True when ``current`` already stores ``value``."""
    if isinstance(current, bool) or current is None:
        return False
    if isinstance(current, int):
        return current == value
    if isinstance(current, str) and INTEGER_PATTERN.fullmatch(current.strip()):
        return int(current) == value
    return False


def merge_tags(existing: object, extra: list[str]) -> list[str]:
    """Append tags without duplicates, preserving order."""
    tags = [str(tag) for tag in (existing or [])]
    for tag in extra:
        if tag not in tags:
            tags.append(tag)
    return tags


def target_detections(label: object, class_name: str) -> list:
    """Detections whose label equals ``class_name``."""
    return [item for item in getattr(label, "detections", None) or [] if str(item.label) == class_name]


def plan_attributes(
    detection: object,
    attrs: dict[str, int],
    replace: bool,
) -> tuple[dict[str, int], list[dict[str, str]]]:
    """Return writes and mismatch issues for one box."""
    writes: dict[str, int] = {}
    issues: list[dict[str, str]] = []
    for name, value in attrs.items():
        current = detection.get_attribute_value(name, None) if detection is not None else None
        if current is None or current == "":
            writes[name] = value
        elif same_int(current, value):
            continue
        elif replace:
            writes[name] = value
            issues.append(
                issue_row(
                    "replaced",
                    field_name=name,
                    old=str(current),
                    new=str(value),
                )
            )
        else:
            issues.append(
                issue_row(
                    "field_mismatch",
                    field_name=name,
                    old=str(current),
                    new=str(value),
                )
            )
    return writes, issues


def ensure_int_fields(dataset, label_field: str, names: list[str], fo_module) -> None:
    """Declare ``label_field.detections.<name>`` as integer fields."""
    if not dataset.has_field(label_field):
        dataset.add_sample_field(
            label_field,
            fo_module.EmbeddedDocumentField,
            embedded_doc_type=fo_module.Detections,
        )
    schema = dataset.get_field_schema(flat=True)
    for name in names:
        path = f"{label_field}.detections.{name}"
        if path not in schema:
            dataset.add_sample_field(path, fo_module.IntField)
            continue
        existing = dataset.get_field(path)
        if not isinstance(existing, fo_module.IntField):
            raise ValueError(f"Field '{path}' is not an integer field")


def row_label(row: CsvRow, label_override: str | None) -> str:
    """Detection label for one CSV row. ``--label`` wins when set."""
    return label_override or row.class_name


def apply_matches(
    dataset,
    fo_module,
    matches: list[SampleMatch],
    label_field: str,
    label_override: str | None,
    sample_tags: list[str],
    replace: bool,
    dry_run: bool,
) -> tuple[int, int, int, list[dict[str, str]]]:
    """Write boxes and attributes. Returns created, updated, unchanged, issues."""
    created = updated = unchanged = 0
    issues: list[dict[str, str]] = []
    by_id = {item.sample_id: item for item in matches}
    for sample in dataset.select(list(by_id)).iter_samples(autosave=not dry_run):
        item = by_id[str(sample.id)]
        row = item.row
        size = metadata_size(getattr(sample, "metadata", None))
        if size is None:
            issues.append(
                issue_row(
                    "missing_metadata",
                    path_img=row.path_img,
                    filepath=str(row.filepath),
                    sample_ids=str(sample.id),
                    detail="Run update_media.py first",
                )
            )
            continue
        if size != (row.img_w, row.img_h):
            issues.append(
                issue_row(
                    "size_mismatch",
                    path_img=row.path_img,
                    filepath=str(row.filepath),
                    sample_ids=str(sample.id),
                    detail=f"csv={row.img_w}x{row.img_h} metadata={size[0]}x{size[1]}",
                )
            )
            continue
        label = sample[label_field] if dataset.has_field(label_field) and sample.has_field(label_field) else None
        class_name = row_label(row, label_override)
        targets = target_detections(label, class_name)
        if len(targets) > 1:
            issues.append(
                issue_row(
                    "ambiguous_label",
                    path_img=row.path_img,
                    sample_ids=str(sample.id),
                    detail=f"{len(targets)} detections with label {class_name}",
                )
            )
            continue
        detection = targets[0] if targets else None
        writes, field_issues = plan_attributes(detection, row.attrs, replace)
        skip = any(issue["issue"] == "field_mismatch" for issue in field_issues)
        for field_issue in field_issues:
            field_issue["path_img"] = row.path_img
            field_issue["sample_ids"] = str(sample.id)
        issues.extend(field_issues)
        if skip:
            continue
        new_box = detection is None
        box_changed = new_box or detection.bounding_box != row.bbox
        tags = merge_tags(sample.tags, sample_tags)
        tags_changed = tags != list(sample.tags or [])
        replaced = any(issue["issue"] == "replaced" for issue in field_issues)
        if not writes and not new_box and not box_changed and not tags_changed:
            unchanged += 1
            continue
        if new_box:
            created += 1
        else:
            updated += 1
        if dry_run:
            continue
        if new_box:
            detection = fo_module.Detection(label=class_name, bounding_box=list(row.bbox))
            existing = list(getattr(label, "detections", None) or [])
            existing.append(detection)
            label = fo_module.Detections(detections=existing)
        elif box_changed:
            detection.bounding_box = list(row.bbox)
        for name, value in writes.items():
            detection.set_attribute_value(name, value)
        if replaced and CHANGED_TAG not in tags:
            tags.append(CHANGED_TAG)
        sample[label_field] = label
        sample.tags = tags
    if not dry_run:
        dataset.save()
    return created, updated, unchanged, issues


def write_issues(dataset_name: str, issues: list[dict[str, str]]) -> Path:
    """Write issue rows under ``tmp/``."""
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"update_box_and_attrs_from_csv_{safe_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ISSUE_COLUMNS))
        writer.writeheader()
        writer.writerows(issues)
    return output


def print_report(values: dict[str, object]) -> None:
    """Print key=value lines."""
    for key, value in values.items():
        print(f"{key}={value}", flush=True)


def run(args: argparse.Namespace, fo_module, compute_phash=None) -> int:
    """Match CSV rows to samples and write detections."""
    if not fo_module.dataset_exists(args.dataset):
        raise ValueError(f"Dataset does not exist: {args.dataset}")
    dataset = fo_module.load_dataset(args.dataset)
    schema = dataset.get_field_schema()
    missing = [name for name in ("sha256", "phash") if name not in schema]
    if missing:
        raise ValueError(f"Dataset has no {', '.join(missing)} field; run scripts/update_media.py first")
    rows, mapping, parse_issues = parse_csv(args.csv, args.attrs)
    attr_names = list(dict.fromkeys(mapping.values()))
    ids, digests, phashes = dataset.values(["id", "sha256", "phash"])
    by_hash, by_phash = index_hashes(ids, digests, phashes)
    if compute_phash is None:
        loaded = None

        def compute_phash(path):
            nonlocal loaded
            if loaded is None:
                loaded = load_compute_phash()
            return loaded(path)

    matches, match_issues, sha256_hits, phash_hits = match_rows(rows, by_hash, by_phash, compute_phash)
    issues = parse_issues + match_issues
    created = updated = unchanged = 0
    if not args.dry_run:
        ensure_int_fields(dataset, args.label_field, attr_names, fo_module)
    if matches:
        created, updated, unchanged, write_issues_rows = apply_matches(
            dataset,
            fo_module,
            matches,
            args.label_field,
            args.label,
            args.sample_tags,
            args.replace,
            args.dry_run,
        )
        issues.extend(write_issues_rows)
    report = write_issues(args.dataset, issues)
    print_report(
        {
            "mode": "dry-run" if args.dry_run else "update",
            "dataset": args.dataset,
            "csv": str(args.csv),
            "label": args.label if args.label is not None else "class_name",
            "label_field": args.label_field,
            "attr_fields": NO_ATTR if args.attrs == [] else ",".join(attr_names),
            "csv_rows": len(rows),
            "matched": len(matches),
            "sha256_hits": sha256_hits,
            "phash_hits": phash_hits,
            "created": created,
            "updated": updated,
            "unchanged": unchanged,
            "issues": len(issues),
            "csv_path": report,
        }
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Import CSV detections into an existing dataset."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        import fiftyone as fo

        return run(args, fo)
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
