"""Copy a single label tag such as ``age_2`` onto a detection field.

``--fields age`` reads tags named ``age_<digits>``. Exactly one such tag writes
that integer onto field ``age``. Two or more leave the field unchanged and add
the detection tag ``err_more_age``. None leave the field unchanged and add
``err_miss_age``. A sample receives ``err`` while any of its boxes still has an
``err_more_*`` or ``err_miss_*`` tag. Those detection tags are removed once the
box has exactly one tag for that field. Replacing a value already stored on the
field adds the sample tag ``changed``. Filling a missing field does not.
Existing label tags other than these error tags are not removed.
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

import fiftyone as fo

logger = logging.getLogger(__name__)

CHANGED_TAG = "changed"
SAMPLE_ERR_TAG = "err"
DEFAULT_LABEL_FIELD = "ground_truth"
FIELD_NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
ISSUE_COLUMNS = ("issue", "sample_id", "label", "detection_id", "field", "old", "new", "detail")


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


def field_names(value: str) -> list[str]:
    """Parse field names, for example ``age`` or ``age,eye_open``."""
    names = name_list(value)
    rejected = [name for name in names if FIELD_NAME_PATTERN.fullmatch(name) is None]
    if rejected:
        raise argparse.ArgumentTypeError(f"use a field name, for example age: {', '.join(rejected)}")
    return names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for copying label tags onto fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument(
        "--sample-tags",
        required=True,
        type=name_list,
        help="Comma-separated sample tags. A sample matches when it has any tag (union).",
    )
    parser.add_argument(
        "--classes",
        required=True,
        type=name_list,
        help="Detection labels whose tags are copied onto fields.",
    )
    parser.add_argument(
        "--fields",
        required=True,
        action="append",
        type=field_names,
        help="Field written from <field>_<digits> tags. Repeat or separate names with commas.",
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
        help="Print the plan and write the CSV without changing fields or tags.",
    )
    return parser.parse_args(argv)


def flatten_fields(groups: list[list[str]]) -> list[str]:
    """Flatten repeated ``--fields`` values and reject a repeated name."""
    names: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for name in group:
            if name in seen:
                raise ValueError(f"Duplicate field: {name}")
            seen.add(name)
            names.append(name)
    return names


def family_codes(tags: object, name: str) -> list[tuple[str, int]]:
    """Return ``name_<digits>`` tags and their numbers."""
    prefix = f"{name}_"
    found = []
    for tag in tags or []:
        if not isinstance(tag, str) or not tag.startswith(prefix):
            continue
        suffix = tag[len(prefix):]
        if suffix.isdigit():
            found.append((tag, int(suffix)))
    return found


def error_tag(kind: str, name: str) -> str:
    """Detection tag for one field, ``err_more_age`` or ``err_miss_age``."""
    return f"err_{kind}_{name}"


def with_flag(tags: list[str], flag: str, present: bool) -> tuple[list[str], bool]:
    """Add or remove ``flag``. Return the tags and whether they changed."""
    has = flag in tags
    if present and not has:
        return [*tags, flag], True
    if not present and has:
        return [tag for tag in tags if tag != flag], True
    return tags, False


def issue_row(
    sample_id: str,
    label: str,
    detection_id: str,
    field: str,
    issue: str,
    detail: str,
) -> dict[str, str]:
    """One CSV row for a box whose field was not written."""
    return {
        "issue": issue,
        "sample_id": sample_id,
        "label": label,
        "detection_id": detection_id,
        "field": field,
        "old": "",
        "new": "",
        "detail": detail,
    }


def overwrite_row(
    label: str,
    detection_id: str,
    field: str,
    old: str,
    new: str,
) -> dict[str, str]:
    """One CSV row for a field whose stored value was replaced."""
    return {
        "issue": "overwritten",
        "sample_id": "",
        "label": label,
        "detection_id": detection_id,
        "field": field,
        "old": old,
        "new": new,
        "detail": "",
    }


def stored_value(current: object) -> int | str | None:
    """Return the stored field value, or None when the field is missing.

    Integers stay integers. Text stays text. Blank text is treated as missing.
    """
    if current is None:
        return None
    if isinstance(current, int) and not isinstance(current, bool):
        return current
    text = str(current).strip()
    if not text:
        return None
    return text


def same_number(current: object, value: int) -> bool:
    """Return True when ``current`` is the same integer as ``value``.

    The text ``"2"`` matches the integer ``2``. Writes still store ``value`` as an int.
    """
    if isinstance(current, bool) or current is None:
        return False
    if isinstance(current, int):
        return current == value
    if isinstance(current, str) and re.fullmatch(r"-?\d+", current):
        return int(current) == value
    return False


def sync_sample_tags(existing: object, *, changed: bool, err: bool) -> list[str]:
    """Add ``changed`` when a stored value was replaced, and keep ``err`` while a box has an error tag."""
    tags = [str(tag) for tag in (existing or [])]
    if changed and CHANGED_TAG not in tags:
        tags.append(CHANGED_TAG)
    has_err = SAMPLE_ERR_TAG in tags
    if err and not has_err:
        tags.append(SAMPLE_ERR_TAG)
    elif not err and has_err:
        tags = [tag for tag in tags if tag != SAMPLE_ERR_TAG]
    return tags


def detection_has_error_tag(detections: list[fo.Detection]) -> bool:
    """Return True when any box still carries ``err_more_*`` or ``err_miss_*``."""
    for detection in detections:
        for tag in detection.tags or []:
            if isinstance(tag, str) and (tag.startswith("err_more_") or tag.startswith("err_miss_")):
                return True
    return False


def plan_detection(
    detection: fo.Detection,
    names: set[str],
    fields: list[str],
) -> tuple[dict[str, int], list[dict[str, str]], list[dict[str, str]], list[str], bool]:
    """Return field writes, issue rows, overwrite rows, detection tags, and whether those tags changed."""
    if str(detection.label) not in names:
        tags = [str(tag) for tag in (detection.tags or [])]
        return {}, [], [], tags, False
    writes: dict[str, int] = {}
    issues: list[dict[str, str]] = []
    overwrites: list[dict[str, str]] = []
    tags = [str(tag) for tag in (detection.tags or [])]
    tags_changed = False
    detection_id = str(getattr(detection, "id", "") or "")
    label = str(detection.label)
    for name in fields:
        found = family_codes(tags, name)
        if not found:
            issues.append(issue_row("", label, detection_id, name, "missing_tag", f"missing tag: {name}"))
            tags, changed = with_flag(tags, error_tag("miss", name), True)
            tags, also = with_flag(tags, error_tag("more", name), False)
            tags_changed = tags_changed or changed or also
            continue
        if len(found) > 1:
            detail = ",".join(tag for tag, _code in sorted(found, key=lambda item: (item[1], item[0])))
            issues.append(issue_row("", label, detection_id, name, "conflict", detail))
            tags, changed = with_flag(tags, error_tag("more", name), True)
            tags, also = with_flag(tags, error_tag("miss", name), False)
            tags_changed = tags_changed or changed or also
            continue
        value = found[0][1]
        tags, changed = with_flag(tags, error_tag("more", name), False)
        tags, also = with_flag(tags, error_tag("miss", name), False)
        tags_changed = tags_changed or changed or also
        current = stored_value(detection.get_attribute_value(name, None))
        if current is None:
            writes[name] = value
        elif not same_number(current, value):
            writes[name] = value
            overwrites.append(overwrite_row(label, detection_id, name, str(current), str(value)))
    return writes, issues, overwrites, tags, tags_changed


def apply_attributes(
    dataset: fo.Dataset,
    sample_ids: list[str],
    label_field: str,
    names: set[str],
    fields: list[str],
    dry_run: bool,
) -> tuple[int, int, list[dict[str, str]], list[dict[str, str]]]:
    """Write planned fields. Returns boxes updated, boxes unchanged, issues, and overwrites."""
    updated = 0
    unchanged = 0
    issues: list[dict[str, str]] = []
    overwrites: list[dict[str, str]] = []
    view = dataset.select(sample_ids)
    logger.info("Updating %s samples", len(sample_ids))
    for sample in view.iter_samples(progress=True, autosave=not dry_run):
        label = sample[label_field] if dataset.has_field(label_field) else None
        detections = list(getattr(label, "detections", None) or [])
        sample_changed = False
        replaced = False
        for detection in detections:
            if str(detection.label) not in names:
                continue
            writes, rows, replaced_rows, tags, tags_changed = plan_detection(detection, names, fields)
            for row in rows + replaced_rows:
                row["sample_id"] = str(sample.id)
            issues.extend(rows)
            overwrites.extend(replaced_rows)
            if writes or tags_changed:
                sample_changed = True
            replaced = replaced or bool(replaced_rows)
            if not writes:
                unchanged += 1
            else:
                updated += 1
            if dry_run:
                continue
            if tags_changed:
                detection.tags = tags
            for field_name, value in writes.items():
                detection.set_attribute_value(field_name, value)
        if dry_run:
            continue
        if sample_changed:
            sample[label_field] = label
        desired_tags = sync_sample_tags(
            sample.tags,
            changed=replaced,
            err=detection_has_error_tag(detections),
        )
        if [str(tag) for tag in (sample.tags or [])] != desired_tags:
            sample.tags = desired_tags
    if not dry_run:
        dataset.save()
    return updated, unchanged, issues, overwrites


def write_issues(dataset_name: str, issues: list[dict[str, str]]) -> Path:
    """Write issue rows under ``tmp/``."""
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"update_label_attributes_{safe_name}.csv"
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


def run(args: argparse.Namespace) -> int:
    """Copy label tags onto detection fields for the selected samples."""
    fields = flatten_fields(args.fields)
    if not fo.dataset_exists(args.dataset):
        raise ValueError(f"Dataset does not exist: {args.dataset}")
    dataset = fo.load_dataset(args.dataset)
    if args.label_field not in dataset.get_field_schema():
        raise ValueError(f"Dataset has no field: {args.label_field}")
    field = dataset.get_field(args.label_field)
    if not issubclass(field.document_type, fo.Detections):
        raise ValueError(f"Field '{args.label_field}' is not Detections")
    view = dataset.match_tags(args.sample_tags, bool=True, all=False)
    logger.info("Matching samples")
    sample_ids = [str(sample_id) for sample_id in view.values("id")]
    if not sample_ids:
        raise ValueError("No samples matched --sample-tags.")
    updated, unchanged, issues, overwrites = apply_attributes(
        dataset,
        sample_ids,
        args.label_field,
        set(args.classes),
        fields,
        args.dry_run,
    )
    report = write_issues(args.dataset, issues + overwrites)
    print_report(
        {
            "mode": "dry-run" if args.dry_run else "update",
            "dataset": args.dataset,
            "label_field": args.label_field,
            "classes": ",".join(args.classes),
            "fields": ",".join(fields),
            "samples": len(sample_ids),
            "updated_boxes": updated,
            "unchanged_boxes": unchanged,
            "overwritten": len(overwrites),
            "err_more": sum(row["issue"] == "conflict" for row in issues),
            "err_miss": sum(row["issue"] == "missing_tag" for row in issues),
            "csv_path": report,
        }
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Copy label tags onto detection fields."""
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
