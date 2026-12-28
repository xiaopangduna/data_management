"""Build CSV rows and plan file copies without overwriting existing files."""

from __future__ import annotations

import csv
import re
from collections.abc import Callable
from pathlib import Path

from data_management.utils.files import next_available_path
from data_management.utils.phash import normalize_hash

STATUS_NEW = "new"
STATUS_EXACT = "exact_dup"
STATUS_NEAR = "near_dup"
STATUS_BATCH = "batch_dup"
STATUS_BATCH_NEAR = "batch_near"
STATUS_CORRUPT = "corrupt"
STATUS_ABNORMAL = "abnormal"
STATUS_NON_IMAGE = "non_image"
REPORT_STATUSES = (
    STATUS_NEW, STATUS_EXACT, STATUS_NEAR, STATUS_BATCH,
    STATUS_BATCH_NEAR, STATUS_CORRUPT, STATUS_ABNORMAL,
)
ALL_STATUSES = frozenset((*REPORT_STATUSES, STATUS_NON_IMAGE))
DUP_STATUSES = frozenset(
    {
        STATUS_EXACT,
        STATUS_NEAR,
        STATUS_BATCH,
        STATUS_BATCH_NEAR,
    }
)
CSV_COLUMNS = (
    "status",
    "filepath",
    "sha256",
    "phash",
    "sample_ids",
    "sample_filepaths",
    "out_filepath",
    "canonical_sha256_name",
    "issue",
    "detail",
    "uniform_color_ratio",
)


def hash_filename(sha256: str, path: Path) -> str:
    """Return ``{sha256}{lowercase-ext}``."""
    return f"{sha256}{path.suffix.lower()}"


def destination_for(
    out_dir: Path,
    path: Path,
    status: str,
    *,
    rename_by_hash: bool,
    sha256: str,
) -> Path:
    """Place under ``out-dir/<status>/`` as a flat file (hash name when enabled)."""
    status_root = out_dir / status
    if rename_by_hash and sha256:
        return status_root / hash_filename(sha256, path)
    return status_root / path.name


def empty_row(
    path: Path,
    *,
    status: str,
    sha256: str = "",
    phash: str = "",
    out_filepath: str = "",
    canonical_sha256_name: str = "",
    issue: str = "",
    detail: str = "",
    sample_ids: str = "",
    sample_filepaths: str = "",
) -> dict[str, str]:
    return {
        "status": status,
        "filepath": str(path),
        "sha256": sha256,
        "phash": phash,
        "sample_ids": sample_ids,
        "sample_filepaths": sample_filepaths,
        "out_filepath": out_filepath,
        "canonical_sha256_name": canonical_sha256_name,
        "issue": issue,
        "detail": detail,
        "uniform_color_ratio": "",
    }


def make_row(
    path: Path, out_dir: Path, status: str, sha256: str, rename_by_hash: bool,
    **fields: str,
) -> dict[str, str]:
    dest = destination_for(out_dir, path, status, rename_by_hash=rename_by_hash, sha256=sha256)
    return empty_row(
        path, status=status, sha256=sha256, out_filepath=str(dest),
        canonical_sha256_name=hash_filename(sha256, path) if sha256 else "",
        **fields,
    )


def rows_for_non_images(
    paths: list[Path],
    out_dir: Path,
    compute_sha256: Callable[[Path], str],
    *,
    rename_by_hash: bool,
) -> list[dict[str, str]]:
    """CSV rows for files that are not supported images. Copied to ``non_image/``."""
    rows: list[dict[str, str]] = []
    for path in paths:
        suffix = path.suffix.lower()
        sha256 = ""
        try:
            sha256 = normalize_hash(compute_sha256(path))
        except OSError:
            sha256 = ""
        rows.append(make_row(
            path, out_dir, STATUS_NON_IMAGE, sha256, rename_by_hash,
            issue="not_image", detail=suffix or "no_suffix",
        ))
    return rows


def plan_materialize(
    rows: list[dict[str, str]],
    *,
    save_dupes: bool = False,
    out_dir: Path | None = None,
    resolve_collisions: bool = False,
) -> tuple[list[tuple[Path, Path]], list[dict[str, str]], int, int]:
    """Mark dest collisions on rows; return copies still to write.

    Duplicate statuses stay in the CSV with their planned ``out_filepath`` and
    are left off the copy list unless ``save_dupes`` is set. Corrupt files are
    also queued for ``out_dir/abnormal`` when ``out_dir`` is set. Returns
    ``(to_write, rows, skipped_dest, skipped_dupes)``.
    """
    to_write: list[tuple[Path, Path]] = []
    reserved: set[Path] = set()
    skipped_dest = 0
    skipped_dupes = 0
    for row in rows:
        if row["status"] not in ALL_STATUSES or not row["out_filepath"]:
            continue
        if not save_dupes and row["status"] in DUP_STATUSES:
            skipped_dupes += 1
            continue
        source = Path(row["filepath"])
        dest = Path(row["out_filepath"])
        original_name = dest.name
        if resolve_collisions:
            dest = next_available_path(dest, reserved)
            row["out_filepath"] = str(dest)
        dest_taken = dest in reserved or dest.exists() or dest.is_symlink()
        if dest_taken:
            detail = row["detail"]
            row["detail"] = f"{detail};dest_exists" if detail else "dest_exists"
            if row["issue"]:
                row["issue"] = f"{row['issue']};dest_exists"
            else:
                row["issue"] = "dest_exists"
            skipped_dest += 1
        else:
            to_write.append((source, dest))
            reserved.add(dest)
        if row["status"] == STATUS_CORRUPT and out_dir is not None:
            abnormal_dest = out_dir / STATUS_ABNORMAL / original_name
            if resolve_collisions:
                abnormal_dest = next_available_path(abnormal_dest, reserved)
            if abnormal_dest in reserved or abnormal_dest.exists() or abnormal_dest.is_symlink():
                skipped_dest += 1
            else:
                to_write.append((source, abnormal_dest))
                reserved.add(abnormal_dest)
    return to_write, rows, skipped_dest, skipped_dupes


def write_report(dataset_name: str, rows: list[dict[str, str]]) -> Path:
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"check_image_dupes_{safe_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return output
