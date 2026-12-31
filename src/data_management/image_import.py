"""Import images from one directory into FiftyOne.

Scan one directory, skip existing filepaths, and append new samples.
Each new sample gets sha256, phash, and image metadata. Does not read
labels. Subdirectories are included only when recursive is set.
Filenames ``video_{video_sha256}_{frame}.jpg`` also store ``video_sha256``.
``vendor`` is written when the caller supplies it.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from data_management.media_hash import (
    PHASH_ALGORITHM,
    compute_phash_hex,
    compute_sha256_hex,
)
from data_management.yolo_import import (
    BATCH_SIZE,
    REPORT_SUBDIR,
    PendingSample,
    exif_orientation_issue,
    issue_row,
    load_existing_filepaths,
    scan_images,
    write_issue_csv,
)

logger = logging.getLogger(__name__)

PHASH_FIELD = "phash"
PHASH_ALGORITHM_FIELD = "phash_algorithm"
SHA256_FIELD = "sha256"
VIDEO_SHA256_FIELD = "video_sha256"
VENDOR_FIELD = "vendor"
MEDIA_LOG_INTERVAL = 2000
VIDEO_FRAME_NAME = re.compile(r"^video_([0-9a-fA-F]{64})_\d+\.[^.]+$")


@dataclass
class ImageMedia:
    sha256: str | None = None
    phash: str | None = None
    metadata: object | None = None
    error: str | None = None


@dataclass
class ImagePrepareResult:
    items_count: int = 0
    skipped: int = 0
    rejected_orientation: int = 0
    issues: list[dict[str, str]] = field(default_factory=list)
    pending: list[PendingSample] = field(default_factory=list)


def video_sha256_from_filename(filename: str) -> str | None:
    """Return the video hash encoded in ``video_{video_sha256}_{frame}.ext``."""
    match = VIDEO_FRAME_NAME.fullmatch(filename)
    if match is None:
        return None
    return match.group(1).lower()


def prepare_images(
    images_dir: Path,
    tags: list[str],
    existing: set[str],
    dry_run: bool,
    *,
    recursive: bool = False,
    vendor: str | None = None,
) -> ImagePrepareResult:
    items, image_subdirs = scan_images(images_dir, recursive=recursive)
    result = ImagePrepareResult(items_count=len(items))
    if image_subdirs:
        result.issues.append(
            issue_row(
                "ignored_subdir",
                filepath=str(images_dir),
                detail=f"{image_subdirs} subdirectory(ies) ignored",
            )
        )
    for filepath, filename, _stem in items:
        if filepath in existing:
            result.skipped += 1
            continue
        issue = exif_orientation_issue(filepath, filename)
        if issue is not None:
            result.issues.append(issue)
            result.rejected_orientation += 1
            continue
        if dry_run:
            continue
        result.pending.append(
            PendingSample(
                filepath,
                filename,
                None,
                None,
                list(tags),
                video_sha256=video_sha256_from_filename(filename),
                vendor=vendor,
            )
        )
    return result


def read_image_media(path: Path, metadata_for=None) -> ImageMedia:
    """Read sha256, phash, and FiftyOne image metadata for one file.

    A failure on one field does not drop the others. ``error`` joins the
    failures so the sample can still be imported.
    """
    if metadata_for is None:
        metadata_for = _import_fiftyone().ImageMetadata.build_for
    media = ImageMedia()
    errors: list[str] = []
    try:
        media.sha256 = compute_sha256_hex(path)
    except OSError as error:
        errors.append(f"sha256: {error}")
    try:
        media.phash = compute_phash_hex(path)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        errors.append(f"phash: {error}")
    try:
        media.metadata = metadata_for(str(path))
    except Exception as error:
        errors.append(f"metadata: {error}")
    if errors:
        media.error = "; ".join(errors)
    return media


def attach_media(pending: list[PendingSample]) -> tuple[list[ImageMedia], list[dict[str, str]]]:
    """Compute media fields for samples that will be inserted."""
    medias: list[ImageMedia] = []
    issues: list[dict[str, str]] = []
    total = len(pending)
    for index, item in enumerate(pending, start=1):
        media = read_image_media(Path(item.filepath))
        medias.append(media)
        if media.error:
            logger.warning("media failed path=%s: %s", item.filepath, media.error)
            issues.append(
                issue_row(
                    "media_error",
                    filepath=item.filepath,
                    filename=item.filename,
                    detail=media.error,
                )
            )
        if index % MEDIA_LOG_INTERVAL == 0 or index == total:
            logger.info("Read media %s/%s", index, total)
    return medias, issues


def issue_csv_path(dataset_name: str) -> Path:
    directory = Path.cwd() / REPORT_SUBDIR
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"import_images_{dataset_name}.csv"


def _import_fiftyone():
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"glob2(\.|$)")
    import fiftyone as fo

    return fo


def _print_counts(result: ImagePrepareResult, csv_path: str, media_errors: int | None) -> None:
    new_samples = result.items_count - result.skipped - result.rejected_orientation
    media = "" if media_errors is None else f" media_errors={media_errors}"
    print(
        f"scanned={result.items_count} new_samples={new_samples} "
        f"skipped_existing={result.skipped}{media} issues={len(result.issues)}"
        + (f" csv_path={csv_path}" if csv_path else ""),
        flush=True,
    )


def _write_issues(dataset_name: str, issues: list[dict[str, str]]) -> str:
    if not issues:
        return ""
    path = issue_csv_path(dataset_name)
    write_issue_csv(path, issues)
    return str(path)


def _make_image_sample(fo_module: object, pending: PendingSample, media: ImageMedia) -> object:
    sample = fo_module.Sample(
        filepath=pending.filepath,
        filename=pending.filename,
        tags=list(pending.tags),
    )
    if media.sha256:
        sample[SHA256_FIELD] = media.sha256
    if media.phash:
        sample[PHASH_FIELD] = media.phash
        sample[PHASH_ALGORITHM_FIELD] = PHASH_ALGORITHM
    if media.metadata is not None:
        sample.metadata = media.metadata
    if pending.video_sha256:
        sample[VIDEO_SHA256_FIELD] = pending.video_sha256
    if pending.vendor:
        sample[VENDOR_FIELD] = pending.vendor
    return sample


def add_image_samples(
    dataset: object,
    fo_module: object,
    pending: list[PendingSample],
    medias: list[ImageMedia],
) -> int:
    written = 0
    total = len(pending)
    for start in range(0, total, BATCH_SIZE):
        batch = [
            _make_image_sample(fo_module, item, media)
            for item, media in zip(
                pending[start:start + BATCH_SIZE],
                medias[start:start + BATCH_SIZE],
                strict=True,
            )
        ]
        dataset.add_samples(batch)
        written += len(batch)
        logger.info("Imported %s/%s", written, total)
    return written


def run_images(
    dataset_name: str,
    images_dir: Path,
    tags: list[str],
    dry_run: bool,
    *,
    recursive: bool = False,
    vendor: str | None = None,
) -> int:
    print(f"mode={'dry-run' if dry_run else 'import'} dataset_name={dataset_name}", flush=True)
    if vendor:
        print(f"vendor={vendor}", flush=True)
    fo_module = _import_fiftyone()
    dataset, existing = load_existing_filepaths(fo_module, dataset_name)
    result = prepare_images(
        images_dir, tags, existing, dry_run, recursive=recursive, vendor=vendor,
    )
    if result.items_count == 0:
        logger.error("No images in directory: %s", images_dir)
        return 1
    medias: list[ImageMedia] = []
    media_errors: int | None = None
    if not dry_run:
        medias, media_issues = attach_media(result.pending)
        result.issues.extend(media_issues)
        media_errors = len(media_issues)
    csv_path = _write_issues(dataset_name, result.issues)
    _print_counts(result, csv_path, media_errors)
    if dry_run:
        return 0
    if dataset is None:
        dataset = fo_module.Dataset(name=dataset_name, persistent=True)
    written = add_image_samples(dataset, fo_module, result.pending, medias)
    dataset.save()
    print(f"written_samples={written} import_done=true", flush=True)
    return 0
