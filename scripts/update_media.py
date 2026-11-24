"""Fill media fields on an existing FiftyOne dataset.

Computes sha256, a 64-bit DCT perceptual hash (stored as ``phash``),
and FiftyOne ``metadata`` (width, height, size, mime). Does not change
filepaths, detections, or tags. Does not create or delete datasets.
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    module=r"glob2(\.|$)",
)

import fiftyone as fo
from PIL import Image

from data_management.media_hash import (
    PHASH_ALGORITHM,
    compute_phash_hex,
    compute_sha256_hex,
    phash_hex_from_image,
)

logger = logging.getLogger(__name__)

SHA256_FIELD = "sha256"
PHASH_FIELD = "phash"
PHASH_ALGORITHM_FIELD = "phash_algorithm"
LOG_INTERVAL = 2000


def nonempty(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for media enrichment.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Add hashes and image metadata to an existing FiftyOne dataset."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=nonempty,
        help="Existing FiftyOne dataset name.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute fields that already have values.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count work only; do not write fields.",
    )
    return parser.parse_args(argv)


def sample_field_is_filled(sample: fo.Sample, field_name: str) -> bool:
    """Return True when a sample already stores a non-empty field.

    Args:
        sample: FiftyOne sample.
        field_name: Field to inspect.

    Returns:
        Whether the field exists and is non-empty.
    """
    if not sample.has_field(field_name):
        return False
    value = sample[field_name]
    return value is not None and value != ""


def metadata_is_filled(sample: fo.Sample) -> bool:
    """Return True when image width/height metadata is present.

    Args:
        sample: FiftyOne sample.

    Returns:
        Whether ``metadata.width`` is available.
    """
    metadata = sample.metadata if sample.has_field("metadata") else None
    return metadata is not None and getattr(metadata, "width", None) is not None


def phash_is_current(sample: fo.Sample) -> bool:
    """Legacy/unversioned hashes must be recomputed, even without overwrite."""
    if not sample_field_is_filled(sample, PHASH_FIELD):
        return False
    if not sample.has_field(PHASH_ALGORITHM_FIELD):
        return False
    return sample[PHASH_ALGORITHM_FIELD] == PHASH_ALGORITHM


def count_enrichment_work(dataset: fo.Dataset, overwrite: bool) -> dict[str, int]:
    """Count samples that would be updated.

    Args:
        dataset: Existing dataset.
        overwrite: Whether filled fields would be recomputed.

    Returns:
        Counts keyed by field name, plus missing files.
    """
    counts = {
        SHA256_FIELD: 0,
        PHASH_FIELD: 0,
        "metadata": 0,
        "missing_files": 0,
        "samples": len(dataset),
    }
    for sample in dataset.iter_samples():
        if not Path(sample.filepath).is_file():
            counts["missing_files"] += 1
            continue
        if overwrite or not sample_field_is_filled(sample, SHA256_FIELD):
            counts[SHA256_FIELD] += 1
        if overwrite or not phash_is_current(sample):
            counts[PHASH_FIELD] += 1
        if overwrite or not metadata_is_filled(sample):
            counts["metadata"] += 1
    return counts


def enrich_sample_hashes(
    sample: fo.Sample,
    file_path: Path,
    overwrite: bool,
) -> tuple[list[str], int]:
    """Write sha256 and phash onto one sample.

    Args:
        sample: Sample to update.
        file_path: Image path on disk.
        overwrite: Recompute existing values.

    Returns:
        Names of fields written, and count of hash failures on this sample.
    """
    written: list[str] = []
    failures = 0
    if overwrite or not sample_field_is_filled(sample, SHA256_FIELD):
        try:
            sample[SHA256_FIELD] = compute_sha256_hex(file_path)
            written.append(SHA256_FIELD)
        except OSError as error:
            failures += 1
            logger.warning(
                "sha256 failed sample=%s path=%s: %s", sample.id, file_path, error
            )
    if overwrite or not phash_is_current(sample):
        try:
            sample[PHASH_FIELD] = compute_phash_hex(file_path)
            sample[PHASH_ALGORITHM_FIELD] = PHASH_ALGORITHM
            written.append(PHASH_FIELD)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            failures += 1
            logger.warning(
                "phash failed sample=%s path=%s: %s", sample.id, file_path, error
            )
    return written, failures


def enrich_dataset(dataset: fo.Dataset, overwrite: bool) -> tuple[int, int, int]:
    """Compute hashes for samples that need them.

    Args:
        dataset: Existing dataset.
        overwrite: Recompute existing values.

    Returns:
        Tuple of (updated_sample_count, missing_file_count, hash_failure_count).
    """
    updated_count = 0
    missing_count = 0
    failure_count = 0
    for sample_index, sample in enumerate(dataset.iter_samples(autosave=True), start=1):
        file_path = Path(sample.filepath)
        if not file_path.is_file():
            missing_count += 1
            logger.warning("Missing file: %s", file_path)
            continue
        written, failures = enrich_sample_hashes(sample, file_path, overwrite)
        failure_count += failures
        if written:
            updated_count += 1
        if sample_index % LOG_INTERVAL == 0:
            logger.info("Hashed %s/%s samples", sample_index, len(dataset))
    return updated_count, missing_count, failure_count


def print_enrich_report(
    dataset_name: str,
    overwrite: bool,
    dry_run: bool,
    counts: dict[str, int],
) -> None:
    """Print a summary of planned or completed enrichment.

    Args:
        dataset_name: Dataset name.
        overwrite: Whether existing values are replaced.
        dry_run: Whether nothing was written.
        counts: Work counters.
    """
    print(f"mode={'dry-run' if dry_run else 'enrich'}")
    print(f"dataset={dataset_name}")
    print(f"overwrite={overwrite}")
    print(f"samples={counts['samples']}")
    print(f"sha256_to_write={counts[SHA256_FIELD]}")
    print(f"phash_to_write={counts[PHASH_FIELD]}")
    print(f"metadata_to_write={counts['metadata']}")
    print(f"missing_files={counts['missing_files']}")


def run_enrich(dataset: fo.Dataset, overwrite: bool) -> None:
    """Write metadata, sha256, and phash onto ``dataset``.

    Args:
        dataset: Existing dataset.
        overwrite: Recompute existing values.
    """
    print("mode=enrich")
    print(f"dataset={dataset.name}")
    print(f"samples={len(dataset)}")
    logger.info("Computing metadata overwrite=%s", overwrite)
    dataset.compute_metadata(overwrite=overwrite, skip_failures=True)
    updated_count, missing_count, failure_count = enrich_dataset(dataset, overwrite)
    print(f"hash_samples_updated={updated_count}")
    print(f"hash_missing_files={missing_count}")
    print(f"hash_failures={failure_count}")
    dataset.save()
    print("enrich_done=true")


def main(argv: list[str] | None = None) -> int:
    """Run dry-run counting or write hashes and metadata.

    Args:
        argv: Optional CLI arguments.

    Returns:
        Process exit code (0 on success).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)7s] %(name)s:%(lineno)d - %(message)s",
    )
    args = parse_args(argv)
    if not fo.dataset_exists(args.dataset):
        logger.error("Dataset does not exist: %s", args.dataset)
        return 1
    dataset = fo.load_dataset(args.dataset)
    if args.dry_run:
        counts = count_enrichment_work(dataset, args.overwrite)
        print_enrich_report(args.dataset, args.overwrite, True, counts)
        return 0
    run_enrich(dataset, args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
