"""Classify folder images before import: validate, batch dedupe, optional dataset match.

Without ``--dataset``, only checks the folder itself (corrupt + batch sha256
duplicates). ``--hamming-max N`` also drops a later image when its pHash is
within Hamming distance ``N`` of an already kept image (``batch_near``).
With ``--dataset``, also matches FiftyOne by ``sha256`` / ``phash``;
``--hamming-max`` widens that pHash match from an exact hash to distance <= N.
Files whose suffix is not a supported image type are counted as ``non_image``
and copied into ``--out-dir/non_image``. Decoded images with EXIF rotation,
suffix/format mismatch, animation, or empty size are ``abnormal``. Writes a
CSV under ``tmp/``. Copies ``new``, ``corrupt``, ``abnormal``, and
``non_image`` into ``--out-dir``; corrupt files are also copied into
``abnormal/``. ``--save-dupes`` also copies ``exact_dup``, ``near_dup``,
``batch_dup``, and ``batch_near``. Outputs use ``{sha256}{ext}`` flat names by
default. Does not modify the dataset.

默认递归，可用 --no-recursive 或 --suffixes 缩小扫描范围。
--no-rename-by-hash 保留原文件名。将输出的 new/ 交给 import_images.py。
报告为 tmp/check_image_dupes_<数据集>.csv 或 tmp/check_image_dupes_folder.csv。
--hamming-max 在目录内只与此前保留的图片比较，不做连通分量合并。

示例（在 data_management 目录运行）::

    # 仅检查文件夹（不连库）
    uv run python scripts/check_image_dupes.py \\
      --images-dir /path/to/candidates \\
      --out-dir /path/to/staging \\
      --dry-run

    # 文件夹内近重复：先看 new= 是否接近目标张数，再去掉 --dry-run
    uv run python scripts/check_image_dupes.py \\
      --images-dir /path/to/candidates \\
      --out-dir /path/to/staging \\
      --hamming-max 8 \\
      --dry-run

    # 对照 FiftyOne 库
    uv run python scripts/check_image_dupes.py \\
      --dataset BBM08S_head \\
      --images-dir /path/to/candidates \\
      --out-dir /path/to/staging \\
      --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import logging
import os
import re
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

from PIL import Image

from data_management.media_hash import compute_phash_hex, compute_sha256_hex, phash_hex_from_image

logger = logging.getLogger(__name__)

DEFAULT_SUFFIXES = (".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp")
IMAGE_SUFFIXES = frozenset(DEFAULT_SUFFIXES)
STATUS_NEW = "new"
STATUS_EXACT = "exact_dup"
STATUS_NEAR = "near_dup"
STATUS_BATCH = "batch_dup"
STATUS_BATCH_NEAR = "batch_near"
STATUS_CORRUPT = "corrupt"
STATUS_ABNORMAL = "abnormal"
STATUS_NON_IMAGE = "non_image"
ALL_STATUSES = frozenset(
    {
        STATUS_NEW,
        STATUS_EXACT,
        STATUS_NEAR,
        STATUS_BATCH,
        STATUS_BATCH_NEAR,
        STATUS_CORRUPT,
        STATUS_ABNORMAL,
        STATUS_NON_IMAGE,
    }
)
EXIF_ORIENTATION = 274
SUFFIX_FORMAT = {
    ".bmp": "BMP",
    ".gif": "GIF",
    ".jpeg": "JPEG",
    ".jpg": "JPEG",
    ".png": "PNG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".webp": "WEBP",
}
DUP_STATUSES = frozenset(
    {
        STATUS_EXACT,
        STATUS_NEAR,
        STATUS_BATCH,
        STATUS_BATCH_NEAR,
    }
)
PHASH_BITS = 64
DEFAULT_WORKERS = min(8, os.cpu_count() or 1)
PROBE_CHUNK = 256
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
)
FOLDER_REPORT_NAME = "folder"


def nonempty(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return stripped


def nonempty_path(value: str) -> Path:
    return Path(nonempty(value))


def positive_int(value: str) -> int:
    """Parse a worker count of at least 1."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("workers must be an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("workers must be >= 1")
    return parsed


def nonnegative_int(value: str) -> int:
    """Parse a pHash Hamming distance in ``0..64``."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("hamming distance must be an integer") from error
    if parsed < 0 or parsed > PHASH_BITS:
        raise argparse.ArgumentTypeError(f"hamming distance must be 0..{PHASH_BITS}")
    return parsed


def parse_suffixes(value: str) -> frozenset[str]:
    """Parse comma-separated image suffixes; must be a subset of supported images."""
    parts = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("provide at least one suffix")
    suffixes: set[str] = set()
    for part in parts:
        suffix = part if part.startswith(".") else f".{part}"
        if suffix not in IMAGE_SUFFIXES:
            allowed = ",".join(sorted(IMAGE_SUFFIXES))
            raise argparse.ArgumentTypeError(
                f"unsupported suffix {suffix}; allowed: {allowed}"
            )
        suffixes.add(suffix)
    return frozenset(suffixes)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=None,
        type=nonempty,
        help="FiftyOne dataset to match against. Omit to only check the folder itself.",
    )
    parser.add_argument("--images-dir", required=True, type=nonempty_path)
    parser.add_argument("--out-dir", required=True, type=nonempty_path)
    parser.add_argument(
        "--suffixes",
        default=",".join(DEFAULT_SUFFIXES),
        type=parse_suffixes,
        help="Comma-separated image suffixes to scan (default: common image types).",
    )
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scan subdirectories (default: on). Use --no-recursive for top level only.",
    )
    parser.add_argument(
        "--rename-by-hash",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Name outputs {sha256}{ext} under each status folder (default: on).",
    )
    parser.add_argument(
        "--hamming-max",
        default=None,
        type=nonnegative_int,
        help=(
            "Max pHash Hamming distance (0..64). Folder mode: a later image within "
            "this distance of an already kept image is batch_near. With --dataset, "
            "pHash hits use this radius instead of an exact hash. Omit for exact "
            "sha256 folder dedupe and exact dataset pHash matches."
        ),
    )
    parser.add_argument(
        "--workers",
        default=DEFAULT_WORKERS,
        type=positive_int,
        help=(
            "Threads for reading, SHA-256, and decode "
            f"(default: {DEFAULT_WORKERS}). Classification stays in path order."
        ),
    )
    parser.add_argument(
        "--save-dupes",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Also copy exact_dup, near_dup, batch_dup, and batch_near "
            "(default: off). new, corrupt, abnormal, and non_image are always "
            "copied unless --dry-run."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Write CSV only; do not write media.")
    return parser.parse_args(argv)


def list_files(root: Path, recursive: bool) -> list[Path]:
    paths = root.rglob("*") if recursive else root.iterdir()
    return sorted(path for path in paths if path.is_file())


def list_images(root: Path, recursive: bool, suffixes: frozenset[str]) -> list[Path]:
    return [path for path in list_files(root, recursive) if path.suffix.lower() in suffixes]


def list_non_images(root: Path, recursive: bool) -> list[Path]:
    """Return files whose suffix is not a supported image type."""
    return [
        path
        for path in list_files(root, recursive)
        if path.suffix.lower() not in IMAGE_SUFFIXES
    ]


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
        canonical = hash_filename(sha256, path) if sha256 else ""
        out_path = destination_for(
            out_dir,
            path,
            STATUS_NON_IMAGE,
            rename_by_hash=rename_by_hash,
            sha256=sha256,
        )
        rows.append(
            empty_row(
                path,
                status=STATUS_NON_IMAGE,
                sha256=sha256,
                out_filepath=str(out_path),
                canonical_sha256_name=canonical,
                issue="not_image",
                detail=suffix or "no_suffix",
            )
        )
    return rows


def normalize_hash(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def parse_phash_int(phash: str) -> int | None:
    """Parse a 64-bit hex pHash. Return None when it is not a usable hash."""
    try:
        value = int(phash, 16)
    except ValueError:
        return None
    if value < 0 or value.bit_length() > PHASH_BITS:
        return None
    return value


def phash_bit_blocks(hamming_max: int) -> list[tuple[int, int]]:
    """Split 64-bit hashes into ``hamming_max + 1`` blocks (pigeonhole).

    Two hashes within this Hamming distance share at least one identical block,
    so only hashes in the same block need comparing. Same split as
    ``dedup_fiftyone.phash_bit_blocks``.
    """
    block_count = hamming_max + 1
    base, remainder = divmod(PHASH_BITS, block_count)
    blocks: list[tuple[int, int]] = []
    shift = 0
    for index in range(block_count):
        width = base + (1 if index < remainder else 0)
        if width <= 0:
            continue
        blocks.append((shift, (1 << width) - 1))
        shift += width
    return blocks


class PhashIndex:
    """Find stored pHash payloads within a Hamming radius.

    Distance 0 matches the hex string. Larger distances compare 64-bit values
    and return matches in insertion order. This index is a lookup, not a
    connected-component clustering: a query hits only hashes already stored.
    """

    def __init__(self, hamming_max: int) -> None:
        if hamming_max < 0 or hamming_max > PHASH_BITS:
            raise ValueError(f"hamming_max must be 0..{PHASH_BITS}")
        self.hamming_max = hamming_max
        self._order = 0
        self._exact: dict[str, list[tuple[int, object]]] = defaultdict(list)
        self._all: list[tuple[int, object]] = []
        self._blocks = phash_bit_blocks(hamming_max) if 0 < hamming_max < PHASH_BITS else []
        self._buckets: list[dict[int, list[tuple[int, int, object]]]] = [
            defaultdict(list) for _ in self._blocks
        ]

    def add(self, phash: str, payload: object) -> None:
        order = self._order
        self._order += 1
        if self.hamming_max <= 0 or self.hamming_max >= PHASH_BITS:
            self._exact[phash].append((order, payload))
            self._all.append((order, payload))
            return
        value = parse_phash_int(phash)
        if value is None:
            return
        item = (order, value, payload)
        for (shift, mask), bucket in zip(self._blocks, self._buckets, strict=True):
            bucket[(value >> shift) & mask].append(item)

    def hits(self, phash: str) -> list[object]:
        if self.hamming_max <= 0:
            return [payload for _order, payload in self._exact.get(phash, [])]
        if self.hamming_max >= PHASH_BITS:
            return [payload for _order, payload in self._all]
        value = parse_phash_int(phash)
        if value is None:
            return []
        found: dict[int, object] = {}
        for (shift, mask), bucket in zip(self._blocks, self._buckets, strict=True):
            for order, kept_value, payload in bucket.get((value >> shift) & mask, []):
                if order in found:
                    continue
                if (value ^ kept_value).bit_count() <= self.hamming_max:
                    found[order] = payload
        return [found[order] for order in sorted(found)]

    def nearest(self, phash: str) -> object | None:
        matched = self.hits(phash)
        return matched[0] if matched else None


class Probe(NamedTuple):
    """Hashes for one image, or a corrupt/abnormal outcome before classification."""

    path: Path
    sha256: str
    phash: str
    issue: str
    detail: str
    abnormal: str = ""
    abnormal_detail: str = ""


def probe_with_callables(
    path: Path,
    compute_sha256: Callable[[Path], str],
    compute_phash: Callable[[Path], str],
    need_phash: bool,
) -> Probe:
    """Hash and validate one image using the injected callables."""
    sha256 = ""
    try:
        sha256 = normalize_hash(compute_sha256(path))
    except OSError as error:
        return Probe(path, "", "", "read_error", str(error))

    validate_error = validate_image(path)
    if validate_error is not None:
        issue = "truncated" if "truncated" in validate_error.lower() else "decode_error"
        return Probe(path, sha256, "", issue, validate_error)

    try:
        abnormal, abnormal_detail = inspect_image(path)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        message = str(error)
        issue = "truncated" if "truncated" in message.lower() else "decode_error"
        return Probe(path, sha256, "", issue, message)
    if abnormal:
        return Probe(path, sha256, "", "", "", abnormal, abnormal_detail)

    phash = ""
    if need_phash:
        try:
            phash = normalize_hash(compute_phash(path))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            return Probe(path, sha256, "", "phash_error", str(error))
    return Probe(path, sha256, phash, "", "")


def probe_builtin(path: Path, phash_from_image: Callable | None, need_phash: bool) -> Probe:
    """Read each file once, then hash and decode those bytes."""
    try:
        data = path.read_bytes()
    except OSError as error:
        return Probe(path, "", "", "read_error", str(error))

    sha256 = hashlib.sha256(data).hexdigest()
    if need_phash and phash_from_image is None:
        raise ValueError("pHash is required but phash_from_image is missing")
    phash = ""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            abnormal, abnormal_detail = inspect_opened_image(path, image)
            if abnormal:
                return Probe(path, sha256, "", "", "", abnormal, abnormal_detail)
            if need_phash:
                assert phash_from_image is not None
                try:
                    phash = normalize_hash(phash_from_image(image))
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
                    return Probe(path, sha256, "", "phash_error", str(error))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        message = str(error)
        issue = "truncated" if "truncated" in message.lower() else "decode_error"
        return Probe(path, sha256, "", issue, message)
    return Probe(path, sha256, phash, "", "")


def iter_probes(
    images: list[Path],
    probe: Callable[[Path], Probe],
    workers: int,
) -> Iterator[Probe]:
    """Yield probes in input order. Workers > 1 only parallelize the probe."""
    if workers <= 1 or len(images) <= 1:
        for path in images:
            yield probe(path)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(images), PROBE_CHUNK):
            yield from pool.map(probe, images[start : start + PROBE_CHUNK])


def validate_image(path: Path) -> str | None:
    """Return an error string when the image cannot fully decode, else None."""
    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        return str(error)
    return None


def inspect_opened_image(path: Path, image: Image.Image) -> tuple[str, str]:
    """Return ``(issue, detail)`` for a decoded image that should not be imported."""
    width, height = image.size
    if width <= 0 or height <= 0:
        return "empty_size", f"{width}x{height}"
    expected = SUFFIX_FORMAT.get(path.suffix.lower())
    if expected and image.format and image.format != expected:
        return "format_mismatch", f"suffix={path.suffix.lower()} format={image.format}"
    frames = getattr(image, "n_frames", 1) or 1
    if frames > 1:
        return "animated", str(frames)
    orientation = None
    try:
        orientation = image.getexif().get(EXIF_ORIENTATION)
    except (OSError, ValueError, AttributeError, SyntaxError):
        orientation = None
    if orientation not in (None, 1):
        return "exif_orientation", str(orientation)
    return "", ""


def inspect_image(path: Path) -> tuple[str, str]:
    """Open ``path`` and inspect it for import-blocking abnormalities."""
    with Image.open(path) as image:
        image.load()
        return inspect_opened_image(path, image)


def build_hash_indexes(
    ids: list[object],
    sha256s: list[object],
    phashes: list[object],
    filepaths: list[object],
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]], int, int]:
    """Return sha256/phash indexes and counts of samples missing each field."""
    by_sha: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_phash: dict[str, list[tuple[str, str]]] = defaultdict(list)
    missing_sha256 = 0
    missing_phash = 0
    for sample_id, digest, phash, filepath in zip(ids, sha256s, phashes, filepaths, strict=True):
        sid = str(sample_id)
        path = str(filepath or "")
        sha = normalize_hash(digest)
        pha = normalize_hash(phash)
        if not sha:
            missing_sha256 += 1
        else:
            by_sha[sha].append((sid, path))
        if not pha:
            missing_phash += 1
        else:
            by_phash[pha].append((sid, path))
    return by_sha, by_phash, missing_sha256, missing_phash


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
    }


def classify_against_dataset(
    sha256: str,
    phash: str,
    by_sha: dict[str, list[tuple[str, str]]],
    by_phash: dict[str, list[tuple[str, str]]],
    *,
    match_dataset: bool,
    phash_index: PhashIndex | None = None,
) -> tuple[str, list[tuple[str, str]], str]:
    """Return status, hits, and detail for dataset matching."""
    if not match_dataset:
        return STATUS_NEW, [], ""
    exact_hits = by_sha.get(sha256, [])
    if exact_hits:
        detail = "ambiguous_sha256" if len(exact_hits) > 1 else ""
        return STATUS_EXACT, exact_hits, detail
    if phash:
        if phash_index is not None:
            near_hits = phash_index.hits(phash)
        else:
            near_hits = by_phash.get(phash, [])
        if near_hits:
            detail = "ambiguous_phash" if len(near_hits) > 1 else ""
            return STATUS_NEAR, near_hits, detail
    return STATUS_NEW, [], ""


def classify_image(
    path: Path,
    sha256: str,
    phash: str,
    by_sha: dict[str, list[tuple[str, str]]],
    by_phash: dict[str, list[tuple[str, str]]],
    out_dir: Path,
    *,
    rename_by_hash: bool,
    match_dataset: bool,
    phash_index: PhashIndex | None = None,
) -> dict[str, str]:
    """Classify one validated image against the dataset indexes."""
    status, hits, detail = classify_against_dataset(
        sha256,
        phash,
        by_sha,
        by_phash,
        match_dataset=match_dataset,
        phash_index=phash_index,
    )
    canonical = hash_filename(sha256, path) if sha256 else ""
    out_path = destination_for(
        out_dir, path, status, rename_by_hash=rename_by_hash, sha256=sha256
    )
    return empty_row(
        path,
        status=status,
        sha256=sha256,
        phash=phash,
        sample_ids=",".join(item[0] for item in hits),
        sample_filepaths=",".join(item[1] for item in hits),
        out_filepath=str(out_path),
        canonical_sha256_name=canonical,
        issue=detail if detail in {"ambiguous_sha256", "ambiguous_phash"} else "",
        detail=detail,
    )


def row_for_abnormal(
    probe: Probe,
    out_dir: Path,
    *,
    rename_by_hash: bool,
) -> dict[str, str]:
    """Build the abnormal CSV row for a decoded image that should be reviewed."""
    canonical = hash_filename(probe.sha256, probe.path) if probe.sha256 else ""
    out_path = destination_for(
        out_dir,
        probe.path,
        STATUS_ABNORMAL,
        rename_by_hash=rename_by_hash,
        sha256=probe.sha256,
    )
    return empty_row(
        probe.path,
        status=STATUS_ABNORMAL,
        sha256=probe.sha256,
        out_filepath=str(out_path),
        canonical_sha256_name=canonical,
        issue=probe.abnormal,
        detail=probe.abnormal_detail,
    )


def row_for_probe_issue(
    probe: Probe,
    out_dir: Path,
    *,
    rename_by_hash: bool,
) -> dict[str, str]:
    """Build the corrupt CSV row for a failed probe."""
    if probe.issue == "read_error":
        return empty_row(
            probe.path,
            status=STATUS_CORRUPT,
            issue="read_error",
            detail=probe.detail,
        )
    canonical = hash_filename(probe.sha256, probe.path) if probe.sha256 else ""
    out_path = destination_for(
        out_dir,
        probe.path,
        STATUS_CORRUPT,
        rename_by_hash=rename_by_hash,
        sha256=probe.sha256,
    )
    return empty_row(
        probe.path,
        status=STATUS_CORRUPT,
        sha256=probe.sha256,
        out_filepath=str(out_path),
        canonical_sha256_name=canonical,
        issue=probe.issue,
        detail=probe.detail,
    )


def hash_and_classify(
    images: list[Path],
    by_sha: dict[str, list[tuple[str, str]]],
    by_phash: dict[str, list[tuple[str, str]]],
    out_dir: Path,
    compute_sha256,
    compute_phash,
    *,
    rename_by_hash: bool = True,
    match_dataset: bool = True,
    hamming_max: int | None = None,
    phash_index: PhashIndex | None = None,
    workers: int = 1,
    builtin_io: bool = False,
    phash_from_image: Callable | None = None,
) -> list[dict[str, str]]:
    """Validate, hash, detect batch dups, then optionally classify against the dataset.

    Reading, SHA-256, and decode run on ``workers`` threads. Classification stays
    on the calling thread in the given image order. When ``hamming_max`` is set,
    images are walked in that order. After an exact sha256 duplicate is removed,
    a later image whose pHash is within that distance of an already kept image is
    ``batch_near``. The kept image is the earliest one, not a connected-component
    representative. ``builtin_io`` reads each file once and hashes those bytes.
    """
    rows: list[dict[str, str]] = []
    seen_sha256: dict[str, Path] = {}
    keeper_index = PhashIndex(hamming_max) if hamming_max is not None else None
    need_phash = match_dataset or hamming_max is not None
    worker_count = max(1, workers)
    if builtin_io:
        probe = partial(probe_builtin, phash_from_image=phash_from_image, need_phash=need_phash)
    else:
        probe = partial(
            probe_with_callables,
            compute_sha256=compute_sha256,
            compute_phash=compute_phash,
            need_phash=need_phash,
        )
    logger.info("Hashing %d images with %d workers", len(images), worker_count if len(images) > 1 else 1)
    for index, probe_result in enumerate(iter_probes(images, probe, worker_count), 1):
        path = probe_result.path
        sha256 = probe_result.sha256
        phash = probe_result.phash
        if probe_result.issue:
            rows.append(
                row_for_probe_issue(probe_result, out_dir, rename_by_hash=rename_by_hash)
            )
        elif probe_result.abnormal:
            rows.append(
                row_for_abnormal(probe_result, out_dir, rename_by_hash=rename_by_hash)
            )
        elif sha256 in seen_sha256:
            first = seen_sha256[sha256]
            canonical = hash_filename(sha256, path)
            out_path = destination_for(
                out_dir,
                path,
                STATUS_BATCH,
                rename_by_hash=rename_by_hash,
                sha256=sha256,
            )
            rows.append(
                empty_row(
                    path,
                    status=STATUS_BATCH,
                    sha256=sha256,
                    phash=phash,
                    out_filepath=str(out_path),
                    canonical_sha256_name=canonical,
                    issue="batch_dup",
                    detail=str(first),
                )
            )
        else:
            seen_sha256[sha256] = path
            keeper = None
            if keeper_index is not None and phash:
                keeper = keeper_index.nearest(phash)
            if isinstance(keeper, str) and keeper:
                canonical = hash_filename(sha256, path)
                out_path = destination_for(
                    out_dir,
                    path,
                    STATUS_BATCH_NEAR,
                    rename_by_hash=rename_by_hash,
                    sha256=sha256,
                )
                rows.append(
                    empty_row(
                        path,
                        status=STATUS_BATCH_NEAR,
                        sha256=sha256,
                        phash=phash,
                        out_filepath=str(out_path),
                        canonical_sha256_name=canonical,
                        issue="batch_near",
                        detail=keeper,
                    )
                )
            else:
                if keeper_index is not None and phash:
                    keeper_index.add(phash, str(path))
                rows.append(
                    classify_image(
                        path,
                        sha256,
                        phash,
                        by_sha,
                        by_phash,
                        out_dir,
                        rename_by_hash=rename_by_hash,
                        match_dataset=match_dataset,
                        phash_index=phash_index,
                    )
                )
        if index % 1000 == 0:
            logger.info("Hashed images %d/%d", index, len(images))
    return rows


def plan_materialize(
    rows: list[dict[str, str]],
    *,
    save_dupes: bool = False,
    out_dir: Path | None = None,
) -> tuple[list[tuple[Path, Path]], list[dict[str, str]], int, int]:
    """Mark dest collisions on rows; return copies still to write.

    Duplicate statuses stay in the CSV with their planned ``out_filepath`` and
    are left off the copy list unless ``save_dupes`` is set. Corrupt files are
    also queued for ``out_dir/abnormal`` when ``out_dir`` is set. Returns
    ``(to_write, rows, skipped_dest, skipped_dupes)``.
    """
    to_write: list[tuple[Path, Path]] = []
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
        dest_taken = dest.exists() or dest.is_symlink()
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
        if row["status"] == STATUS_CORRUPT and out_dir is not None:
            abnormal_dest = out_dir / STATUS_ABNORMAL / dest.name
            if abnormal_dest.exists() or abnormal_dest.is_symlink():
                skipped_dest += 1
            else:
                to_write.append((source, abnormal_dest))
    return to_write, rows, skipped_dest, skipped_dupes


def apply_materialize(to_write: list[tuple[Path, Path]]) -> int:
    """Copy sources to destinations. Returns number written."""
    written = 0
    for source, dest in to_write:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            continue
        shutil.copy2(source, dest)
        written += 1
    return written


def write_report(dataset_name: str, rows: list[dict[str, str]]) -> Path:
    safe_name = re.sub(r"[^\w.-]", "_", dataset_name)
    output = Path.cwd() / "tmp" / f"check_image_dupes_{safe_name}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return output


def count_status(rows: list[dict[str, str]], status: str) -> int:
    return sum(1 for row in rows if row["status"] == status)


def run(args: argparse.Namespace, fo=None, compute_sha256=None, compute_phash=None) -> int:
    images_dir = args.images_dir.expanduser().resolve(strict=True)
    if not images_dir.is_dir():
        raise ValueError(f"Not a directory: {images_dir}")
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"out-dir is not a directory: {out_dir}")

    match_dataset = bool(args.dataset)
    missing_sha256 = 0
    missing_phash = 0
    by_sha: dict[str, list[tuple[str, str]]] = {}
    by_phash: dict[str, list[tuple[str, str]]] = {}

    if match_dataset:
        if fo is None:
            raise ValueError("FiftyOne is required when --dataset is set")
        if not fo.dataset_exists(args.dataset):
            raise ValueError(f"Dataset does not exist: {args.dataset}")
        dataset = fo.load_dataset(args.dataset)
        schema = dataset.get_field_schema()
        if "sha256" not in schema or "phash" not in schema:
            raise ValueError("Dataset missing sha256/phash; import with scripts/import_images.py")
        ids, sha256s, phashes, filepaths = dataset.values(
            ["id", "sha256", "phash", "filepath"]
        )
        by_sha, by_phash, missing_sha256, missing_phash = build_hash_indexes(
            ids, sha256s, phashes, filepaths
        )

    dataset_phash_index = None
    if match_dataset and args.hamming_max is not None and args.hamming_max > 0:
        dataset_phash_index = PhashIndex(args.hamming_max)
        for digest, samples in by_phash.items():
            for sample in samples:
                dataset_phash_index.add(digest, sample)

    need_phash = match_dataset or args.hamming_max is not None
    sha_was_default = compute_sha256 is None
    phash_was_default = compute_phash is None
    phash_from_image = None
    if compute_sha256 is None:
        compute_sha256 = compute_sha256_hex
    if need_phash and compute_phash is None:
        compute_phash = compute_phash_hex
        phash_from_image = phash_hex_from_image
    if compute_phash is None:
        compute_phash = lambda _path: ""
    builtin_io = sha_was_default and (not need_phash or phash_was_default)

    images = list_images(images_dir, args.recursive, args.suffixes)
    non_images = list_non_images(images_dir, args.recursive)
    rows = hash_and_classify(
        images,
        by_sha,
        by_phash,
        out_dir,
        compute_sha256,
        compute_phash,
        rename_by_hash=args.rename_by_hash,
        match_dataset=match_dataset,
        hamming_max=args.hamming_max,
        phash_index=dataset_phash_index,
        workers=args.workers,
        builtin_io=builtin_io,
        phash_from_image=phash_from_image,
    )
    rows.extend(
        rows_for_non_images(
            non_images,
            out_dir,
            compute_sha256,
            rename_by_hash=args.rename_by_hash,
        )
    )
    to_write, rows, skipped_dest, skipped_dupes = plan_materialize(
        rows, save_dupes=args.save_dupes, out_dir=out_dir
    )
    report_name = args.dataset if match_dataset else FOLDER_REPORT_NAME
    report = write_report(report_name, rows)

    print(f"mode={'dry-run' if args.dry_run else 'write'}")
    print(f"dataset={args.dataset or 'none'}")
    print(f"hamming_max={'off' if args.hamming_max is None else args.hamming_max}")
    print(f"save_dupes={'on' if args.save_dupes else 'off'}")
    print(f"workers={args.workers}")
    print(f"scanned={len(images)}")
    print(f"non_image={len(non_images)}")
    print(f"new={count_status(rows, STATUS_NEW)}")
    print(f"exact_dup={count_status(rows, STATUS_EXACT)}")
    print(f"near_dup={count_status(rows, STATUS_NEAR)}")
    print(f"batch_dup={count_status(rows, STATUS_BATCH)}")
    print(f"batch_near={count_status(rows, STATUS_BATCH_NEAR)}")
    print(f"corrupt={count_status(rows, STATUS_CORRUPT)}")
    print(f"abnormal={count_status(rows, STATUS_ABNORMAL)}")
    if match_dataset:
        print(f"missing_sha256={missing_sha256}")
        print(f"missing_phash={missing_phash}")
    print(f"planned_writes={len(to_write)}")
    print(f"skipped_dest_exists={skipped_dest}")
    print(f"skipped_dup_copies={skipped_dupes}")
    print(f"csv_path={report}")
    if args.dry_run:
        print("written=0")
    else:
        written = apply_materialize(to_write)
        print(f"written={written}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        if args.dataset:
            import fiftyone as fo

            return run(args, fo)
        return run(args, fo=None)
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
