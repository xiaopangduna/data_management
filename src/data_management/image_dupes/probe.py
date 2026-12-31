"""Inspect images concurrently while preserving input order."""

from __future__ import annotations

import hashlib
import io
import logging
from functools import partial
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from data_management.utils.files import list_files
from data_management.utils.phash import normalize_hash

logger = logging.getLogger(__name__)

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
DEFAULT_UNIFORM_THRESHOLD = 0.95
PROBE_CHUNK = 256
HASH_LOG_INTERVAL = 1000

IMAGE_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


def scan_files(root: Path, recursive: bool) -> tuple[list[Path], list[Path]]:
    images, others = [], []
    for path in list_files(root, recursive):
        if path.suffix.lower() in SUFFIX_FORMAT:
            images.append(path)
        else:
            others.append(path)
    return images, others


class Probe(NamedTuple):
    """Hashes for one image, or a corrupt/abnormal outcome before classification."""

    path: Path
    sha256: str
    phash: str
    issue: str
    detail: str
    abnormal: str = ""
    abnormal_detail: str = ""
    uniform_color_ratio: float | None = None


def uniform_color_ratio(image: Image.Image) -> float:
    """Estimate the median RGB on a grid, then test every thumbnail pixel."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    small = cv2.resize(np.asarray(rgb), (120, 80), interpolation=cv2.INTER_AREA)
    samples = small[::4, ::4].reshape(-1, 3)
    middle = len(samples) // 2
    color = np.partition(samples, middle, axis=0)[middle].astype(int)
    mask = cv2.inRange(small, tuple(map(int, color - 6)), tuple(map(int, color + 6)))
    return cv2.countNonZero(mask) / mask.size


def inspect_opened_image(
    path: Path, image: Image.Image, threshold: float,
) -> tuple[str, str, float | None]:
    """Return ``(issue, detail, uniform_color_ratio)`` for a decoded image that should not be imported."""
    width, height = image.size
    if width <= 0 or height <= 0:
        return "empty_size", f"{width}x{height}", None
    expected = SUFFIX_FORMAT.get(path.suffix.lower())
    if expected and image.format and image.format != expected:
        return "format_mismatch", f"suffix={path.suffix.lower()} format={image.format}", None
    frames = getattr(image, "n_frames", 1) or 1
    if frames > 1:
        return "animated", str(frames), None
    orientation = None
    try:
        orientation = image.getexif().get(EXIF_ORIENTATION)
    except (OSError, ValueError, AttributeError, SyntaxError):
        orientation = None
    if orientation not in (None, 1):
        return "exif_orientation", str(orientation), None
    ratio = uniform_color_ratio(image)
    if ratio >= threshold:
        return "near_solid_color", f"ratio={ratio:.6f}", ratio
    return "", "", ratio


def probe_image(
    path: Path, *, need_phash: bool, threshold: float,
    compute_sha256: Callable[[Path], str] | None = None,
    compute_phash: Callable[[Path], str] | None = None,
    phash_from_image: Callable[[Image.Image], str] | None = None,
) -> Probe:
    """Reuse file bytes for decoding unless a path-based SHA function is supplied."""
    source: Path | io.BytesIO = path
    try:
        if compute_sha256 is None:
            data = path.read_bytes()
            sha256 = hashlib.sha256(data).hexdigest()
            source = io.BytesIO(data)
        else:
            sha256 = normalize_hash(compute_sha256(path))
    except OSError as error:
        return Probe(path, "", "", "read_error", str(error))

    if need_phash and compute_phash is None and phash_from_image is None:
        raise ValueError("pHash is required but phash_from_image is missing")
    phash = ""
    try:
        with Image.open(source) as image:
            image.load()
            abnormal, detail, ratio = inspect_opened_image(path, image, threshold)
            if abnormal:
                return Probe(path, sha256, "", "", "", abnormal, detail, ratio)
            if need_phash:
                try:
                    if compute_phash is not None:
                        phash = normalize_hash(compute_phash(path))
                    else:
                        assert phash_from_image is not None
                        phash = normalize_hash(phash_from_image(image))
                except IMAGE_ERRORS as error:
                    return Probe(path, sha256, "", "phash_error", str(error))
    except IMAGE_ERRORS as error:
        message = str(error)
        issue = "truncated" if "truncated" in message.lower() else "decode_error"
        return Probe(path, sha256, "", issue, message)
    return Probe(path, sha256, phash, "", "", uniform_color_ratio=ratio)


def probe_files(
    images: list[Path], *, workers: int, need_phash: bool, threshold: float,
    compute_sha256=None, compute_phash=None, phash_from_image=None,
) -> Iterator[Probe]:
    probe = partial(
        probe_image, need_phash=need_phash, threshold=threshold,
        compute_sha256=compute_sha256, compute_phash=compute_phash,
        phash_from_image=phash_from_image,
    )
    workers = max(1, workers)
    logger.info("Hashing %d images with %d workers", len(images), workers if len(images) > 1 else 1)
    return iter_probes(images, probe, workers)


def iter_probes(
    images: list[Path],
    probe: Callable[[Path], Probe],
    workers: int,
) -> Iterator[Probe]:
    """Yield probes in input order. Workers > 1 only parallelize the probe."""
    total = len(images)
    done = 0

    def report(item: Probe) -> Probe:
        nonlocal done
        done += 1
        if done % HASH_LOG_INTERVAL == 0 or done == total:
            logger.info("Hashed images %d/%d", done, total)
        return item

    if workers <= 1 or total <= 1:
        for path in images:
            yield report(probe(path))
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, total, PROBE_CHUNK):
            for item in pool.map(probe, images[start : start + PROBE_CHUNK]):
                yield report(item)
