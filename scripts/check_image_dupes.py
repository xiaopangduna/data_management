"""导入前检查目录中的图片，识别无效文件、批内重复和库内重复。

省略 `--dataset` 时只在目录内检查。先按 `sha256` 识别完全重复。
应用 `--hamming-max N`（默认 0）后，后遇到的图片与已保留图片的 pHash 汉明距离
不超过 N 时记为 `batch_near`。指定 `--dataset` 时还按 `sha256` 和
`phash` 匹配 FiftyOne 库；`--hamming-max` 将库内 pHash 匹配从完全
相同放宽到距离不超过 N。
不支持的扩展名记为 `non_image`，复制到 `--out-dir/non_image`。
可解码但有 EXIF 旋转、扩展名与格式不符、为动画、尺寸为空或近纯色的图片记为
`abnormal`。近纯色阈值由 --uniform-color-threshold 设置（默认 0.95）。报告写入 `tmp/`。正式运行会将 `new`、`corrupt`、
`abnormal` 和 `non_image` 复制到 `--out-dir`，损坏图片也会复制到
`abnormal/`。加 `--save-dupes` 时还会复制 `exact_dup`、`near_dup`、
`batch_dup` 和 `batch_near`。默认平铺并保留原文件名，同名时追加
`-2`、`-3` 等后缀。指定 `--rename-by-hash` 可使用 `{sha256}{ext}`。
脚本不修改数据集。每次运行把图片哈希写入 `--out-dir/hashes.csv`。
路径、大小、修改时间和近纯色阈值都相同的文件会复用缓存，分类仍按当次参数重算。
若 `--images-dir` 是上次输出的 `new/`，也会读取其上级目录中的 `hashes.csv`。

默认递归，可用 --no-recursive 只扫描当前目录。将 new/ 交给 import_images.py。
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
import logging
import os
from collections import Counter
from pathlib import Path

from data_management.image_dupes.cache import (
    HASH_CACHE_NAME,
    add_materialized_records,
    cache_paths,
    load_hash_cache,
    records_from_probes,
    write_hash_cache,
)
from data_management.image_dupes.classify import (
    CheckOptions, DatasetIndex, build_hash_indexes as build_hash_indexes,
    classify_image as classify_image, classify_images, load_dataset_index,
)
from data_management.image_dupes.output import (
    REPORT_STATUSES, destination_for as destination_for, empty_row as empty_row,
    plan_materialize, rows_for_non_images, write_report,
)
from data_management.image_dupes.probe import (
    DEFAULT_UNIFORM_THRESHOLD, Probe, probe_files, scan_files,
)
from data_management.media_hash import compute_phash_hex, compute_sha256_hex, phash_hex_from_image
from data_management.utils.files import apply_materialize
from data_management.utils.phash import PHASH_BITS, PhashIndex

logger = logging.getLogger(__name__)

DEFAULT_WORKERS = min(8, os.cpu_count() or 1)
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
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scan subdirectories (default: on). Use --no-recursive for top level only.",
    )
    parser.add_argument(
        "--rename-by-hash",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use {sha256}{ext} instead of the original filename.",
    )
    parser.add_argument(
        "--hamming-max",
        default=0,
        type=nonnegative_int,
        help=(
            "Max pHash Hamming distance (0..64). Folder mode: a later image within "
            "this distance of an already kept image is batch_near. With --dataset, "
            "pHash hits use the same radius. Default: 0 (identical pHash only)."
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
    parser.add_argument(
        "--uniform-color-threshold", type=float, default=DEFAULT_UNIFORM_THRESHOLD,
        help="Flag near-solid images at or above this RGB coverage (0, 1], default 0.80.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Write CSV only; do not write media.")
    args = parser.parse_args(argv)
    if not 0 < args.uniform_color_threshold <= 1:
        parser.error("--uniform-color-threshold must be in (0, 1]")
    return args


# Compatibility entry points for callers importing the script directly.
def list_images(root: Path, recursive: bool) -> list[Path]:
    return scan_files(root, recursive)[0]


def list_non_images(root: Path, recursive: bool) -> list[Path]:
    return scan_files(root, recursive)[1]


def probe_images(
    images: list[Path],
    images_dir: Path,
    out_dir: Path,
    *,
    workers: int,
    need_phash: bool,
    threshold: float,
    compute_sha256=None,
    compute_phash=None,
    phash_from_image=None,
) -> tuple[list[Probe], int, int]:
    """Return probes in input order, using cached hashes when files are unchanged."""
    cache = load_hash_cache(cache_paths(images_dir, out_dir))
    slots: list[Probe | None] = []
    misses: list[Path] = []
    hits = 0
    for path in images:
        cached = cache.lookup(path, need_phash=need_phash, threshold=threshold)
        if cached is None:
            slots.append(None)
            misses.append(path)
        else:
            slots.append(cached)
            hits += 1
    logger.info("Hash cache hits %d misses %d", hits, len(misses))
    probed = list(probe_files(
        misses, workers=workers, need_phash=need_phash, threshold=threshold,
        compute_sha256=compute_sha256, compute_phash=compute_phash,
        phash_from_image=phash_from_image,
    )) if misses else []
    miss_iter = iter(probed)
    probes = [item if item is not None else next(miss_iter) for item in slots]
    return probes, hits, len(misses)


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
    uniform_color_threshold: float = DEFAULT_UNIFORM_THRESHOLD,
) -> list[dict[str, str]]:
    dataset = DatasetIndex(by_sha, by_phash, phash_index=phash_index) if match_dataset else None
    options = CheckOptions(out_dir, rename_by_hash, hamming_max)
    probes = probe_files(
        images, workers=workers, need_phash=match_dataset or hamming_max is not None,
        threshold=uniform_color_threshold,
        compute_sha256=None if builtin_io else compute_sha256,
        compute_phash=None if builtin_io else compute_phash,
        phash_from_image=phash_from_image if builtin_io else None,
    )
    return classify_images(probes, options, dataset, len(images))


def run(args: argparse.Namespace, fo=None, compute_sha256=None, compute_phash=None) -> int:
    images_dir = args.images_dir.expanduser().resolve(strict=True)
    if not images_dir.is_dir():
        raise ValueError(f"Not a directory: {images_dir}")
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"out-dir is not a directory: {out_dir}")

    dataset = load_dataset_index(fo, args.dataset, args.hamming_max)
    options = CheckOptions(out_dir, args.rename_by_hash, args.hamming_max)
    images, non_images = scan_files(images_dir, args.recursive)
    need_phash = dataset is not None or args.hamming_max is not None
    builtin = compute_sha256 is None and (not need_phash or compute_phash is None)
    if compute_sha256 is None:
        compute_sha256 = compute_sha256_hex
    if compute_phash is None:
        compute_phash = compute_phash_hex
    probes, cache_hits, cache_misses = probe_images(
        images, images_dir, out_dir,
        workers=args.workers, need_phash=need_phash,
        threshold=args.uniform_color_threshold,
        compute_sha256=None if builtin else compute_sha256,
        compute_phash=None if builtin else compute_phash,
        phash_from_image=phash_hex_from_image,
    )
    rows = classify_images(probes, options, dataset, len(images))
    rows.extend(rows_for_non_images(
        non_images, out_dir, compute_sha256, rename_by_hash=args.rename_by_hash,
    ))
    to_write, rows, skipped_dest, skipped_dupes = plan_materialize(
        rows, save_dupes=args.save_dupes, out_dir=out_dir,
        resolve_collisions=not args.rename_by_hash,
    )
    report = write_report(args.dataset or FOLDER_REPORT_NAME, rows)
    hash_records = records_from_probes(probes, args.uniform_color_threshold)
    counts = Counter(row["status"] for row in rows)
    print(f"mode={'dry-run' if args.dry_run else 'write'}")
    print(f"dataset={args.dataset or 'none'}")
    print(f"hamming_max={'off' if args.hamming_max is None else args.hamming_max}")
    print(f"save_dupes={'on' if args.save_dupes else 'off'}")
    print(f"workers={args.workers}")
    print(f"scanned={len(images)}")
    print(f"non_image={len(non_images)}")
    print(f"cache_hits={cache_hits}")
    print(f"cache_misses={cache_misses}")
    for status in REPORT_STATUSES:
        print(f"{status}={counts[status]}")
    if dataset is not None:
        print(f"missing_sha256={dataset.missing_sha256}")
        print(f"missing_phash={dataset.missing_phash}")
    print(f"planned_writes={len(to_write)}")
    print(f"skipped_dest_exists={skipped_dest}")
    print(f"skipped_dup_copies={skipped_dupes}")
    print(f"csv_path={report}")
    if args.dry_run:
        hash_cache = write_hash_cache(out_dir / HASH_CACHE_NAME, hash_records)
        print(f"hash_cache={hash_cache}")
        print("written=0")
    else:
        written = apply_materialize(to_write)
        hash_records = add_materialized_records(
            hash_records, probes, rows, args.uniform_color_threshold,
        )
        hash_cache = write_hash_cache(out_dir / HASH_CACHE_NAME, hash_records)
        print(f"hash_cache={hash_cache}")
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
