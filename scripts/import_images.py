"""Import images from one directory into FiftyOne.

Creates a persistent dataset if needed and appends images whose resolved
filepath is not already present. New samples store sha256, phash, and
image metadata. Does not read labels. Existing samples are skipped entirely.
Only the given directory is scanned unless --recursive is set.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from data_management.image_import import run_images
from data_management.yolo_import import nonempty, tag_list

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=nonempty)
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--sample-tags", required=True, type=tag_list)
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Import images in subdirectories. Directory symlinks are not followed.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        images_dir = args.images_dir.expanduser().resolve(strict=True)
        if not images_dir.is_dir():
            raise ValueError(f"Not a directory: {images_dir}")
        return run_images(
            args.dataset,
            images_dir,
            args.sample_tags,
            args.dry_run,
            recursive=args.recursive,
        )
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
