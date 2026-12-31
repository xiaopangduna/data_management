"""从指定目录导入图片到 FiftyOne。

需要时创建持久化数据集，追加解析后的 `filepath` 尚未入库的图片。
新样本保存 `sha256`、`phash` 和图片元数据。已有样本直接跳过。
脚本只导入图片。默认只扫描当前目录，指定 `--recursive` 时扫描子目录。
文件名符合 `video_{video_sha256}_{帧号}.jpg` 时写入 `video_sha256`。
传入 `--vendor` 时，新样本写入 `vendor`。

入库前先校正图片像素方向，并移除 Orientation 标签或使其为 1。
其它 Orientation 值的新图会跳过，问题 CSV 记为 exif_orientation；预览
也执行这项检查。若后续导入 YOLO 标签，坐标须对应校正后的图片。

示例（在 data_management 目录运行）::

    uv run python scripts/import_images.py \\
      --dataset BBM08S_head \\
      --images-dir /path/to/staging/new \\
      --sample-tags head,train \\
      --dry-run

    uv run python scripts/import_images.py \\
      --dataset public_data \\
      --images-dir /path/to/staging/new \\
      --sample-tags baby_monitor \\
      --vendor bilibili \\
      --dry-run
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
    parser.add_argument(
        "--vendor",
        default=None,
        type=nonempty,
        help="Write this value to sample field vendor on newly imported images.",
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
            vendor=args.vendor,
        )
    except KeyboardInterrupt:
        logger.error("Interrupted")
        return 130
    except Exception as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
