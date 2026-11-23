"""Split files in a directory into fixed-size groups."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


def nonempty_path(value: str) -> Path:
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("must not be empty")
    return Path(stripped)


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=nonempty_path, help="待划分目录，只处理这一层的文件")
    parser.add_argument("--out", required=True, type=nonempty_path, help="输出根目录，组目录建在这里")
    parser.add_argument("--size", type=positive_int, default=5000, help="每组文件数，默认 5000")
    parser.add_argument("--dry-run", action="store_true", help="只打印分组，不移动文件")
    return parser.parse_args(argv)


def require_dir(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"{label} is not a directory: {resolved}")
    return resolved


def list_files(src: Path) -> list[Path]:
    return sorted(
        (path for path in src.iterdir() if not path.is_dir()),
        key=lambda path: path.name,
    )


def chunk_files(files: list[Path], size: int) -> list[list[Path]]:
    return [files[start : start + size] for start in range(0, len(files), size)]


def group_width(group_count: int) -> int:
    if group_count <= 0:
        return 2
    return max(2, len(str(group_count - 1)))


def group_name(index: int, width: int) -> str:
    return f"group_{index:0{width}d}"


def group_dirs(out_dir: Path, group_count: int) -> list[Path]:
    width = group_width(group_count)
    return [out_dir / group_name(index, width) for index in range(group_count)]


def ensure_groups_available(directories: list[Path]) -> None:
    for directory in directories:
        if not directory.exists():
            continue
        if not directory.is_dir():
            raise ValueError(f"group path is not a directory: {directory}")
        if any(directory.iterdir()):
            raise ValueError(f"group directory is not empty: {directory}")


def move_groups(groups: list[list[Path]], directories: list[Path]) -> None:
    for files, directory in zip(groups, directories, strict=True):
        directory.mkdir(parents=True, exist_ok=True)
        for source in files:
            dest = directory / source.name
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"destination exists: {dest}")
            shutil.move(str(source), str(dest))


def run(args: argparse.Namespace) -> int:
    src = require_dir(args.src, "src")
    out_dir = args.out.expanduser().resolve()
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"out is not a directory: {out_dir}")

    files = list_files(src)
    groups = chunk_files(files, args.size)
    directories = group_dirs(out_dir, len(groups))
    ensure_groups_available(directories)
    width = group_width(len(groups))

    print(f"mode={'dry-run' if args.dry_run else 'move'}")
    print(f"src={src}")
    print(f"out={out_dir}")
    print(f"files={len(files)}")
    print(f"size={args.size}")
    print(f"groups={len(groups)}")
    for index, chunk in enumerate(groups):
        print(f"{group_name(index, width)}: {len(chunk)}")

    if args.dry_run or not groups:
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    move_groups(groups, directories)
    return 0


def main(argv: list[str] | None = None) -> int:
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
