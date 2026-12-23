"""文件扫描与输出路径工具。"""

from __future__ import annotations

import shutil
from pathlib import Path


def list_files(root: Path, recursive: bool) -> list[Path]:
    paths = root.rglob("*") if recursive else root.iterdir()
    return sorted(path for path in paths if path.is_file())


def next_available_path(dest: Path, reserved: set[Path]) -> Path:
    """Return an unused path by appending a number before the extension."""
    candidate = dest
    index = 2
    while candidate in reserved or candidate.exists() or candidate.is_symlink():
        candidate = dest.with_name(f"{dest.stem}-{index}{dest.suffix}")
        index += 1
    return candidate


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
