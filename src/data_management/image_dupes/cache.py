"""Reuse previously computed image hashes across duplicate checks."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from data_management.image_dupes.probe import Probe

logger = logging.getLogger(__name__)

HASH_CACHE_NAME = "hashes.csv"
HASH_CACHE_COLUMNS = (
    "filepath",
    "filename",
    "size",
    "mtime_ns",
    "sha256",
    "phash",
    "issue",
    "detail",
    "abnormal",
    "abnormal_detail",
    "uniform_color_ratio",
    "uniform_color_threshold",
)


@dataclass(frozen=True)
class HashRecord:
    filepath: str
    filename: str
    size: int
    mtime_ns: int
    sha256: str
    phash: str
    issue: str
    detail: str
    abnormal: str
    abnormal_detail: str
    uniform_color_ratio: str
    uniform_color_threshold: str

    def to_row(self) -> dict[str, str]:
        return {
            "filepath": self.filepath,
            "filename": self.filename,
            "size": str(self.size),
            "mtime_ns": str(self.mtime_ns),
            "sha256": self.sha256,
            "phash": self.phash,
            "issue": self.issue,
            "detail": self.detail,
            "abnormal": self.abnormal,
            "abnormal_detail": self.abnormal_detail,
            "uniform_color_ratio": self.uniform_color_ratio,
            "uniform_color_threshold": self.uniform_color_threshold,
        }


def cache_paths(images_dir: Path, out_dir: Path) -> list[Path]:
    """Return hash-cache files to read, most specific first."""
    paths = [out_dir / HASH_CACHE_NAME, images_dir / HASH_CACHE_NAME]
    parent_cache = images_dir.parent / HASH_CACHE_NAME
    if parent_cache not in paths:
        paths.append(parent_cache)
    return paths


def _parse_record(row: dict[str, str]) -> HashRecord | None:
    filepath = (row.get("filepath") or "").strip()
    filename = (row.get("filename") or Path(filepath).name).strip()
    if not filepath or not filename:
        return None
    try:
        size = int(row.get("size") or "")
        mtime_ns = int(row.get("mtime_ns") or "")
    except ValueError:
        return None
    return HashRecord(
        filepath=filepath,
        filename=filename,
        size=size,
        mtime_ns=mtime_ns,
        sha256=(row.get("sha256") or "").strip(),
        phash=(row.get("phash") or "").strip(),
        issue=(row.get("issue") or "").strip(),
        detail=(row.get("detail") or "").strip(),
        abnormal=(row.get("abnormal") or "").strip(),
        abnormal_detail=(row.get("abnormal_detail") or "").strip(),
        uniform_color_ratio=(row.get("uniform_color_ratio") or "").strip(),
        uniform_color_threshold=(row.get("uniform_color_threshold") or "").strip(),
    )


class HashCache:
    def __init__(self) -> None:
        self.by_path: dict[str, HashRecord] = {}
        self.by_name: dict[str, list[HashRecord]] = defaultdict(list)

    def add(self, record: HashRecord) -> None:
        if record.filepath in self.by_path:
            return
        self.by_path[record.filepath] = record
        self.by_name[record.filename].append(record)

    def lookup(self, path: Path, *, need_phash: bool, threshold: float) -> Probe | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        record = self._match(path, stat.st_size, stat.st_mtime_ns, threshold)
        if record is None:
            return None
        if record.issue == "read_error":
            return None
        if (
            need_phash
            and not record.phash
            and not record.issue
            and not record.abnormal
        ):
            return None
        ratio = None
        if record.uniform_color_ratio:
            try:
                ratio = float(record.uniform_color_ratio)
            except ValueError:
                ratio = None
        return Probe(
            path,
            record.sha256,
            record.phash,
            record.issue,
            record.detail,
            record.abnormal,
            record.abnormal_detail,
            ratio,
        )

    def _match(
        self, path: Path, size: int, mtime_ns: int, threshold: float,
    ) -> HashRecord | None:
        threshold_text = f"{threshold:.6f}"
        for key in (str(path), str(path.resolve())):
            record = self.by_path.get(key)
            if record is not None and _same_file(record, size, mtime_ns, threshold_text):
                return record
        candidates = [
            record
            for record in self.by_name.get(path.name, [])
            if _same_file(record, size, mtime_ns, threshold_text)
        ]
        identities = {
            (record.sha256, record.phash, record.issue, record.abnormal)
            for record in candidates
        }
        if len(identities) == 1:
            return candidates[0]
        return None


def _same_file(record: HashRecord, size: int, mtime_ns: int, threshold_text: str) -> bool:
    return (
        record.size == size
        and record.mtime_ns == mtime_ns
        and record.uniform_color_threshold == threshold_text
    )


def load_hash_cache(paths: list[Path]) -> HashCache:
    cache = HashCache()
    for path in paths:
        if not path.is_file():
            continue
        loaded = 0
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                record = _parse_record(row)
                if record is None:
                    continue
                cache.add(record)
                loaded += 1
        logger.info("Loaded %d hash cache rows from %s", loaded, path)
    return cache


def record_for_path(
    path: Path, probe: Probe, threshold: float,
) -> HashRecord | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    ratio = ""
    if probe.uniform_color_ratio is not None:
        ratio = f"{probe.uniform_color_ratio:.6f}"
    return HashRecord(
        filepath=str(path),
        filename=path.name,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        sha256=probe.sha256,
        phash=probe.phash,
        issue=probe.issue,
        detail=probe.detail,
        abnormal=probe.abnormal,
        abnormal_detail=probe.abnormal_detail,
        uniform_color_ratio=ratio,
        uniform_color_threshold=f"{threshold:.6f}",
    )


def write_hash_cache(path: Path, records: list[HashRecord]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HASH_CACHE_COLUMNS)
        writer.writeheader()
        writer.writerows(record.to_row() for record in records)
    return path


def records_from_probes(
    probes: list[Probe], threshold: float,
) -> list[HashRecord]:
    records: list[HashRecord] = []
    seen: set[str] = set()
    for probe in probes:
        record = record_for_path(probe.path, probe, threshold)
        if record is None or record.filepath in seen:
            continue
        seen.add(record.filepath)
        records.append(record)
    return records


def add_materialized_records(
    records: list[HashRecord],
    probes: list[Probe],
    rows: list[dict[str, str]],
    threshold: float,
) -> list[HashRecord]:
    """Append cache rows for copied outputs that now exist on disk."""
    by_source = {str(probe.path): probe for probe in probes}
    seen = {record.filepath for record in records}
    extra: list[HashRecord] = []
    for row in rows:
        probe = by_source.get(row.get("filepath", ""))
        dest_text = row.get("out_filepath") or ""
        if probe is None or not dest_text:
            continue
        dest = Path(dest_text)
        if not dest.is_file() or str(dest) in seen:
            continue
        record = record_for_path(dest, probe, threshold)
        if record is None:
            continue
        seen.add(record.filepath)
        extra.append(record)
        abnormal_dest = dest.parent.parent / "abnormal" / dest.name
        if row.get("status") == "corrupt" and abnormal_dest.is_file() and str(abnormal_dest) not in seen:
            abnormal_record = record_for_path(abnormal_dest, probe, threshold)
            if abnormal_record is not None:
                seen.add(abnormal_record.filepath)
                extra.append(abnormal_record)
    return [*records, *extra]
