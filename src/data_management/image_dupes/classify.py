"""Classify probes in input order against the batch and optional dataset."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from data_management.utils.phash import PhashIndex, normalize_hash

from .output import (
    STATUS_ABNORMAL, STATUS_BATCH, STATUS_BATCH_NEAR, STATUS_CORRUPT,
    STATUS_EXACT, STATUS_NEAR, STATUS_NEW, empty_row, make_row,
)
from .probe import Probe

logger = logging.getLogger(__name__)
HashIndex = dict[str, list[tuple[str, str]]]


@dataclass
class DatasetIndex:
    by_sha: HashIndex = field(default_factory=dict)
    by_phash: HashIndex = field(default_factory=dict)
    missing_sha256: int = 0
    missing_phash: int = 0
    phash_index: PhashIndex | None = None


def load_dataset_index(fo, name: str, hamming_max: int | None) -> DatasetIndex | None:
    if not name:
        return None
    if fo is None:
        raise ValueError("FiftyOne is required when --dataset is set")
    if not fo.dataset_exists(name):
        raise ValueError(f"Dataset does not exist: {name}")
    dataset = fo.load_dataset(name)
    schema = dataset.get_field_schema()
    if "sha256" not in schema or "phash" not in schema:
        raise ValueError("Dataset missing sha256/phash; import with scripts/import_images.py")
    values = dataset.values(["id", "sha256", "phash", "filepath"])
    index = DatasetIndex(*build_hash_indexes(*values))
    if hamming_max is not None and hamming_max > 0:
        index.phash_index = PhashIndex(hamming_max)
        for digest, samples in index.by_phash.items():
            for sample in samples:
                index.phash_index.add(digest, sample)
    return index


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
    return make_row(
        path, out_dir, status, sha256, rename_by_hash, phash=phash,
        sample_ids=",".join(item[0] for item in hits),
        sample_filepaths=",".join(item[1] for item in hits),
        issue=detail, detail=detail,
    )


@dataclass(frozen=True)
class CheckOptions:
    out_dir: Path
    rename_by_hash: bool = True
    hamming_max: int | None = None


class BatchClassifier:
    def __init__(self, options: CheckOptions, dataset: DatasetIndex | None):
        self.options = options
        self.dataset = dataset
        self.seen: dict[str, Path] = {}
        radius = options.hamming_max
        self.keepers = PhashIndex(radius) if radius is not None else None

    def classify(self, probe: Probe) -> dict[str, str]:
        path, sha, phash = probe.path, probe.sha256, probe.phash
        out, rename = self.options.out_dir, self.options.rename_by_hash
        if probe.issue == "read_error":
            return empty_row(path, status=STATUS_CORRUPT, issue=probe.issue, detail=probe.detail)
        if probe.issue:
            return make_row(path, out, STATUS_CORRUPT, sha, rename,
                            issue=probe.issue, detail=probe.detail)
        if probe.abnormal:
            return make_row(path, out, STATUS_ABNORMAL, sha, rename,
                            issue=probe.abnormal, detail=probe.abnormal_detail)
        if sha in self.seen:
            return make_row(path, out, STATUS_BATCH, sha, rename, phash=phash,
                            issue=STATUS_BATCH, detail=str(self.seen[sha]))

        # Exact matches include earlier near duplicates. Only keepers seed near matches.
        self.seen[sha] = path
        if self.keepers is not None and phash:
            keeper = self.keepers.nearest(phash)
            if isinstance(keeper, str) and keeper:
                return make_row(path, out, STATUS_BATCH_NEAR, sha, rename, phash=phash,
                                issue=STATUS_BATCH_NEAR, detail=keeper)
            self.keepers.add(phash, str(path))
        if self.dataset is None:
            return make_row(path, out, STATUS_NEW, sha, rename, phash=phash)
        return classify_image(
            path, sha, phash, self.dataset.by_sha, self.dataset.by_phash, out,
            rename_by_hash=rename, match_dataset=True, phash_index=self.dataset.phash_index,
        )


def classify_images(
    probes: Iterable[Probe], options: CheckOptions, dataset: DatasetIndex | None, total: int,
) -> list[dict[str, str]]:
    batch = BatchClassifier(options, dataset)
    rows = []
    for index, probe in enumerate(probes, 1):
        row = batch.classify(probe)
        if probe.uniform_color_ratio is not None:
            row["uniform_color_ratio"] = f"{probe.uniform_color_ratio:.6f}"
        rows.append(row)
        if index % 1000 == 0 or index == total:
            logger.info("Classified images %d/%d", index, total)
    return rows
