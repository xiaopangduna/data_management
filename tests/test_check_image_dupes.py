import csv
import hashlib
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location(
    "check_image_dupes", Path(__file__).parents[1] / "scripts/check_image_dupes.py"
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_rgb(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (8, 8), color=color)
    image.paste(tuple(255 - c for c in color), (0, 0, 4, 8))
    image.save(path)
    return path


def save_oriented(path: Path, color: tuple[int, int, int], orientation: int = 6) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (8, 16), color=color)
    exif = image.getexif()
    exif[274] = orientation
    image.save(path, format="JPEG", exif=exif)
    return path


def named_sha(path: Path) -> str:
    """Stable digests keyed by stem for classification tests."""
    return sha(path.stem.encode())


def named_phash(path: Path) -> str:
    table = {
        "new": "01" + "a" * 14,
        "exact": "ff" + "a" * 14,
        "near": "03" + "a" * 14,
        "a": "aa" + "a" * 14,
        "b": "aa" + "a" * 14,
        "dup": "05" + "a" * 14,
    }
    return table.get(path.stem, "00" + "a" * 14)


def test_cli_defaults():
    args = check.parse_args(
        ["--dataset", "demo", "--images-dir", "/images", "--out-dir", "/out"]
    )
    assert args.dataset == "demo"
    assert args.images_dir == Path("/images")
    assert args.out_dir == Path("/out")
    assert args.rename_by_hash is False
    assert args.save_dupes is False
    assert args.recursive is True
    assert args.hamming_max == 0
    assert args.workers == check.DEFAULT_WORKERS
    assert not args.dry_run
    folder_only = check.parse_args(["--images-dir", "/images", "--out-dir", "/out"])
    assert folder_only.dataset is None
    assert folder_only.hamming_max == 0
    base = ["--dataset", "demo", "--images-dir", "/images", "--out-dir", "/out"]
    assert check.parse_args(base + ["--save-dupes"]).save_dupes is True
    assert check.parse_args(base + ["--no-save-dupes"]).save_dupes is False
    assert check.parse_args(base + ["--hamming-max", "8"]).hamming_max == 8
    assert check.parse_args(base + ["--workers", "4"]).workers == 4
    with pytest.raises(SystemExit):
        check.parse_args(base + ["--workers", "0"])
    with pytest.raises(SystemExit):
        check.parse_args(base + ["--hamming-max", "-1"])
    with pytest.raises(SystemExit):
        check.parse_args(base + ["--hamming-max", "65"])
    assert check.parse_args(base + ["--no-recursive"]).recursive is False
    with pytest.raises(SystemExit):
        check.parse_args(base + ["--export-media", "symlink"])
    with pytest.raises(SystemExit):
        check.parse_args(base + ["--materialize", "new"])
    with pytest.raises(SystemExit):
        check.parse_args(base + ["--hashes", "sha256"])


def test_suffixes_option_removed():
    with pytest.raises(SystemExit):
        check.parse_args(["--images-dir", "/images", "--out-dir", "/out", "--suffixes", ".jpg"])


def test_original_names_resolve_collisions(tmp_path):
    out_dir = tmp_path / "out"
    dest = out_dir / "new" / "Photo.JPG"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"existing")
    sources = [tmp_path / part / dest.name for part in ("a", "b")]
    rows = [
        check.empty_row(source, status="new", out_filepath=str(dest))
        for source in sources
    ]
    copies, rows, skipped, _ = check.plan_materialize(rows, resolve_collisions=True)
    assert skipped == 0
    assert copies == list(zip(sources, [dest.with_name("Photo-2.JPG"), dest.with_name("Photo-3.JPG")]))
    assert [row["out_filepath"] for row in rows] == [str(path) for _, path in copies]


def test_build_indexes_and_classify(tmp_path):
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    images_dir.mkdir()
    new_path = save_rgb(images_dir / "new.jpg", (1, 0, 0))
    exact_path = save_rgb(images_dir / "exact.jpg", (2, 0, 0))
    near_path = save_rgb(images_dir / "near.jpg", (3, 0, 0))

    by_sha, by_phash, missing_sha, missing_ph = check.build_hash_indexes(
        ["1", "2", "3"],
        [named_sha(exact_path), None, sha(b"other")],
        ["ff" + "a" * 14, "03" + "a" * 14, ""],
        ["/ds/exact.jpg", "/ds/near.jpg", "/ds/other.jpg"],
    )
    assert missing_sha == 1 and missing_ph == 1
    assert len(by_sha[named_sha(exact_path)]) == 1
    assert len(by_phash["03" + "a" * 14]) == 1

    exact_row = check.classify_image(
        exact_path,
        named_sha(exact_path),
        named_phash(exact_path),
        by_sha,
        by_phash,
        out_dir,
        rename_by_hash=True,
        match_dataset=True,
    )
    near_row = check.classify_image(
        near_path,
        named_sha(near_path),
        named_phash(near_path),
        by_sha,
        by_phash,
        out_dir,
        rename_by_hash=True,
        match_dataset=True,
    )
    new_row = check.classify_image(
        new_path,
        named_sha(new_path),
        named_phash(new_path),
        by_sha,
        by_phash,
        out_dir,
        rename_by_hash=True,
        match_dataset=True,
    )
    assert exact_row["status"] == "exact_dup"
    assert exact_row["sample_ids"] == "1"
    assert near_row["status"] == "near_dup"
    assert near_row["sample_ids"] == "2"
    assert new_row["status"] == "new"
    assert new_row["out_filepath"].endswith(f"new/{named_sha(new_path)}.jpg")
    assert new_row["canonical_sha256_name"] == f"{named_sha(new_path)}.jpg"


def test_destination_hash_flat_and_dest_exists(tmp_path):
    out_dir = tmp_path / "out"
    path = save_rgb(tmp_path / "images" / "sub" / "a.jpg", (1, 2, 3))
    digest = "abc123"
    dest = check.destination_for(
        out_dir, path, "new", rename_by_hash=True, sha256=digest
    )
    assert dest == out_dir / "new" / f"{digest}.jpg"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"existing")
    rows = [
        check.empty_row(
            path,
            status="new",
            sha256=digest,
            out_filepath=str(dest),
            canonical_sha256_name=f"{digest}.jpg",
        )
    ]
    to_write, rows, skipped, skipped_dupes = check.plan_materialize(rows)
    assert not to_write and skipped == 1 and skipped_dupes == 0
    assert rows[0]["issue"] == "dest_exists"


def test_plan_materialize_skips_dupes_unless_requested(tmp_path):
    source = save_rgb(tmp_path / "a.jpg", (1, 2, 3))
    new_dest = tmp_path / "out" / "new" / "a.jpg"
    dup_dest = tmp_path / "out" / "exact_dup" / "a.jpg"
    rows = [
        check.empty_row(source, status="new", out_filepath=str(new_dest)),
        check.empty_row(
            source, status="exact_dup", out_filepath=str(dup_dest), detail="keep"
        ),
    ]
    to_write, rows, skipped_dest, skipped_dupes = check.plan_materialize(rows)
    assert to_write == [(source, new_dest)]
    assert skipped_dest == 0 and skipped_dupes == 1
    assert rows[1]["out_filepath"] == str(dup_dest)
    assert rows[1]["detail"] == "keep"
    to_write, _rows, skipped_dest, skipped_dupes = check.plan_materialize(
        rows, save_dupes=True
    )
    assert to_write == [(source, new_dest), (source, dup_dest)]
    assert skipped_dest == 0 and skipped_dupes == 0


def test_corrupt_truncated_image(tmp_path):
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    images_dir.mkdir()
    good = save_rgb(images_dir / "good.jpg", (10, 20, 30))
    bad = images_dir / "bad.jpg"
    data = good.read_bytes()
    bad.write_bytes(data[: max(40, len(data) // 4)])

    rows = check.hash_and_classify(
        [bad],
        {},
        {},
        out_dir,
        lambda path: sha(path.read_bytes()),
        named_phash,
        rename_by_hash=True,
        match_dataset=True,
    )
    assert rows[0]["status"] == "corrupt"
    assert rows[0]["issue"] == "truncated"
    assert rows[0]["sha256"]
    assert rows[0]["out_filepath"].endswith(f"corrupt/{rows[0]['sha256']}.jpg")


def test_abnormal_exif_orientation_and_format_mismatch(tmp_path):
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    rotated = save_oriented(images_dir / "rotated.jpg", (1, 2, 3), orientation=6)
    mismatched = images_dir / "fake.jpg"
    Image.new("RGB", (8, 8), color=(4, 5, 6)).save(mismatched, format="PNG")

    rows = check.hash_and_classify(
        [rotated, mismatched],
        {},
        {},
        out_dir,
        lambda path: sha(path.read_bytes()),
        named_phash,
        rename_by_hash=True,
        match_dataset=False,
    )
    assert rows[0]["status"] == "abnormal"
    assert rows[0]["issue"] == "exif_orientation"
    assert rows[0]["detail"] == "6"
    assert rows[0]["out_filepath"].endswith(f"abnormal/{rows[0]['sha256']}.jpg")
    assert rows[1]["status"] == "abnormal"
    assert rows[1]["issue"] == "format_mismatch"
    assert "PNG" in rows[1]["detail"]


def test_batch_dup_keeps_first_for_dataset_match(tmp_path):
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    first = save_rgb(images_dir / "a.jpg", (9, 9, 9))
    second = images_dir / "b.jpg"
    second.write_bytes(first.read_bytes())
    digest = sha(first.read_bytes())
    rows = check.hash_and_classify(
        [first, second],
        {},
        {},
        out_dir,
        lambda path: sha(path.read_bytes()),
        named_phash,
        rename_by_hash=True,
        match_dataset=True,
    )
    assert rows[0]["status"] == "new"
    assert rows[0]["sha256"] == digest
    assert rows[1]["status"] == "batch_dup"
    assert rows[1]["detail"] == str(first)
    assert rows[1]["out_filepath"].endswith(f"batch_dup/{digest}.jpg")


def test_hash_and_classify_read_error(tmp_path):
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    images_dir.mkdir()
    missing = images_dir / "gone.jpg"

    def boom(_path: Path) -> str:
        raise OSError("no such file")

    rows = check.hash_and_classify(
        [missing], {}, {}, out_dir, boom, boom, rename_by_hash=True, match_dataset=True
    )
    assert rows[0]["status"] == "corrupt"
    assert rows[0]["issue"] == "read_error"
    assert "no such file" in rows[0]["detail"]


def test_ambiguous_sha256_detail(tmp_path):
    out_dir = tmp_path / "out"
    path = save_rgb(tmp_path / "images" / "dup.jpg", (5, 5, 5))
    digest = named_sha(path)
    by_sha = {digest: [("1", "/a"), ("2", "/b")]}
    row = check.classify_image(
        path,
        digest,
        named_phash(path),
        by_sha,
        {},
        out_dir,
        rename_by_hash=True,
        match_dataset=True,
    )
    assert row["status"] == "exact_dup"
    assert row["detail"] == "ambiguous_sha256"
    assert row["issue"] == "ambiguous_sha256"
    assert row["sample_ids"] == "1,2"


class Dataset:
    def __init__(self, ids, sha256s, phashes, filepaths):
        self._ids = ids
        self._sha256s = sha256s
        self._phashes = phashes
        self._filepaths = filepaths

    def get_field_schema(self):
        return {"sha256": object(), "phash": object()}

    def values(self, fields):
        assert fields == ["id", "sha256", "phash", "filepath"]
        return [self._ids, self._sha256s, self._phashes, self._filepaths]


def test_run_copies_and_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    save_rgb(images_dir / "new.jpg", (1, 0, 0))
    save_rgb(images_dir / "exact.jpg", (2, 0, 0))
    save_rgb(images_dir / "near.jpg", (3, 0, 0))
    dataset = Dataset(
        ["1", "2"],
        [named_sha(images_dir / "exact.jpg"), sha(b"other")],
        ["ff" + "a" * 14, "03" + "a" * 14],
        ["/ds/exact.jpg", "/ds/near.jpg"],
    )
    fo = SimpleNamespace(dataset_exists=lambda name: True, load_dataset=lambda name: dataset)

    dry_args = check.parse_args(
        [
            "--dataset",
            "demo",
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert check.run(dry_args, fo, named_sha, named_phash) == 0
    assert not any(out_dir.rglob("*")) if not out_dir.exists() else not list(out_dir.rglob("*.jpg"))
    output = capsys.readouterr().out
    assert "new=1" in output and "exact_dup=1" in output and "near_dup=1" in output
    assert "written=0" in output
    report = tmp_path / "tmp" / "check_image_dupes_demo.csv"
    assert report.is_file()

    write_args = check.parse_args(
        ["--dataset", "demo", "--images-dir", str(images_dir), "--out-dir", str(out_dir)]
    )
    assert check.run(write_args, fo, named_sha, named_phash) == 0
    new_dest = out_dir / "new" / "new.jpg"
    exact_dest = out_dir / "exact_dup" / "exact.jpg"
    near_dest = out_dir / "near_dup" / "near.jpg"
    assert new_dest.is_file() and not new_dest.is_symlink()
    assert not exact_dest.exists()
    assert not near_dest.exists()
    output = capsys.readouterr().out
    assert "written=1" in output
    assert "save_dupes=off" in output
    assert "skipped_dup_copies=2" in output

    save_dir = tmp_path / "out_dupes"
    save_args = check.parse_args(
        [
            "--dataset",
            "demo",
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(save_dir),
            "--save-dupes",
        ]
    )
    assert check.run(save_args, fo, named_sha, named_phash) == 0
    assert (save_dir / "new" / new_dest.name).is_file()
    assert (save_dir / "exact_dup" / exact_dest.name).is_file()
    assert (save_dir / "near_dup" / near_dest.name).is_file()
    output = capsys.readouterr().out
    assert "written=3" in output
    assert "save_dupes=on" in output
    assert "skipped_dup_copies=0" in output


def test_list_images_respects_suffixes(tmp_path):
    images_dir = tmp_path / "images"
    save_rgb(images_dir / "a.jpg", (1, 0, 0))
    save_rgb(images_dir / "b.png", (0, 1, 0))
    (images_dir / "c.txt").write_text("x")
    listed = check.list_images(images_dir, False)
    assert [path.name for path in listed] == ["a.jpg", "b.png"]
    non_images = check.list_non_images(images_dir, False)
    assert [path.name for path in non_images] == ["c.txt"]


def test_folder_only_mode_no_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    first = save_rgb(images_dir / "a.jpg", (1, 2, 3))
    second = images_dir / "b.jpg"
    second.write_bytes(first.read_bytes())
    save_rgb(images_dir / "c.jpg", (9, 9, 9))
    good = save_rgb(images_dir / "good.jpg", (4, 5, 6))
    bad = images_dir / "bad.jpg"
    bad.write_bytes(good.read_bytes()[: max(40, len(good.read_bytes()) // 4)])
    (images_dir / "notes.txt").write_text("not an image")
    (images_dir / "README").write_text("also not an image")
    save_oriented(images_dir / "rotated.jpg", (7, 8, 9), orientation=6)

    args = check.parse_args(
        ["--images-dir", str(images_dir), "--out-dir", str(out_dir)]
    )
    assert args.dataset is None
    assert check.run(
        args, fo=None, compute_sha256=lambda p: sha(p.read_bytes()),
        compute_phash=lambda p: sha(p.read_bytes())[:16],
    ) == 0
    output = capsys.readouterr().out
    assert "dataset=none" in output
    assert "hamming_max=0" in output
    assert "new=3" in output
    assert "batch_dup=1" in output
    assert "batch_near=0" in output
    assert "corrupt=1" in output
    assert "abnormal=1" in output
    assert "non_image=2" in output
    assert "exact_dup=0" in output and "near_dup=0" in output
    report = tmp_path / "tmp" / "check_image_dupes_folder.csv"
    assert report.is_file()
    report_text = report.read_text(encoding="utf-8")
    assert "non_image" in report_text
    assert "notes.txt" in report_text
    assert "README" in report_text
    assert (out_dir / "non_image" / "notes.txt").is_file()
    assert (out_dir / "non_image" / "README").is_file()
    assert "skipped_dup_copies=1" in output
    assert (out_dir / "new").is_dir()
    assert not (out_dir / "batch_dup").exists()
    assert (out_dir / "corrupt").is_dir()
    assert (out_dir / "abnormal" / "rotated.jpg").is_file()
    assert (out_dir / "abnormal" / "bad.jpg").is_file()

    save_dir = tmp_path / "out_dupes"
    save_args = check.parse_args(
        [
            "--images-dir",
            str(images_dir),
            "--out-dir",
            str(save_dir),
            "--save-dupes",
        ]
    )
    assert check.run(save_args, fo=None, compute_sha256=lambda p: sha(p.read_bytes())) == 0
    assert (save_dir / "batch_dup").is_dir()
    assert "skipped_dup_copies=0" in capsys.readouterr().out


def test_missing_fields_error(tmp_path):
    class BadDataset:
        def get_field_schema(self):
            return {"sha256": object()}

    fo = SimpleNamespace(
        dataset_exists=lambda name: True, load_dataset=lambda name: BadDataset()
    )
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    args = check.parse_args(
        ["--dataset", "demo", "--images-dir", str(images_dir), "--out-dir", str(tmp_path / "out")]
    )
    with pytest.raises(ValueError, match="import_images.py"):
        check.run(args, fo, named_sha, named_phash)


def test_phash_index_matches_bruteforce():
    import random

    rng = random.Random(0)
    hashes = [f"{rng.getrandbits(64):016x}" for _ in range(40)]
    index = check.PhashIndex(3)
    for position, item in enumerate(hashes[:20]):
        index.add(item, position)
    for item in hashes[20:]:
        value = int(item, 16)
        expected = [
            position
            for position, kept in enumerate(hashes[:20])
            if (value ^ int(kept, 16)).bit_count() <= 3
        ]
        assert index.hits(item) == expected
    exact = check.PhashIndex(0)
    exact.add(hashes[0], "a")
    exact.add(hashes[0], "b")
    exact.add(hashes[1], "c")
    assert exact.hits(hashes[0]) == ["a", "b"]
    assert exact.nearest(hashes[1]) == "c"
    assert exact.nearest("ffffffffffffffff") is None


def test_folder_hamming_keeps_earliest_image(tmp_path):
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    first = save_rgb(images_dir / "a.jpg", (255, 0, 0))
    second = save_rgb(images_dir / "b.jpg", (0, 255, 0))
    third = save_rgb(images_dir / "c.jpg", (0, 0, 255))
    copy = images_dir / "d.jpg"
    copy.write_bytes(second.read_bytes())
    table = {
        first: "0000000000000000",
        second: "0000000000000001",
        third: "0000000000000003",
        copy: "0000000000000001",
    }
    rows = check.hash_and_classify(
        [first, second, third, copy],
        {},
        {},
        out_dir,
        lambda path: sha(path.read_bytes()),
        lambda path: table[path],
        rename_by_hash=False,
        match_dataset=False,
        hamming_max=1,
    )
    assert [row["status"] for row in rows] == ["new", "batch_near", "new", "batch_dup"]
    assert rows[1]["issue"] == "batch_near"
    assert rows[1]["detail"] == str(first)
    assert rows[1]["out_filepath"].endswith("batch_near/b.jpg")
    assert rows[2]["status"] == "new"
    # A near duplicate still anchors later byte-for-byte matches.
    assert rows[3]["detail"] == str(second)


def test_folder_hamming_off_does_not_hash(tmp_path):
    images_dir = tmp_path / "images"
    first = save_rgb(images_dir / "a.jpg", (255, 0, 0))
    second = save_rgb(images_dir / "b.jpg", (0, 255, 0))

    def unused(_path: Path) -> str:
        raise AssertionError("phash should not be computed")

    rows = check.hash_and_classify(
        [first, second],
        {},
        {},
        tmp_path / "out",
        lambda path: sha(path.read_bytes()),
        unused,
        rename_by_hash=False,
        match_dataset=False,
    )
    assert [row["status"] for row in rows] == ["new", "new"]


def test_dataset_hamming_radius_matches_nearby_phash(tmp_path):
    out_dir = tmp_path / "out"
    path = save_rgb(tmp_path / "images" / "q.jpg", (1, 2, 3))
    near_hash = "0000000000000001"
    far_hash = "000000000000000f"
    by_phash = {
        near_hash: [("s1", "/ds/near.jpg")],
        far_hash: [("s2", "/ds/far.jpg")],
    }
    query = "0000000000000000"
    missed = check.classify_image(
        path,
        "abc",
        query,
        {},
        by_phash,
        out_dir,
        rename_by_hash=False,
        match_dataset=True,
    )
    assert missed["status"] == "new"
    index = check.PhashIndex(1)
    for digest, samples in by_phash.items():
        for sample in samples:
            index.add(digest, sample)
    hit = check.classify_image(
        path,
        "abc",
        query,
        {},
        by_phash,
        out_dir,
        rename_by_hash=False,
        match_dataset=True,
        phash_index=index,
    )
    assert hit["status"] == "near_dup"
    assert hit["sample_ids"] == "s1"
    assert hit["sample_filepaths"] == "/ds/near.jpg"


def test_workers_keep_path_order(tmp_path):
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    first = save_rgb(images_dir / "a.jpg", (255, 0, 0))
    near = save_rgb(images_dir / "b.jpg", (0, 255, 0))
    duplicate = images_dir / "c.jpg"
    duplicate.write_bytes(first.read_bytes())
    later = save_rgb(images_dir / "d.jpg", (0, 0, 255))
    table = {
        first: "0000000000000000",
        near: "0000000000000001",
        duplicate: "0000000000000001",
        later: "0000000000000003",
    }
    rows = check.hash_and_classify(
        [first, near, duplicate, later],
        {},
        {},
        out_dir,
        lambda path: sha(path.read_bytes()),
        lambda path: table[path],
        rename_by_hash=False,
        match_dataset=False,
        hamming_max=1,
        workers=4,
    )
    assert [row["status"] for row in rows] == ["new", "batch_near", "batch_dup", "new"]
    assert rows[1]["detail"] == str(first)
    assert rows[2]["detail"] == str(first)


def test_builtin_io_hashes_bytes_once_and_keeps_order(tmp_path):
    images_dir = tmp_path / "images"
    first = save_rgb(images_dir / "a.jpg", (255, 0, 0))
    second = save_rgb(images_dir / "b.jpg", (0, 255, 0))
    seen: list[tuple[int, int]] = []

    def phash_from_image(image: Image.Image) -> str:
        seen.append(image.size)
        return "0000000000000000"

    def unused(_path: Path) -> str:
        raise AssertionError("builtin io should not call path hashers")

    rows = check.hash_and_classify(
        [first, second],
        {},
        {},
        tmp_path / "out",
        unused,
        unused,
        rename_by_hash=False,
        match_dataset=False,
        hamming_max=0,
        workers=2,
        builtin_io=True,
        phash_from_image=phash_from_image,
    )
    assert rows[0]["sha256"] == sha(first.read_bytes())
    assert rows[1]["sha256"] == sha(second.read_bytes())
    assert [row["status"] for row in rows] == ["new", "batch_near"]
    assert rows[1]["detail"] == str(first)
    assert seen == [(8, 8), (8, 8)]


def test_uniform_color_threshold(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    image = Image.new("RGB", (120, 80), (0, 255, 20))
    image.paste((255, 255, 255), (0, 0, 6, 80))
    image.save(images / "green.png")
    args = ["--images-dir", str(images), "--out-dir", "out", "--dry-run"]
    report = tmp_path / "tmp/check_image_dupes_folder.csv"
    assert check.main(args) == 0
    with report.open() as handle:
        row = next(csv.DictReader(handle))
    assert row["status"] == "abnormal"
    assert row["issue"] == "near_solid_color"
    assert float(row["uniform_color_ratio"]) == 0.95
    assert check.main([*args, "--uniform-color-threshold", "0.96"]) == 0
    with report.open() as handle:
        assert next(csv.DictReader(handle))["status"] == "new"


def test_hash_cache_reuses_unchanged_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    save_rgb(images_dir / "a.jpg", (1, 2, 3))
    save_rgb(images_dir / "b.jpg", (4, 5, 6))
    args = check.parse_args(
        ["--images-dir", str(images_dir), "--out-dir", str(out_dir), "--dry-run"]
    )
    assert check.run(args, fo=None) == 0
    first = capsys.readouterr().out
    assert "cache_hits=0" in first
    assert "cache_misses=2" in first
    cache_path = out_dir / "hashes.csv"
    assert cache_path.is_file()

    def boom(_path: Path) -> str:
        raise AssertionError("cached files should not be hashed again")

    assert check.run(args, fo=None, compute_sha256=boom, compute_phash=boom) == 0
    second = capsys.readouterr().out
    assert "cache_hits=2" in second
    assert "cache_misses=0" in second
    assert "scanned=2" in second


def test_hash_cache_invalidates_changed_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    path = save_rgb(images_dir / "a.jpg", (1, 2, 3))
    args = check.parse_args(
        ["--images-dir", str(images_dir), "--out-dir", str(out_dir), "--dry-run"]
    )
    assert check.run(args, fo=None) == 0
    capsys.readouterr()
    save_rgb(path, (9, 8, 7))
    assert check.run(args, fo=None) == 0
    output = capsys.readouterr().out
    assert "cache_hits=0" in output
    assert "cache_misses=1" in output


def test_hash_cache_reuses_copied_new_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    save_rgb(images_dir / "a.jpg", (1, 2, 3))
    first_args = check.parse_args(
        ["--images-dir", str(images_dir), "--out-dir", str(out_dir)]
    )
    assert check.run(first_args, fo=None) == 0
    capsys.readouterr()
    copied = out_dir / "new" / "a.jpg"
    assert copied.is_file()

    def boom(_path: Path) -> str:
        raise AssertionError("copied files should reuse cached hashes")

    second_args = check.parse_args(
        [
            "--images-dir",
            str(out_dir / "new"),
            "--out-dir",
            str(tmp_path / "out8"),
            "--hamming-max",
            "8",
            "--dry-run",
        ]
    )
    assert check.run(second_args, fo=None, compute_sha256=boom, compute_phash=boom) == 0
    output = capsys.readouterr().out
    assert "cache_hits=1" in output
    assert "cache_misses=0" in output
    assert "new=1" in output


def test_run_logs_hash_and_classify_progress(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    images_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    save_rgb(images_dir / "a.jpg", (1, 2, 3))
    save_rgb(images_dir / "b.jpg", (4, 5, 6))
    args = check.parse_args(
        ["--images-dir", str(images_dir), "--out-dir", str(out_dir), "--dry-run"]
    )
    with caplog.at_level(logging.INFO):
        assert check.run(args, fo=None) == 0
    assert "Hashed images 2/2" in caplog.text
    assert "Classified images 2/2" in caplog.text
