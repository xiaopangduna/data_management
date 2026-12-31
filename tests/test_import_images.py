"""Unit tests for image-only import (no FiftyOne DB)."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

from data_management import image_import
from data_management.image_import import (
    prepare_images,
    run_images,
    video_sha256_from_filename,
)
from data_management.media_hash import PHASH_ALGORITHM, compute_phash_hex

ROOT = Path(__file__).parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    module_name = name.replace(".py", "")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


import_images = load_script("import_images.py")


def test_parse_args_requires_sample_tags():
    with pytest.raises(SystemExit):
        import_images.parse_args(
            [
                "--dataset",
                "demo",
                "--images-dir",
                "/tmp/images",
            ]
        )


def test_parse_args_dedupes_tags():
    args = import_images.parse_args(
        [
            "--dataset",
            "demo",
            "--images-dir",
            "/tmp/images",
            "--sample-tags",
            "head,train,train",
        ]
    )
    assert args.sample_tags == ["head", "train"]
    assert args.dry_run is False
    assert args.recursive is False
    assert args.vendor is None


def test_parse_args_recursive():
    args = import_images.parse_args(
        [
            "--dataset",
            "demo",
            "--images-dir",
            "/tmp/images",
            "--sample-tags",
            "train",
            "--recursive",
        ]
    )
    assert args.recursive is True


def test_parse_args_vendor():
    args = import_images.parse_args(
        [
            "--dataset",
            "public_data",
            "--images-dir",
            "/tmp/images",
            "--sample-tags",
            "baby_monitor",
            "--vendor",
            "bilibili",
        ]
    )
    assert args.vendor == "bilibili"
    with pytest.raises(SystemExit):
        import_images.parse_args(
            [
                "--dataset",
                "public_data",
                "--images-dir",
                "/tmp/images",
                "--sample-tags",
                "baby_monitor",
                "--vendor",
                "  ",
            ]
        )


def test_prepare_images_skips_existing(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"x")
    (images / "b.jpg").write_bytes(b"y")
    result = prepare_images(images, ["head", "train"], set(), dry_run=False)
    existing = {result.pending[0].filepath}
    kept_name = result.pending[1].filename
    again = prepare_images(images, ["head", "train"], existing, dry_run=False)
    assert again.items_count == 2
    assert again.skipped == 1
    assert len(again.pending) == 1
    assert again.pending[0].filename == kept_name
    assert again.pending[0].boxes is None
    assert again.pending[0].label_filepath is None
    assert again.pending[0].tags == ["head", "train"]


def test_prepare_images_dedupes_symlink(tmp_path: Path):
    real = tmp_path / "real"
    real.mkdir()
    target = real / "a.jpg"
    target.write_bytes(b"x")
    link_dir = tmp_path / "links"
    link_dir.mkdir()
    (link_dir / "a.jpg").symlink_to(target)
    (link_dir / "b.jpg").symlink_to(target)
    result = prepare_images(link_dir, ["train"], set(), dry_run=False)
    assert result.items_count == 1
    assert result.skipped == 0
    assert len(result.pending) == 1
    assert result.pending[0].filepath == str(target.resolve())
    assert result.pending[0].filename in {"a.jpg", "b.jpg"}


def test_prepare_images_records_ignored_subdir(tmp_path: Path):
    images = tmp_path / "images"
    nested = images / "nested"
    nested.mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"x")
    (nested / "b.jpg").write_bytes(b"y")
    result = prepare_images(images, ["train"], set(), dry_run=False)
    assert result.items_count == 1
    assert len(result.pending) == 1
    assert result.pending[0].filename == "a.jpg"
    assert len(result.issues) == 1
    assert result.issues[0]["issue"] == "ignored_subdir"
    assert result.issues[0]["filepath"] == str(images)
    assert result.issues[0]["detail"] == "1 subdirectory(ies) ignored"


def test_prepare_images_recursive_includes_nested(tmp_path: Path):
    images = tmp_path / "images"
    nested = images / "nested"
    nested.mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"x")
    (nested / "b.jpg").write_bytes(b"y")
    (nested / "a.jpg").write_bytes(b"z")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "c.jpg").write_bytes(b"w")
    (images / "via_link").symlink_to(linked)
    result = prepare_images(images, ["train"], set(), dry_run=False, recursive=True)
    assert result.items_count == 3
    assert result.issues == []
    assert {item.filename for item in result.pending} == {"a.jpg", "b.jpg"}
    assert len(result.pending) == 3
    assert len({item.filepath for item in result.pending}) == 3


def test_prepare_images_dry_run_skips_pending(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"x")
    result = prepare_images(images, ["train"], set(), dry_run=True)
    assert result.items_count == 1
    assert result.skipped == 0
    assert result.pending == []


class FakeSample(dict):
    def __init__(self, filepath: str, filename: str, tags: list[str]):
        super().__init__()
        self.filepath = filepath
        self.filename = filename
        self.tags = list(tags)
        self.metadata = None


class FakeDataset:
    def __init__(self):
        self.samples: list[FakeSample] = []
        self.saved = False

    def add_samples(self, batch: list[FakeSample]) -> None:
        self.samples.extend(batch)

    def save(self) -> None:
        self.saved = True


def install_fake_dataset(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    fiftyone = image_import._import_fiftyone()
    holder: dict[str, object] = {}

    class FakeFiftyOne:
        ImageMetadata = fiftyone.ImageMetadata

        def Dataset(self, name: str, persistent: bool) -> FakeDataset:
            holder["name"] = name
            holder["persistent"] = persistent
            holder["dataset"] = FakeDataset()
            return holder["dataset"]

        def Sample(self, filepath: str, filename: str, tags: list[str]) -> FakeSample:
            return FakeSample(filepath, filename, tags)

    monkeypatch.setattr(image_import, "_import_fiftyone", lambda: FakeFiftyOne())
    monkeypatch.setattr(image_import, "load_existing_filepaths", lambda _fo, _name: (None, set()))
    return holder


def test_run_images_empty_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    images = tmp_path / "images"
    images.mkdir()
    monkeypatch.setattr(image_import, "_import_fiftyone", lambda: object())
    monkeypatch.setattr(image_import, "load_existing_filepaths", lambda _fo, _name: (None, set()))

    def fail_media(*_args, **_kwargs):
        raise AssertionError("dry-run must not read media")

    monkeypatch.setattr(image_import, "attach_media", fail_media)
    assert run_images("demo", images, ["train"], dry_run=True) == 1


def test_run_images_dry_run_writes_issue_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    images = tmp_path / "images"
    (images / "nested").mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(image_import, "_import_fiftyone", lambda: object())
    monkeypatch.setattr(image_import, "load_existing_filepaths", lambda _fo, _name: (None, set()))

    def fail_media(*_args, **_kwargs):
        raise AssertionError("dry-run must not read media")

    monkeypatch.setattr(image_import, "attach_media", fail_media)
    assert run_images("demo", images, ["train"], dry_run=True) == 0
    text = (tmp_path / "tmp" / "import_images_demo.csv").read_text(encoding="utf-8")
    assert "ignored_subdir" in text


def test_run_images_writes_media_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    images = tmp_path / "images"
    images.mkdir()
    path = images / "a.jpg"
    Image.new("RGB", (16, 8), (1, 2, 3)).save(path)
    holder = install_fake_dataset(monkeypatch)
    assert run_images("demo", images, ["train"], dry_run=False) == 0
    dataset = holder["dataset"]
    assert isinstance(dataset, FakeDataset)
    assert dataset.saved is True
    assert holder["persistent"] is True
    sample = dataset.samples[0]
    assert sample["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert sample["phash"] == compute_phash_hex(path)
    assert sample["phash_algorithm"] == PHASH_ALGORITHM
    assert sample.metadata.width == 16
    assert sample.metadata.height == 8
    assert sample.metadata.num_channels == 3
    assert sample.tags == ["train"]


def test_run_images_keeps_sample_when_phash_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    images = tmp_path / "images"
    images.mkdir()
    good = images / "good.jpg"
    Image.new("RGB", (16, 8), (1, 2, 3)).save(good)
    bad = images / "bad.jpg"
    data = good.read_bytes()
    bad.write_bytes(data[: max(40, len(data) // 4)])
    monkeypatch.chdir(tmp_path)
    holder = install_fake_dataset(monkeypatch)
    assert run_images("demo", images, ["train"], dry_run=False) == 0
    dataset = holder["dataset"]
    assert isinstance(dataset, FakeDataset)
    by_name = {sample.filename: sample for sample in dataset.samples}
    assert by_name["bad.jpg"]["sha256"] == hashlib.sha256(bad.read_bytes()).hexdigest()
    assert "phash" not in by_name["bad.jpg"]
    text = (tmp_path / "tmp" / "import_images_demo.csv").read_text(encoding="utf-8")
    assert "media_error" in text
    assert "bad.jpg" in text


VIDEO_HASH = "01a6cafe25d57018ed3fb430861c565889ee63c768bcde43142d0f9e4676da62"


def test_video_sha256_from_filename():
    assert video_sha256_from_filename(f"video_{VIDEO_HASH}_00000.jpg") == VIDEO_HASH
    assert video_sha256_from_filename(f"video_{VIDEO_HASH.upper()}_12.JPG") == VIDEO_HASH
    assert video_sha256_from_filename("a.jpg") is None
    assert video_sha256_from_filename(f"{VIDEO_HASH}_00000.jpg") is None
    assert video_sha256_from_filename(f"video_{VIDEO_HASH}.jpg") is None
    assert video_sha256_from_filename("video_00000.jpg") is None


def test_prepare_images_reads_video_sha256_and_vendor(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    video_name = f"video_{VIDEO_HASH}_00000.jpg"
    (images / video_name).write_bytes(b"x")
    (images / "plain.jpg").write_bytes(b"y")
    result = prepare_images(
        images, ["baby_monitor"], set(), dry_run=False, vendor="bilibili",
    )
    by_name = {item.filename: item for item in result.pending}
    assert by_name[video_name].video_sha256 == VIDEO_HASH
    assert by_name[video_name].vendor == "bilibili"
    assert by_name["plain.jpg"].video_sha256 is None
    assert by_name["plain.jpg"].vendor == "bilibili"


def test_run_images_writes_video_sha256_and_vendor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    images = tmp_path / "images"
    images.mkdir()
    video_path = images / f"video_{VIDEO_HASH}_00000.jpg"
    plain_path = images / "plain.jpg"
    Image.new("RGB", (16, 8), (1, 2, 3)).save(video_path)
    Image.new("RGB", (16, 8), (4, 5, 6)).save(plain_path)
    holder = install_fake_dataset(monkeypatch)
    assert run_images(
        "demo", images, ["baby_monitor"], dry_run=False, vendor="bilibili",
    ) == 0
    dataset = holder["dataset"]
    assert isinstance(dataset, FakeDataset)
    by_name = {sample.filename: sample for sample in dataset.samples}
    video = by_name[video_path.name]
    plain = by_name[plain_path.name]
    assert video["video_sha256"] == VIDEO_HASH
    assert video["vendor"] == "bilibili"
    assert "video_sha256" not in plain
    assert plain["vendor"] == "bilibili"
    assert video.tags == ["baby_monitor"]
