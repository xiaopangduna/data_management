"""Tests for COCO split helpers (no FiftyOne DB)."""

from pathlib import Path

from data_management.yolo_import import (
    coco_split_dirs,
    list_split_names,
    prepare_leaf,
)


def test_list_split_names(tmp_path: Path):
    images = tmp_path / "images"
    (images / "train2017").mkdir(parents=True)
    (images / "val2017").mkdir()
    (images / "test2017").mkdir()
    (images / "note.txt").write_text("x", encoding="utf-8")
    assert list_split_names(images) == ["test2017", "train2017", "val2017"]


def test_coco_split_dirs_missing_labels(tmp_path: Path):
    images_dir, labels_dir = coco_split_dirs(tmp_path, "test2017")
    assert images_dir == tmp_path / "images" / "test2017"
    assert labels_dir is None
    (tmp_path / "labels" / "test2017").mkdir(parents=True)
    _, labels_dir = coco_split_dirs(tmp_path, "test2017")
    assert labels_dir == tmp_path / "labels" / "test2017"


def test_prepare_leaf_unlabeled_split_and_skip_existing(tmp_path: Path):
    images = tmp_path / "images" / "test2017"
    images.mkdir(parents=True)
    (images / "a.jpg").write_bytes(b"x")
    (images / "b.jpg").write_bytes(b"y")
    result = prepare_leaf(
        images,
        ["coco", "test2017"],
        None,
        None,
        existing={str(images / "a.jpg")},
        dry_run=True,
        relpath_root=tmp_path,
    )
    assert result.skipped == 1
    assert result.unlabeled == 1
    assert result.pending == []
    assert result.new_filepaths == [str(images / "b.jpg")]
