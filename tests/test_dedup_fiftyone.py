"""Regression tests for disk-backed whole-dataset statistics."""
import sqlite3

from scripts import dedup_fiftyone as dedup


def test_disk_groups_match_pairwise_reference(tmp_path):
    import random

    import numpy as np

    rng = random.Random(17)
    values = sorted(rng.sample(range(1 << 20), 200))
    hashes = np.array(values, dtype=np.uint64)
    groups = [[i] for i in range(len(values))]
    merged = []
    for group in groups:
        for target in merged:
            if all((values[a] ^ values[b]).bit_count() < 8 for a in group for b in target):
                target.extend(group)
                break
        else:
            merged.append(group.copy())
    actual = dedup.group_level(hashes, tmp_path)
    for group in merged:
        assert all(actual[i] == group[0] for i in group)


def test_apply_exact_reset_multiple_keeps_without_reading_images(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from PIL import Image

    class Sample(dict):
        def __init__(self, sid, tags):
            super().__init__(phash_group_8="old")
            self.id = sid
            self.tags = tags

        def save(self):
            pass

    class Dataset(dict):
        def has_field(self, field):
            return True

        def get_field(self, field):
            return ""

        def select_fields(self, fields):
            return self

        def iter_samples(self, autosave):
            return iter(self.values())

        def delete_samples(self, ids):
            for sid in ids:
                del self[sid]

    monkeypatch.setitem(sys.modules, "fiftyone", SimpleNamespace(StringField=str))
    good = tmp_path / "missing.png"
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"invalid")

    def unexpected_open(*args, **kwargs):
        raise AssertionError("Deduplication must not open images")

    monkeypatch.setattr(Image, "open", unexpected_open)
    rows = [
        ("a", "0", ["keep_8", "keep_16", "drop_16", "train"], good),
        ("b", "00", ["keep_8"], good),
        ("c", "1", ["keep_8"], good),
        ("d", "2", ["keep_8"], good),
        ("e", "ffff", [], bad),
        ("f", "fffe", [], good),
        ("g", "ffffffff", ["keep_8", "test"], good),
        ("h", "ffffffffffff", [], good),
        ("i", "fffffffffffe", [], good),
        ("j", "", [], good),
    ]
    dataset = Dataset((sid, Sample(sid, tags.copy())) for sid, _, tags, _ in rows)
    db = sqlite3.connect(tmp_path / "db")
    dedup.ingest(db, [{"_id": sid, "phash": h, "tags": tags, "filepath": str(path)}
                      for sid, h, tags, path in rows])
    summary = dedup.analyze(db, tmp_path)
    assert summary["to_delete"] == 1
    assert summary["existing_group_keeps"] == 2
    assert summary["new_keep_8"] == 2
    assert summary["missing_phash_representatives"] == 1
    assert "images_checked" not in summary
    assert "issues" not in summary
    assert "skipped_groups" not in summary
    dedup.apply(dataset, db)
    assert "b" not in dataset
    assert dataset["a"].tags == ["train", "drop_8"]
    assert dataset["c"].tags == dataset["d"].tags == ["keep_8"]
    assert dataset["a"]["phash_group_8"] == dataset["d"]["phash_group_8"]
    assert dataset["e"].tags == ["keep_8"]
    assert dataset["f"].tags == ["drop_8"]
    assert dataset["e"]["phash_group_8"] == dataset["f"]["phash_group_8"] == "000000000000fffe"
    assert dataset["j"].tags == []
    assert dataset["j"]["phash_group_8"] is None
    assert dataset["g"].tags == ["keep_8", "test"]
    assert dataset["h"].tags == ["keep_8"]
    assert dataset["i"].tags == ["drop_8"]
