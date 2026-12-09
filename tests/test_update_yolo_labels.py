"""Update YOLO txt boxes on samples that are already in FiftyOne."""
import csv
import importlib.util
import sys
from pathlib import Path

import fiftyone as fo
import pytest
from PIL import Image

from data_management.media_hash import compute_sha256_hex
from data_management.yolo_import import COCO_80_CLASSES

ROOT = Path(__file__).parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


update = load_script("update_yolo_labels")
PERSON_BOX = (0.4, 0.3, 0.2, 0.4)
YOLO_PERSON = "0 0.5 0.5 0.2 0.4\n"


class MemorySample:
    def __init__(self, fields: dict):
        self._fields = fields

    def __getitem__(self, key: str):
        return self._fields[key]

    def __setitem__(self, key: str, value: object) -> None:
        self._fields[key] = value

    def get(self, key: str):
        return self._fields.get(key)

    def has_field(self, key: str) -> bool:
        return key in self._fields

    def __getattr__(self, key: str):
        if key in self._fields:
            return self._fields[key]
        raise AttributeError(key)


class MemoryView:
    def __init__(self, samples: list[MemorySample]):
        self.samples = samples

    def values(self, field: str) -> list:
        return [sample.get(field) for sample in self.samples]

    def set_values(self, field: str, values: list) -> None:
        for sample, value in zip(self.samples, values, strict=True):
            sample[field] = value


class MemoryDataset:
    """Just enough of a FiftyOne dataset to exercise the update writes."""

    def __init__(self):
        self.name = "memory"
        self.records: dict[str, MemorySample] = {}

    def add(
        self,
        sample_id: str,
        filepath: str,
        tags: list[str] | None = None,
        ground_truth=None,
        sha256=None,
        phash=None,
    ):
        fields = {"id": sample_id, "filepath": filepath, "tags": list(tags or [])}
        if ground_truth is not None:
            fields["ground_truth"] = ground_truth
        if sha256 is not None:
            fields["sha256"] = sha256
        if phash is not None:
            fields["phash"] = phash
        self.records[sample_id] = MemorySample(fields)
        return sample_id

    def get_field_schema(self) -> dict:
        names: set[str] = set()
        for record in self.records.values():
            names.update(record._fields)
        return {name: None for name in names}

    def values(self, field: str) -> list:
        return [sample.get(field) for sample in self.records.values()]

    def select(self, sample_ids: list[str]) -> MemoryView:
        return MemoryView([self.records[sample_id] for sample_id in sample_ids])

    def has_field(self, field: str) -> bool:
        return any(sample.has_field(field) for sample in self.records.values())

    def save(self) -> None:
        return None

    def count(self) -> int:
        return len(self.records)

    def __getitem__(self, sample_id: str) -> MemorySample:
        return self.records[sample_id]


def test_class_names_coco_token_and_custom_order():
    assert update.class_names("coco") == list(COCO_80_CLASSES)
    assert update.class_names("  coco  ")[0] == "person"
    assert len(update.class_names("coco")) == 80
    assert update.class_names("cat,person") == ["cat", "person"]
    assert update.class_names("coco,person") == ["coco", "person"]
    with pytest.raises(Exception):
        update.class_names(" ")
    with pytest.raises(Exception):
        update.class_names("person,person")


def test_parse_args_requires_label_inputs():
    args = update.parse_args(
        [
            "--dataset",
            "demo",
            "--images-dir",
            "/tmp/images",
            "--label-dir",
            "/tmp/labels",
            "--classes",
            "coco",
            "--sample-tags",
            "coco,train,train",
            "--dry-run",
        ]
    )
    assert args.classes[0] == "person"
    assert len(args.classes) == 80
    assert args.sample_tags == ["coco", "train"]
    assert args.label_field == "ground_truth"
    assert args.dry_run is True
    with pytest.raises(SystemExit):
        update.parse_args(["--dataset", "demo", "--images-dir", "/tmp/images"])
    with pytest.raises(SystemExit):
        update.parse_args(
            [
                "--dataset",
                "demo",
                "--images-dir",
                "/tmp/images",
                "--label-dir",
                "/tmp/labels",
                "--classes",
                "person,person",
                "--sample-tags",
                "batch",
            ]
        )


def leaf(tmp_path: Path) -> tuple[Path, Path]:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    return images, labels


def write_file(path: Path, text: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if text is None:
        path.write_bytes(b"x")
    else:
        path.write_text(text, encoding="utf-8")


def boxes_from(table: dict[str, list]) -> update.BoxesFor:
    def load(sample_ids: list[str]) -> dict[str, list]:
        return {sample_id: table.get(sample_id, []) for sample_id in sample_ids}

    return load


def plan_for(
    images: Path,
    labels: Path,
    names: list[str],
    by_sha256: dict[str, list[str]],
    current: dict[str, list] | None = None,
    by_phash: dict[str, list[str]] | None = None,
    sha: dict[str, str] | None = None,
    phash: dict[str, str] | None = None,
    phash_error: set[str] | None = None,
):
    sha = sha or {}
    phash = phash or {}
    phash_error = phash_error or set()

    def sha256_of(path: Path) -> str:
        if path.name not in sha:
            raise OSError(path.name)
        return sha[path.name]

    def phash_of(path: Path) -> str:
        if path.name in phash_error:
            raise ValueError(path.name)
        return phash.get(path.name, "")

    return update.build_plan(
        images,
        labels,
        names,
        by_sha256,
        by_phash or {},
        boxes_from(current or {}),
        sha256_of,
        phash_of,
    )


def test_build_plan_matches_sha256_and_skips_unusable_labels(tmp_path: Path):
    images, labels = leaf(tmp_path)
    write_file(images / "a.jpg")
    write_file(labels / "a.txt", YOLO_PERSON)
    write_file(images / "b.jpg")
    write_file(labels / "b.txt", "\n")
    write_file(images / "c.jpg")
    write_file(images / "d.jpg")
    write_file(labels / "d.txt", YOLO_PERSON)
    write_file(images / "e.jpg")
    write_file(images / "e.png")
    write_file(labels / "e.txt", YOLO_PERSON)
    write_file(images / "f.jpg")
    write_file(labels / "f.txt", YOLO_PERSON)
    write_file(images / "k.jpg")
    write_file(labels / "k.txt", YOLO_PERSON)
    write_file(images / "g.jpg")
    write_file(labels / "g.txt", YOLO_PERSON)
    write_file(images / "i.jpg")
    write_file(labels / "i.txt", "nope\n")
    write_file(images / "j.jpg")
    write_file(labels / "j.txt", YOLO_PERSON)
    write_file(labels / "zzz.txt", YOLO_PERSON)
    write_file(images / "nested" / "h.jpg")
    current = {
        "s-a": [("head", (0.1, 0.1, 0.2, 0.2)), ("person", (0.0, 0.0, 0.1, 0.1))],
        "s-b": [("person", PERSON_BOX), ("head", (0.2, 0.2, 0.2, 0.2))],
        "s-g": [("head", (0.1, 0.1, 0.1, 0.1)), ("person", PERSON_BOX)],
        "s-j": [("car", (0.2, 0.2, 0.2, 0.2)), ("person", (0.0, 0.0, 0.1, 0.1)), ("head", (0.3, 0.3, 0.1, 0.1))],
    }
    plan = plan_for(
        images,
        labels,
        ["person", "car"],
        {"aaa": ["s-a"], "bbb": ["s-b"], "fff": ["s-f"], "ggg": ["s-g"], "jjj": ["s-j"]},
        current,
        sha={
            "a.jpg": "aaa",
            "b.jpg": "bbb",
            "d.jpg": "ddd",
            "f.jpg": "fff",
            "k.jpg": "fff",
            "g.jpg": "ggg",
            "j.jpg": "jjj",
        },
        phash={"d.jpg": "no-such-phash"},
    )

    assert plan.scanned == 11
    assert plan.sha256_hits == 4
    assert plan.phash_hits == 0
    assert plan.stem_collisions == 2
    assert plan.missing_label == 1
    assert plan.parse_errors == 1
    assert plan.unmatched == 1
    assert plan.duplicate_samples == 2
    assert plan.unchanged == 1
    assert plan.orphan_labels == 1
    assert set(plan.to_write) == {"s-a", "s-b", "s-j"}
    assert plan.to_write["s-a"].boxes == (("person", PERSON_BOX),)
    assert plan.to_write["s-b"].boxes == ()
    assert plan.to_write["s-j"].boxes == (("person", PERSON_BOX),)
    assert {row["issue"] for row in plan.issues} == {
        "ignored_subdir",
        "orphan_label",
        "stem_collision",
        "missing_label",
        "parse_error",
        "unmatched",
        "duplicate_sample",
    }
    unmatched = next(row for row in plan.issues if row["issue"] == "unmatched")
    assert unmatched["sha256"] == "ddd"
    assert unmatched["phash"] == "no-such-phash"
    assert all(row["sample_id"] == "s-f" for row in plan.issues if row["issue"] == "duplicate_sample")


def test_build_plan_falls_back_to_a_unique_phash(tmp_path: Path):
    images, labels = leaf(tmp_path)
    write_file(images / "a.jpg")
    write_file(labels / "a.txt", YOLO_PERSON)
    plan = plan_for(
        images,
        labels,
        ["person"],
        {},
        by_phash={"abc": ["s-a"]},
        sha={"a.jpg": "not-stored"},
        phash={"a.jpg": "ABC"},
    )
    assert plan.phash_hits == 1
    assert plan.sha256_hits == 0
    assert plan.to_write["s-a"].boxes == (("person", PERSON_BOX),)


def test_build_plan_reports_ambiguous_and_hash_errors(tmp_path: Path):
    images, labels = leaf(tmp_path)
    for name in ("ambiguous.jpg", "phash.jpg", "broken.jpg", "unread.jpg"):
        write_file(images / name)
        write_file(labels / f"{Path(name).stem}.txt", YOLO_PERSON)
    plan = plan_for(
        images,
        labels,
        ["person"],
        {"dup": ["s1", "s2"]},
        by_phash={"shared": ["p1", "p2"]},
        sha={"ambiguous.jpg": "dup", "phash.jpg": "miss", "broken.jpg": "miss"},
        phash={"phash.jpg": "shared"},
        phash_error={"broken.jpg"},
    )
    assert plan.ambiguous_sha256 == 1
    assert plan.ambiguous_phash == 1
    assert plan.phash_errors == 1
    assert plan.read_errors == 1
    assert plan.to_write == {}


def test_build_plan_uses_class_id_order_and_coco_names(tmp_path: Path):
    images, labels = leaf(tmp_path)
    write_file(images / "a.jpg")
    write_file(labels / "a.txt", "1 0.5 0.5 0.2 0.4\n")
    custom = plan_for(images, labels, ["cat", "person"], {"aaa": ["s-a"]}, sha={"a.jpg": "aaa"})
    assert custom.to_write["s-a"].boxes == (("person", PERSON_BOX),)

    write_file(labels / "a.txt", YOLO_PERSON)
    coco = plan_for(images, labels, update.class_names("coco"), {"aaa": ["s-a"]}, sha={"a.jpg": "aaa"})
    assert coco.to_write["s-a"].boxes[0][0] == "person"
    assert coco.to_write["s-a"].boxes[0][1] == PERSON_BOX


def test_build_plan_reports_orphans_when_the_image_dir_is_empty(tmp_path: Path):
    images, labels = leaf(tmp_path)
    write_file(labels / "zzz.txt", YOLO_PERSON)
    plan = plan_for(images, labels, ["person"], {})
    assert plan.scanned == 0
    assert plan.orphan_labels == 1
    assert plan.to_write == {}


def test_update_class_detections_moves_the_paired_box_and_creates_the_rest():
    head = fo.Detection(label="head", bounding_box=[0.1, 0.1, 0.2, 0.2], tags=["age_1"])
    head.set_attribute_value("age", 1)
    moved = fo.Detection(label="person", bounding_box=[0.42, 0.32, 0.2, 0.4], tags=["age_0", "ignore"])
    moved.set_attribute_value("note", "keep")
    dropped = fo.Detection(label="person", bounding_box=[0.8, 0.8, 0.1, 0.1], tags=["age_2"])
    merged = update.update_class_detections(
        fo.Detections(detections=[head, moved, dropped]),
        (("person", PERSON_BOX), ("person", (0.0, 0.0, 0.1, 0.1))),
        {"person"},
    )

    assert [item.label for item in merged.detections] == ["head", "person", "person"]
    assert merged.detections[0] is head
    assert head.get_attribute_value("age") == 1
    assert merged.detections[1] is moved
    assert list(moved.bounding_box) == list(PERSON_BOX)
    assert moved.tags == ["age_0", "ignore"]
    assert moved.get_attribute_value("note") == "keep"
    created = merged.detections[2]
    assert created is not dropped
    assert list(created.bounding_box) == [0.0, 0.0, 0.1, 0.1]
    assert list(created.tags or []) == []


def test_update_class_detections_pairs_by_iou_within_one_label():
    left = fo.Detection(label="person", bounding_box=[0.0, 0.0, 0.3, 0.3], tags=["left"])
    right = fo.Detection(label="person", bounding_box=[0.6, 0.6, 0.3, 0.3], tags=["right"])
    other = fo.Detection(label="head", bounding_box=[0.62, 0.62, 0.3, 0.3], tags=["head"])
    merged = update.update_class_detections(
        fo.Detections(detections=[left, right, other]),
        (("person", (0.62, 0.62, 0.3, 0.3)), ("person", (0.02, 0.02, 0.3, 0.3))),
        {"person", "head"},
    )

    assert [item.tags for item in merged.detections] == [["right"], ["left"]]
    assert merged.detections[0] is right
    assert merged.detections[1] is left
    assert other not in merged.detections
    low = fo.Detection(label="person", bounding_box=[0.0, 0.0, 0.2, 0.2], tags=["keep"])
    shifted = update.update_class_detections(
        fo.Detections(detections=[low]),
        (("person", (0.15, 0.0, 0.2, 0.2)),),
        {"person"},
    )
    assert shifted.detections[0] is not low
    assert list(shifted.detections[0].tags or []) == []
    assert update.box_iou([0.0, 0.0, 0.2, 0.2], [0.15, 0.0, 0.2, 0.2]) < update.MATCH_IOU


def test_contained_txt_box_inherits_the_full_image_box():
    image = fo.Detection(label="head", bounding_box=[0.0, 0.0, 1.0, 1.0], tags=["age_2", "sex_2"])
    image.set_attribute_value("age", 2)
    image.set_attribute_value("sex", 2)
    precise = (0.2, 0.1, 0.3, 0.4)
    other = (0.6, 0.5, 0.2, 0.2)
    merged = update.update_class_detections(
        fo.Detections(detections=[image]),
        (("head", precise), ("head", other)),
        {"head"},
    )

    assert [item.label for item in merged.detections] == ["head", "head"]
    assert merged.detections[0] is image
    assert list(image.bounding_box) == list(precise)
    assert image.tags == ["age_2", "sex_2"]
    assert image.get_attribute_value("age") == 2
    copied = merged.detections[1]
    assert copied is not image
    assert list(copied.bounding_box) == list(other)
    assert copied.tags == ["age_2", "sex_2"]
    assert copied.get_attribute_value("age") == 2
    assert copied.get_attribute_value("sex") == 2
    assert update.contain_fraction([0.0, 0.0, 1.0, 1.0], precise) >= update.CONTAIN_FRACTION
    assert update.box_iou([0.0, 0.0, 1.0, 1.0], precise) < update.MATCH_IOU


def test_run_update_replaces_classes_and_second_run_is_unchanged(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    images, labels = leaf(tmp_path)
    image = images / "a.jpg"
    write_file(image)
    write_file(labels / "a.txt", YOLO_PERSON)
    head = fo.Detection(label="head", bounding_box=[0.1, 0.1, 0.2, 0.2])
    head.set_attribute_value("age", 1)
    dataset = MemoryDataset()
    sample_id = dataset.add(
        "s-a",
        "/library/coco2017/a.jpg",
        tags=["keep"],
        sha256=compute_sha256_hex(image),
        phash="stored-phash",
        ground_truth=fo.Detections(
            detections=[
                head,
                fo.Detection(label="car", bounding_box=[0.2, 0.2, 0.2, 0.2]),
                fo.Detection(label="person", bounding_box=[0.0, 0.0, 0.1, 0.1]),
            ]
        ),
    )

    dry = update.run_update(dataset, images, labels, ["person", "car"], ["batch"], True)
    assert dry == 0
    loaded = dataset[sample_id]
    assert [item.label for item in loaded.ground_truth.detections] == ["head", "car", "person"]
    assert loaded.tags == ["keep"]
    assert loaded.has_field("label_filepath") is False

    written = update.run_update(dataset, images, labels, ["person", "car"], ["batch"], False)
    assert written == 0
    loaded = dataset[sample_id]
    assert [item.label for item in loaded.ground_truth.detections] == ["head", "person"]
    person = loaded.ground_truth.detections[1]
    assert [round(value, 6) for value in person.bounding_box] == list(PERSON_BOX)
    assert loaded.ground_truth.detections[0].get_attribute_value("age") == 1
    assert loaded.tags == ["keep", "batch", "changed"]
    assert Path(loaded["label_filepath"]).resolve() == (labels / "a.txt").resolve()
    assert loaded["sha256"] == compute_sha256_hex(image)
    assert loaded.filepath == "/library/coco2017/a.jpg"

    again = update.run_update(dataset, images, labels, ["person", "car"], ["batch"], False)
    assert again == 0
    assert dataset[sample_id].tags == ["keep", "batch", "changed"]
    output = capsys.readouterr().out
    assert "to_write=0" in output
    assert "unchanged=1" in output
    assert "update_done=true" in output


def test_run_update_keeps_tags_when_the_box_still_overlaps(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images, labels = leaf(tmp_path)
    image = images / "a.jpg"
    write_file(image)
    write_file(labels / "a.txt", YOLO_PERSON)
    person = fo.Detection(label="person", bounding_box=[0.42, 0.32, 0.2, 0.4], tags=["age_0"])
    person.set_attribute_value("note", "keep")
    dataset = MemoryDataset()
    sample_id = dataset.add(
        "s-a",
        "/library/a.jpg",
        sha256=compute_sha256_hex(image),
        phash="stored-phash",
        ground_truth=fo.Detections(detections=[person]),
    )

    assert update.run_update(dataset, images, labels, ["person"], ["batch"], False) == 0
    loaded = dataset[sample_id].ground_truth.detections
    assert loaded[0] is person
    assert [round(value, 6) for value in loaded[0].bounding_box] == list(PERSON_BOX)
    assert loaded[0].tags == ["age_0"]
    assert loaded[0].get_attribute_value("note") == "keep"


def test_run_update_clears_classes_for_an_empty_txt(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images, labels = leaf(tmp_path)
    image = images / "b.jpg"
    write_file(image)
    write_file(labels / "b.txt", "")
    dataset = MemoryDataset()
    sample_id = dataset.add(
        "s-b",
        "/library/coco2017/b.jpg",
        sha256=compute_sha256_hex(image),
        phash="stored-phash",
        ground_truth=fo.Detections(
            detections=[
                fo.Detection(label="head", bounding_box=[0.1, 0.1, 0.2, 0.2]),
                fo.Detection(label="person", bounding_box=[0.4, 0.3, 0.2, 0.4]),
            ]
        ),
    )
    assert update.run_update(dataset, images, labels, ["person"], ["batch"], False) == 0
    loaded = dataset[sample_id]
    assert [item.label for item in loaded.ground_truth.detections] == ["head"]
    assert loaded.tags == ["batch", "changed"]


def test_run_update_leaves_samples_when_the_label_cannot_be_applied(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images, labels = leaf(tmp_path)
    missing = images / "c.jpg"
    bad = images / "i.jpg"
    outside = images / "d.jpg"
    write_file(missing)
    write_file(bad)
    Image.new("RGB", (8, 8), color=(20, 30, 40)).save(outside)
    write_file(labels / "i.txt", "nope\n")
    write_file(labels / "d.txt", YOLO_PERSON)
    write_file(labels / "zzz.txt", YOLO_PERSON)
    dataset = MemoryDataset()
    missing_id = dataset.add(
        "s-c",
        "/library/c.jpg",
        tags=["keep"],
        sha256="other-c",
        phash="phash-c",
        ground_truth=fo.Detections(
            detections=[fo.Detection(label="person", bounding_box=[0.1, 0.1, 0.1, 0.1])]
        ),
    )
    bad_id = dataset.add(
        "s-i",
        "/library/i.jpg",
        sha256="other-i",
        phash="phash-i",
        ground_truth=fo.Detections(
            detections=[fo.Detection(label="person", bounding_box=[0.2, 0.2, 0.2, 0.2])]
        ),
    )
    assert update.run_update(dataset, images, labels, ["person"], ["batch"], False) == 0
    assert dataset.count() == 2
    assert [item.bounding_box for item in dataset[missing_id].ground_truth.detections] == [[0.1, 0.1, 0.1, 0.1]]
    assert dataset[missing_id].tags == ["keep"]
    assert [item.bounding_box for item in dataset[bad_id].ground_truth.detections] == [[0.2, 0.2, 0.2, 0.2]]
    csv_path = next((tmp_path / "tmp").glob("update_yolo_labels_*.csv"))
    with csv_path.open(encoding="utf-8") as handle:
        issues = {row["issue"] for row in csv.DictReader(handle)}
        assert issues == {"missing_label", "parse_error", "unmatched", "orphan_label"}


def test_run_update_rejects_an_empty_image_dir(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    images, labels = leaf(tmp_path)
    write_file(labels / "zzz.txt", YOLO_PERSON)
    dataset = MemoryDataset()
    dataset.add("s-keep", "/library/keep.jpg", sha256="abc", phash="def")
    assert update.run_update(dataset, images, labels, ["person"], ["batch"], False) == 1
    assert dataset.count() == 1


def test_run_update_requires_hash_fields(tmp_path: Path):
    images, labels = leaf(tmp_path)
    write_file(images / "a.jpg")
    write_file(labels / "a.txt", YOLO_PERSON)
    dataset = MemoryDataset()
    dataset.add("s-a", "/library/a.jpg", tags=["keep"])
    assert update.run_update(dataset, images, labels, ["person"], ["batch"], False) == 1
    assert dataset["s-a"].tags == ["keep"]


def test_main_missing_dataset_and_file_path(tmp_path: Path, monkeypatch):
    images, labels = leaf(tmp_path)
    write_file(images / "a.jpg")
    monkeypatch.setattr(update.fo, "dataset_exists", lambda name: False)
    code = update.main(
        [
            "--dataset",
            "does-not-exist",
            "--images-dir",
            str(images),
            "--label-dir",
            str(labels),
            "--classes",
            "person",
            "--sample-tags",
            "batch",
        ]
    )
    assert code == 1
    image = tmp_path / "a.jpg"
    write_file(image)
    assert (
        update.main(
            [
                "--dataset",
                "does-not-exist",
                "--images-dir",
                str(image),
                "--label-dir",
                str(labels),
                "--classes",
                "person",
                "--sample-tags",
                "batch",
            ]
        )
        == 1
    )
