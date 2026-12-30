"""Delete sample fields from a FiftyOne dataset."""
import importlib.util
import sys
from pathlib import Path

import fiftyone as fo
import pytest
from PIL import Image

ROOT = Path(__file__).parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


delete = load_script("delete_sample_fields")


def test_parse_args_rejects_reserved_and_nested_fields():
    args = delete.parse_args(
        ["--dataset", "public_data", "--fields", "pred_owlv2_large,eval_fp", "--dry-run"]
    )
    assert args.fields == ["pred_owlv2_large", "eval_fp"]
    assert args.sample_tags == []
    assert args.dry_run is True
    tagged = delete.parse_args(
        [
            "--dataset", "public_data",
            "--fields", "pred_owlv2_large",
            "--sample-tags", "celeba_train,celeba_val",
        ]
    )
    assert tagged.sample_tags == ["celeba_train", "celeba_val"]
    with pytest.raises(SystemExit):
        delete.parse_args(["--dataset", "public_data", "--fields", "ground_truth"])
    with pytest.raises(SystemExit):
        delete.parse_args(["--dataset", "public_data", "--fields", "ground_truth.detections.age"])
    with pytest.raises(SystemExit):
        delete.parse_args(["--dataset", "public_data", "--fields", " "])


def add_sample(dataset: fo.Dataset, directory: Path, tags: list[str], field: str) -> str:
    path = directory / f"{tags[0]}.jpg"
    Image.new("RGB", (8, 8)).save(path)
    sample = fo.Sample(
        filepath=str(path),
        tags=tags,
        ground_truth=fo.Detections(
            detections=[fo.Detection(label="head", bounding_box=[0.2, 0.2, 0.2, 0.2])]
        ),
    )
    sample[field] = fo.Detections(
        detections=[fo.Detection(label="head", bounding_box=[0.1, 0.1, 0.2, 0.2])]
    )
    return str(dataset.add_sample(sample))


def test_dry_run_keeps_schema_and_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = fo.Dataset()
    try:
        sample_id = add_sample(dataset, tmp_path, ["celeba_train"], "pred_owlv2_large")
        args = delete.parse_args(
            ["--dataset", dataset.name, "--fields", "pred_owlv2_large,missing_pred", "--dry-run"]
        )
        assert delete.run(args, dataset) == 0
        dataset.reload()
        assert dataset.has_field("pred_owlv2_large")
        assert len(dataset[sample_id].pred_owlv2_large.detections) == 1
        report = tmp_path / "tmp" / f"delete_sample_fields_{dataset.name}.csv"
        assert "missing_field" in report.read_text(encoding="utf-8")
    finally:
        dataset.delete()


def test_delete_drops_schema_from_every_sample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = fo.Dataset()
    try:
        first = add_sample(dataset, tmp_path, ["celeba_train"], "pred_owlv2_large")
        second = add_sample(dataset, tmp_path, ["celeba_val"], "pred_owlv2_large")
        args = delete.parse_args(["--dataset", dataset.name, "--fields", "pred_owlv2_large"])
        assert delete.run(args, dataset) == 0
        dataset.reload()
        assert dataset.has_field("pred_owlv2_large") is False
        assert dataset.has_field("ground_truth")
        assert len(dataset[first].ground_truth.detections) == 1
        assert dataset[first].tags == ["celeba_train"]
        assert dataset[second].tags == ["celeba_val"]
    finally:
        dataset.delete()


def test_sample_tags_clear_values_and_keep_schema(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = fo.Dataset()
    try:
        train_id = add_sample(dataset, tmp_path, ["celeba_train"], "pred_owlv2_large")
        val_id = add_sample(dataset, tmp_path, ["celeba_val"], "pred_owlv2_large")
        args = delete.parse_args(
            [
                "--dataset", dataset.name,
                "--fields", "pred_owlv2_large",
                "--sample-tags", "celeba_train",
            ]
        )
        assert delete.run(args, dataset) == 0
        dataset.reload()
        assert dataset.has_field("pred_owlv2_large")
        train = dataset[train_id]
        val = dataset[val_id]
        assert train.pred_owlv2_large is None or not train.pred_owlv2_large.detections
        assert len(val.pred_owlv2_large.detections) == 1
    finally:
        dataset.delete()
