from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image


@pytest.fixture
def export(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import export_boxes_to_csv

    return export_boxes_to_csv


@pytest.mark.parametrize("options, expected", [
    ([], [0, 0, 0, 1, 1]),
    (["--label-tags", "head-eye_open_0,head-eye_open_1,body-age_0"], [1, 2]),
])
def test_class_ids_and_tag_filtering(export, tmp_path, options, expected):
    args = export.parse_args([
        "--dataset", "test", "--sample-tags", "train", "--out-dir", str(tmp_path),
        "--labels", "head,body", *options,
    ])
    image = tmp_path / "sample.png"
    Image.new("RGB", (32, 32)).save(image)
    boxes = [
        ("head", ["eye_open_1", "eye_open_1"]),
        ("head", ["eye_open_0", "eye_open_1"]),
        ("head", []),
        ("body", ["age_0"]),
        ("body", ["eye_open_0"]),
        ("face", ["age_0"]),
    ]
    detections = [
        SimpleNamespace(id=str(index), label=label, tags=tags, bounding_box=[0, 0, 1, 1])
        for index, (label, tags) in enumerate(boxes)
    ]
    sample = dict(ground_truth=SimpleNamespace(detections=detections))
    class Sample(dict):
        id = "sample"
        filepath = image

    rows, _, _, counts = export.collect_rows([Sample(sample)], args, tmp_path)
    assert [row["class_id"] for row in rows] == expected
    if options:
        assert [row["label_tag"] for row in rows] == ["head-eye_open_1", "body-age_0"]
        assert counts == {"unmatched_label_tags": 2, "multi_match_label_tags": 1}
