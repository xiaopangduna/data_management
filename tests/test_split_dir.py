import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "split_dir", Path(__file__).parents[1] / "scripts/split_dir.py"
)
split_dir = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split_dir)


def write_file(path: Path, data: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
    return path


def test_cli_defaults():
    args = split_dir.parse_args(["--src", "/src", "--out", "/out"])
    assert args.src == Path("/src")
    assert args.out == Path("/out")
    assert args.size == 5000
    assert not args.dry_run


def test_size_must_be_positive():
    with pytest.raises(SystemExit):
        split_dir.parse_args(["--src", "/src", "--out", "/out", "--size", "0"])


def test_splits_files_without_type_filter(tmp_path: Path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    write_file(src / "c.jpg")
    write_file(src / "a.json")
    write_file(src / "b.txt")
    write_file(src / "nested" / "skip.png")
    args = split_dir.parse_args(["--src", str(src), "--out", str(out), "--size", "2"])

    assert split_dir.run(args) == 0

    assert sorted(path.name for path in (out / "group_00").iterdir()) == ["a.json", "b.txt"]
    assert sorted(path.name for path in (out / "group_01").iterdir()) == ["c.jpg"]
    assert (src / "nested" / "skip.png").is_file()
    assert [path.name for path in src.iterdir() if not path.is_dir()] == []


def test_dry_run_does_not_move(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    src = tmp_path / "src"
    out = tmp_path / "out"
    write_file(src / "a.jpg")
    write_file(src / "b.json")
    args = split_dir.parse_args(
        ["--src", str(src), "--out", str(out), "--size", "1", "--dry-run"]
    )

    assert split_dir.run(args) == 0

    output = capsys.readouterr().out
    assert "mode=dry-run" in output
    assert "group_00: 1" in output
    assert "group_01: 1" in output
    assert (src / "a.jpg").is_file()
    assert (src / "b.json").is_file()
    assert not out.exists()


def test_refuses_nonempty_group_before_moving(tmp_path: Path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    write_file(src / "a.jpg", "keep")
    write_file(src / "b.json", "keep")
    write_file(out / "group_00" / "old.txt", "old")
    args = split_dir.parse_args(["--src", str(src), "--out", str(out), "--size", "1"])

    with pytest.raises(ValueError, match="group directory is not empty"):
        split_dir.run(args)

    assert (src / "a.jpg").read_text() == "keep"
    assert (src / "b.json").read_text() == "keep"
    assert (out / "group_01").exists() is False


def test_group_width_grows_with_group_count():
    assert split_dir.group_width(1) == 2
    assert split_dir.group_width(100) == 2
    assert split_dir.group_width(101) == 3
