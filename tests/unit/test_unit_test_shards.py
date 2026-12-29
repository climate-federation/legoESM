import ast
import json
from pathlib import Path

from scripts.matrix import unit_test_shards as uts


def test_every_file_lands_in_exactly_one_shard():
    files = uts.test_files()
    table = {f: float(i % 7) for i, f in enumerate(files[::2])}
    shards = uts.assign(files, table, 5)
    flat = [f for s in shards for f in s]
    assert sorted(flat) == files and len(flat) == len(set(flat))
    assert "tests/unit/test_unit_test_shards.py" in flat


def test_greedy_balance_and_new_files_round_robin():
    files = ["a", "b", "c", "d", "e", "f"]
    shards = uts.assign(files, {"a": 10.0, "b": 6.0, "c": 4.0}, 2)
    assert shards == [["a", "d", "f"], ["b", "c", "e"]]


def test_durations_from_junit_sums_per_file(tmp_path: Path):
    xml = tmp_path / "j.xml"
    xml.write_text(
        '<testsuites><testsuite>'
        '<testcase classname="tests.unit.test_x" name="a" time="1.5"/>'
        '<testcase classname="tests.unit.test_x.TestK" name="b" time="2.0"/>'
        '<testcase classname="tests.unit.sub.test_y" name="c" time="0.5"/>'
        '<testcase classname="tests.unit.z_test.TestK" name="d" time="1.0"/>'
        '</testsuite></testsuites>')
    assert uts.durations_from_junit(xml) == {
        "tests/unit/sub/test_y.py": 0.5, "tests/unit/test_x.py": 3.5,
        "tests/unit/z_test.py": 1.0}



def test_an_empty_shard_fails_instead_of_printing_nothing(monkeypatch, capsys):
    monkeypatch.setattr(uts, "test_files", lambda: ["only.py"])
    assert uts.main(["--shards", "2", "--index", "1"]) == 1
    assert capsys.readouterr().out == ""
    assert uts.main(["--shards", "2", "--index", "0"]) == 0


def test_surfdata_manifest_and_github_routing(capsys):
    manifest = json.loads(uts.SURFDATA.read_text())
    assert manifest["reason"].strip() and manifest["files"]
    expected = []
    for path, names in manifest["files"].items():
        source = uts.REPO / path
        assert source.is_file() and names and len(names) == len(set(names))
        tree = ast.parse(source.read_text())
        assert any(isinstance(node, ast.ImportFrom)
                   and node.module == "tests._land_surfdata"
                   and any(alias.name == "require_surfdata" for alias in node.names)
                   for node in ast.walk(tree))
        # Some tests reach require_surfdata via _build_driver or _small_cfg.
        calls = {
            fn.name: {node.func.id for node in ast.walk(fn)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
            for fn in tree.body if isinstance(fn, ast.FunctionDef)
        }
        for name in names:
            # pytest --deselect matches prefixes, including parametrized cases.
            assert [key for key in calls if key.startswith(name)] == [name]
            assert "require_surfdata" in calls[name] or any(
                "require_surfdata" in calls.get(helper, ()) for helper in calls[name]
            ), (path, name)
            expected.append(f"{path}::{name}")

    assert uts.main(["--slurm-surfdata"]) == 0
    assert capsys.readouterr().out.splitlines() == expected
    assert uts.main(["--github", "--shards", "1", "--index", "0"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert uts.MPI_BENCH in uts.test_files()
    assert [row[0] for row in rows] == [p for p in uts.test_files() if p != uts.MPI_BENCH]
    assert sorted(arg for _, *args in rows for arg in args) == sorted(
        f"--deselect={node}" for node in expected)
    for path, *args in rows:
        assert all(arg.startswith(f"--deselect={path}::") for arg in args)
