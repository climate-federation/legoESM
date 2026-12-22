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
