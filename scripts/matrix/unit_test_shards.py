"""Split tests/unit/ test files into balanced CI shards.

    python scripts/matrix/unit_test_shards.py --shards 16 --index 3
        prints the test files of shard 3 (0-based), one per line.
    Add --github to omit the MPI bench and append pytest --deselect options
    for the surfdata cases. Use --slurm-surfdata to print their node IDs.
    python scripts/matrix/unit_test_shards.py --update-from junit.xml
        rewrites the committed per-file duration table from a JUnit report.

Files in the table are placed largest first on the currently lightest shard;
files missing from it (new tests) are dealt round-robin by sorted path, so
every file lands in exactly one shard.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SURFDATA = Path(__file__).with_name("unit_surfdata_slurm.json")
MPI_BENCH = "tests/unit/test_bench_coupled_latlon.py"
TABLE = Path(__file__).with_name("unit_test_durations.json")


def test_files(root: Path = REPO) -> list[str]:
    unit = root / "tests/unit"
    found = set(unit.rglob("test_*.py")) | set(unit.rglob("*_test.py"))
    return sorted(str(p.relative_to(root)) for p in found)


def assign(files: list[str], durations: dict[str, float], n: int) -> list[list[str]]:
    shards: list[list[str]] = [[] for _ in range(n)]
    load = [0.0] * n
    known = sorted((f for f in files if f in durations), key=lambda f: (-durations[f], f))
    for f in known:
        i = load.index(min(load))
        shards[i].append(f)
        load[i] += durations[f]
    for k, f in enumerate(f for f in files if f not in durations):
        shards[k % n].append(f)
    return [sorted(s) for s in shards]


def durations_from_junit(path: Path) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for case in ET.parse(path).getroot().iter("testcase"):
        mod = case.get("classname", "").split(".")
        # classname is "tests.unit.test_x" or "tests.unit.test_x.TestClass"
        while mod and not (mod[-1].startswith("test_") or mod[-1].endswith("_test")):
            mod.pop()
        if mod:
            out["/".join(mod) + ".py"] += float(case.get("time", 0.0))
    return {k: round(v, 1) for k, v in sorted(out.items())}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--shards", type=int)
    p.add_argument("--index", type=int)
    p.add_argument("--update-from", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--github", action="store_true")
    mode.add_argument("--slurm-surfdata", action="store_true")
    a = p.parse_args(argv)
    if a.github or a.slurm_surfdata:
        cases = json.loads(SURFDATA.read_text())["files"]
        if a.slurm_surfdata:
            for path, names in cases.items():
                for name in names:
                    print(f"{path}::{name}")
            return 0
    if a.update_from:
        TABLE.write_text(json.dumps(durations_from_junit(a.update_from), indent=0) + "\n")
        return 0
    if a.shards is None or a.index is None or not 0 <= a.index < a.shards:
        p.error("need --shards N and --index i with 0 <= i < N")
    table = json.loads(TABLE.read_text()) if TABLE.exists() else {}
    eligible = test_files()
    if a.github:
        eligible = [path for path in eligible if path != MPI_BENCH]
    files = assign(eligible, table, a.shards)[a.index]
    if not files:
        # An empty list would make pytest collect the whole repository.
        print(f"shard {a.index} of {a.shards} selected no test files", file=sys.stderr)
        return 1
    for path in files:
        names = cases.get(path, ()) if a.github else ()
        print(path, *(f"--deselect={path}::{name}" for name in names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
