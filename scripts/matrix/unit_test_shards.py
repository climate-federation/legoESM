"""Split tests/unit/ test files into balanced CI shards.

    python scripts/matrix/unit_test_shards.py --shards 16 --index 3
        prints the test files of shard 3 (0-based), one per line.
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
    a = p.parse_args(argv)
    if a.update_from:
        TABLE.write_text(json.dumps(durations_from_junit(a.update_from), indent=0) + "\n")
        return 0
    if a.shards is None or a.index is None or not 0 <= a.index < a.shards:
        p.error("need --shards N and --index i with 0 <= i < N")
    table = json.loads(TABLE.read_text()) if TABLE.exists() else {}
    files = assign(test_files(), table, a.shards)[a.index]
    if not files:
        # An empty list would make pytest collect the whole repository.
        print(f"shard {a.index} of {a.shards} selected no test files", file=sys.stderr)
        return 1
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
