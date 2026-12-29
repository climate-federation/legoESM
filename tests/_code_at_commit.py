"""Bit-for-bit "unchanged since commit X" checks that hold on every machine.

The bits of a result depend on the processor and on the JAX, NumPy and libm
versions, so stored bits only match where they were written (#2969).  The code of
the reference commit is therefore run again, here and now, on the same inputs.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

_CHILD = """
import importlib.util, pathlib, sys
import numpy as np
path, func, out = sys.argv[1:]
spec = importlib.util.spec_from_file_location("reference_case", path)
case = importlib.util.module_from_spec(spec)
sys.modules["reference_case"] = case
spec.loader.exec_module(case)
arrays = getattr(case, func)()
tree = pathlib.Path.cwd().resolve()
for name, module in tuple(sys.modules.items()):
    file = getattr(module, "__file__", None)
    if name.split(".")[0] in ("legoesm", "scripts") and file:
        if not pathlib.Path(file).resolve().is_relative_to(tree):
            raise SystemExit(f"{name} is today's code: {file}")
np.savez(out, **arrays)
"""


def tree_at(commit: str, tmp_path: Path, paths: tuple[str, ...] = ()) -> Path:
    """The packages (plus the repository ``paths``) of ``commit``, unpacked.  Unlike
    a shared clone, git archive also works in a clone without the old files (blobs)."""
    tree = tmp_path / commit
    tree.mkdir()
    archive = subprocess.run(["git", "archive", commit, "packages", "src", *paths],
                             cwd=REPO, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=archive, check=True)
    return tree


def arrays_at(commit: str, file: str, func: str, tmp_path: Path,
              paths: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """``func()`` of today's test ``file``, run in its own process on the
    packages (plus the repository ``paths``) of ``commit``.  Other test modules
    it imports are today's; ``legoesm`` and ``scripts`` never are."""
    tree = tree_at(commit, tmp_path, paths)
    case = tree / Path(file).resolve().relative_to(REPO)
    case.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(file, case)
    roots = (tree / "src", *sorted((tree / "packages").iterdir()), tree, REPO)
    out = tmp_path / f"{commit}.npz"
    child = subprocess.run(
        [sys.executable, "-c", _CHILD, str(case), func, str(out)], cwd=tree,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, roots))},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert child.returncode == 0, child.stdout[-4000:]
    with np.load(out) as saved:
        return dict(saved)


def assert_same_bits(actual: dict, reference: dict) -> None:
    assert reference and actual.keys() == reference.keys()
    for key, want in reference.items():
        got = np.asarray(actual[key])
        assert (got.shape, got.dtype) == (want.shape, want.dtype), key
        assert got.tobytes() == want.tobytes(), key
