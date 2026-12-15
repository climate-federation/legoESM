"""The saved-score comparison refuses planted evaluation confounds."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "compare_sfno", Path(__file__).resolve().parents[2]
    / "scripts/plot/compare_sfno_dycore_emulators.py")
plotter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plotter)


def test_refuses_equal_count_different_samples_and_changed_persistence(tmp_path):
    one, two = tmp_path / "one.zarr", tmp_path / "two.zarr"
    one.mkdir()
    two.mkdir()
    a = {"data": str(tmp_path), "split": "all", "n_samples": 1,
         "grid": [384, 768], "precision": "single", "sh_env": {},
         "rmse": {"ps": 2.0}, "rmse_persistence": {"ps": 3.0},
         "scored_area_fraction": {"ps": 1.0}}
    assert plotter.incompatibilities(a, a, [str(one)], [str(one)]) == []
    assert "sample paths differ" in plotter.incompatibilities(a, a, [str(one)], [str(two)])
    for key, value in (("rmse_persistence", {"ps": 4.0}), ("precision", "double"),
                       ("scored_area_fraction", {"ps": .5}), ("n_samples", 2)):
        b = copy.deepcopy(a)
        b[key] = value
        assert plotter.incompatibilities(a, b, [str(one)], [str(one)])
    b = copy.deepcopy(a)
    b["rmse"]["ps"] = float("nan")
    assert plotter.incompatibilities(a, b, [str(one)], [str(one)])


def test_reconstructs_absolute_extra_validation_stores(tmp_path):
    score = {"data": str(tmp_path / "base"), "split": "validation"}
    extra = tmp_path / "extra" / "1958-01-01T00.zarr"
    run = {"validation": ["1958-01-01T00.zarr", str(extra)]}
    assert plotter.sample_paths(score, run) == sorted([
        str(tmp_path / "base" / "1958-01-01T00.zarr"), str(extra)])


def test_writes_profiles_and_numbers_but_withholds_mixed_validation(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    store = data / "1958-01-01T00.zarr"
    store.mkdir()
    roots = [tmp_path / "no_shift", tmp_path / "shifts"]
    names = ["ps", *[v + "500" for v in ("z", "t", "u", "v", "w", "q")]]
    for i, root in enumerate(roots):
        root.mkdir()
        (root / "run.json").write_text(json.dumps({"validation": [str(store)] * (1 + i)}))
        for name in plotter.SETS:
            path = root / name
            path.mkdir()
            score = {"run": str(root), "checkpoint": f"epoch_000{i}.eqx", "epoch": i,
                     "data": str(data), "split": "validation" if name == "new_validation" else "all",
                     "n_samples": 1 + i if name == "new_validation" else 1,
                     "grid": [384, 768], "precision": "single", "sh_env": {},
                     "rmse": dict.fromkeys(names, 2.0 + i),
                     "rmse_persistence": dict.fromkeys(names, 4.0),
                     "scored_area_fraction": dict.fromkeys(names, 1.0)}
            (path / "scores.json").write_text(json.dumps(score))
    out = tmp_path / "output"
    args = ["--no-shift-eval", str(roots[0]), "--shift-eval", str(roots[1]), "--out-dir", str(out)]
    plotter.main(args)
    audit = json.loads((out / "audit.json").read_text())
    assert audit["sets"]["new_validation"]["withheld"]
    assert not audit["sets"]["val_dTm4"]["withheld"]
    assert len((out / "rmse.csv").read_text().splitlines()) == 1 + 4 * len(names)
    assert all((out / f).stat().st_size > 0 for f in ("comparison.png", "comparison.pdf"))
    changed = roots[1] / "val_dTp4" / "scores.json"
    score = json.loads(changed.read_text())
    score["epoch"] = 2
    changed.write_text(json.dumps(score))
    with pytest.raises(ValueError, match="checkpoint changes"):
        plotter.main(args)
