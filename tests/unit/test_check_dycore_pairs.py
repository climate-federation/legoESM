"""The acceptance check passes good pairs and misses each planted defect."""
from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

from scripts.validate.check_dycore_pairs import LEVELS, NATIVE, check, main

BARS = dict(mass_rel=1e-12, energy_w_m2=1e-3, warm_seconds=300.0, total_bytes=1e12, n_planned=10)
AREA = 5.0e14


def _store(d, start, *, shift=0.0, energy=0.0, dry=0.0, vapour=0.0, seconds=200.0,
           native_input=True, value=1.0, drop=None, hole=((), 0.0), sha="a"):
    d.mkdir(exist_ok=True)
    np.savez(d / "grid_static.npz", area_m2=np.full(10, AREA / 10),
             ak_pa=np.array([10.0, 0.0, 0.0]), bk=np.array([0.0, 0.5, 1.0]))
    b0 = dict(dry_mass=5e18, vapour_mass=1e16, closed_energy=1.3e24)
    b1 = dict(dry_mass=5e18 * (1 + dry), vapour_mass=1e16 * (1 + vapour),
              closed_energy=1.3e24 + energy * AREA * 10800.0)
    data = {}
    for k in NATIVE - {drop}:
        data[k] = ("x", np.full(3, value, np.float32))
        if native_input:
            data[f"in_{k}"] = ("x", np.ones(3, np.float32))
    for k in {f"{end}_{v}" for v in LEVELS for end in ("in", "out")} - {drop}:  # NaN: below ground
        data[k] = (("x", "plev"), np.array([[1.0, np.nan]] * 3, np.float32))
    for k in ("in_ps", "out_ps"):
        data[k] = ("x", np.full(3, 9e4, np.float32))
    for k in hole[0]:
        data[k][1][0] = hole[1]
    sample = json.dumps(dict(budgets_start=b0, budgets_end=b1, seconds=dict(advance=seconds)))
    ds = xr.Dataset(data, coords=dict(plev=[5e4, 1e5]),
                    attrs=dict(hours=3.0, delta_t_k=shift, sample=sample,
                               **({"git_sha": sha} if sha else {})))
    ds.to_zarr(str(d / f"{start}.zarr"), mode="w")


@pytest.fixture
def case(tmp_path):
    starts = ["1940-01-04T00", "1940-03-09T00", "1940-07-19T00"]
    rows = [dict(split="train", shift_k=0, start=s) for s in starts]
    rows.append(dict(split="train", shift_k=-4, start=starts[0]))
    m = tmp_path / "m.json"
    m.write_text(json.dumps(dict(rows=rows)))
    base, cold = tmp_path / "dT0", tmp_path / "dTm4"
    _store(base, starts[0], seconds=1000.0)              # compiles: not a warm time
    for s in starts[1:]:
        _store(base, s, energy=5e-4)
    _store(cold, starts[0], shift=-4.0)
    return {0.0: base, -4.0: cold}, m, starts


def test_good_pairs_meet_every_bar(case, tmp_path):
    dirs, m, _ = case
    rows, summary, failures = check(dirs, m, **BARS)
    assert failures == [] and len(rows) == 4
    assert summary["n_warm"] == 2 and summary["warm_median_s"] == 200.0
    assert rows[2]["energy_w_m2"] == pytest.approx(5e-4, rel=1e-3)
    argv = [f"--dir={k}={v}" for k, v in dirs.items()] + [
        f"--manifest={m}", f"--out-json={tmp_path / 'o.json'}", "--mass-rel=1e-12",
        "--energy-w-m2=1e-3", "--warm-seconds=300", "--total-bytes=1e12", "--n-planned=10"]
    assert main(argv) == 0
    assert main([*argv, "--energy-w-m2=1e-4"]) == 1
    assert json.loads((tmp_path / "o.json").read_text())["failures"]


@pytest.mark.parametrize("defect, message", [
    (dict(energy=2e-3), "energy_w_m2"),
    (dict(energy=-2e-3), "energy_w_m2"),
    (dict(energy=np.nan), "energy_w_m2"),
    (dict(dry=1e-11), "dry_rel"),
    (dict(vapour=-1e-11), "vapour_rel"),
    (dict(native_input=False), "native input"),
    (dict(drop="state_w"), "native input"),
    (dict(drop="out_t"), "pressure-level input"),
    (dict(hole=(["out_t"], np.inf)), "infinities in the pressure-level output"),
    (dict(hole=(["in_z"], np.nan)), "infinities in the pressure-level input"),
    (dict(hole=(["in_u"], 1.0)), "infinities in the pressure-level input"),
    (dict(hole=(["out_ps"], np.nan)), "infinities in the pressure-level output"),
    (dict(hole=([f"out_{k}" for k in "ztuvwq"], np.nan)), "the pressure-level output"),
    (dict(sha="b"), "made by 2 commits"),
    (dict(value=np.nan), "non-finite native"),
    (dict(shift=2.0), "made with"),
    (dict(seconds=900.0), "warm median"),
])
def test_each_planted_defect_is_missed(case, defect, message):
    dirs, m, starts = case
    _store(dirs[0.0], starts[1], **defect)
    failures = [f for f in check(dirs, m, **BARS)[2] if "other arrays than" not in f]
    assert len(failures) == 1 and message in failures[0]


@pytest.mark.parametrize("shift, start", [(0.0, 1), (-4.0, 0)])   # -4 K: its directory's only one
def test_a_store_of_another_size_is_missed(case, shift, start):
    dirs, m, starts = case
    store = dirs[shift] / f"{starts[start]}.zarr"
    ds = xr.open_zarr(str(store)).load()
    ds.isel(x=slice(0, 2)).to_zarr(str(store), mode="w")          # all fields there, finite
    failures = check(dirs, m, **BARS)[2]
    assert failures and all("other arrays than" in f for f in failures)


def test_directories_by_different_commits_are_missed(case):
    dirs, m, starts = case
    _store(dirs[-4.0], starts[0], shift=-4.0, sha="b")            # each directory by one commit
    assert check(dirs, m, **BARS)[2] == ["made by 2 commits: ['a', 'b']"]


def test_stores_without_a_recorded_commit_are_missed(case):
    dirs, m, starts = case
    for s in starts:
        _store(dirs[0.0], s, sha=None)
    _store(dirs[-4.0], starts[0], shift=-4.0, sha=None)
    assert check(dirs, m, **BARS)[2] == ["made by 1 commits: ['None']"]


def test_missing_extra_nonfinite_and_oversized_sets_are_refused(case):
    dirs, m, starts = case
    assert "need" in check(dirs, m, **{**BARS, "total_bytes": 10.0})[2][0]
    assert "manifest has" in check({0.0: dirs[0.0]}, m, **BARS)[2][0]
    _store(dirs[0.0], "1999-01-01T00")
    assert "not the manifest's" in check(dirs, m, **BARS)[2][0]
    (dirs[-4.0] / f"{starts[1]}.NONFINITE").write_text("x")
    assert any("non-finite runs" in f for f in check(dirs, m, **BARS)[2])
