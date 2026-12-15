"""The round-342 CORE window loader on a synthetic deck (no data files needed)."""

from __future__ import annotations

from pathlib import Path

import jax
import netCDF4
import numpy as np
import pytest
from legoesm.core.numerics_mode import numerics_scope

from scripts.validate.ocean_fidelity.orca2_l4 import (
    nemo_testcase_l4_orca2_round342_s4_year_driver as r342_driver,
)

o1 = r342_driver.o1
SOURCE_SHAPE = (5, 7)
TARGET_SHAPE = (3, 4)
# 12 steps reach 6 six-hourly, 2 daily and all 12 monthly records.
MAX_STEPS = 12
CADENCE = {"u_10": 1460, "v_10": 1460, "t_10": 1460, "q_10": 1460, "slp.": 1460,
           "ncar_rad": 365, "ncar_precip": 12}


@pytest.fixture(autouse=True)
def _x64():
    previous = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def _write_manifest(root: Path) -> Path:
    manifest = root / "input_files.sha256"
    manifest.write_text("".join(
        f"{r342_driver.sha256_file(path)}  {path.name}\n"
        for path in sorted(root.glob("*.nc"))
    ))
    return manifest


def _synthetic_deck(root: Path) -> Path:
    rng = np.random.default_rng(342)
    variables: dict[str, list[str]] = {}
    for _field, filename, variable, _bicubic in o1.FIELD_SPECS:
        variables.setdefault(filename, []).append(variable)
    for filename, names in variables.items():
        count = next(n for key, n in CADENCE.items() if filename.startswith(key))
        with netCDF4.Dataset(root / filename, "w") as ds:
            ds.createDimension("time", count)
            ds.createDimension("y", SOURCE_SHAPE[0])
            ds.createDimension("x", SOURCE_SHAPE[1])
            for name in names:
                ds.createVariable(name, "f8", ("time", "y", "x"))[:] = rng.uniform(
                    -1.0, 1.0, (count, *SOURCE_SHAPE))
    for filename, planes in (("weights_core2_orca2_bilin.nc", 4),
                             ("weights_core2_orca2_bicub.nc", 16)):
        with netCDF4.Dataset(root / filename, "w") as ds:
            ds.createDimension("y", TARGET_SHAPE[0])
            ds.createDimension("x", TARGET_SHAPE[1])
            for k in range(1, 5):
                ds.createVariable(f"src{k:02d}", "f8", ("y", "x"))[:] = rng.integers(
                    1, SOURCE_SHAPE[0] * SOURCE_SHAPE[1] + 1, TARGET_SHAPE)
            for k in range(1, planes + 1):
                ds.createVariable(f"wgt{k:02d}", "f8", ("y", "x"))[:] = rng.uniform(
                    -0.2, 1.0, TARGET_SHAPE)
    with netCDF4.Dataset(root / "ORCA_R2_zps_domcfg.nc", "w") as ds:
        ds.createDimension("y", TARGET_SHAPE[0])
        ds.createDimension("x", TARGET_SHAPE[1])
        for name, (lo, hi) in (("glamt", (-170, 170)), ("glamv", (-170, 170)),
                               ("gphit", (-60, 60)), ("gphiv", (-60, 60))):
            ds.createVariable(name, "f8", ("y", "x"))[:] = rng.uniform(lo, hi, TARGET_SHAPE)
    return _write_manifest(root)


def _load(root: Path, manifest: Path, mode: str | None) -> dict[str, np.ndarray]:
    if mode is None:
        return r342_driver.load_core_window_for_steps(root, manifest, MAX_STEPS)
    with numerics_scope(mode):
        return r342_driver.load_core_window_for_steps(root, manifest, MAX_STEPS)


def _assert_bits_equal(got: dict, want: dict) -> None:
    assert sorted(got) == sorted(want) == sorted(f for f, *_ in o1.FIELD_SPECS)
    for name in want:
        assert got[name].dtype == want[name].dtype == np.float64, name
        assert got[name].shape == want[name].shape, name
        assert got[name].tobytes() == want[name].tobytes(), name


@pytest.mark.parametrize("mode", [None, "nemo_fast"])
def test_core_window_matches_eager_bitwise(tmp_path: Path, mode: str | None) -> None:
    manifest = _synthetic_deck(tmp_path)
    loaded = _load(tmp_path, manifest, mode)
    with jax.disable_jit():
        eager = _load(tmp_path, manifest, mode)
    _assert_bits_equal(loaded, eager)
    assert loaded["precip_raw"].shape == (12, *TARGET_SHAPE)


def test_core_window_compiles_once_per_kind_outside_nemo_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _synthetic_deck(tmp_path)
    calls: list[tuple[bool, bool]] = []
    interp = o1.nemo_fld_interp

    def spy(source, indices, weights, *, bicubic):
        calls.append((isinstance(source, jax.core.Tracer), bicubic))
        return interp(source, indices, weights, bicubic=bicubic)

    monkeypatch.setattr(o1, "nemo_fld_interp", spy)
    compiled = _load(tmp_path, manifest, None)
    assert sorted(calls) == [(True, False), (True, True)]
    calls.clear()
    fast = _load(tmp_path, manifest, "nemo_fast")
    records = {kind: sum(compiled[field].shape[0] for field, _f, _v, b in o1.FIELD_SPECS
                         if b == kind) for kind in (False, True)}
    assert records == {False: 46, True: 12}
    assert sorted(calls) == ([(False, False)] * 46) + ([(False, True)] * 12)
    _assert_bits_equal(fast, compiled)


def test_core_window_refuses_source_index_outside_record(tmp_path: Path) -> None:
    _synthetic_deck(tmp_path)
    with netCDF4.Dataset(tmp_path / "weights_core2_orca2_bilin.nc", "a") as ds:
        # One-based, so this decodes to the first index past the record.
        ds["src01"][0, 0] = SOURCE_SHAPE[0] * SOURCE_SHAPE[1] + 1
    manifest = _write_manifest(tmp_path)
    with pytest.raises(r342_driver.common.GateError,
                       match="CORE source index outside the T_10_MOD record"):
        r342_driver.load_core_window_for_steps(tmp_path, manifest, MAX_STEPS)
