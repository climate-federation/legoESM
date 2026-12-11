"""Shared NEMO ``fld_read`` weighted-map regressions."""

from __future__ import annotations

import os
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm.ocean.forcing.nemo_fld_read import (
    decode_source_indices,
    nemo_fld_interp,
    read_netcdf_variable_cached,
    rotate_en_to_ij,
)


def test_decode_source_indices_preserves_nemo_fortran_flat_values():
    tables = np.array([[[1.0]], [[2.0]], [[5.0]], [[6.0]]])
    np.testing.assert_array_equal(
        decode_source_indices(tables), np.array([[[0]], [[1]], [[4]], [[5]]])
    )
    malformed = tables.copy()
    malformed[0, 0, 0] = 1.5
    with pytest.raises(ValueError, match="positive integer"):
        decode_source_indices(malformed)


def test_bilinear_map_runs_through_production_jit_in_source_order():
    source = np.arange(12.0, dtype=np.float64).reshape(3, 4)
    indices = np.array(
        [
            [[0, 1], [4, 5]],
            [[1, 2], [5, 6]],
            [[4, 5], [8, 9]],
            [[5, 6], [9, 10]],
        ],
        dtype=np.int64,
    )
    weights = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)[:, None, None]
    weights = np.broadcast_to(weights, indices.shape)
    expected = np.zeros(indices.shape[1:], dtype=np.float64)
    flat = source.reshape(-1)
    for corner in range(4):
        expected = expected + weights[corner] * flat[indices[corner]]
    actual = np.asarray(
        jax.jit(lambda x, i, w: nemo_fld_interp(x, i, w, bicubic=False))(
            source, indices, weights
        )
    )
    np.testing.assert_array_equal(actual, expected)


def test_bicubic_map_keeps_three_complete_gradient_loops():
    source = np.arange(30.0, dtype=np.float64).reshape(5, 6)
    indices = np.array([[[7]], [[8]], [[13]], [[14]]], dtype=np.int64)
    weights = np.arange(1.0, 17.0, dtype=np.float64).reshape(16, 1, 1) / 100.0
    flat = source.reshape(-1)
    expected = np.array([[0.0]], dtype=np.float64)
    for corner in range(4):
        expected = expected + weights[corner] * flat[indices[corner]]
    differences = []
    for corner in range(4):
        point = int(indices[corner, 0, 0])
        jj, ii = divmod(point, source.shape[1])
        di = source[jj, ii + 1] - source[jj, ii - 1]
        dj = source[jj + 1, ii] - source[jj - 1, ii]
        dij = (
            source[jj + 1, ii + 1] - source[jj + 1, ii - 1]
            - (source[jj - 1, ii + 1] - source[jj - 1, ii - 1])
        )
        differences.append((di, dj, dij))
    for offset, scale, component in ((4, 0.5, 0), (8, 0.5, 1), (12, 0.25, 2)):
        for corner in range(4):
            expected = (
                expected
                + weights[corner + offset] * scale * differences[corner][component]
            )
    actual = np.asarray(
        jax.jit(lambda x, i, w: nemo_fld_interp(x, i, w, bicubic=True))(
            source, indices, weights
        )
    )
    np.testing.assert_array_equal(actual, expected)


def test_rotation_geographic_arm_is_identity_under_jit():
    u = np.array([[1.0, -2.0]], dtype=np.float64)
    v = np.array([[3.0, 4.0]], dtype=np.float64)
    ui, vj = jax.jit(rotate_en_to_ij)(u, v, np.ones_like(u), np.zeros_like(u))
    np.testing.assert_array_equal(np.asarray(ui), u)
    np.testing.assert_array_equal(np.asarray(vj), v)


def _write_records(path, name, values, **attrs):
    import netCDF4  # noqa: N813

    with netCDF4.Dataset(path, "w") as ds:
        for axis, size in zip(("t", "z", "y", "x"), values.shape):
            ds.createDimension(axis, size)
        var = ds.createVariable(name, "f4", ("t", "z", "y", "x")[: values.ndim], zlib=True)
        var.setncatts(attrs)
        var[:] = values


def _records():
    values = np.arange(12 * 31 * 3 * 4, dtype=np.float32).reshape(12, 31, 3, 4) / 7.0 - 50.0
    values[0, 0, 0, 0] = -0.0
    values[5, 3, 1, 2] = 1.0e3  # outside valid_max: masked on an auto-masked read
    return values


@pytest.mark.parametrize("auto_maskandscale", [True, False])
def test_cached_variable_equals_per_record_reads_and_is_read_only(tmp_path, auto_maskandscale):
    import netCDF4  # noqa: N813

    path = tmp_path / "t.nc"
    _write_records(path, "votemper", _records(), valid_min=-100.0, valid_max=100.0)
    cached = read_netcdf_variable_cached(path, "votemper", auto_maskandscale=auto_maskandscale)
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_maskandscale(auto_maskandscale)
        for index in range(12):
            record = np.asarray(ds.variables["votemper"][index, :30], dtype=np.float64)
            assert cached[index, :30].tobytes() == record.tobytes()
    assert np.signbit(cached[0, 0, 0, 0])
    with pytest.raises(ValueError, match="read-only"):
        cached[0, 0, 0, 0] = 1.0


def test_mask_mode_is_applied_and_cached_separately(tmp_path):
    import netCDF4  # noqa: N813

    path = tmp_path / "packed.nc"
    _write_records(path, "CHLA", _records(), scale_factor=np.float32(0.5),
                   add_offset=np.float32(1.0))
    scaled = read_netcdf_variable_cached(path, "CHLA", auto_maskandscale=True)
    packed = read_netcdf_variable_cached(path, "CHLA", auto_maskandscale=False)
    assert scaled.tobytes() != packed.tobytes()
    for mode, cached in ((True, scaled), (False, packed)):
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_maskandscale(mode)
            record = np.asarray(ds.variables["CHLA"][:], dtype=np.float64)
        assert cached.tobytes() == record.tobytes()


def _watch_netcdf_opens(monkeypatch, *, allow):
    """Record NetCDF opens from here on; an open beyond ``allow`` fails the test."""
    import netCDF4  # noqa: N813

    real, opened = netCDF4.Dataset, []

    def watched(*args, **kwargs):
        opened.append(args[0])
        if len(opened) > allow:
            raise AssertionError("NetCDF file opened again")
        return real(*args, **kwargs)

    monkeypatch.setattr(netCDF4, "Dataset", watched)
    return opened


def test_warm_read_opens_no_file_and_a_replaced_file_is_reread(tmp_path, monkeypatch):
    path = tmp_path / "s.nc"
    _write_records(path, "vosaline", _records())
    first = read_netcdf_variable_cached(path, "vosaline", auto_maskandscale=True)
    _watch_netcdf_opens(monkeypatch, allow=0)
    assert read_netcdf_variable_cached(path, "vosaline", auto_maskandscale=True) is first
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    with pytest.raises(AssertionError, match="opened again"):
        read_netcdf_variable_cached(path, "vosaline", auto_maskandscale=True)


def test_orca2_ts_builder_reads_each_deck_file_once(tmp_path, monkeypatch):
    from legoesm.ocean.fidelity.nemo_testcase_recipe import build_orca2_ts_at_step

    temperature, salinity = tmp_path / "t.nc", tmp_path / "s.nc"
    _write_records(temperature, "votemper", _records())
    _write_records(salinity, "vosaline", _records() + np.float32(35.0))
    tmask = np.ones((3, 4, 30), dtype=bool)

    def build(kt):
        return build_orca2_ts_at_step(temperature, salinity, tmask, kt=kt, dt_s=5400.0,
                                      apply_hand_alterations=False)

    opened = _watch_netcdf_opens(monkeypatch, allow=2)
    cold = {kt: build(kt) for kt in (1, 2920)}
    assert sorted(map(str, opened)) == sorted(map(str, (temperature, salinity)))
    for kt in (1, 2920, 1460):
        warm = build(kt)
        if kt in cold:
            for got, want in zip(warm, cold[kt]):
                assert got.tobytes() == want.tobytes()


SHIPPED_ORCA2_DECK = Path("/data/abyssal/dbalwada/nemo-testcases-l4/inputs/ORCA2_ICE_v5.0.0")


@pytest.mark.skipif(not SHIPPED_ORCA2_DECK.is_dir(), reason="needs the shipped ORCA2 deck")
def test_orca2_damping_builder_warm_call_opens_no_file(monkeypatch):
    from legoesm.ocean.fidelity.nemo_testcase_recipe import build_orca2_damping_for_step

    tmask = np.ones((148, 180, 30), dtype=bool)
    cold = build_orca2_damping_for_step(SHIPPED_ORCA2_DECK, tmask, kt=1, dt_s=5400.0)
    _watch_netcdf_opens(monkeypatch, allow=0)
    warm = build_orca2_damping_for_step(SHIPPED_ORCA2_DECK, tmask, kt=1, dt_s=5400.0)
    for got, want in zip(warm[:3], cold[:3]):
        assert np.asarray(got).tobytes() == np.asarray(want).tobytes()
    build_orca2_damping_for_step(SHIPPED_ORCA2_DECK, tmask, kt=1460, dt_s=5400.0)
