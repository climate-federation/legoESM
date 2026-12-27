"""CMOR accumulator sidecar persistence across a restart-chained AMIP run.

The restart-chain launcher resumes each ~10-day SLURM link from a checkpoint,
but the CMOR **monthly** accumulator was recreated empty every link, so a
calendar month (~30 days) never completed within one link and the ``Amon``
means were never written.  The fix persists the three CMOR accumulators
(``SpatialMonthlyAccumulator`` / ``SpatialDailyAccumulator`` / zonal
``MonthlyAccumulator``) to an additive ``cmor_accum_day_*.npz`` sidecar written
next to the checkpoint, and restores it on resume.

These tests pin:

* ``get_state`` / ``set_state`` exact round-trip identity for each accumulator
  (state and ``finalize()`` equal),
* the KEY cross-restart claim — a month split at day 15 across a
  ``save_cmor_accumulators`` → fresh diagnostics → ``load_cmor_accumulators``
  boundary completes, with the monthly mean equal to the exact average of all
  31 daily fields,
* daily + zonal restore through the same sidecar,
* backward-compat (missing sidecar → ``False``, no crash),
* a dims-mismatch / unknown-version ``set_state`` raising ``ValueError``.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from legoesm.diagnostics.monthly_means import (
    MonthlyAccumulator,
    SpatialDailyAccumulator,
    SpatialMonthlyAccumulator,
)

# Tiny CMIP target grid so the payload arrays stay small (res=30° → 6×12).
_RES_DEG = 30.0
_NLAT = 6
_NLON = 12
_NLEV = 4
_MON2D = ("tas", "rsut", "rlut")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _make_diag(output_dir):
    """A minimal CMIP-enabled ``DiagnosticCollector`` (all three accumulators
    + a ``cf_writer``, no NetCDF write until a flush)."""
    from legoesm.driver.diagnostics import DiagnosticCollector

    sigma = np.linspace(0.1, 0.9, _NLEV)
    dsigma = np.full(_NLEV, 1.0 / _NLEV)
    return DiagnosticCollector(
        nlev=_NLEV,
        sigma_full=sigma,
        dsigma=dsigma,
        experiment_id="test",
        cmip_output=True,
        output_dir=str(output_dir),
        cmip_resolution_deg=_RES_DEG,
        n_days=400,
    )


def _day_fields(rng):
    """One day's synthetic fields: 3 named 2-D fields + a 3-D field, float64."""
    base = {
        "tas": 280.0,
        "rsut": 100.0,
        "rlut": 240.0,
    }
    fields_2d = {
        name: (rng.standard_normal((_NLAT, _NLON)) + base[name])
        for name in _MON2D
    }
    field_3d = rng.standard_normal((_NLAT, _NLON, _NLEV)) + 250.0
    return fields_2d, field_3d


def _seq_mean(frames):
    """Sequential float64 mean matching the accumulator's day-by-day sum."""
    acc = np.zeros_like(frames[0], dtype=np.float64)
    for f in frames:
        acc += f.astype(np.float64)
    return acc / len(frames)


# --------------------------------------------------------------------------- #
# get_state / set_state round-trip identity
# --------------------------------------------------------------------------- #
def _assert_spatial_monthly_equal(a, b):
    assert a._call_counts == b._call_counts
    assert a._max_count_ever == b._max_count_ever
    assert set(a._data_2d) == set(b._data_2d)
    assert set(a._data_3d) == set(b._data_3d)
    for store_a, store_b in ((a._data_2d, b._data_2d), (a._data_3d, b._data_3d)):
        for key in store_a:
            assert set(store_a[key]) == set(store_b[key])
            for name in store_a[key]:
                sa, ca = store_a[key][name]
                sb, cb = store_b[key][name]
                assert ca == cb
                np.testing.assert_array_equal(sa, sb)
                assert sa.dtype == sb.dtype == np.float64


def _assert_daily_equal(a, b):
    assert a._call_counts == b._call_counts
    assert a._max_count_ever == b._max_count_ever
    assert a.track_extremes == b.track_extremes
    assert set(a._data) == set(b._data)
    for key in a._data:
        assert set(a._data[key]) == set(b._data[key])
        for name in a._data[key]:
            sa, ca, mna, mxa = a._data[key][name]
            sb, cb, mnb, mxb = b._data[key][name]
            assert ca == cb
            np.testing.assert_array_equal(sa, sb)
            if mna is None:
                assert mnb is None and mxb is None
            else:
                np.testing.assert_array_equal(mna, mnb)
                np.testing.assert_array_equal(mxa, mxb)


def _assert_monthly_zonal_equal(a, b):
    assert a._call_counts == b._call_counts
    assert a._max_count_ever == b._max_count_ever
    assert set(a._data) == set(b._data)
    assert set(a._scalars) == set(b._scalars)
    for key in a._data:
        assert set(a._data[key]) == set(b._data[key])
        for fkey in a._data[key]:
            sa, ca = a._data[key][fkey]
            sb, cb = b._data[key][fkey]
            np.testing.assert_array_equal(sa, sb)
            np.testing.assert_array_equal(ca, cb)
    for key in a._scalars:
        assert set(a._scalars[key]) == set(b._scalars[key])
        for name in a._scalars[key]:
            sa, ca = a._scalars[key][name]
            sb, cb = b._scalars[key][name]
            assert sa == sb  # exact float
            assert ca == cb


def test_spatial_monthly_roundtrip():
    a = SpatialMonthlyAccumulator(nlat=_NLAT, nlon=_NLON, nlev=_NLEV)
    rng = np.random.default_rng(1)
    for doy in (5, 40, 70):  # Jan, Feb, Mar
        f2d, f3d = _day_fields(rng)
        a.add_2d(doy, 0, f2d)
        a.add_3d(doy, 0, {"ta": f3d})
    state = a.get_state()
    b = SpatialMonthlyAccumulator(nlat=_NLAT, nlon=_NLON, nlev=_NLEV)
    b.set_state(state)
    _assert_spatial_monthly_equal(a, b)
    fa = a.finalize(min_sample_fraction=0)
    fb = b.finalize(min_sample_fraction=0)
    assert fa["months"] == fb["months"]
    for k in fa:
        if k == "months":
            continue
        np.testing.assert_array_equal(fa[k], fb[k])


def test_spatial_daily_roundtrip():
    a = SpatialDailyAccumulator(nlat=_NLAT, nlon=_NLON, track_extremes={"tas"})
    rng = np.random.default_rng(2)
    # Two samples on day 5 (non-trivial min/max), one on day 6.
    for doy, n in ((5, 2), (6, 1)):
        for _ in range(n):
            f2d, _ = _day_fields(rng)
            a.add_2d(doy, 0, f2d)
    state = a.get_state()
    b = SpatialDailyAccumulator(nlat=_NLAT, nlon=_NLON, track_extremes={"tas"})
    b.set_state(state)
    _assert_daily_equal(a, b)
    fa = a.finalize(min_sample_fraction=0)
    fb = b.finalize(min_sample_fraction=0)
    assert fa["days"] == fb["days"]
    for k in fa:
        if k == "days":
            continue
        np.testing.assert_array_equal(fa[k], fb[k])


def test_monthly_zonal_roundtrip():
    a = MonthlyAccumulator(nlev=_NLEV, n_lat_bins=8)
    rng = np.random.default_rng(3)
    lat = np.linspace(-89.0, 89.0, 20)
    for doy in (5, 40):
        a.add_2d(doy, 0, {"tas": rng.standard_normal(20) + 280.0}, lat)
        a.add_3d(doy, 0, {"T": rng.standard_normal((20, _NLEV)) + 250.0}, lat)
        a.add_scalar(doy, 0, {"toa": float(rng.standard_normal())})
    state = a.get_state()
    b = MonthlyAccumulator(nlev=_NLEV, n_lat_bins=8)
    b.set_state(state)
    _assert_monthly_zonal_equal(a, b)
    fa = a.finalize(min_sample_fraction=0)
    fb = b.finalize(min_sample_fraction=0)
    assert fa["months"] == fb["months"]
    for k in fa:
        if k in ("months", "lat"):
            continue
        np.testing.assert_array_equal(fa[k], fb[k])


# --------------------------------------------------------------------------- #
# KEY cross-restart test: a month split at day 15 completes on resume.
# --------------------------------------------------------------------------- #
def test_cross_restart_month_completes(tmp_path):
    year = 0
    rng = np.random.default_rng(10)
    # Pre-generate 31 January days so the reference average is exact.
    days = {}  # doy -> (fields_2d, field_3d)
    for doy in range(1, 32):
        days[doy] = _day_fields(rng)

    # --- link 1: accumulate days 1..15 into diagnostics A -----------------
    diag_a = _make_diag(tmp_path / "runA")
    for doy in range(1, 16):
        f2d, f3d = days[doy]
        diag_a._spatial_monthly.add_2d(doy, year, f2d)
        diag_a._spatial_monthly.add_3d(doy, year, {"ta": f3d})
    sidecar = tmp_path / "cmor_accum_day_0015.npz"
    diag_a.save_cmor_accumulators(sidecar)
    assert sidecar.exists()

    # --- link 2: FRESH diagnostics B, restore, accumulate days 16..31 -----
    diag_b = _make_diag(tmp_path / "runB")
    # Fresh accumulator is empty before restore.
    assert diag_b._spatial_monthly.finalize().get("months") == []
    assert diag_b.load_cmor_accumulators(sidecar) is True
    for doy in range(16, 32):
        f2d, f3d = days[doy]
        diag_b._spatial_monthly.add_2d(doy, year, f2d)
        diag_b._spatial_monthly.add_3d(doy, year, {"ta": f3d})

    # Step into February (month 2) and pop the now-complete January.
    data = diag_b._spatial_monthly.pop_completed_months(year, 2)
    assert (year, 1) in data["months"]
    i = data["months"].index((year, 1))

    # January mean == exact average of ALL 31 daily fields (spanning restart).
    for var in _MON2D:
        ref = _seq_mean([days[doy][0][var] for doy in range(1, 32)])
        got = data[f"field_2d_{var}"][i]
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-9)
    ref3d = _seq_mean([days[doy][1] for doy in range(1, 32)])
    got3d = data["field_3d_ta"][i]
    np.testing.assert_allclose(got3d, ref3d, rtol=1e-9, atol=1e-9)


def test_cross_restart_daily_and_zonal(tmp_path):
    """Daily + zonal accumulators also survive the sidecar round-trip."""
    year = 0
    rng = np.random.default_rng(11)
    lat = np.linspace(-89.0, 89.0, 20)
    daily = {}   # doy -> 2-D tas field
    scalars = {}  # doy -> scalar value

    diag_a = _make_diag(tmp_path / "A")
    for doy in range(1, 16):
        tas = rng.standard_normal((_NLAT, _NLON)) + 280.0
        daily[doy] = tas
        diag_a._spatial_daily.add_2d(doy, year, {"tas": tas})
        val = float(rng.standard_normal())
        scalars[doy] = val
        diag_a.monthly_accum.add_scalar(doy, year, {"toa": val})
    sidecar = tmp_path / "cmor_accum_day_0015.npz"
    diag_a.save_cmor_accumulators(sidecar)

    diag_b = _make_diag(tmp_path / "B")
    assert diag_b.load_cmor_accumulators(sidecar) is True
    for doy in range(16, 32):
        tas = rng.standard_normal((_NLAT, _NLON)) + 280.0
        daily[doy] = tas
        diag_b._spatial_daily.add_2d(doy, year, {"tas": tas})
        val = float(rng.standard_normal())
        scalars[doy] = val
        diag_b.monthly_accum.add_scalar(doy, year, {"toa": val})

    # Daily: all 31 days present, each mean == its single sample.
    ddata = diag_b._spatial_daily.finalize(min_sample_fraction=0)
    assert ddata["days"] == [(year, doy) for doy in range(1, 32)]
    for j, doy in enumerate(range(1, 32)):
        np.testing.assert_allclose(
            ddata["field_2d_tas"][j], daily[doy], rtol=1e-9, atol=1e-9
        )

    # Zonal scalar: January global-mean toa == average of all 31 scalars.
    zdata = diag_b.monthly_accum.finalize(min_sample_fraction=0)
    assert (year, 1) in zdata["months"]
    k = zdata["months"].index((year, 1))
    ref = np.mean([scalars[doy] for doy in range(1, 32)])
    np.testing.assert_allclose(zdata["scalar_toa"][k], ref, rtol=1e-9, atol=1e-9)


# --------------------------------------------------------------------------- #
# backward-compat + validation
# --------------------------------------------------------------------------- #
def test_load_missing_sidecar_returns_false(tmp_path):
    diag = _make_diag(tmp_path / "run")
    missing = tmp_path / "no_such_cmor_accum.npz"
    assert diag.load_cmor_accumulators(missing) is False
    # Accumulators left empty (fresh-start behaviour) — no crash.
    assert diag._spatial_monthly.finalize().get("months") == []
    assert diag._spatial_daily.finalize().get("days") == []


def test_set_state_dims_mismatch_raises():
    a = SpatialMonthlyAccumulator(nlat=_NLAT, nlon=_NLON, nlev=_NLEV)
    a.add_2d(5, 0, {"tas": np.zeros((_NLAT, _NLON))})
    with pytest.raises(ValueError):
        SpatialMonthlyAccumulator(
            nlat=_NLAT, nlon=_NLON, nlev=_NLEV + 4
        ).set_state(a.get_state())

    d = SpatialDailyAccumulator(nlat=_NLAT, nlon=_NLON)
    d.add_2d(5, 0, {"tas": np.zeros((_NLAT, _NLON))})
    with pytest.raises(ValueError):
        SpatialDailyAccumulator(nlat=_NLAT + 2, nlon=_NLON).set_state(
            d.get_state()
        )

    m = MonthlyAccumulator(nlev=_NLEV, n_lat_bins=8)
    m.add_scalar(5, 0, {"x": 1.0})
    with pytest.raises(ValueError):
        MonthlyAccumulator(nlev=_NLEV, n_lat_bins=16).set_state(m.get_state())


def test_set_state_unknown_version_raises():
    a = SpatialMonthlyAccumulator(nlat=_NLAT, nlon=_NLON, nlev=_NLEV)
    a.add_2d(5, 0, {"tas": np.zeros((_NLAT, _NLON))})
    state = dict(a.get_state())
    manifest = json.loads(str(state["__manifest__"].item()))
    manifest["version"] = 999
    state["__manifest__"] = np.asarray(json.dumps(manifest))
    with pytest.raises(ValueError):
        SpatialMonthlyAccumulator(
            nlat=_NLAT, nlon=_NLON, nlev=_NLEV
        ).set_state(state)


# --------------------------------------------------------------------------- #
# codex round-2 regressions (double-write / data-loss)
# --------------------------------------------------------------------------- #
def test_flush_then_save_yields_drained_sidecar(tmp_path):
    """HIGH #1: a sidecar re-persisted AFTER ``flush_cmip_monthly`` drains the
    completed months holds ONLY the in-progress month — so restarting from a
    checkpoint whose flush already wrote those months does not re-append them.
    """
    year = 0
    rng = np.random.default_rng(20)
    diag_a = _make_diag(tmp_path / "A")
    # Month 1 (Jan): days 1..15 — will complete + be flushed.
    for doy in range(1, 16):
        f2d, f3d = _day_fields(rng)
        diag_a._spatial_monthly.add_2d(doy, year, f2d)
        diag_a._spatial_monthly.add_3d(doy, year, {"ta": f3d})
    # Month 2 (Feb): one in-progress sample at doy 41.
    f2d, f3d = _day_fields(rng)
    diag_a._spatial_monthly.add_2d(41, year, f2d)
    diag_a._spatial_monthly.add_3d(41, year, {"ta": f3d})

    # Drain completed months WITHOUT NetCDF I/O (write=False pops < current
    # month); day 40 → day-of-year 41 → February, so January is popped.
    diag_a.flush_cmip_monthly(40.0, write=False)
    assert (year, 1) not in diag_a._spatial_monthly._data_2d  # drained

    sidecar = tmp_path / "cmor_accum_day_0040.npz"
    diag_a.save_cmor_accumulators(sidecar)

    diag_b = _make_diag(tmp_path / "B")
    assert diag_b.load_cmor_accumulators(sidecar) is True
    out = diag_b._spatial_monthly.finalize(min_sample_fraction=0)
    # The drained January must NOT reappear; only the in-progress February.
    assert (year, 1) not in out["months"]
    assert (year, 2) in out["months"]


def test_save_cmor_accumulators_atomic(tmp_path):
    """MED #3: the sidecar write is atomic — the target is always a complete
    file and no ``.tmp`` scratch is left behind, including on overwrite."""
    diag = _make_diag(tmp_path / "run")
    rng = np.random.default_rng(21)
    for doy in range(1, 6):
        f2d, _ = _day_fields(rng)
        diag._spatial_monthly.add_2d(doy, 0, f2d)
    sidecar = tmp_path / "cmor_accum_day_0005.npz"
    tmp_scratch = tmp_path / "cmor_accum_day_0005.npz.tmp"

    diag.save_cmor_accumulators(sidecar)
    assert sidecar.exists()
    assert not tmp_scratch.exists()  # no lingering temp

    # Overwrite (a later, drained re-persist) must still land atomically.
    for doy in range(6, 11):
        f2d, _ = _day_fields(rng)
        diag._spatial_monthly.add_2d(doy, 0, f2d)
    diag.save_cmor_accumulators(sidecar)
    assert sidecar.exists()
    assert not tmp_scratch.exists()

    # The overwritten target is a valid, loadable sidecar reflecting 10 samples.
    diag2 = _make_diag(tmp_path / "run2")
    assert diag2.load_cmor_accumulators(sidecar) is True
    s, c = diag2._spatial_monthly._data_2d[(0, 1)]["tas"]
    assert c == 10


def _record_writes(diag):
    """Capture every monthly payload the CMOR writer is handed (no NetCDF)."""
    written = []
    diag._write_cmip_data = lambda data: written.append(data)
    return written


def _finalize_link(diag, out_dir, final_day):
    """Run the MPAS clean-completion finalizer on ``diag`` (#2866 path)."""
    import types

    from legoesm.driver.model_driver import ModelDriver

    fake = types.SimpleNamespace(
        diagnostics=diag, _mpi_rank=None, _output_dir=out_dir)
    fake._save_cmor_accumulator_sidecar = types.MethodType(
        ModelDriver._save_cmor_accumulator_sidecar, fake)
    ModelDriver._finalize_mpas_cmip(fake, final_day)


def test_run_ending_mid_month_withholds_and_extends(tmp_path):
    """#2866: a run that ends inside a month must NOT write that month as a
    full monthly mean, and must leave a final sidecar from which a
    run-extending restart completes it.  Closure: across the two links every
    sample lands in exactly one written month (no month lost or duplicated),
    and the split month's mean equals the unsplit mean of all its samples."""
    year = 0
    rng = np.random.default_rng(31)
    frames = {doy: _day_fields(rng)[0] for doy in range(1, 60)}  # Jan + Feb

    # Link 1: 1 Jan .. 19 Feb, ends at day 50.0 (= doy 51, inside February);
    # the in-loop periodic checkpoint already wrote the day-50 sidecar.
    out = tmp_path / "run"
    out.mkdir()
    diag_a = _make_diag(out)
    written_a = _record_writes(diag_a)
    for doy in range(1, 51):
        diag_a._spatial_monthly.add_2d(doy, year, frames[doy])
    sidecar = out / "cmor_accum_day_0050.npz"
    diag_a.save_cmor_accumulators(sidecar)
    _finalize_link(diag_a, out, 50.0)
    assert [m for d in written_a for m in d["months"]] == [(year, 1)], (
        "partial February written as a full monthly mean")
    assert sidecar.exists(), "final sidecar removed: run not extendable"

    # Link 2: extend from the day-50 checkpoint to day 59.0 (= 1 March).
    diag_b = _make_diag(out)
    written_b = _record_writes(diag_b)
    assert diag_b.load_cmor_accumulators(sidecar) is True
    for doy in range(51, 60):
        diag_b._spatial_monthly.add_2d(doy, year, frames[doy])
    _finalize_link(diag_b, out, 59.0)
    assert [m for d in written_b for m in d["months"]] == [(year, 2)]

    jan, feb = written_a[0], written_b[0]
    for var in _MON2D:
        np.testing.assert_allclose(
            jan[f"field_2d_{var}"][0],
            _seq_mean([frames[d][var] for d in range(1, 32)]),
            rtol=1e-13, atol=0)
        np.testing.assert_allclose(
            feb[f"field_2d_{var}"][0],
            _seq_mean([frames[d][var] for d in range(32, 60)]),
            rtol=1e-13, atol=0)


def test_save_with_final_day_withholds_in_progress_month(tmp_path):
    """The shared ``save`` path (cube / lat-lon ``_finalize_run``) applies the
    same rule: with ``final_day`` the in-progress month is withheld, returned,
    and left in the accumulator for the final sidecar."""
    rng = np.random.default_rng(32)
    diag = _make_diag(tmp_path)
    written = _record_writes(diag)
    for doy in range(1, 41):
        diag._spatial_monthly.add_2d(doy, 0, _day_fields(rng)[0])
    withheld = diag.save(tmp_path, final_day=40.0)
    assert [m for d in written for m in d["months"]] == [(0, 1)]
    assert withheld["months"] == {(0, 2): 9}
    assert set(diag._spatial_monthly._data_2d) == {(0, 2)}


def test_thirty_day_january_carries_every_sample(tmp_path):
    """B3: 30 January days yield no monthly payload; extension writes 31."""
    diag = _make_diag(tmp_path)
    written = _record_writes(diag)
    for doy in range(1, 31):
        diag._spatial_monthly.add_2d(
            doy, 0, {"tas": np.full((_NLAT, _NLON), float(doy))})
    withheld = diag.save(tmp_path, final_day=30.0)
    assert written == []
    assert withheld["months"] == {(0, 1): 30}
    sidecar = tmp_path / "cmor_accum_day_0030.npz"
    diag.save_cmor_accumulators(sidecar)
    resumed = _make_diag(tmp_path / "resume")
    assert resumed.load_cmor_accumulators(sidecar)
    total, count = resumed._spatial_monthly._data_2d[(0, 1)]["tas"]
    assert count == 30
    np.testing.assert_array_equal(total, np.full((_NLAT, _NLON), 465.0))
    resumed._spatial_monthly.add_2d(
        31, 0, {"tas": np.full((_NLAT, _NLON), 31.0)})
    written = _record_writes(resumed)
    assert resumed.finalize_cmip_files(31.0)["months"] == {}
    assert [m for d in written for m in d["months"]] == [(0, 1)]
    # Input sum 496 = 31 samples * written mean 16; no remaining storage.
    np.testing.assert_array_equal(
        written[0]["field_2d_tas"][0] * 31, np.full((_NLAT, _NLON), 496.0))


def test_terminal_split_day_preserves_sum_and_count(tmp_path):
    """An incomplete day crosses the terminal sidecar without sample loss."""
    diag = _make_diag(tmp_path)
    written = []
    diag.cf_writer.write_daily = lambda data, **kw: written.append(data)
    for value in (2.0, 4.0):
        diag._spatial_daily.add_2d(
            1, 0, {"tas": np.full((_NLAT, _NLON), value)})
    withheld = diag.save(tmp_path, final_day=0.5)
    assert written == []
    assert withheld["days"] == {(0, 1): 2}
    sidecar = tmp_path / "cmor_accum_day_0000.npz"
    diag.save_cmor_accumulators(sidecar)
    resumed = _make_diag(tmp_path / "resume")
    assert resumed.load_cmor_accumulators(sidecar)
    total, count, _, _ = resumed._spatial_daily._data[(0, 1)]["tas"]
    assert count == 2
    np.testing.assert_array_equal(total, np.full((_NLAT, _NLON), 6.0))
    resumed._spatial_daily.add_2d(
        1, 0, {"tas": np.full((_NLAT, _NLON), 6.0)})
    resumed.cf_writer.write_daily = lambda data, **kw: written.append(data)
    assert resumed.finalize_cmip_files(1.0)["days"] == {}
    assert [d for payload in written for d in payload["days"]] == [(0, 1)]
    # Input sum 12 = 3 samples * written mean 4; no remaining storage.
    np.testing.assert_array_equal(
        written[0]["field_2d_tas"][0] * 3, np.full((_NLAT, _NLON), 12.0))


def test_final_day_across_year_boundary(tmp_path):
    """Months are compared as (year, month): a run ending in February of model
    year 1 writes December of year 0 and January of year 1, withholds only
    February of year 1."""
    diag = _make_diag(tmp_path)
    written = _record_writes(diag)
    rng = np.random.default_rng(33)
    for day in range(334, 365 + 40):                 # 1 Dec y0 .. 9 Feb y1
        diag._spatial_monthly.add_2d(day % 365 + 1, day // 365,
                                     _day_fields(rng)[0])
    withheld = diag.finalize_cmip_files(365.0 + 40.0)
    assert [m for d in written for m in d["months"]] == [(0, 12), (1, 1)]
    assert withheld["months"] == {(1, 2): 9}


def test_failed_terminal_write_keeps_buckets(tmp_path):
    """The flush helpers pop before writing: a writer failure must restore the
    accumulators, so the terminal sidecar cannot persist popped-but-unwritten
    months."""
    diag = _make_diag(tmp_path)
    rng = np.random.default_rng(34)
    for doy in range(1, 41):
        diag._spatial_monthly.add_2d(doy, 0, _day_fields(rng)[0])

    def _fail(data):
        raise OSError("disk full")
    diag._write_cmip_data = _fail
    with pytest.raises(OSError):
        diag.finalize_cmip_files(40.0)
    assert set(diag._spatial_monthly._data_2d) == {(0, 1), (0, 2)}
    assert diag._spatial_monthly._data_2d[(0, 1)]["tas"][1] == 31
