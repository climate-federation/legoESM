"""The MPAS lane must record its water-budget closure, and must not fake it.

This exists because the check was absent rather than wrong: the tracker lives
inside a collector method the MPAS run loop never calls, so every run of the
AMIP campaign published a blank moisture residual while a ~0.4 mm/day gap
between reported global evaporation and rainfall went unexamined. A test that
only asserted "the residual is small" would have passed against that blank.
So the assertions here are about the WIRING: that a known imbalance comes out
of the tracker with the right sign and size, that a rank-local call on the
multi-rank path publishes nothing, and that rank 0 publishes the GLOBAL number
from the owned-cell gather (#1321).
"""
from __future__ import annotations

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")

from legoesm import constants  # noqa: E402
from legoesm.diagnostics.energy_budget import MoistureBudgetTracker  # noqa: E402
from legoesm.driver.model_driver import ModelDriver  # noqa: E402


class _Sigma:
    def __init__(self, nlev):
        self.dsigma = jnp.full((nlev,), 1.0 / nlev)

    def pressure_at_half(self, p_s):
        n = self.dsigma.size
        sig = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(self.dsigma)])
        return p_s[..., None] * sig[None, :]


class _Field:
    def __init__(self, data):
        self.data = data


class _State:
    def __init__(self, q_v, p_s):
        self.tracers = {"q_v": _Field(q_v)}
        self.p_s = _Field(p_s)


class _Grid:
    def __init__(self, ncol):
        self.areaCell = jnp.ones((ncol,))


class _Accum:
    """The flux accumulator, as far as this closure is concerned.

    Its state is load-bearing: an incomplete window means the CMOR slot getter
    would hand back an INSTANTANEOUS diagnostic instead of the window mean, and
    a closure that mixed a mean rainfall with an instantaneous evaporation
    would manufacture an imbalance out of nothing.
    """

    def __init__(self, samples=True, complete=True):
        self._samples, self._complete = samples, complete

    def has_samples(self):
        return self._samples

    def is_complete(self):
        return self._complete


class _Diag:
    condensate_mass = ("q_c", "q_i")        # the run's microphysics declaration

    def __init__(self):
        self.moisture_tracker = MoistureBudgetTracker()


class _Driver:
    """Only the attributes ``_feed_mpas_moisture_budget`` actually reads."""

    _feed_mpas_moisture_budget = ModelDriver._feed_mpas_moisture_budget

    def __init__(self, ncol=16, nlev=4, voronoi_layout=None, accum=None):
        self.state = _State(jnp.full((ncol, nlev), 0.01),
                            jnp.full((ncol,), 1.0e5))
        self.sigma = _Sigma(nlev)
        self.grid = _Grid(ncol)
        self._voronoi_layout = voronoi_layout
        self._mpas_sfc_accum = _Accum() if accum is None else accum


def _kw(ncol, *, precip_mm_day, hfls_w_m2, evspsbl):
    # The closure reads the WATER (evspsbl); hfls rides along as the CMOR
    # output does.  The water is always spelled out by the test -- no default
    # rebuilt from the heat.
    return {"precip": jnp.full((ncol,), precip_mm_day / 86400.0),
            "hfls": jnp.full((ncol,), hfls_w_m2),
            "evspsbl": evspsbl}


def _water_of(ncol, hfls_w_m2):
    return jnp.full((ncol,), hfls_w_m2 / constants.L_v)


def test_a_known_imbalance_reaches_the_tracker_with_the_right_size():
    """Evaporation 3 mm/day against rain 2 leaves a 1 mm/day residual."""
    d = _Driver()
    diag = _Diag()
    e_mm_day = 3.0
    hfls = e_mm_day / 86400.0 * constants.L_v      # mm/day -> W/m2
    # Two feeds: the tracker needs a previous sample to form dW/dt, and with a
    # STEADY column that tendency is zero, so the residual is exactly E - P.
    d._feed_mpas_moisture_budget(0.0, diag, _kw(16, precip_mm_day=2.0,
                                                hfls_w_m2=hfls, evspsbl=_water_of(16, hfls)))
    d._feed_mpas_moisture_budget(1.0, diag, _kw(16, precip_mm_day=2.0,
                                                hfls_w_m2=hfls, evspsbl=_water_of(16, hfls)))
    res = diag.moisture_tracker.residual
    assert len(res) == 2, "the tracker was not fed"
    assert np.isnan(res[0]), (
        "the FIRST sample has no tendency and must report nothing, not zero")
    assert res[-1] == pytest.approx(1.0, abs=0.05), (
        f"a 1 mm/day imbalance came back as {res[-1]:.3f}")


def test_a_closed_budget_reads_zero():
    """Rain equal to evaporation on a steady column must leave no residual —
    otherwise the test above would pass on any number the tracker invents."""
    d = _Driver()
    diag = _Diag()
    hfls = 2.0 / 86400.0 * constants.L_v
    for day in (0.0, 1.0):
        d._feed_mpas_moisture_budget(day, diag,
                                     _kw(16, precip_mm_day=2.0,
                                         hfls_w_m2=hfls, evspsbl=_water_of(16, hfls)))
    assert diag.moisture_tracker.residual[-1] == pytest.approx(0.0, abs=0.05)


def test_the_partitioned_lane_publishes_nothing_rather_than_a_local_number():
    """Under a cell partition the tracker's area mean would be rank-local and
    would double-count halo cells. Silence is the correct output."""
    d = _Driver(voronoi_layout=object())
    d._mpi_world_size = 2
    diag = _Diag()
    d._feed_mpas_moisture_budget(0.0, diag, _kw(16, precip_mm_day=2.0,
                                                hfls_w_m2=100.0, evspsbl=_water_of(16, 100.0)))
    assert diag.moisture_tracker.residual == []


def test_rank0_publishes_the_global_number_from_gathered_fields():
    """Under a 2-rank partition, rank 0 is handed the GATHERED global q_v /
    p_s / fluxes and must use them with the GLOBAL areaCell -- not its own
    rank-local state (here deliberately wrong: 4 columns, a different q_v and
    unit areas) -- and so reproduce the serial residual on the same global
    fields.  Non-uniform areas make a wrong weighting visible."""
    ncol, nlev = 16, 4
    area = jnp.linspace(1.0, 4.0, ncol)
    q1 = jnp.full((ncol, nlev), 0.01)
    q2 = q1 * jnp.linspace(1.0, 1.2, ncol)[:, None]   # W grows, unevenly
    ps = jnp.full((ncol,), 1.0e5)
    e = jnp.linspace(1.0, 5.0, ncol) / 86400.0         # uneven evaporation
    base = _kw(ncol, precip_mm_day=2.0, hfls_w_m2=50.0, evspsbl=e)

    serial, sdiag = _Driver(ncol, nlev), _Diag()
    serial.grid.areaCell = area
    for day, q in ((0.0, q1), (1.0, q2)):
        serial.state.tracers["q_v"] = _Field(q)
        serial._feed_mpas_moisture_budget(day, sdiag, base)

    root, rdiag = _Driver(4, nlev, voronoi_layout=object()), _Diag()
    root._mpi_world_size = 2
    root._grid_global = _Grid(ncol)
    root._grid_global.areaCell = area
    for day, q in ((0.0, q1), (1.0, q2)):
        root._feed_mpas_moisture_budget(
            day, rdiag, {**base, "q_v": q, "p_s": ps}, global_fields=True)

    assert len(rdiag.moisture_tracker.residual) == 2
    assert rdiag.moisture_tracker.residual[-1] == pytest.approx(
        sdiag.moisture_tracker.residual[-1], rel=1e-12)



@pytest.mark.parametrize("global_fields", (False, True))
def test_cloud_in_the_air_is_storage_not_a_leak(global_fields):
    """Vapour turns into cloud, ice and hail and stays: the residual is zero on
    the serial path (from the state) and on rank 0 (from the gather).  A tracer
    that is no mass of its own (rime inside the ice) is not counted."""
    ncol, nlev = 16, 4
    d, diag = _Driver(ncol, nlev, voronoi_layout=object() if global_fields else None), _Diag()
    d._mpi_world_size, d._grid_global = 2 if global_fields else 1, _Grid(ncol)
    kw = _kw(ncol, precip_mm_day=0.0, hfls_w_m2=0.0, evspsbl=jnp.zeros((ncol,)))
    f = lambda x: jnp.full((ncol, nlev), x)
    for day, x in ((0.0, 5e-4), (1.0, 1e-3)):
        tr = {"q_v": 0.01 - 3 * x, "q_c": x, "q_i": x, "q_h": x, "q_s": 5 * x}
        if global_fields:
            kw = {**kw, "q_v": f(tr["q_v"]), "p_s": d.state.p_s.data, "condensate": f(3 * x)}
        else:
            d.state.tracers = {k: _Field(f(v)) for k, v in tr.items()}
        d._feed_mpas_moisture_budget(day, diag, kw, global_fields=global_fields)
    assert abs(diag.moisture_tracker.residual[-1]) < 1e-3
    assert diag.moisture_tracker.dW_dt[-1] == pytest.approx(0.0, abs=1e-8)


def test_a_dry_run_is_skipped_not_crashed():
    d = _Driver()
    d.state.tracers = None
    diag = _Diag()
    d._feed_mpas_moisture_budget(0.0, diag, _kw(16, precip_mm_day=2.0,
                                                hfls_w_m2=100.0, evspsbl=_water_of(16, 100.0)))
    assert diag.moisture_tracker.residual == []


def test_withheld_fluxes_are_skipped():
    """A partial diagnostic window publishes no fluxes; the budget must not
    close against a None and record a spurious imbalance."""
    d = _Driver()
    diag = _Diag()
    d._feed_mpas_moisture_budget(0.0, diag, {"precip": None, "hfls": None,
                                            "evspsbl": None})
    assert diag.moisture_tracker.residual == []


def test_heat_without_water_warns_and_skips():
    """A window with precip and hfls but no evspsbl is NOT closed against
    hfls / L_v (the hidden fallback the water channel removed): the closure
    warns and records nothing."""
    d = _Driver()
    diag = _Diag()
    kw = _kw(16, precip_mm_day=2.0, hfls_w_m2=100.0, evspsbl=_water_of(16, 100.0))
    kw["evspsbl"] = None
    with pytest.warns(UserWarning, match="refuses to derive water"):
        d._feed_mpas_moisture_budget(0.0, diag, kw)
    assert diag.moisture_tracker.residual == []


def test_the_closure_reads_the_water_not_the_heat():
    """Water 3 mm/day beside heat implying 1 mm/day: the residual is 2, the
    number a hfls / L_v rebuild could not give."""
    d = _Driver()
    diag = _Diag()
    hfls = 1.0 / 86400.0 * constants.L_v
    e = jnp.full((16,), 3.0 / 86400.0)
    for day in (0.0, 1.0):
        d._feed_mpas_moisture_budget(day, diag, _kw(16, precip_mm_day=1.0,
                                                    hfls_w_m2=hfls, evspsbl=e))
    assert diag.moisture_tracker.residual[-1] == pytest.approx(2.0, abs=0.05)


def test_the_cmor_feed_actually_calls_it():
    """The point of this change is the CALL, not the method.

    Every test above exercises ``_feed_mpas_moisture_budget`` directly and would
    keep passing if the call site vanished — which is exactly how the check came
    to be missing in the first place. This names the enclosing function that
    runs on the MPAS lane and fails if the call is dropped.
    """
    import inspect
    src = inspect.getsource(ModelDriver._feed_mpas_cmip_accumulators)
    assert "_feed_mpas_moisture_budget" in src, (
        "the MPAS CMOR feed no longer records the water budget")


def test_an_incomplete_window_is_not_closed_against():
    """A partial window makes the slot getter fall back to instantaneous
    values; mixing those with a mean invents an imbalance."""
    d = _Driver(accum=_Accum(samples=True, complete=False))
    diag = _Diag()
    d._feed_mpas_moisture_budget(0.0, diag, _kw(16, precip_mm_day=2.0,
                                                hfls_w_m2=100.0, evspsbl=_water_of(16, 100.0)))
    assert diag.moisture_tracker.residual == []


def test_the_first_sample_after_a_restart_reports_nothing():
    """The tendency baseline lives in memory and no checkpoint carries it, so
    a restarted segment has no closure until its second window. Reporting zero
    there would publish a clean pass at the start of every segment of a chained
    run -- which is most of this campaign's runs."""
    from legoesm.diagnostics.energy_budget import MoistureBudgetTracker as _T
    fresh = _T()          # what a restart hands us
    d = _Driver()
    diag = _Diag()
    diag.moisture_tracker = fresh
    d._feed_mpas_moisture_budget(10.0, diag, _kw(16, precip_mm_day=2.0,
                                                 hfls_w_m2=100.0, evspsbl=_water_of(16, 100.0)))
    assert np.isnan(diag.moisture_tracker.residual[-1])


@pytest.mark.slow
def test_the_series_row_carries_this_intervals_closure(tmp_path, monkeypatch):
    """The time-series row written at a diagnostic step must hold the closure
    the CMOR feed records at THAT step, not the previous interval's (#2171).

    The feed is wrapped to stamp a distinct value per call; the row must
    carry it.  Read before the feed, the row would hold the previous stamp
    (or NaN for the first window).  This is the behavioural test of the
    read-after-feed order (it replaced a test that read the loop's source)."""
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=20,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=1, cmip_output=True,
                            monthly_means=True, cmip_resolution_deg=10.0),
        days=2, dataset="analytical", radiation="gray", convection="none",
        turbulence="none", precision="fp64", distributed=False,
    )
    d = ModelDriver(cfg, output_dir=str(tmp_path))
    d.setup()
    real = ModelDriver._feed_mpas_cmip_accumulators
    stamps = []

    def feed(self, day, **kw):
        real(self, day, **kw)
        if kw.get("flux_only"):
            stamps.append(1000.0 + len(stamps))
            self.diagnostics.moisture_tracker.residual.append(stamps[-1])
    monkeypatch.setattr(ModelDriver, "_feed_mpas_cmip_accumulators", feed)
    d.run()

    assert len(stamps) == 2, f"expected two diagnostic windows, fed {len(stamps)}"
    (ts_path,) = list(tmp_path.rglob("timeseries.npz"))
    with np.load(ts_path) as z:
        series = np.asarray(z["moisture_residual"])
    np.testing.assert_array_equal(series[-2:], stamps)


def _two_day_mpas_driver(tmp_path):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=20,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=1, cmip_output=True,
                            monthly_means=True, cmip_resolution_deg=10.0),
        days=2, dataset="analytical", radiation="gray", convection="none",
        turbulence="none", precision="fp64", distributed=False,
    )
    d = ModelDriver(cfg, output_dir=str(tmp_path))
    d.setup()
    return d


@pytest.mark.slow
def test_a_window_the_feed_did_not_record_drops_the_tendency_baseline(
        tmp_path, monkeypatch):
    """A window whose flux feed records no closure must drop the tendency
    baseline, so the next closure does not difference water across the gap;
    a recorded window must keep it (an unconditional drop would erase every
    baseline and no closure would survive).  Replaces a test that read the
    loop's source text.  The first window is fed but left unrecorded."""
    real = ModelDriver._feed_mpas_cmip_accumulators
    fed, drops = [], []

    def feed(self, day, **kw):
        n = len(self.diagnostics.moisture_tracker.residual)
        real(self, day, **kw)
        if kw.get("flux_only"):
            del self.diagnostics.moisture_tracker.residual[n:]
            if fed:                       # window 1 unrecorded, window 2 recorded
                self.diagnostics.moisture_tracker.residual.append(2000.0)
            fed.append(day)

    real_drop = MoistureBudgetTracker.drop_baseline

    def drop(self):
        drops.append(len(fed))
        real_drop(self)
    monkeypatch.setattr(ModelDriver, "_feed_mpas_cmip_accumulators", feed)
    monkeypatch.setattr(MoistureBudgetTracker, "drop_baseline", drop)
    _two_day_mpas_driver(tmp_path).run()

    assert len(fed) == 2, f"expected two diagnostic windows, fed {len(fed)}"
    assert drops == [1], drops            # once, right after the unrecorded window
