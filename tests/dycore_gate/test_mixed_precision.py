"""``mixed`` is worth running: nearly all arithmetic in fp32, and the air mass
conserved as in fp64; SPEEDY's moist step runs in fp32 and mixed."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.icon_nh_ic import isothermal_rest
from legoesm.atmosphere.forcing.idealized.kessler_forcing import (
    make_kessler_forcing_spectral)
from scripts.matrix.conservation_probes import fp64_share
from tests.dycore_gate.test_factory_products import deck_config


@pytest.fixture
def driver(tmp_path):
    from legoesm.core.precision import get_policy, set_policy
    from legoesm.driver.model_driver import ModelDriver
    prev = get_policy()                 # setup() installs the run's policy

    def make(row, precision, microphysics="none", **over):
        cfg = deck_config(row, microphysics)._replace(precision=precision, **over)
        cfg = cfg._replace(dycore=cfg.dycore._replace(
            fix_mass=False, energy_fixer=False, column_lane=row[1] == "icon"))
        d = ModelDriver(cfg, output_dir=str(tmp_path))
        d.setup()
        return d
    yield make
    set_policy(prev)


@pytest.mark.parametrize("row", [("hydrostatic", "mpas", "mpas"),
                                 ("hydrostatic", "latlon_cgrid", "latlon")],
                         ids="-".join)
def test_mixed_is_fp32_work_and_exact_air_mass(row, driver):
    """The surface pressure is carried in fp64 and must not turn the layer
    masses, and with them most of the step, into fp64 (0.6 to 0.9 of it); the
    air fluxes are summed in fp64, or the air mass drifts (1e-14 in 20 steps)."""
    d = driver(row, "mixed")
    grid, s = d.grid, d.state
    if row[1] == "mpas":
        lat, lon = np.asarray(grid.latCell), np.asarray(grid.lonCell)
        area = np.asarray(grid.areaCell, np.float64)
    else:
        lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon),
                               indexing="ij")
        area = np.asarray(grid.grid_area, np.float64)
    wave = np.cos(lat) ** 2 * np.sin(3 * lon)
    ps0 = np.asarray(s.p_s.data, np.float64) + 300.0 * wave
    s = s._replace(
        p_s=s.p_s.replace(data=jnp.asarray(ps0)),
        T=s.T.replace(data=s.T.data + jnp.asarray(5.0 * wave[..., None],
                                                  s.T.data.dtype)))
    dt = float(d.config.dycore.dt)
    step = jax.jit(lambda x: type(d.model).step(d.model, x, dt))
    for _ in range(20):
        s = step(s)
    ps = np.asarray(s.p_s.data)
    assert ps.dtype == np.float64 and s.T.data.dtype == jnp.float32
    assert np.abs(ps - ps0).max() > 10.0                    # it moves
    assert abs((area * (ps - ps0)).sum() / (area * ps0).sum()) < 1e-16
    assert fp64_share(step, s) < 0.15


@pytest.mark.parametrize("integrator,stateful", [
    ("ssp_rk54", False), ("leapfrog_si", False), ("leapfrog_si", True)])
def test_spectral_mixed_keeps_only_the_surface_pressure_in_fp64(
        integrator, stateful, tmp_path):
    """ln p_s is carried in complex128, all else and the work in complex64: in
    complex64 the air mass of a moving state wanders (1e-6 in 60 steps)."""
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import quadrature_mass
    from legoesm.core.precision import get_policy, set_policy
    from legoesm.driver.model_driver import ModelDriver
    prev = get_policy()
    try:
        cfg = deck_config(("hydrostatic", "spectral", "gaussian"))
        d = ModelDriver(cfg._replace(
            precision="mixed",
            grid=cfg.grid._replace(vertical_coord="sigma"),
            dycore=cfg.dycore._replace(fix_mass=False, energy_fixer=False,
                                       time_integrator=integrator)),
            output_dir=str(tmp_path))
        d.setup()
        rng, s = np.random.default_rng(0), d.state
        waves = np.asarray(d.grid.ms)[4:30] > 0

        def moved(f, size):
            x = f.data[4:30]
            z = rng.normal(size=(2, *x.shape)) * size
            z = (z[0] + 1j * z[1]) * waves.reshape((-1,) + (1,) * (x.ndim - 1))
            return f.replace(data=f.data.at[4:30].add(z.astype(x.dtype)))
        s = s._replace(vor_hat=moved(s.vor_hat, 1e-6), T_hat=moved(s.T_hat, 0.5),
                       lnps_hat=moved(s.lnps_hat, 1e-3))
        dt, seen = float(d.config.dycore.dt), []

        def physics(state, grid, sigma, phys_state=None, forcing=None):
            seen.append(state.lnps_hat.data.dtype)
            still = jax.tree.map(jnp.zeros_like, state)
            return (still, phys_state) if phys_state is not None else still
        if stateful:                    # the carry is threaded outside the jit
            physics._requires_phys_state = True
        ps = jnp.zeros(()) if stateful else None
        mass = float(quadrature_mass(s.lnps_hat.data, d.grid))
        before = np.asarray(s.lnps_hat.data)
        for _ in range(20):
            s = d.model.step(s, dt, physics, phys_state=ps)
        assert abs(float(quadrature_mass(s.lnps_hat.data, d.grid)) / mass - 1) < 1e-12
        assert np.abs(np.asarray(s.lnps_hat.data) - before).max() > 1e-4
        older = [d.model._state_prev] if integrator == "leapfrog_si" else []
        for level in (s, *older):
            assert {k: str(getattr(level, k).data.dtype) for k in (
                "vor_hat", "div_hat", "T_hat", "lnps_hat", "phis_hat")} == {
                "vor_hat": "complex64", "div_hat": "complex64",
                "T_hat": "complex64", "lnps_hat": "complex128",
                "phis_hat": "complex64"}
        assert set(seen) == {jnp.dtype(jnp.complex64)}
        if integrator == "ssp_rk54":
            assert fp64_share(lambda x: d.model.step(x, dt), s) < 0.15
    finally:
        set_policy(prev)


SPEEDY = ("hydrostatic", "speedy", "gaussian")


def _wet(d):
    """Cloud and rain in scattered cells of dry air: they evaporate whole."""
    s = d.state
    wet = np.random.default_rng(0).random(s.tracers["q_c"].data.shape)
    q = jnp.asarray(np.where(wet < 0.1, 1e-3 * wet, 0.0),
                    s.tracers["q_c"].data.dtype)
    return s._replace(tracers={**s.tracers, **{
        k: s.tracers[k].replace(data=q) for k in ("q_c", "q_r")}})


@pytest.mark.parametrize("forcing", [None, {}], ids=["plain", "driver"])
@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_speedy_rain_empties_cells(precision, forcing, driver):
    """Kessler takes all the water of a cell.  The step refuses a sink beyond
    the carried mass, and a mass rounded to fp32, or physics that sees a rounded
    mixing ratio, turns that into a refusal (6e-8 Pa).  ``driver``: the route of
    a run with forcing data, which evaluates the physics before the step."""
    d = driver(SPEEDY, precision, "kessler")
    s = _wet(d)
    assert {v.data.dtype for v in s.tracers.values()} == {jnp.dtype("float32")}
    dt = float(d.config.dycore.dt)
    rain = make_kessler_forcing_spectral(dt)
    seen = []

    def physics(state, grid, sigma, forcing=None):
        seen.append(state.tracers["q_c"].data.dtype)
        return rain(state, grid, sigma)
    for _ in range(3):
        s = d.model.step(s, dt, physics, forcing_data=forcing)
    assert set(seen) == {jnp.dtype("float64")}
    carry = d.model._carry
    assert float(carry.tracer_sink_deficit) == 0.0
    assert carry.w_curr["q_c"].dtype == jnp.float64
    assert s.tracers["q_c"].data.dtype == jnp.float32


def test_speedy_still_refuses_a_sink_beyond_the_cell(driver):
    """1.001 of a cell's cloud water is refused in mixed as in fp64."""
    d = driver(SPEEDY, "mixed", "kessler")
    s, dt = _wet(d), float(d.config.dycore.dt)
    rain = make_kessler_forcing_spectral(dt)

    def greedy(state, grid, sigma):
        t = rain(state, grid, sigma)
        q = state.tracers["q_c"]
        return t._replace(tracers={**t.tracers, "q_c": q.replace(
            data=-1.001 * q.data / dt)})
    with pytest.raises(RuntimeError, match="physics sink exceeded the mass"):
        d.model.step(s, dt, greedy)


@pytest.mark.parametrize("turbulence", ["none", "icon_tmx"])
@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_icon_below_fp64_keeps_its_masses(precision, turbulence, driver):
    """ICON with rain and radiation through the driver, a cloud evaporating
    everywhere: the dynamics in fp32 (the transport is fp64), ``mixed`` keeps density and tracers in
    fp64 and the dry air exact, and physics never takes more cloud water than
    there is (it took 1e-10 kg/kg too much a step, rounding)."""
    d = driver(("nonhydrostatic", "icon", "mpas"), precision, "kessler",
               turbulence=turbulence, radiation="gray", days=0.25)
    nat, rng = d.state.native, np.random.default_rng(0)
    nat = nat._replace(
        vn=nat.vn + jnp.asarray(5.0 * rng.normal(size=nat.vn.shape), nat.vn.dtype),
        tracers=nat.tracers.at[:, :, d.model.tracer_names.index("q_c")].set(2e-3))
    d.state = d.model.from_bundle(nat)
    before = float(d.model.compute_dry_mass(d.state))
    dt = jnp.asarray(d.config.dycore.dt, nat.vn.dtype)
    assert fp64_share(lambda n: d.model.dyn._step(n, dt)[0],
                      nat._replace(tracers=None)) < 0.02
    assert d.run() == "COMPLETED"
    new = d.state.native
    wide = {"rho", "tracers"} if precision == "mixed" else set()
    assert {k for k in ("vn", "w", "rho", "exner", "theta_v", "heat_lo", "tracers")
            if getattr(new, k).dtype == jnp.float64} == wide
    drift = abs(float(d.model.compute_dry_mass(d.state)) / before - 1.0)
    # mixed: round-off of 72 steps, 5e-16 each (no trend over 2304); fp32
    # stores the masses in fp32: below one rounding of the total
    assert drift < (1e-13 if precision == "mixed" else 2.0 ** -24)
    assert float(new.tracers.min()) > -1e-30


@pytest.mark.parametrize("precision, limit", [("fp32", 1e-7), ("mixed", 1e-14)])
def test_icon_even_vapour_source_takes_no_dry_air(precision, limit, driver):
    """The same small vapour source in every cell, 20 steps.  Computed in fp32,
    ``1 + D`` is wrong by the same amount everywhere and the dry air moves by
    2.5e-7; computed in fp64 but stored in fp32, the density still rounds its
    small change (5e-8); ``mixed`` stores it too."""
    from legoesm.core.state import HydrostaticTendencies
    d = driver(("nonhydrostatic", "icon", "mpas"), precision, "kessler")
    m, dt = d.model, float(d.config.dycore.dt)
    shape = d.state.native.rho.shape

    def source(state, mesh, pressure, phys_state=None, forcing=None):
        return HydrostaticTendencies(
            du_dt=None, dv_dt=None, dT_dt=None, dp_s_dt=None, dphis_dt=None,
            tracer_tendencies={"q_v": jnp.full(shape, 9e-8 / dt, jnp.float32)},
            sed_flux_half=jnp.zeros((shape[0], shape[1] + 1, 3), jnp.float32))
    nat, rng = d.state.native, np.random.default_rng(0)
    s = m.from_bundle(nat._replace(
        rho=nat.rho * jnp.asarray(1.0 + 1e-3 * rng.random(shape), nat.rho.dtype)))
    before = float(m.compute_dry_mass(s))
    for _ in range(20):
        s = m.step(s, dt, source)
    assert abs(float(m.compute_dry_mass(s)) / before - 1.0) < limit


@pytest.mark.parametrize("precision, limit", [("fp32", 1e-7), ("mixed", 1e-14)])
def test_icon_phase_changes_keep_the_water(precision, limit, driver):
    """All cloud evaporates, then all vapour condenses, ten times.  The total
    water stays, and a tendency ``-q / dt`` takes no more than there is,
    although it is rounded, and so is the ``q`` that physics sees."""
    from legoesm.core.state import HydrostaticTendencies
    d = driver(("nonhydrostatic", "icon", "mpas"), precision, "kessler")
    m, dt = d.model, float(d.config.dycore.dt)
    nat, rng = d.state.native, np.random.default_rng(0)
    shape, (iv, ic, ir) = nat.rho.shape, (m.tracer_names.index(k) for k in ("q_v", "q_c", "q_r"))

    def moved(src, dst):
        def physics(state, mesh, pressure, phys_state=None, forcing=None):
            rate = state.tracers[src].data / jnp.float32(dt)
            return HydrostaticTendencies(
                du_dt=None, dv_dt=None, dT_dt=None, dp_s_dt=None, dphis_dt=None,
                tracer_tendencies={src: -rate, dst: rate},
                sed_flux_half=jnp.zeros((shape[0], shape[1] + 1, 3), jnp.float32))
        return physics
    evaporate, condense = moved("q_c", "q_v"), moved("q_v", "q_c")
    layer = (np.asarray(m.dyn.grid.cell_area, np.float64)[:, None]
             * np.asarray(m.dyn.metrics.ddqz_z_full, np.float64))

    def water(s):
        q = np.asarray(s.native.tracers, np.float64).sum(axis=2)
        return float((layer * np.asarray(s.native.rho, np.float64) * q).sum())
    rain = jnp.asarray(2e-3 * rng.random(shape), nat.tracers.dtype)
    s = m.from_bundle(nat._replace(tracers=nat.tracers.at[:, :, ir].set(rain)))
    before = water(s)
    for _ in range(10):
        for physics, emptied in ((condense, iv), (evaporate, ic)):
            s = m.step(s, dt, physics)
            q = np.asarray(s.native.tracers)
            assert q.min() >= 0.0
            assert q[:, :, emptied].max() <= 2.0 ** -22 * q.max()
    assert abs(water(s) / before - 1.0) < limit


def test_icon_shares_a_rounding_deficit(driver):
    """A sink takes all vapour that physics sees, 2^-36 more than there is, and
    hardly any other water is left: no single species could pay for it.  A sink
    of twice the vapour is no rounding, and its negative value stays."""
    m = driver(("nonhydrostatic", "icon", "mpas"), "mixed", "kessler").model
    nat = m._stored(isothermal_rest(m.dyn.grid, m.dyn.metrics))
    iv, ic, ir = (m.tracer_names.index(k) for k in ("q_v", "q_c", "q_r"))
    vapour, other = 2.0 ** -10 - 2.0 ** -36, 3 * 2.0 ** -38
    q = np.full(nat.rho.shape + (3,), other)
    q[:, :, iv] = vapour
    nat = nat._replace(tracers=jnp.asarray(q))

    def after(sink):
        rate = {"q_v": jnp.full(nat.rho.shape, -sink, jnp.float32)}
        rho, new, _ = m._mass_update(nat, rate, 1.0, lambda x: x)
        return np.asarray(new * (rho / nat.rho)[:, :, None])
    new = after(2.0 ** -10)
    assert (new[:, :, iv] == 0.0).all()
    np.testing.assert_allclose(new[:, :, [ic, ir]], other - 2.0 ** -37, rtol=1e-12)
    np.testing.assert_allclose(after(2.0 ** -9)[:, :, iv], vapour - 2.0 ** -9, rtol=1e-12)


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_icon_below_fp64_stays_on_the_equation_of_state(precision, driver):
    """Density, Exner function and virtual potential temperature are carried
    apart; ICON's product form of the last one rounds the same way every step:
    5e-6 off the equation of state in 300 steps, 1e-6 as an increment (fp64,
    from this rough start: 5e-7)."""
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import eos_exner_theta
    d = driver(("nonhydrostatic", "icon", "mpas"), precision)
    m, dt = d.model, float(d.config.dycore.dt)
    nat, rng = d.state.native, np.random.default_rng(0)
    s = m.from_bundle(nat._replace(
        vn=nat.vn + jnp.asarray(5.0 * rng.normal(size=nat.vn.shape), nat.vn.dtype)))
    for _ in range(300):
        s = m.step(s, dt)
    rho, exner, theta = (jnp.asarray(getattr(s.native, k), jnp.float64)
                         for k in ("rho", "exner", "theta_v"))
    apart = exner / eos_exner_theta(rho, theta * exner)[0] - 1.0
    assert float(jnp.sqrt(jnp.mean(apart ** 2))) < 2e-6
