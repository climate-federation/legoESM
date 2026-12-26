"""Every consumer of the condensate slots reads the microphysics scheme's
condensate-mass declaration: P3's snow slot holds rime MASS (already inside
its ice) and its graupel slot rime VOLUME, so neither is water mass, snow,
nor buoyancy loading.  Each test builds a P3 riming state (cloud liquid ->
ice at a rate, rime mass up by the same rate, rime volume up) whose declared
water is unchanged, and a control on the standard declaration."""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm.atmosphere.physics.microphysics.config import (  # noqa: E402
    MicrophysicsConfig, condensate_mass_slots, condensate_mass_species)

P3 = MicrophysicsConfig(scheme="p3")
P3_SLOTS = condensate_mass_slots("p3")


def _rimed(tr, r=2e-4, b=3e-7):
    """Slot-layout riming: q_c -> q_i, rime mass + volume grow."""
    return (tr.at[..., 1].add(-r).at[..., 3].add(r)
            .at[..., 4].add(r).at[..., 5].add(b))


def _tracers(shape, seed=0):
    rng = np.random.default_rng(seed)
    tr = np.zeros(shape + (9,))
    tr[..., 0] = 0.01 + 1e-3 * rng.standard_normal(shape)
    tr[..., 1] = 5e-4
    tr[..., 3] = 1e-4
    return jnp.asarray(tr)


def test_scm_scoring_condensate_is_the_declaration():
    import scripts.run.run_scm_rce_campaign as scm
    assert scm._condensate_species("p3") == ("q_c", "q_r", "q_i")
    assert scm._condensate_species("morrison") == (
        "q_c", "q_r", "q_i", "q_s", "q_g")


def test_spectral_les_buoyancy_ignores_rime():
    from legoesm.atmosphere.dynamics.les import spectral_les_plane as sl
    cfg = sl.SpectralLESConfig(nx=8, ny=8, nz=6, Lx=800.0, Ly=800.0, Lz=600.0,
                               buoyancy=True, theta_ref0=300.0, n_tracers=9,
                               condensate_slots=P3_SLOTS)
    g = sl.make_grid(cfg)
    th = 300.0 + jnp.asarray(
        np.random.default_rng(1).standard_normal((8, 8, 6)))
    tr = _tracers((8, 8, 6))
    b0 = sl.buoyancy_w_moist(th, tr, g)
    np.testing.assert_allclose(sl.buoyancy_w_moist(th, _rimed(tr), g), b0,
                               rtol=0, atol=1e-13)
    # control: the standard slots load the rime as condensate
    gs = sl.make_grid(cfg._replace(condensate_slots=(1, 2, 3, 4, 5)))
    assert float(jnp.max(jnp.abs(sl.buoyancy_w_moist(th, _rimed(tr), gs)
                                 - b0))) > 1e-6


def test_pseudo_incompressible_buoyancy_ignores_rime():
    from legoesm.atmosphere.dynamics.les import pseudo_incompressible_plane as pip
    cfg = pip.PseudoIncompressibleConfig(nx=4, ny=4, nz=6, Lx=400.0, Ly=400.0,
                                         Lz=600.0, n_tracers=9,
                                         condensate_slots=P3_SLOTS)
    g = pip.make_grid(cfg)
    th = jnp.full((4, 4, 6), 300.0)
    tr = _tracers((4, 4, 6))
    b0 = pip.buoyancy_faces(th, tr, g)
    np.testing.assert_allclose(pip.buoyancy_faces(th, _rimed(tr), g), b0,
                               rtol=0, atol=1e-13)
    gs = pip.make_grid(cfg._replace(condensate_slots=(1, 2, 3, 4, 5)))
    assert float(jnp.max(jnp.abs(pip.buoyancy_faces(th, _rimed(tr), gs)
                                 - b0))) > 1e-6


def test_compressible_plane_buoyancy_ignores_rime():
    """Through the plane core's config: the acoustic moist buoyancy reads
    CompressibleEulerConfig.condensate_slots."""
    from types import SimpleNamespace
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        CompressibleEulerConfig)
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
        _acoustic_moist_buoyancy_w)
    from legoesm.grids.vertical import create_height_coordinate
    hc = create_height_coordinate(6, H=12_000.0, p_sfc=101_480.0)
    th = jnp.asarray(np.random.default_rng(2).standard_normal((8, 8, 6)))
    tr = _tracers((8, 8, 6))
    tr = tr.at[..., 1].set(5e-4 * (1 + jnp.arange(8.0))[None, :, None])
    rimed = _rimed(tr, r=tr[..., 1] * 0.5, b=3e-7)
    st = lambda t: SimpleNamespace(  # noqa: E731
        tracers=SimpleNamespace(data=t), theta_prime=SimpleNamespace(data=th))
    cfg = CompressibleEulerConfig(moist_buoyancy=True,
                                  condensate_slots=P3_SLOTS)
    b0 = _acoustic_moist_buoyancy_w(st(tr), hc, cfg)
    b1 = _acoustic_moist_buoyancy_w(st(rimed), hc, cfg)
    np.testing.assert_allclose(b1, b0, rtol=0, atol=1e-13)
    bs = _acoustic_moist_buoyancy_w(
        st(rimed), hc, cfg._replace(condensate_slots=(1, 2, 3, 4, 5)))
    assert float(jnp.max(jnp.abs(bs - b0))) > 1e-6


def test_les_and_plane_adapters_take_p3_on_declared_slots():
    from legoesm.atmosphere.dynamics.les.spectral_les_moist import (
        make_anelastic_reference, make_les_microphysics_fn)
    from legoesm.atmosphere.physics.microphysics.integration import (
        make_microphysics_physics)
    nz, dz = 6, 100.0
    z_c = (np.arange(nz) + 0.5) * dz
    ref = make_anelastic_reference(z_c, np.arange(nz + 1) * dz, 101500.0,
                                   np.full(nz, 300.0), np.zeros(nz))
    micro = make_les_microphysics_fn(P3, ref, dz, 10.0,
                                     condensate_slots=P3_SLOTS)
    tr = _tracers((2, 2, nz))
    dth, dtr, pr = micro(jnp.full((2, 2, nz), 300.0), tr)
    assert dtr.shape == tr.shape
    assert bool(jnp.all(jnp.isfinite(dth))) and bool(jnp.all(jnp.isfinite(pr)))
    assert callable(make_microphysics_physics(P3, model_type="plane", dt=10.0,
                                              condensate_slots=P3_SLOTS))
    # a core left on the standard slots is refused
    with pytest.raises(ValueError, match="rime"):
        make_les_microphysics_fn(P3, ref, dz, 10.0)
    with pytest.raises(ValueError, match="rime"):
        make_microphysics_physics(P3, model_type="plane", dt=10.0)


def test_step_ledger_water_ignores_rime():
    """in - out - d(storage) = 0: riming is a phase change, so the ledger's
    water rows sum to zero on the declared species."""
    from legoesm.core.field import Field
    from legoesm.diagnostics.process_ledger import (
        N_LEDGER, step_ledger_from_stages)
    from types import SimpleNamespace
    nc, nl = 5, 4
    tr = _tracers((nc, nl))
    names = ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g")

    def state(t):
        f = lambda a: Field(data=a, name="x", dims=("nCells", "level"), units="1")  # noqa: E731
        return SimpleNamespace(
            p_s=Field(data=jnp.full((nc,), 1e5), name="p_s", dims=("nCells",), units="Pa"),
            T=f(jnp.full((nc, nl), 260.0)),
            tracers={k: f(t[..., i]) for i, k in enumerate(names)})
    pre, end = state(tr), state(_rimed(tr))
    stages = (pre, pre, end, end, end, end)
    dsig = jnp.full((nl,), 1.0 / nl)
    rows = jnp.zeros((nc, N_LEDGER, 2))
    led = step_ledger_from_stages(
        rows, stages, dsig, 60.0,
        water_species=("q_v",) + condensate_mass_species("p3"))
    np.testing.assert_allclose(led[..., 0].sum(axis=1), 0.0, atol=1e-15)
    led_std = step_ledger_from_stages(rows, stages, dsig, 60.0)
    assert float(jnp.max(jnp.abs(led_std[..., 0].sum(axis=1)))) > 1e-6


@pytest.mark.parametrize("hail", [0.0, 4e-4])
def test_energy_frozen_condensate_ignores_rime(hail):
    from types import SimpleNamespace
    from legoesm.core.field import Field
    from legoesm.driver.diagnostics import _frozen_condensate
    one = jnp.ones((3, 2))
    f = lambda a, k: Field(data=a, name=k, dims=("c", "l"), units="kg/kg")  # noqa: E731
    st = SimpleNamespace(tracers={"q_i": f(2e-4 * one, "q_i"),
                                  "q_s": f(1e-4 * one, "q_s"),
                                  "q_g": f(3e-7 * one, "q_g"),
                                  "q_h": f(hail * one, "q_h")})
    np.testing.assert_array_equal(
        _frozen_condensate(st, condensate_mass_species("p3")), (2e-4 + hail) * one)
    assert float(_frozen_condensate(st)[0, 0]) > 3e-4  # control: standard


@pytest.mark.parametrize("which", ["ecrad_ifs", "cam6_snow"])
def test_radiation_snow_optics_refuse_rime_slot(which):
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    from legoesm.atmosphere.physics.radiation.integration import (
        make_radiation_physics)
    cfg = (RadiationConfig(scheme="ecrad_ifs") if which == "ecrad_ifs" else
           RadiationConfig(scheme="rrtmgp",
                           cloud_config=CloudConfig(cam6_snow_in_rad=True)))
    with pytest.raises(ValueError, match="rime"):
        make_radiation_physics(
            cfg, "mpas" if which == "ecrad_ifs" else "hydrostatic",
            condensate_slots=P3_SLOTS)


def test_rce_snapshot_condensate_reads_declaration():
    import scripts.run.rce_snapshot as snap
    assert snap._condensate_slots(9, P3_SLOTS) == ([1, 3], [2])
    assert snap._condensate_slots(9) == ([1, 3], [2, 4, 5])


@pytest.mark.parametrize("slots", [(1, 2, 3), (1, 2, 3, 4, 5)])
def test_declared_condensate_and_optional_hail_both_load(slots):
    """Hail adds its own mass while the declaration alone decides rime loading."""
    from legoesm.atmosphere.dynamics.les.spectral_les_plane import virtual_theta
    from legoesm.atmosphere.dynamics.les.pseudo_incompressible_plane import (
        PseudoIncompressibleConfig, _theta_rho)
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import moist_theta_factors
    from legoesm.core.tracers import option_tracer_slots
    from legoesm.atmosphere.physics.microphysics.config import SeifertBehengConfig
    from legoesm import constants
    micro = MicrophysicsConfig(scheme="seifert_beheng", seifert_beheng=
                               SeifertBehengConfig(variant="icon_2mom"))
    options = option_tracer_slots(micro)
    hail = options["q_h"]
    tr = jnp.pad(_tracers((2, 2, 6)), ((0, 0), (0, 0), (0, 0),
                                     (0, max(options.values()) + 1 - 9)))
    tr = _rimed(tr).at[..., hail].set(4e-4)
    theta = jnp.full(tr.shape[:-1], 300.0)
    # Independent ordered sum retains the established default arithmetic.
    expected = 1.0 + (1.0 / constants.epsilon - 1.0) * tr[..., 0]
    for k in slots:
        expected = expected - tr[..., k]
    expected = theta * (expected - tr[..., hail])
    np.testing.assert_array_equal(
        virtual_theta(theta, tr, hail, condensate_slots=slots), expected)
    cfg = PseudoIncompressibleConfig(
        nx=2, ny=2, nz=6, Lx=200.0, Ly=200.0, Lz=600.0,
        n_tracers=tr.shape[-1], condensate_slots=slots)
    np.testing.assert_array_equal(
        _theta_rho(theta, tr, cfg, tuple(options.items())),
        moist_theta_factors(theta, tr, 0, slots + (hail,), density="dry")[1])
    # Removing a nonzero hail input is a planted violation for both consumers.
    assert float(jnp.max(jnp.abs(expected - virtual_theta(
        theta, tr, condensate_slots=slots)))) > 1e-3


def test_p3_positivity_never_pays_rime_from_vapour():
    """Negative rime is a passenger deficit, with zero water/heat payment."""
    from legoesm.atmosphere.dynamics.les.spectral_les_moist import conserving_positive
    tr = _tracers((2, 2, 6)).at[..., 4].set(-1e-4).at[..., 5].set(-1e-7)
    theta = jnp.full(tr.shape[:-1], 290.0)
    rho = jnp.ones(6)

    def repair(q):
        return conserving_positive(q, rho, 40.0, theta=theta, exner=rho,
                                   microphysics_config=P3, mass_slots=P3_SLOTS)

    out, created, heat = repair(tr)
    for eager, compiled in zip((out, created, heat), jax.jit(repair)(tr)):
        np.testing.assert_array_equal(eager, compiled)
    np.testing.assert_array_equal(out[..., :4], tr[..., :4])
    np.testing.assert_array_equal(heat, theta)
    assert float(created) == 0.0
    # The former six-mass-slot payment demonstrably spends vapour and heat.
    wrong, _, wrong_heat = conserving_positive(
        tr, rho, 40.0, theta=theta, exner=rho, mass_slots=(1, 2, 3, 4, 5))
    assert float(jnp.max(tr[..., 0] - wrong[..., 0])) > 1e-5
    assert float(jnp.max(jnp.abs(wrong_heat - theta))) > 1e-3


def test_p3_profiles_and_snapshots_keep_optional_hail(tmp_path):
    from legoesm.atmosphere.dynamics.crm.rce_diagnostics import crm_comparison_profiles_plane
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import make_rest_state
    from legoesm.grids.plane import create_plane_grid
    from legoesm.grids.vertical import create_height_coordinate
    import scripts.run.rce_snapshot as snap
    grid = create_plane_grid(nx=4, ny=4, nlev=6, dx=1000.0, dy=1000.0)
    hc = create_height_coordinate(6, H=6000.0)
    state = make_rest_state(grid, hc)
    tr = jnp.pad(_rimed(_tracers((4, 4, 6))),
                 ((0, 0), (0, 0), (0, 0), (0, 3))).at[..., 11].set(4e-4)
    state = state._replace(tracers=state.tracers.replace(data=tr))
    fields = snap._fields(state, grid, hc, hail_slot=11, mass_slots=P3_SLOTS)
    prof = crm_comparison_profiles_plane(state, hc, hail_slot=11,
                                         condensate_slots=P3_SLOTS)
    expected = tr[..., 1] + tr[..., 3] + tr[..., 2] + tr[..., 11]
    np.testing.assert_array_equal(fields["cond"], expected)
    np.testing.assert_array_equal(
        prof.q_cloud, (tr[..., 1] + tr[..., 3]).mean((0, 1)))
    np.testing.assert_array_equal(
        prof.q_precip, (tr[..., 2] + tr[..., 11]).mean((0, 1)))
    import scripts.run.run_rcemip_plane as runner
    runner._emit_profile_npz(tmp_path, 1, 60.0, state, hc,
                             condensate_slots=P3_SLOTS, hail_slot=11)
    with np.load(tmp_path / "profile_step_00000001.npz") as saved:
        np.testing.assert_array_equal(saved["q_precip_mean"],
                                      (tr[..., 2] + tr[..., 11]).mean((0, 1)))
    # Nonzero rime makes the unfiltered path a decisive negative control.
    assert float(jnp.max(jnp.abs(snap._fields(
        state, grid, hc, hail_slot=11)["cond"] - expected))) > 1e-4


@pytest.mark.parametrize("hail_rate", [0.0, 1e-7])
def test_spectral_module_ledger_counts_mass_not_rime(monkeypatch, hail_rate):
    from legoesm.atmosphere.physics import combined as cb
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import isothermal_rest_state_spectral
    from legoesm.core.field import Field
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.diagnostics.process_ledger import ROW_MICROPHYSICS, column_mass_integral
    grid = create_gaussian_grid(4)
    sigma = create_sigma_coordinate(6)
    shape = (grid.n_lat, grid.n_lon, 6)
    one = jnp.ones(shape)
    state = isothermal_rest_state_spectral(grid, sigma, perturbation_amplitude=0.0,
                                          tracers={"q_v": one * 0.01})
    zero = jax.tree.map(jnp.zeros_like, state)
    rates = {"q_c": -1e-7, "q_i": 1e-7, "q_s": 1e-7,
             "q_g": 2.5e-10, "q_h": hail_rate}
    tendency = zero._replace(tracers={
        k: Field(one * v, name=k) for k, v in rates.items()})

    def fake_factory(*args, **kwargs):
        return lambda *args, **kwargs: tendency

    monkeypatch.setattr(cb, "make_microphysics_physics", fake_factory)
    cfg = cb.PhysicsConfig(microphysics=P3)
    physics = cb.make_physics(cfg, "spectral_pe", dt=60.0, budget_ledger=True)
    _, _, ledger = physics(state, grid, sigma)
    # Positive ledger water is an input to the atmospheric store (+down into column).
    expected = column_mass_integral(
        jnp.full((grid.n_lat * grid.n_lon, 6), hail_rate),
        jnp.full((grid.n_lat * grid.n_lon,), 1e5), sigma.dsigma)
    np.testing.assert_allclose(ledger[:, ROW_MICROPHYSICS, 0], expected,
                               rtol=1e-12, atol=1e-15)
