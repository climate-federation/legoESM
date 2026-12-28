"""Driver integration of the SPEEDY dycore: the factory row builds it, refuses
inert/forbidden settings, and the built model steps Held-Suarez."""
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp  # noqa: E402
from legoesm.driver.component_factory import (  # noqa: E402
    create_atmosphere_dycore, driver_solver_name, supported_matrix)
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig  # noqa: E402


def _cfg(**dc):
    base = dict(model_type="hydrostatic", discretization="speedy", dt=2400.0,
                fix_mass=False, energy_fixer=False)
    base.update(dc)
    return ExperimentConfig(grid=GridConfig(grid_type="gaussian", resolution=30, nlev=8,
                                            vertical_coord="sigma"),
                            dycore=DycoreConfig(**base))


def test_row_advertised_and_resolved():
    rows = {(r["model_type"], r["discretization"], r["grid_type"]): r["solver"]
            for r in supported_matrix()}
    assert rows[("hydrostatic", "speedy", "gaussian")] == "speedy_primitive_equations"
    assert driver_solver_name(_cfg()) == "speedy_primitive_equations"
    from legoesm.atmosphere.dynamics import (
        AVAILABLE_SOLVERS, DISCRETIZATION_OPTIONS, resolve_solver_name)
    assert "speedy" in DISCRETIZATION_OPTIONS
    assert "speedy_primitive_equations" in AVAILABLE_SOLVERS
    assert resolve_solver_name(dynamics="hydrostatic",
                               discretization="speedy") == "speedy_primitive_equations"


def test_factory_builds_and_steps_held_suarez():
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_spectral)
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    model = create_atmosphere_dycore(_cfg(), grid, sigma)
    assert isinstance(model, sp.SpeedyPrimitiveEquationModel)
    s = sp.speedy_rest_state(grid, sigma)
    s = s._replace(T_hat=s.T_hat.replace(
        data=s.T_hat.data.at[3, -1].add(0.5)))
    for _ in range(4):
        s = model.step(s, 2400.0, physics_fn=held_suarez_forcing_spectral)
    assert np.all(np.isfinite(np.asarray(s.vor_hat.data)))
    assert float(jnp.abs(s.vor_hat.data).max()) > 0


def test_factory_scheme_mass_species_and_standard_bit_parity():
    """P3 is wired; standard species keep the former arithmetic bit for bit."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import moist_density_temperature
    from legoesm.atmosphere.physics.microphysics.config import condensate_mass_species
    from legoesm.core.conservation import WATER_MASS_SPECIES
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    model = create_atmosphere_dycore(_cfg()._replace(microphysics="p3"), grid, sigma)
    assert getattr(model.config, "condensate_species", None) == condensate_mass_species("p3")
    T = jnp.full((48, 96, 8), 280.0)
    tr = {k: jnp.full_like(T, (i + 1) * 1e-4)
          for i, k in enumerate(WATER_MASS_SPECIES[:-1])}
    s = sp.speedy_rest_state(grid, sigma)._replace(tracers=tr)
    z = jnp.zeros_like(s.vor_hat.data)
    ph = s._replace(vor_hat=s.vor_hat.replace(data=z),
                    div_hat=s.div_hat.replace(data=z), T_hat=s.T_hat.replace(data=z),
                    lnps_hat=s.lnps_hat.replace(data=jnp.zeros_like(s.lnps_hat.data)))
    for scheme in ("none", "kessler", "morrison", "thompson"):
        model = create_atmosphere_dycore(_cfg()._replace(microphysics=scheme), grid, sigma)
        species = model.config.condensate_species
        assert species == condensate_mass_species(scheme)
        got = sp.speedy_density_temperature_increment(T, tr, species)
        old = moist_density_temperature(T, tr) - T
        assert np.asarray(got).tobytes() == np.asarray(old).tobytes(), scheme
        src, got, expl = sp.speedy_physics_air_sources(ph, s, grid, model.ops, species)
        old = sum(src[k] for k in WATER_MASS_SPECIES if k in src) + expl
        assert np.asarray(got).tobytes() == np.asarray(old).tobytes(), scheme


@pytest.mark.parametrize("dc,match", [
    (dict(fix_mass=True), "no mass fixer"),
    (dict(energy_fixer=True), "energy_fixer"),
    (dict(time_integrator="ssp_rk3"), "time_integrator"),
    (dict(hyperdiff_scale=2.0), "hyperdiff_scale"),
])
def test_factory_refusals(dc, match):
    grid = sp.create_speedy_grid(30)
    with pytest.raises(ValueError, match=match):
        create_atmosphere_dycore(_cfg(**dc), grid, sp.speedy_sigma_coordinate(8))


def test_factory_refuses_non_speedy_levels():
    from legoesm.grids.vertical import make_hybrid_levels
    with pytest.raises(ValueError, match="sigma levels only"):
        create_atmosphere_dycore(_cfg(), sp.create_speedy_grid(30),
                                 make_hybrid_levels(8))
    s8 = sp.speedy_sigma_coordinate(8)
    with pytest.raises(ValueError, match="midpoints"):
        create_atmosphere_dycore(_cfg(), sp.create_speedy_grid(30),
                                 s8._replace(sigma_full=s8.sigma_full * 1.01))


def _driver(tmpdir, days, **kw):
    from legoesm.driver.config import OutputConfig
    from legoesm.driver.model_driver import ModelDriver
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="gaussian", resolution=30, nlev=8,
                        vertical_coord="speedy"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="speedy",
                            dt=2400.0, fix_mass=False, energy_fixer=False),
        output=OutputConfig(output_dir="", diag_days=1, checkpoint_days=1),
        days=days, dataset="analytical", radiation="gray",
        convection="none", turbulence="none", precision="fp64", **kw)
    cfg.validate_strict()
    d = ModelDriver(cfg, output_dir=str(tmpdir))
    d.setup()
    return d


def test_speedy_default_ic_is_not_announced_as_isothermal_2853(tmp_path, caplog):
    """#2853: SPEEDY seeds its own lapse-rate rest atmosphere (T_init is not
    read), so the isothermal-placeholder warning must not fire."""
    import logging
    with caplog.at_level(logging.WARNING, logger="legoesm.driver"):
        _driver(tmp_path / "w", 1.0)
    assert not [r for r in caplog.records
                if r.getMessage().startswith("ic='default':")]


def test_model_driver_runs_speedy(tmp_path):
    """The ModelDriver time loop runs the SPEEDY dycore end to end (gray
    physics through the spectral lane's forcing_data path)."""
    d = _driver(tmp_path / "run", 1.0)
    assert isinstance(d.model, sp.SpeedyPrimitiveEquationModel)
    assert (d.grid.n_lon, d.grid.n_lat) == (96, 48)
    assert np.allclose(np.asarray(d.sigma.sigma_half), sp.SPEEDY_HALF_LEVELS[8])
    s0 = d.state
    assert d.run() == "COMPLETED"
    assert np.all(np.isfinite(np.asarray(d.state.T_hat.data)))
    assert float(jnp.abs(d.state.T_hat.data - s0.T_hat.data).max()) > 1e-6


def test_model_driver_speedy_bitexact_restart(tmp_path):
    """1 + 1 day chained through a checkpoint == 2-day straight run, bitwise:
    the checkpoint carries SPEEDY's leapfrog history (n-1 level, dt)."""
    import glob
    import os
    dA = _driver(tmp_path / "straight", 2.0)
    assert dA.run() == "COMPLETED"
    dB = _driver(tmp_path / "chain1", 1.0)
    assert dB.run() == "COMPLETED"
    ck = sorted(glob.glob(os.path.join(str(tmp_path / "chain1"), "checkpoint_day_*.npz")))
    assert ck
    dC = _driver(tmp_path / "chain2", 2.0)
    step, day = dC.load_checkpoint(ck[-1])
    assert (step, day) == (36, 1.0)
    assert dC.run(start_step=step, start_day=day) == "COMPLETED"
    for name in ("vor_hat", "div_hat", "T_hat", "lnps_hat"):
        a = np.asarray(getattr(dA.state, name).data)
        c = np.asarray(getattr(dC.state, name).data)
        np.testing.assert_array_equal(a.view(np.uint64), c.view(np.uint64), err_msg=name)
    # non-vacuous: the same resume WITHOUT the restored leapfrog history
    # (a fresh SPEEDY startup from the checkpoint level) is not bitwise
    dD = _driver(tmp_path / "chain3", 2.0)
    step, day = dD.load_checkpoint(ck[-1])
    dD.model.reset()
    assert dD.run(start_step=step, start_day=day) == "COMPLETED"
    assert not np.array_equal(np.asarray(dA.state.T_hat.data),
                              np.asarray(dD.state.T_hat.data))


def test_checkpoint_dycore_mismatch_refused(tmp_path):
    """A SPEEDY checkpoint cannot be loaded into a spectral-PE run (its
    leapfrog history would be dropped), nor the reverse."""
    import glob
    import os
    d = _driver(tmp_path / "a", 1.0)
    assert d.run() == "COMPLETED"
    ck = sorted(glob.glob(os.path.join(str(tmp_path / "a"), "checkpoint_day_*.npz")))[-1]
    from legoesm.driver.config import OutputConfig
    from legoesm.driver.model_driver import ModelDriver
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="gaussian", resolution=30, nlev=8, vertical_coord="sigma"),
        dycore=DycoreConfig(energy_fixer=False, discretization="spectral", dt=600.0),
        output=OutputConfig(output_dir="", diag_days=1, checkpoint_days=1),
        days=1.0, dataset="analytical", radiation="gray", convection="none",
        turbulence="none", precision="fp64")
    sp_drv = ModelDriver(cfg, output_dir=str(tmp_path / "b"))
    sp_drv.setup()
    with pytest.raises(ValueError, match="SPEEDY"):
        sp_drv.load_checkpoint(ck)
    # a SPEEDY checkpoint whose history is refused (here: another dt) leaves
    # the driver's state AND the model's carry as they were (codex round 6)
    with np.load(ck) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["speedy_dt"] = np.asarray(1200.0)
    bad = os.path.join(os.path.dirname(ck), "bad_dt.npz")   # beside its run_manifest
    np.savez(bad, **arrs)
    d2 = _driver(tmp_path / "c", 1.0)
    d2.load_checkpoint(ck)                   # seed a valid leapfrog history
    state0, carry0 = d2.state, d2.model.carry
    assert carry0 is not None
    with pytest.raises(ValueError, match="checkpoint dt 1200.0"):
        d2.load_checkpoint(str(bad))
    assert d2.state is state0 and d2.model.carry is carry0
    # malformed history (a scalar n-1 ln p_s; the same check covers the
    # tracer masses and the surface reservoir) is refused, not broadcast
    arrs["speedy_dt"] = np.asarray(2400.0)
    arrs["speedy_prev_lnps_hat"] = np.asarray(0.0)
    bad2 = os.path.join(os.path.dirname(ck), "bad_hist.npz")
    np.savez(bad2, **arrs)
    with pytest.raises(ValueError, match="wrong shape"):
        d2.load_checkpoint(bad2)
    assert d2.state is state0 and d2.model.carry is carry0
    # a history written with the physics inside the leapfrog (no stamp)
    with np.load(ck) as z:
        old = {k: z[k] for k in z.files if k != "speedy_physics_coupling"}
    bad3 = os.path.join(os.path.dirname(ck), "old_coupling.npz")
    np.savez(bad3, **old)
    with pytest.raises(ValueError, match="inside the leapfrog"):
        d2.load_checkpoint(bad3)
    assert d2.state is state0 and d2.model.carry is carry0


def test_config_speedy_levels_validated():
    with pytest.raises(ValueError, match="vertical_coord"):
        ExperimentConfig(grid=GridConfig(grid_type="gaussian", resolution=30, nlev=8,
                                         vertical_coord="sigma"),
                         dycore=DycoreConfig(discretization="speedy", fix_mass=False,
                                             energy_fixer=False)).validate_strict()
    with pytest.raises(ValueError, match="transition_exponent"):
        ExperimentConfig(grid=GridConfig(grid_type="gaussian", resolution=30, nlev=8,
                                         vertical_coord="speedy", transition_exponent=2),
                         dycore=DycoreConfig(discretization="speedy", fix_mass=False,
                                             energy_fixer=False)).validate_strict()
    with pytest.raises(ValueError, match="kx 5/7/8"):
        ExperimentConfig(grid=GridConfig(grid_type="gaussian", resolution=30, nlev=10,
                                         vertical_coord="speedy"),
                         dycore=DycoreConfig(discretization="speedy", fix_mass=False,
                                             energy_fixer=False)).validate_strict()


def test_create_model_by_solver_name():
    from legoesm.atmosphere.dynamics import create_model
    m = create_model("speedy_primitive_equations", grid=sp.create_speedy_grid(30),
                     sigma_coord=sp.speedy_sigma_coordinate(8))
    assert isinstance(m, sp.SpeedyPrimitiveEquationModel)


def test_model_driver_moist_speedy_smoke(tmp_path):
    """Moist physics on the SPEEDY lane: the driver attaches q_v/q_c/q_r, the
    dycore transports them and the physics precipitates (published surface
    precip), 2 days."""
    d = _driver(tmp_path / "moist", 2.0)
    from legoesm.driver.config import OutputConfig
    from legoesm.driver.model_driver import ModelDriver
    cfg = d.config._replace(convection="sbm",
                            output=OutputConfig(output_dir="", diag_days=1,
                                                checkpoint_days=0))
    d = ModelDriver(cfg, output_dir=str(tmp_path / "moist2"))
    d.setup()
    assert sorted(d.state.tracers) == ["q_c", "q_r", "q_v"]
    q0 = np.asarray(d.state.tracers["q_v"].data)
    assert d.run() == "COMPLETED"
    q1 = np.asarray(d.state.tracers["q_v"].data)
    assert np.all(np.isfinite(q1)) and np.max(np.abs(q1 - q0)) > 1e-6
    assert d.model._sfc_precip is not None


def test_stateful_physics_carry_once_per_step():
    """Prognostic physics (phys_state): evaluated once per step at SPEEDY's
    physics level (level n), its advanced carry
    published on the model, dynamics tendencies supplied when q_v exists."""
    from typing import NamedTuple

    class PS(NamedTuple):
        count: jax.Array
        dyn_tendency_T: object = None
        dyn_tendency_qv: object = None

    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma)
    s0 = sp.speedy_rest_state(grid, sigma)
    s0 = s0._replace(tracers={"q_v": jnp.full((48, 96, 8), 1e-3)})
    seen = []

    def phys(state, grid_, sigma_, phys_state=None, forcing=None):
        seen.append((state, phys_state))
        z = jnp.zeros_like(state.vor_hat.data)
        tend = state._replace(vor_hat=state.vor_hat.replace(data=z),
                              div_hat=state.div_hat.replace(data=z),
                              T_hat=state.T_hat.replace(data=z),
                              lnps_hat=state.lnps_hat.replace(
                                  data=jnp.zeros_like(state.lnps_hat.data)),
                              tracers={"q_v": jnp.zeros((48, 96, 8))})
        return tend, phys_state._replace(count=phys_state.count + 1)
    phys._requires_phys_state = True

    ps = PS(count=jnp.asarray(0))
    s1 = m.step(s0, 2400.0, physics_fn=phys, phys_state=ps)
    ps = m._phys_state
    s2 = m.step(s1, 2400.0, physics_fn=phys, phys_state=ps)
    assert int(m._phys_state.count) == 2 and len(seen) == 2
    assert seen[0][0] is s0                 # startup: physics at level 0
    assert seen[1][0] is s1                 # leapfrog: physics at level n
    assert seen[1][1].dyn_tendency_T.shape == (48, 96, 8)
    assert np.all(np.isfinite(np.asarray(seen[1][1].dyn_tendency_qv)))
    del s2


def test_run_amip_cli_selects_speedy():
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)
    p = build_arg_parser()
    a = _postprocess_args(p.parse_args([
        "--discretization", "speedy", "--truncation", "30", "--nlev", "8",
        "--vertical-coord", "speedy", "--dt", "2400", "--days", "1",
        "--output", "/tmp/unused"]), p)
    c = build_config_from_args(a)
    assert (c.grid.grid_type, c.grid.resolution, c.grid.nlev, c.grid.vertical_coord,
            c.dycore.discretization, c.dycore.dt) == (
        "gaussian", 30, 8, "speedy", "speedy", 2400.0)
    with pytest.raises(SystemExit):
        p2 = build_arg_parser()
        _postprocess_args(p2.parse_args([
            "--discretization", "speedy", "--grid-type", "latlon",
            "--output", "/tmp/unused"]), p2)
