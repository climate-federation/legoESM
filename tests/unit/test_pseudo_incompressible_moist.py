"""Moist microphysics hook for the pseudo-incompressible dycore (composable, reused
spectral-LES adapter). A supersaturated column must condense (q_c↑), release latent heat
(θ↑), conserve total water, and integrate stably operator-split with the dynamics step.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.dynamics.les import pseudo_incompressible_plane as pip
from legoesm.atmosphere.dynamics.les.spectral_les_moist import make_anelastic_reference
from legoesm.atmosphere.forcing.scm.sam_case_scm import SAM_SCM_CASES
from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig, SeifertBehengConfig
from legoesm.core.tracers import option_tracer_slots
from legoesm import constants


def _grid(nz=40):
    cfg = pip.PseudoIncompressibleConfig(
        nx=8, ny=4, nz=nz, Lx=800.0, Ly=400.0, Lz=2000.0, theta_ref0=300.0,
        scheme="van_leer", moist=True, n_tracers=3, sgs="none", surface="free")
    return pip.make_grid(cfg)


def test_make_microphysics_unknown_scheme_raises():
    g = _grid()
    with pytest.raises((ValueError, KeyError)):
        pip.make_microphysics(g, MicrophysicsConfig(scheme="bogus"), dt=1.0)


def test_supersaturated_column_condenses_and_heats():
    g = _grid()
    micro = pip.make_microphysics(g, MicrophysicsConfig(scheme="kessler"), dt=1.0)
    sh = (g.cfg.ny, g.cfg.nx, g.cfg.nz)
    theta = jnp.broadcast_to(g.theta0[None, None, :], sh)
    # heavily supersaturated vapour (q_v=20 g/kg warm) → kessler must condense q_c
    tr = jnp.zeros(sh + (3,)).at[..., 0].set(0.020)
    dth, dtr, _precip = micro(theta, tr)
    # latent heating warms θ where condensation occurs
    assert float(jnp.max(dth)) > 0.0, "no latent heating from condensation"
    # vapour decreases, cloud water increases
    assert float(jnp.min(dtr[..., 0])) < 0.0, "q_v did not decrease"
    assert float(jnp.max(dtr[..., 1])) > 0.0, "q_c did not form"
    # total water (qv+qc+qr) tendency ≈ 0 (condensation conserves water)
    dwater = dtr[..., 0] + dtr[..., 1] + dtr[..., 2]
    assert float(jnp.max(jnp.abs(dwater))) < 1e-6, "total water not conserved"


def test_operator_split_step_stable():
    """Dynamics step + operator-split microphysics integrate stably over a few steps."""
    g = _grid(nz=30)
    dt = 1.0
    micro = pip.make_microphysics(g, MicrophysicsConfig(scheme="kessler"), dt=dt)
    sh = (g.cfg.ny, g.cfg.nx, g.cfg.nz)
    theta = jnp.broadcast_to(g.theta0[None, None, :], sh) + 0.01 * jax.random.normal(
        jax.random.PRNGKey(0), sh)
    tr = jnp.zeros(sh + (3,)).at[..., 0].set(0.012)
    s = pip.PseudoIncompressibleState(
        u=jnp.zeros(sh), v=jnp.zeros(sh), w=jnp.zeros((g.cfg.ny, g.cfg.nx, g.cfg.nz + 1)),
        theta=theta, pi_prev=jnp.zeros(sh), tracers=tr)
    for _ in range(5):
        s = pip.step(s, g, dt)
        dth, dtr, _ = micro(s.theta, s.tracers)
        s = s._replace(theta=s.theta + dt * dth, tracers=s.tracers + dt * dtr)
    assert np.all(np.isfinite(np.asarray(s.theta)))
    assert np.all(np.isfinite(np.asarray(s.tracers)))
    assert float(jnp.min(s.tracers)) > -1e-9     # positivity (no large negatives)


def test_cloudice2mom_needs_caller_latitude():
    cfg = MicrophysicsConfig(scheme="icon_cloudice2mom")
    grid = pip.make_grid(_grid().cfg, microphysics_config=cfg)
    with pytest.raises(ValueError, match="needs a domain latitude"):
        pip.make_microphysics(grid, cfg, dt=1.0)


@pytest.mark.parametrize("scheme,variant,count,lwf", [
    ("seifert_beheng", "gsam_m2005", 9, False),
    ("seifert_beheng", "icon_2mom", 14, False),
    ("seifert_beheng", "icon_2mom", 16, True),
    ("icon_cloudice2mom", "gsam_m2005", 10, False),
])
def test_option_tracers_transport_and_close_column_water(scheme, variant, count, lwf):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon

    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(variant=variant, icon_2mom_lprogmelt=lwf))
    base = _grid(nz=30).cfg._replace(n_tracers=9)
    g = pip.make_grid(base, microphysics_config=cfg)
    assert g.cfg.n_tracers == count
    slots = option_tracer_slots(cfg)
    assert dict(g.option_slots or ()) == slots
    dt = 1.0
    ref = make_anelastic_reference(g.z_c, g.z_f, constants.p_ref, g.theta0)
    micro = pip.make_microphysics(g, cfg, dt, latitude_deg=SAM_SCM_CASES["bomex"].latitude_deg)
    shape = (g.cfg.ny, g.cfg.nx, g.cfg.nz)
    theta = jnp.broadcast_to(g.theta0, shape)
    tracers = jnp.zeros(shape + (count,)).at[..., 0].set(0.012)
    tracers = tracers.at[..., 0, 2].set(1e-3).at[..., 0, 7].set(1e5)
    if slots:
        tracers = tracers.at[..., slots["n_inact"]].set(100.0)
    water_slots = tuple(range(6))
    if "q_h" in slots:
        hail = slots["q_h"]
        widths = icon.icon_2mom_widths(cfg.seifert_beheng.icon_2mom)
        tracers = tracers.at[..., 0, hail].set(1e-3)
        tracers = tracers.at[..., 1, hail].set(widths["presence_width"] / 3)
        tracers = tracers.at[..., 0, slots["N_h"]].set(1e5)
        water_slots += (hail,)
        graupel = tracers.at[..., 5].set(tracers[..., hail]).at[..., hail].set(0.0)
        np.testing.assert_array_equal(pip.buoyancy_faces(theta, tracers, g),
                                      pip.buoyancy_faces(theta, graupel, g))
    if lwf:
        tracers = tracers.at[..., 0, 5].set(1e-3).at[..., 0, slots["N_g"]].set(1e5)
        tracers = tracers.at[..., 0, slots["qgl"]].set(2.5e-4)
        tracers = tracers.at[..., 0, slots["qhl"]].set(5e-4)
    zero = jnp.zeros(shape)
    w = jnp.zeros(shape[:-1] + (shape[-1] + 1,))
    state = pip.PseudoIncompressibleState(zero, zero, w, theta, zero, tracers)
    advect = jax.jit(lambda s: pip.step(s, g, dt))
    micro = jax.jit(micro)
    mass = ref.rho_c * g.dz
    for _ in range(2):
        state = advect(state)
        assert np.all(np.asarray(state.tracers[..., 9:]) >= 0)
        dtheta, dtr, precip = micro(state.theta, state.tracers, w_half=state.w)
        if slots:
            before = jnp.sum(sum(state.tracers[..., k] for k in water_slots) * mass, axis=-1)
            delta = jnp.zeros_like(before)
            if "q_h" in slots and not lwf:
                delta = jnp.sum(sum(
                    icon._entry_clip(icon.Switches(widths), state.tracers[..., k])
                    - state.tracers[..., k] for k in water_slots[2:]
                ) * mass, axis=-1)
            change = dt * jnp.sum(sum(dtr[..., k] for k in water_slots) * mass, axis=-1)
            assert np.all(np.abs(change + dt * precip - delta) <= 1e-12 * (before + delta))
        state = state._replace(theta=state.theta + dt * dtheta,
                               tracers=state.tracers + dt * dtr)
    assert all(np.isfinite(x).all() for x in state)
    if lwf:
        for liquid, parent in (("qgl", 5), ("qhl", slots["q_h"])):
            values = state.tracers[..., slots[liquid]]
            assert jnp.any(values > 0)
            assert jnp.all((values >= 0) & (values <= state.tracers[..., parent]))



if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
