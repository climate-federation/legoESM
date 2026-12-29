"""CLUBB also mixes cloud ice, rain, snow and their numbers (``hydrometeor_mixing="cam6"``).

CAM6 hands every constituent but droplet number and the aerosol to CLUBB as an eddy scalar (clubb_intr.F90:675-706,
1862-1870, 2191-2212; advance_windm_edsclrm_module.F90:437-500).  Fixture ``oracle_fixtures/clubb_cesm21_mixing.npz``: six
ocean columns of an unchanged CESM 2.1 run (1 January 1979) before and after the first CLUBB call of a physics step
(scripts/validate/oracle/clubb_rcm_supersat/make_fixture.py).  The diffusivity comes from our own closure, a later CLUBB
release than the original's, so the comparison is not to round-off.
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, layer_mass_density  # noqa: E402
from legoesm.atmosphere.physics.turbulence import clubb as C  # noqa: E402, N812
from legoesm.atmosphere.physics.turbulence.surface_layer import SurfaceLayerConfig  # noqa: E402
from legoesm.thermo import saturation_mixing_ratio  # noqa: E402
from tests.atmosphere.test_zm_detrain_oracle import _land_forcing, mpas_case  # noqa: E402, F401

FX = np.load(Path(__file__).parent / "oracle_fixtures" / "clubb_cesm21_mixing.npz")
NAMES = ("q_i", "q_r", "q_s", "N_i", "N_r", "N_s")
DP = np.diff(FX["p_half"], axis=1)
DT = 600.0


def _call(hydrometeors, dt=DT, **choice):
    x = {k: jnp.asarray(FX[k]) for k in FX.files}
    p_full = 0.5 * (x["p_half"][:, 1:] + x["p_half"][:, :-1])
    z_full, z_half = compute_heights_from_sigma(x["T"], x["p_half"], q_v=x["q_v"], form="cam_fv")
    rho = layer_mass_density(x["p_half"], z_half)
    ustar = jnp.sqrt(jnp.hypot(x["tau_x"], x["tau_y"]) / rho[:, -1])
    cfg = C.CLUBBConfig(prognostic=True, clubb_dt=300.0, saturation_formula="gfdl", mixing_length_thvm="clubb",
                        rcm_supersat="cam21", surface=SurfaceLayerConfig(prescribed_evap_kg_m2_s=x["evap"]), **choice)
    return C.clubb_turbulence_prognostic(
        x["u"], x["v"], x["T"], x["q_v"], x["moments"], p_full, x["p_half"], z_full, z_half, x["T_sfc"],
        saturation_mixing_ratio(x["T_sfc"], x["p_half"][:, -1]), rho, dt, cfg, q_c=x["q_c"], lat=x["lat"], omega=x["omega"],
        omega_cam_layer_density=True, surface_flux=(x["tau_x"], x["tau_y"], x["shf"], x["lhf"], ustar),
        hydrometeors=hydrometeors)[0]


@pytest.fixture(scope="module")
def mixed():
    return _call({n: jnp.asarray(FX[n]) for n in NAMES}, hydrometeor_mixing="cam6")


def test_reproduces_the_original_call(mixed):
    for n in NAMES:
        want, got = FX[n + "_after"] - FX[n], DT * np.asarray(mixed.dq_hydrometeors_dt[n])
        ratio = np.sqrt(((got - want) ** 2).sum()) / np.sqrt((want ** 2).sum())
        print(n, "rms error / rms change", ratio)
        assert ratio < 0.05, (n, ratio)
        assert np.abs(want).max() > 1.0e-3 * np.abs(FX[n]).max(), n                # the original does mix it here


def test_column_mass_is_unchanged_and_nothing_else_moves(mixed):
    for n in NAMES:
        change = DT * np.asarray(mixed.dq_hydrometeors_dt[n])
        assert np.abs((change * DP).sum(1)).max() < 1e-13 * (np.abs(change) * DP).sum(1).max(), n
        assert (FX[n] + change).min() >= 0.0, n
    off = _call(None)
    assert off.dq_hydrometeors_dt is None
    for f in ("du_dt", "dT_dt", "dq_v_dt", "dq_c_dt", "Kh_iface"):
        np.testing.assert_array_equal(np.asarray(getattr(mixed, f)), np.asarray(getattr(off, f)), err_msg=f)


def test_a_well_mixed_field_stays_and_one_substep_agrees_with_the_solver(monkeypatch):
    """Uniform in, uniform out; and with one sub-step the tendency is the eddy-scalar solve at c_K10h * Kh_zm."""
    seen, real = [], C.diffuse_eddy_scalars

    def spy(scalars, Kmh_zm, *a, **k):
        seen.append(np.asarray(Kmh_zm))
        return real(scalars, Kmh_zm, *a, **k)

    monkeypatch.setattr(C, "diffuse_eddy_scalars", spy)
    out = _call({"q_s": jnp.full(FX["T"].shape, 1.0e-4)}, dt=300.0, hydrometeor_mixing="cam6")
    np.testing.assert_allclose(np.asarray(out.dq_hydrometeors_dt["q_s"]) * 300.0, 0.0, atol=1e-17)
    got, full = seen[-1][:, 1:-1], C.CLUBBParams().c_K10h * np.asarray(out.Kh_iface)[:, ::-1][:, 1:-1]
    low = FX["p_half"][:, ::-1][:, 1:-1] > 3.0e4                                   # Pa; tapered above CLUBB's domain
    np.testing.assert_allclose(got[low], full[low], rtol=1e-12)
    assert (got <= full * (1.0 + 1e-12)).all() and (got < full).any()


@pytest.mark.parametrize("dt", [300.0, 600.0])
def test_strong_mixing_leaves_no_holes_and_keeps_the_column(monkeypatch, dt):
    """Rain in one layer under a diffusivity whose explicit half overdraws that layer: the solve alone goes
    negative (CAM then creates the missing mass); the step returns nothing below zero with the column's mass."""
    holes, real = [], C.diffuse_eddy_scalars

    def strong(scalars, Kmh_zm, *a, **k):
        if len(scalars) != 1:                                                       # heat and total water
            return real(scalars, Kmh_zm, *a, **k)
        out = real(scalars, jnp.full_like(Kmh_zm, 300.0).at[:, 0].set(0.0).at[:, -1].set(0.0), *a, **k)
        jax.debug.callback(lambda x: holes.append(float(x)), out[0].min())
        return out

    monkeypatch.setattr(C, "diffuse_eddy_scalars", strong)
    q = jnp.zeros(FX["T"].shape).at[:, -4].set(1.0e-3)
    out = _call({"q_r": q}, dt=dt, hydrometeor_mixing="cam6")
    after = np.asarray(q + dt * out.dq_hydrometeors_dt["q_r"])
    jax.effects_barrier()
    assert len(holes) == dt / 300.0 and holes[0] < -1.0e-5, holes
    assert after.min() > -1.0e-18
    np.testing.assert_allclose((after * DP).sum(1), (np.asarray(q) * DP).sum(1), rtol=1e-13)


def test_gradient_through_the_mixing():
    from jax.test_util import check_grads
    x = {n: jnp.asarray(FX[n]) for n in ("q_s",)}

    def f(a):
        return 1e6 * _call({"q_s": x["q_s"] * (1.0 + 1e-3 * a)}, hydrometeor_mixing="cam6").dq_hydrometeors_dt["q_s"]

    check_grads(f, (jnp.zeros(FX["T"].shape),), order=1, modes=("fwd", "rev"), eps=1e-2, rtol=1e-6, atol=1e-9)


def test_an_empty_column_keeps_its_derivative():
    """Rain added to one layer of columns without rain comes out mixed, with its mass."""
    dq = jnp.zeros(FX["T"].shape).at[:, -4].set(1.0)
    _, out = jax.jvp(lambda q: q + DT * _call({"q_r": q}, hydrometeor_mixing="cam6").dq_hydrometeors_dt["q_r"],
                     (jnp.zeros_like(dq),), (dq,))
    np.testing.assert_allclose((np.asarray(out) * DP).sum(1), (np.asarray(dq) * DP).sum(1), rtol=1e-12)
    assert np.abs(np.asarray(out - dq)).max() > 1e-3                                # and is mixed


@pytest.mark.parametrize("detrain", [False, True])
def test_mesh_lane_applies_it(mpas_case, detrain):                                 # noqa: F811
    """The MPAS lane hands over the tracers it carries, returns their tendencies next to the detrained ice, and keeps
    every column's mass; droplet number is not CLUBB's to mix.  The aerosol numbers start in the lowest layer only, as
    after a surface source: with no wind to lift them, the mixing alone brings them into the layer above."""
    from legoesm.atmosphere.physics.convection.config import ZhangMcFarlaneConfig
    from legoesm.atmosphere.physics.turbulence import integration as TI            # noqa: N812
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    mesh, sigma, state = mpas_case
    ncell, nlev = state.T.data.shape
    z = jnp.linspace(0.0, 1.0, nlev) ** 4
    tr = dict(state.tracers, **{n: state.T.replace(data=jnp.broadcast_to(a * z, (ncell, nlev)).astype(state.T.data.dtype), name=n)
                                for n, a in (("q_i", 1e-5), ("q_r", 2e-4), ("q_s", 1e-4), ("N_i", 1e4), ("N_r", 1e5), ("N_s", 1e3))})
    aerosols = {"nwfa": 1e9, "nifa": 1e6}
    tr.update({n: state.T.replace(data=jnp.zeros((ncell, nlev), state.T.data.dtype).at[:, -1].set(a), name=n)
               for n, a in aerosols.items()})
    state = state._replace(tracers=tr)

    def run(form):
        fn = TI._make_mpas_turbulence(
            TurbulenceConfig(scheme="clubb", clubb=C.CLUBBConfig(prognostic=True, hydrometeor_mixing=form)), DT,
            f_land=jnp.ones((ncell,)), zm_config=ZhangMcFarlaneConfig())
        frc = _land_forcing(ncell)
        if detrain:
            frc["conv_dlf"] = jnp.full((ncell, nlev), 2.0e-8)
        return fn(state, mesh, sigma, forcing=frc)[0].tracer_tendencies

    off, on = run("off"), run("cam6")
    detrained = {"q_i", "N_i", "q_c", "N_c"} if detrain else set()
    assert set(off) == {"q_v"} | detrained and set(on) == set(off) | set(NAMES) | set(aerosols)
    dp = np.asarray(sigma.layer_thickness_dp(state.p_s.data))
    for n in aerosols:
        assert (np.asarray(on[n].data)[:, -2] > 0.0).all() and (np.asarray(on[n].data)[:, -1] < 0.0).all(), n
    for n in (*NAMES, *aerosols):
        d = np.asarray(on[n].data) - (np.asarray(off[n].data) if n in off else 0.0)
        assert np.abs(d).max() * DT > 1e-3 * np.abs(np.asarray(tr[n].data)).max(), n
        assert np.abs((d * dp).sum(-1)).max() < 1e-10 * (np.abs(d) * dp).sum(-1).max(), n
    np.testing.assert_array_equal(np.asarray(on["q_v"].data), np.asarray(off["q_v"].data))


def test_refusals():
    hyd = {"q_s": jnp.asarray(FX["q_s"])}
    for bad in ("CAM6", "", None, True):
        with pytest.raises(ValueError, match="hydrometeor_mixing must be one of"):
            _call(hyd, hydrometeor_mixing=bad)
    with pytest.raises(ValueError, match="handed over none"):                      # a lane that does not pass them
        _call(None, hydrometeor_mixing="cam6")
    with pytest.raises(ValueError, match="hydrometeor_mixing='off' but"):
        _call(hyd)


def test_the_single_column_driver_refuses_what_it_cannot_do():
    """integrate_clubb_column has no ice, rain or snow to hand over: the option must not be ignored there."""
    x = {k: jnp.asarray(FX[k]) for k in FX.files}
    p_full = 0.5 * (x["p_half"][:, 1:] + x["p_half"][:, :-1])
    z_full, z_half = compute_heights_from_sigma(x["T"], x["p_half"], q_v=x["q_v"], form="cam_fv")
    with pytest.raises(ValueError, match="handed over none"):
        C.integrate_clubb_column(
            x["u"], x["v"], x["T"], x["q_v"], p_full, x["p_half"], z_full, z_half, x["T_sfc"], 0.0 * x["T_sfc"] + 1e-2,
            300.0, 1, C.CLUBBConfig(prognostic=True, hydrometeor_mixing="cam6"), lat=x["lat"])
