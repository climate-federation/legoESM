"""louis, clubb_lite, smagorinsky and tke close the column energy budget (#3384).

They mixed potential temperature, which makes energy in a stable column, and
gave no heat for the kinetic energy they took from the wind. Pinned here, on
columns built with the lane's own height and density helpers (so ``rho*dz``
equals the host ``dp/g``): the total energy of the host update changes by
exactly ``shflx + lhflx``.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho  # noqa: E402
from legoesm.atmosphere.physics.turbulence import clubb_lite, louis, smagorinsky, tke  # noqa: E402
from legoesm.atmosphere.physics.turbulence.integration import _read_turb_carry  # noqa: E402
from legoesm.atmosphere.physics.turbulence.myj_wrf import MYJConfig, TKE_FLOOR_J_KG  # noqa: E402
from legoesm.atmosphere.physics.turbulence.surface_layer import latent_enthalpy_correction  # noqa: E402
from legoesm.atmosphere.physics.turbulence.config import (  # noqa: E402
    CLUBBLiteConfig, LouisConfig, SmagorinskyConfig, SurfaceLayerConfig, TKEConfig,
)
from legoesm.atmosphere.physics.turbulence.vertical_diffusion import (  # noqa: E402
    dry_static_energy_diffusion_increment, implicit_vertical_diffusion_theta,
)
from legoesm.core.process_ledger import column_total_energy  # noqa: E402

DT = 600.0
SCHEMES = {
    "louis": (louis, LouisConfig()),
    "clubb_lite": (clubb_lite, CLUBBLiteConfig()),
    "smagorinsky": (smagorinsky, SmagorinskyConfig()),
    "smagorinsky_lilly": (smagorinsky, SmagorinskyConfig(stability_form="lilly")),
}
# potential temperature aloft minus at the ground [K], surface minus air [K]
PROFILES = {"stable": (25.0, -3.0), "neutral": (0.0, 0.0), "convective": (-2.0, 6.0)}


def column(profile="stable", ncol=3, nlev=20):
    d_theta, d_sfc = PROFILES[profile]
    p_half = jnp.linspace(2.0e4, 1.0e5, nlev + 1)[None, :] * jnp.ones((ncol, 1))
    p_full = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
    x = (1.0e5 - p_full) / 8.0e4                                        # 0 at the ground, 1 aloft
    T = (290.0 + d_theta * x) * (p_full / constants.p_ref) ** constants.kappa
    q_v = 8.0e-3 * (1.0 - x) ** 3
    u = 6.0 + (29.0 + jnp.arange(ncol)[:, None]) * x
    z_full, z_half = compute_heights_from_sigma(T, p_half, q_v=q_v)
    return dict(u=u, v=0.3 * u, T=T, q_v=q_v, p_full=p_full, p_half=p_half, z_full=z_full,
                z_half=z_half, T_sfc=T[:, -1] + d_sfc, q_sfc=1.2 * q_v[:, -1],
                rho=compute_rho(T, p_full, q_v=q_v))


def run(name, kw):
    module, cfg = SCHEMES[name]
    if name == "clubb_lite":
        out, _ = module.clubb_lite_turbulence(tke=jnp.full_like(kw["T"], 0.4), dt=DT, config=cfg, **kw)
        return out
    return getattr(module, f"{name.split('_')[0]}_turbulence")(dt=DT, config=cfg, **kw)


def energy_made(kw, out):
    """[W/m2] energy of the host update beyond the surface fluxes."""
    p_s, dp = kw["p_half"][:, -1], kw["p_half"][:, 1:] - kw["p_half"][:, :-1]

    def energy(T, u, v, q_v):
        return column_total_energy(p_s, dp / p_s[:, None], T, u=u, v=v, q_v=q_v, dp=dp)

    old = [kw[k] for k in ("T", "u", "v", "q_v")]
    new = [x + DT * d for x, d in zip(old, (out.dT_dt, out.du_dt, out.dv_dt, out.dq_v_dt))]
    return np.asarray((energy(*new) - energy(*old)) / DT - out.shflx - out.lhflx)


@pytest.mark.parametrize("profile", list(PROFILES))
@pytest.mark.parametrize("name", list(SCHEMES))
def test_energy_closes_and_needs_both_parts(name, profile, monkeypatch):
    kw = column(profile)
    out = run(name, kw)
    assert np.all(np.abs(energy_made(kw, out)) < 1e-7)

    module = SCHEMES[name][0]
    with monkeypatch.context() as m:                    # without the friction heat: energy is lost
        m.setattr(module, "ke_dissipation_heating", lambda u, *a: jnp.zeros_like(u))
        assert np.all(energy_made(kw, run(name, kw)) < -1e-2)
    # Mixing potential temperature does not close (the Lilly form does not mix the stable column).
    if profile != "neutral" and (name, profile) != ("smagorinsky_lilly", "stable"):
        with monkeypatch.context() as m:
            m.setattr(module, "dry_static_energy_diffusion_increment",
                      lambda T, K, rho, dz, dzh, z, dt, f: implicit_vertical_diffusion_theta(
                          T, K, rho, dz, dzh, kw["p_full"], dt, f) - T)
            assert np.all(np.abs(energy_made(kw, run(name, kw))) > 1e-4)


@pytest.mark.parametrize("name", list(SCHEMES))
def test_energy_closes_in_single_precision(name):
    """The finite-volume cores run in 32 bit: the heat must not drown in the rounding of T."""
    kw = column("convective", ncol=16)
    out = run(name, {k: x.astype(jnp.float32) for k, x in kw.items()})
    assert out.dT_dt.dtype == jnp.float32
    made = energy_made(kw, jax.tree.map(lambda x: x.astype(jnp.float64), out))
    print(name, "32 bit: mean %.4f, rms %.4f W/m2" % (made.mean(), np.sqrt((made ** 2).mean())))
    assert np.max(np.abs(made)) < 0.1


def test_a_dry_adiabat_stays():
    """No heat flux on a dry adiabat, as with potential temperature, up to the vertical grid's
    hydrostatic error; the old mistake, mixing T itself, moves it by kelvins."""
    kw = column("neutral")
    T = kw["T"]
    z_full, z_half = compute_heights_from_sigma(T, kw["p_half"])       # dry
    dz, dzh = z_half[:, :-1] - z_half[:, 1:], z_full[:, :-1] - z_full[:, 1:]
    dT = dry_static_energy_diffusion_increment(
        T, jnp.full_like(dzh, 30.0), compute_rho(T, kw["p_full"]), dz, dzh, z_full, DT, jnp.zeros(T.shape[0]))
    assert float(jnp.max(jnp.abs(dT))) < 5e-3


@pytest.mark.parametrize("name", list(SCHEMES))
def test_gradient_of_the_heat_matches_finite_differences(name):
    kw = column("convective")

    def loss(scale):
        return 1e8 * jnp.sum(run(name, dict(kw, u=scale * kw["u"], v=scale * kw["v"])).dT_dt ** 2)

    h = 1e-3                                            # 0.03 m/s aloft
    slope = float(jax.grad(loss)(1.0))
    fd = float((loss(1.0 + h) - loss(1.0 - h)) / (2 * h))
    assert abs(fd) > 0.0
    np.testing.assert_allclose(slope, fd, rtol=2e-3)
    np.testing.assert_allclose(jax.jit(loss)(1.0), loss(1.0), rtol=1e-9)


# --- tke (MYJ): carries turbulent energy of its own -------------------------


def tke_column(profile, ncol=3, nlev=16):
    kw = column(profile, ncol=ncol, nlev=nlev)
    return dict(kw, tke=jnp.full_like(kw["T"], TKEConfig().tke_min))


def tke_store(p_half, e):
    """[J/m2] turbulent energy: each slot holds half of each adjacent layer."""
    m = (p_half[:, 1:] - p_half[:, :-1]) / constants.g
    return np.asarray(jnp.sum(0.5 * m * e, axis=1) + jnp.sum(0.5 * m[:, 1:] * e[:, :-1], axis=1))


def tke_steps(kw, nsteps, step=None):
    """Host updates carrying tke; yields (column before, output, W/m2 made)."""
    step = step or jax.jit(lambda c: tke.tke_turbulence(dt=DT, config=TKEConfig(), **c))
    for _ in range(nsteps):
        out, e = step(kw)
        made = energy_made(kw, out) + (tke_store(kw["p_half"], e) - tke_store(kw["p_half"], kw["tke"])) / DT
        yield kw, out, made
        kw = dict(kw, tke=e, **{k: kw[k] + DT * getattr(out, d) for k, d in
                                (("T", "dT_dt"), ("u", "du_dt"), ("v", "dv_dt"), ("q_v", "dq_v_dt"))})


@pytest.mark.parametrize("profile", list(PROFILES))
def test_tke_energy_closes_over_steps_and_needs_both_parts(profile, monkeypatch):
    for _, _, made in tke_steps(tke_column(profile), 6):
        assert np.all(np.abs(made) < 1e-7), made
    for name in ("ke_dissipation_heating", "column_energy_fixer_heating"):
        with monkeypatch.context() as m:
            zero = (lambda u, *a: jnp.zeros_like(u)) if name.startswith("ke") else (
                lambda r, mass, w: jnp.zeros_like(mass))
            m.setattr(tke, name, zero)
            made = np.stack([x for _, _, x in tke_steps(tke_column(profile), 3)])
        assert np.max(np.abs(made)) > 1e-2, name


@pytest.mark.parametrize("floor", [TKE_FLOOR_J_KG, 0.0])
def test_tke_column_wholly_at_the_floor_shares_the_remainder_by_mass(floor, monkeypatch):
    """All weights equal (the tke the scheme returns is the floor, or zero, everywhere):
    the remainder is uniform per unit mass, finite, and so is the gradient."""
    real = tke.myjpbl_column
    monkeypatch.setattr(tke, "myjpbl_column", lambda **c: real(**c)._replace(
        tke=jnp.full_like(c["tke"], floor)))
    kw = tke_column("stable")

    def heat(scale):
        return tke.tke_turbulence(dt=DT, config=TKEConfig(),
                                  **dict(kw, u=scale * kw["u"]))[0].dT_dt

    (_, out, made), = tke_steps(kw, 1, step=lambda c: tke.tke_turbulence(dt=DT, config=TKEConfig(), **c))
    assert np.all(np.abs(made) < 1e-7)
    with monkeypatch.context() as m:
        m.setattr(tke, "column_energy_fixer_heating", lambda r, mass, w: jnp.zeros_like(mass))
        spread = np.asarray(out.dT_dt - heat(1.0))
    if floor == TKE_FLOOR_J_KG:
        np.testing.assert_allclose(spread, spread[:, :1] * np.ones_like(spread), rtol=1e-6)
    assert np.all(np.isfinite(jax.grad(lambda s: jnp.sum(heat(s) ** 2))(1.0)))


def test_tke_energy_closes_in_single_precision():
    kw = tke_column("convective", ncol=16)
    out, e = tke.tke_turbulence(dt=DT, config=TKEConfig(),
                                **{k: x.astype(jnp.float32) for k, x in kw.items()})
    assert out.dT_dt.dtype == jnp.float32
    d = lambda x: x.astype(jnp.float64)
    made = energy_made(kw, jax.tree.map(d, out)) + (
        tke_store(kw["p_half"], d(e)) - tke_store(kw["p_half"], kw["tke"])) / DT
    print("tke 32 bit: max %.4f W/m2" % np.abs(made).max())
    assert np.max(np.abs(made)) < 0.1


def test_tke_gradient_of_the_heat_matches_finite_differences():
    kw = tke_column("convective")

    @jax.jit
    def loss(scale):
        return 1e8 * jnp.sum(tke.tke_turbulence(
            dt=DT, config=TKEConfig(), **dict(kw, u=scale * kw["u"]))[0].dT_dt ** 2)

    h = 1e-5
    slope = float(jax.grad(loss)(1.0))
    fd = float((loss(1.0 + h) - loss(1.0 - h)) / (2 * h))
    assert abs(fd) > 0.0
    np.testing.assert_allclose(slope, fd, rtol=1e-3)


def test_tke_mixes_dry_static_energy_so_a_dry_adiabat_stays(monkeypatch):
    """What is mixed, not only that it is conserved: mixing T would also conserve,
    but moves a dry adiabat by kelvins."""
    monkeypatch.setattr(tke, "ke_dissipation_heating", lambda u, *a: jnp.zeros_like(u))
    monkeypatch.setattr(tke, "column_energy_fixer_heating", lambda r, mass, w: jnp.zeros_like(mass))
    kw = tke_column("neutral")
    q = jnp.zeros_like(kw["q_v"])
    z_full, z_half = compute_heights_from_sigma(kw["T"], kw["p_half"])    # dry
    kw = dict(kw, q_v=q, q_sfc=q[:, -1], z_full=z_full, z_half=z_half,
              rho=compute_rho(kw["T"], kw["p_full"]), tke=jnp.full_like(q, 1.0))
    cfg = TKEConfig(surface=SurfaceLayerConfig(prescribed_shflx_w_m2=0.0,
                                               prescribed_lhflx_w_m2=0.0))
    out, _ = tke.tke_turbulence(dt=DT, config=cfg, **kw)
    assert float(jnp.max(out.Kh)) > 1.0                                   # it does mix
    assert float(jnp.max(jnp.abs(out.dT_dt))) * DT < 2e-2


@pytest.mark.parametrize("profile", list(PROFILES))
@pytest.mark.parametrize("form", ["dry_static_energy", "wrf_theta_e"])
def test_tke_heat_mixing_keeps_the_column_enthalpy(form, profile, monkeypatch):
    """Without friction heat and without the spread remainder, on MYJ's own
    layer masses (rho dz), the air gains exactly the heat flux it booked.
    WRF's theta_e mixing does not."""
    monkeypatch.setattr(tke, "ke_dissipation_heating", lambda u, *a: jnp.zeros_like(u))
    monkeypatch.setattr(tke, "column_energy_fixer_heating", lambda r, mass, w: jnp.zeros_like(mass))
    cfg = TKEConfig(myj=MYJConfig(heat_mixing=form))
    if form == "dry_static_energy":
        # constant-L surface, so the booked flux and the given one are the same number
        monkeypatch.setattr(tke, "latent_enthalpy_correction", lambda lhflx, *a: jnp.zeros_like(lhflx))
        cfg = cfg._replace(surface=SurfaceLayerConfig(prescribed_shflx_w_m2=100.0))
    step = jax.jit(lambda c: tke.tke_turbulence(dt=DT, config=cfg, **c))
    left = []
    for c, out, _ in tke_steps(tke_column(profile), 6, step=step):
        rho = c["p_full"] / (constants.R_d * c["T"] * (1.0 + (constants.R_v / constants.R_d - 1.0) * c["q_v"]))
        mass = rho * (c["z_half"][:, :-1] - c["z_half"][:, 1:])
        air = out.shflx if form == "dry_static_energy" else (
            out.shflx + latent_enthalpy_correction(out.lhflx, out.evap_sfc, cfg.surface))
        left.append(np.asarray(constants.c_pd * jnp.sum(mass * out.dT_dt, axis=1) - air))
    if form == "dry_static_energy":
        assert np.max(np.abs(left)) < 1e-6, left
        # and the flux it booked is the flux it was given
        np.testing.assert_allclose(out.shflx, 100.0, rtol=1e-12)
    elif profile == "convective":
        assert np.max(np.abs(left)) > 1.0, left


def test_tke_unknown_heat_mixing_is_refused():
    kw = tke_column("stable")
    with pytest.raises(ValueError, match="Unknown MYJConfig.heat_mixing"):
        tke.tke_turbulence(dt=DT, config=TKEConfig(myj=MYJConfig(heat_mixing="theta")), **kw)


def test_tke_without_a_carried_store_warns():
    cfg = TKEConfig()
    with pytest.warns(UserWarning, match="does not close across"):
        _read_turb_carry(None, "tke", 2, 8, cfg, jnp.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _read_turb_carry(None, "tke", 2, 8, CLUBBLiteConfig(), jnp.float64)
