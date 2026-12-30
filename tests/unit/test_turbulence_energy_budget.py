"""louis, clubb_lite and smagorinsky close the column energy budget (#3384).

They mixed potential temperature, which makes energy in a stable column, and
gave no heat for the kinetic energy they took from the wind. Pinned here, on
columns built with the lane's own height and density helpers (so ``rho*dz``
equals the host ``dp/g``): the total energy of the host update changes by
exactly ``shflx + lhflx``.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho  # noqa: E402
from legoesm.atmosphere.physics.turbulence import clubb_lite, louis, smagorinsky  # noqa: E402
from legoesm.atmosphere.physics.turbulence.config import (  # noqa: E402
    CLUBBLiteConfig, LouisConfig, SmagorinskyConfig,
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
