"""Pieces ICON TMX needs on the ICON-grid model: model-top weights, shear from the shared
kinematics, and the energy of evaporated mass."""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import ICONVerticalConfig, build_icon_metrics  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx  # noqa: E402
from legoesm.core import operators_icon as op  # noqa: E402
from legoesm.grids.icon_grid import create_icon_grid  # noqa: E402


def test_top_weights_extrapolate_a_quadratic():
    g = create_icon_grid(1)
    topo = 1500.0 * jnp.exp(-((g.cell_lat / 0.5) ** 2))
    m = build_icon_metrics(g, ICONVerticalConfig(num_levels=12), topography=topo)

    def f(z):
        return 3.0 - 2e-3 * z + 5e-8 * z**2
    top, full = m.z_ifc[:, 0], 0.5 * (m.z_ifc[:, :3] + m.z_ifc[:, 1:4])
    np.testing.assert_allclose((m.wgtfacq1_c * f(full)).sum(axis=1), f(top), rtol=1e-11)
    np.testing.assert_allclose(m.wgtfacq1_e, op.cell_to_edge(m.wgtfacq1_c, g), rtol=1e-14)


def test_shear_from_kinematics_is_icons_shear():
    grad = jnp.asarray(np.random.default_rng(0).normal(size=(50, 3, 3)))
    ref = tmx.compute_shear(grad)
    d12 = grad[:, 0, 1] + grad[:, 1, 0]
    hdef2, hdiv = (grad[:, 0, 0] - grad[:, 1, 1]) ** 2 + d12**2, grad[:, 0, 0] + grad[:, 1, 1]
    new = tmx.shear_from_kinematics(hdef2, hdiv, grad[:, 0, 2] + grad[:, 2, 0], grad[:, 1, 2] + grad[:, 2, 1],
                                    grad[:, 2, 2])
    for a, b in zip(new, ref):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-14)


def _column(kh, shfl):
    rng = np.random.default_rng(1)
    n, k, dt = 5, 6, 600.0
    x = dict(mair=rng.uniform(100.0, 900.0, (n, k)), ghf=np.sort(rng.uniform(30.0, 9000.0, (n, k)))[:, ::-1],
             qv=rng.uniform(0, 0.02, (n, k)), qc=rng.uniform(0, 1e-3, (n, k)), qi=rng.uniform(0, 1e-4, (n, k)),
             qr=rng.uniform(0, 1e-4, (n, k)), qs=rng.uniform(0, 1e-4, (n, k)), qg=rng.uniform(0, 1e-4, (n, k)),
             ta=rng.uniform(230.0, 300.0, (n, k)))
    x = {a: jnp.asarray(b) for a, b in x.items()}
    evap = jnp.asarray([-1e-4, -5e-5, 0.0, 2e-5, -3e-4])                 # positive down
    kh, dzh = kh * jnp.asarray(rng.uniform(0.1, 30.0, (n, k + 1))), jnp.full((n, k + 1), 1e-2)
    new = {q: tmx.vdiff_tracer(2, dt, x["mair"], dzh, kh, evap if q == "qv" else 0.0 * evap, x[q])[1]
           for q in ("qv", "qc", "qi")}
    low = x["ta"][:, -1]
    icon = tmx.vdiff_temperature(tmx.IconTmxConfig(), dt, x["mair"], dzh, kh, x["ghf"], shfl, shfl,
                                 tmx.evaporation_energy_flux(evap, low), x["qr"], x["qs"], x["qg"],
                                 x["qv"], x["qc"], x["qi"], new["qv"], new["qc"], new["qi"], x["ta"])[1]
    temp = tmx.evaporated_temperature(dt, x["mair"], evap, low, icon, new["qv"], new["qc"], new["qi"],
                                      x["qr"], x["qs"], x["qg"])
    mass, *q = tmx.add_evaporation_mass(dt, x["mair"], evap, new["qv"], new["qc"], new["qi"], x["qr"], x["qs"], x["qg"])
    return x, evap, dt, icon, temp, mass, dict(zip(("qv", "qc", "qi", "qr", "qs", "qg"), q))


def _energy(mass, ghf, temp, q):
    return (mass * tmx.internal_energy_tmx(ghf, q["qr"], q["qs"], q["qg"], temp, q["qv"], q["qc"], q["qi"])).sum(axis=1)


def test_evaporation_alone_keeps_the_temperature():
    x, evap, dt, icon, temp, mass, q = _column(0.0, jnp.zeros(5))
    np.testing.assert_allclose(icon, x["ta"], rtol=1e-13)
    np.testing.assert_allclose(temp, x["ta"], rtol=1e-13)


def test_column_energy_closes_with_the_evaporated_mass():
    shfl = jnp.asarray([-150.0, 20.0, -30.0, 0.0, -400.0])
    x, evap, dt, icon, temp, mass, q = _column(1.0, shfl)
    c = tmx.icon_aes_graupel_constants()
    carried = c["cvv"] * x["ta"][:, -1] + tmx._GRAV * x["ghf"][:, -1] * tmx._CVD / tmx._CPD
    want = -dt * (shfl + evap * carried)
    got = _energy(mass, x["ghf"], temp, q) - _energy(x["mair"], x["ghf"], x["ta"], x)
    scale = float(_energy(mass, x["ghf"], temp, q).max())
    np.testing.assert_allclose(got, want, atol=1e-13 * scale)
    # without the correction the added mass is missing its heat
    off = _energy(mass, x["ghf"], icon, q) - _energy(x["mair"], x["ghf"], x["ta"], x)
    assert float(jnp.abs(off - want).max()) > 1e-9 * scale


def test_evaporated_temperature_gradient():
    x, evap, dt, icon, *_ = _column(1.0, jnp.full(5, -100.0))
    water = [x[k] for k in ("qv", "qc", "qi", "qr", "qs", "qg")]

    def f(e, t):
        return tmx.evaporated_temperature(dt, x["mair"], 1e-4 * e, x["ta"][:, -1], 300.0 * jnp.asarray(t), *water) / 300.0
    check_grads(f, (evap * 1e4, icon / 300.0), order=2, modes=("fwd", "rev"))
