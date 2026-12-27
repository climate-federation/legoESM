"""FV3 duo ``conserve_energy``: every column keeps an exact energy budget."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (  # noqa: E402
    ORACLE_DAMPING,
    FV3DuoConfig,
    FV3DuoDynamicsModel,
)
from legoesm.core.fv3_dynamics import (  # noqa: E402
    energy_and_head,
    energy_flux_convergence,
    ke_layer_jax,
)
from legoesm.grids.factory import create_fv3_duo_grid  # noqa: E402
from legoesm.grids.fv3_native_gridstruct import (  # noqa: E402
    FV3_CP_AIR,
    FV3_GRAV,
    FV3_RDGAS,
)

N, NG, KM, DT = 12, 3, 5, 900.0
W = slice(NG, NG + N)


@pytest.fixture(autouse=True)
def _drop_compiled_graphs():
    yield
    jax.clear_caches()


@pytest.fixture(scope="module")
def grid():
    """C12 with a 1500 m mountain across a cube edge."""
    flat = create_fv3_duo_grid(N, NG)
    gs6 = flat.ctx_np["gs6"]
    lon, lat = (np.stack([np.asarray(g[k]) for g in gs6]) for k in ("agrid_lon", "agrid_lat"))
    d2 = (np.sin(0.5 * (lat - 0.5)) ** 2
          + np.cos(lat) * np.cos(0.5) * np.sin(0.5 * (lon - np.pi / 4)) ** 2)
    return create_fv3_duo_grid(N, NG, phis6=1500.0 * constants.g * np.exp(-d2 / 0.04))


def _stack(grid, key):
    return jnp.asarray(np.stack([np.asarray(g[key]) for g in grid.ctx_np["gs6"]]))


def _total_energy(bundle, grid, model):
    """Mass and energy [J] of a constant-lid column, written out here."""
    s = bundle["state"]
    dp = np.asarray(s["delp"])[:, W, W]
    t_v = np.asarray(s["pt"])[:, W, W]
    if model.config.moist:
        t_v = t_v * (1.0 + model.zvir * np.asarray(bundle["q"][0])[:, W, W])
    ground = np.stack([np.asarray(h) for h in grid.ctx_np["hs6"]])[:, W, W]
    ke = np.asarray(ke_layer_jax(s["u"], s["v"], _stack(grid, "rsin2"),
                                 _stack(grid, "cosa_s"), n=N, ng=NG))
    if model.config.hydrostatic:
        e = (dp * (FV3_CP_AIR * t_v + ke + ground[..., None])).sum(-1)
    else:
        dz = -np.asarray(s["delz"])
        above = np.cumsum(dz[..., ::-1], -1)[..., ::-1]
        phi = ground[..., None] + FV3_GRAV * (above - 0.5 * dz)
        w = np.asarray(s["w"])[:, W, W]
        e = ((dp * ((FV3_CP_AIR - FV3_RDGAS) * t_v + ke + 0.5 * w ** 2 + phi)).sum(-1)
             + model.ptop * (ground + FV3_GRAV * dz.sum(-1)))
    area = np.asarray(_stack(grid, "area"))[:, W, W]
    return (area * dp.sum(-1)).sum() / FV3_GRAV, (area * e).sum() / FV3_GRAV


@pytest.mark.parametrize("cfg", [
    dict(), dict(k_split=2), dict(moist=True),
    dict(hydrostatic=False), dict(hydrostatic=False, moist=True)],
    ids=["hydrostatic", "k_split", "moist", "nonhydrostatic", "nonhydrostatic_moist"])
def test_energy_is_exact_over_a_mountain(grid, cfg):
    def run(on):
        model = FV3DuoDynamicsModel(grid, FV3DuoConfig(
            km=KM, n_split=6, conserve_energy=on, **cfg))
        s = model.dcmip16_initial_state()
        start, drift = _total_energy(s, grid, model), []
        for _ in range(3):
            s = model.step(s, DT)
            drift.append([abs(b / a - 1.0)
                          for a, b in zip(start, _total_energy(s, grid, model))])
        return np.max(drift, axis=0), np.asarray(s["state"]["pt"])[:, W, W]
    (mass, energy), T = run(True)
    (_, energy_off), T_off = run(False)
    assert mass < 5e-15 and energy < 5e-15, (mass, energy)
    assert energy_off > 1e-8                                # not vacuous
    # the heat is the truncation error of the step, not a second forcing
    assert np.abs(T - T_off).max() < 0.5, np.abs(T - T_off).max()


def test_energy_flux_is_shared_between_columns(grid):
    """With one head everywhere the energy flux is the mass flux; with any
    head what leaves a column enters its neighbour, cube seams included."""
    ctx, rarea = grid.ctx_jax, _stack(grid, "rarea")
    area = np.asarray(_stack(grid, "area"))[:, W, W]
    rng = np.random.default_rng(0)
    m_a = N + 2 * NG
    cap = {"mfx": jnp.asarray(rng.standard_normal((6, N + 1, m_a, KM))),
           "mfy": jnp.asarray(rng.standard_normal((6, m_a, N + 1, KM)))}
    kw = dict(n=N, ng=NG, km=KM)
    head = jnp.asarray(rng.standard_normal((6, N, N, KM)))
    one = np.asarray(energy_flux_convergence(ctx, jnp.ones_like(head), cap, rarea, **kw))
    got = np.asarray(energy_flux_convergence(ctx, head, cap, rarea, **kw))
    for c in (one, got):
        assert abs((area * c).sum()) < 1e-13 * np.abs(area * c).sum()
    fx, fy = (np.asarray(cap[k]).sum(-1) for k in ("mfx", "mfy"))
    inner = (fx[:, 1:N - 1, :N] - fx[:, 2:N, :N])[:, :, 1:-1] + (
        fy[:, :N, 1:N - 1] - fy[:, :N, 2:N])[:, 1:-1]
    np.testing.assert_allclose((area * one)[:, 1:-1, 1:-1], inner, atol=1e-11)


def test_the_flux_of_a_uniform_head_is_the_mass_flux(grid, monkeypatch):
    """The accumulated mass fluxes, seam-blended, move the mass the core moved:
    every column, cube seams included."""
    from legoesm.core import fv3_dynamics as dyn
    seen = {}

    def spy(ctx, head, cap, rarea, **kw):
        seen["mass"] = energy_flux_convergence(ctx, jnp.ones_like(head), cap, rarea, **kw)
        return jnp.zeros_like(seen["mass"])
    monkeypatch.setattr(dyn, "energy_flux_convergence", spy)
    model = FV3DuoDynamicsModel(grid, FV3DuoConfig(km=KM, n_split=6))
    s = model.dcmip16_initial_state()
    with jax.disable_jit():
        out = model.step(s, DT)
    moved = np.asarray((out["state"]["delp"] - s["state"]["delp"]).sum(-1))[:, W, W]
    assert np.abs(moved).max() > 0.1
    np.testing.assert_allclose(np.asarray(seen["mass"]), moved,
                               atol=1e-9 * np.abs(moved).max())


def test_mean_geopotential_of_a_layer():
    """Isothermal at rest: the mass mean of phi over a deep layer."""
    n, ng, dp = 1, 0, np.array([900.0, 4000.0])
    state = {"delp": jnp.asarray(dp).reshape(1, 1, 1, 2),
             "u": jnp.zeros((1, 1, 2, 2)), "v": jnp.zeros((1, 2, 1, 2))}
    one = jnp.ones((1, 1, 1))
    _, head = energy_and_head(jnp.full((1, 1, 1, 2), 250.0), state, jnp.zeros((1, 1, 1)),
                              {"rsin2": one, "cosa_s": one}, cp=FV3_CP_AIR, ptop=100.0,
                              hydrostatic=True, n=n, ng=ng)
    phi = (np.asarray(head)[0, 0, 0] - FV3_CP_AIR * 250.0) / (FV3_RDGAS * 250.0)
    p = [np.linspace(a, b, 200001) for a, b in ((100.0, 1000.0), (1000.0, 5000.0))]
    want = [np.trapezoid(np.log(5000.0 / x), x) / (x[-1] - x[0]) for x in p]
    np.testing.assert_allclose(phi, want, rtol=1e-7)


@pytest.mark.parametrize("hydrostatic", [True, False])
def test_fp32_state_keeps_the_energy_to_its_rounding(grid, hydrostatic):
    model = FV3DuoDynamicsModel(grid, FV3DuoConfig(
        km=KM, n_split=6, hydrostatic=hydrostatic, storage_dtype="float32"))
    s = model.dcmip16_initial_state()
    start = _total_energy(s, grid, model)
    for _ in range(3):
        s = model.step(s, DT)
    assert s["state"]["pt"].dtype == jnp.float32
    drift = [abs(b / a - 1.0) for a, b in zip(start, _total_energy(s, grid, model))]
    assert np.max(drift) < 2e-7, drift


def test_the_oracle_deck_and_the_global_fixer_exclude_it(grid):
    assert FV3DuoConfig().conserve_energy and not ORACLE_DAMPING["conserve_energy"]
    model = FV3DuoDynamicsModel(grid, FV3DuoConfig(km=KM, n_split=2, consv_te=1.0))
    with pytest.raises(ValueError, match="exclude each other"):
        model.step(model.dcmip16_initial_state(), DT)


def test_gradient_through_the_budget(grid):
    model = FV3DuoDynamicsModel(grid, FV3DuoConfig(km=KM, n_split=2))
    s = model.dcmip16_initial_state()
    raw = model.make_segment_fn(1, 300.0).raw
    bump = jnp.asarray(np.random.default_rng(1).standard_normal((6, N, N, KM)))

    def loss(eps):
        pt = s["state"]["pt"].at[:, W, W].add(eps * bump)
        out = raw({**s, "state": {**s["state"], "pt": pt}})[0]["state"]["pt"][:, W, W]
        return jnp.sum((out - 280.0) ** 2) * 1e-3
    grad = float(jax.grad(loss)(0.0))
    h = 1e-3
    fd = float((loss(h) - loss(-h)) / (2 * h))
    assert np.isfinite(grad) and abs(grad / fd - 1.0) < 1e-5, (grad, fd)
