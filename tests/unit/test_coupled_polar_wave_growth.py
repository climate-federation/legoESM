"""scripts/validate/coupled_polar_wave_growth.py: the numbers it reports, and that
its ``--former-share`` switch adds the former waves alone."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (  # noqa: E402
    CGridLatLonHydrostaticState, CGridLatLonPrimitiveEquationConfig,
    CGridLatLonPrimitiveEquationModel)
from legoesm.core.field import Field  # noqa: E402
from legoesm.core.state import HydrostaticTendencies  # noqa: E402
from legoesm.grids.latlon import create_latlon_grid  # noqa: E402
from legoesm.grids.operators_latlon_cgrid import (  # noqa: E402
    interp_cell_to_uface, interp_cell_to_vface_halo)
from legoesm.grids.vertical import create_sigma_coordinate  # noqa: E402
from scripts.validate.coupled_polar_wave_growth import (  # noqa: E402
    above_cutoff, add_former_waves, face_energy_weights, step_energy)

DT, NLEV = 1800.0, 5


def _model():
    grid = create_latlon_grid(n_lat=16, radius=constants.R_earth, omega=constants.Omega)
    return CGridLatLonPrimitiveEquationModel(
        grid, create_sigma_coordinate(n_levels=NLEV, dtype=jnp.float64),
        CGridLatLonPrimitiveEquationConfig(use_polar_filter=True, fix_mass=False), dt=DT)


def test_above_cutoff_returns_the_removed_waves_only():
    lon = np.arange(32) * 2.0 * np.pi / 32
    mask = np.tile((np.arange(17) <= 4).astype(np.float32), (3, 1))
    removed = 0.7 * np.sin(9 * lon)
    x = jnp.asarray((3.0 + np.cos(4 * lon) + removed)[None, :, None] * np.ones((3, 1, 2)))
    got = np.asarray(above_cutoff(x, mask))
    np.testing.assert_allclose(got, removed[None, :, None] * np.ones((3, 1, 2)), atol=1e-14)


def test_step_energy_splits_the_change_exactly():
    rng = np.random.default_rng(0)
    u0, d, p = (jnp.asarray(rng.standard_normal((4, 6, 3))) for _ in range(3))
    w = jnp.asarray(rng.uniform(1.0, 2.0, (4, 6, 3)))
    energy, dynamics, physics = step_energy(u0, u0 + d, u0 + d + p, w)
    start = 0.5 * jnp.sum(w * u0 * u0)
    assert abs(float(energy - start - dynamics - physics)) < 1e-13 * float(energy)
    assert float(step_energy(u0, u0 + d, u0 + d, w)[2]) == 0.0


def test_face_weights_give_the_kinetic_energy_of_the_core():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import latlon_trisk_kinetic_energy
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import latlon_face_ke_weights
    rng = np.random.default_rng(2)
    model = _model()
    grid = model.grid
    u = rng.normal(0, 10, (grid.n_lat, grid.n_lon + 1, NLEV))
    u[:, -1] = u[:, 0]
    u, v = jnp.asarray(u), model.wall_v(jnp.asarray(rng.normal(0, 10, (grid.n_lat + 1, grid.n_lon, NLEV))))
    p_s = jnp.asarray(1.0e5 * rng.uniform(0.7, 1.0, (grid.n_lat, grid.n_lon)))
    w_u, w_v = face_energy_weights(model, p_s)
    area = jnp.asarray(grid.area)
    K = latlon_trisk_kinetic_energy(u, v, *latlon_face_ke_weights(grid), area)
    want = jnp.sum(area[..., None] * model.sigma_coord.layer_thickness_dp(p_s) * K) / constants.g / jnp.sum(area)
    got = 0.5 * (jnp.sum(w_u * u[:, :-1] ** 2) + jnp.sum(w_v * v ** 2))
    np.testing.assert_allclose(float(got), float(want), rtol=1e-13)


def test_former_share_adds_the_former_waves_above_the_cutoff_and_nothing_else():
    """Winds: ``share`` times what ``filtered momentum / layer mass`` carries above
    the cutoff, the kept waves unchanged; heating: the same total energy."""
    rng = np.random.default_rng(1)
    model = _model()
    grid, sigma, mask, mask_v = model.grid, model.sigma_coord, model._polar_mask, model._polar_mask_v
    s3 = (grid.n_lat, grid.n_lon, NLEV)
    u = rng.normal(0, 10, (s3[0], s3[1] + 1, NLEV))
    u[:, -1] = u[:, 0]
    st = CGridLatLonHydrostaticState(
        u=jnp.asarray(u), v=model.wall_v(jnp.asarray(rng.normal(0, 10, (s3[0] + 1, s3[1], NLEV)))),
        T=jnp.full(s3, 260.0), p_s=jnp.asarray(1.0e5 * rng.uniform(0.7, 1.0, s3[:2])),
        phis=jnp.zeros(s3[:2]), tracers={})
    du, dv, dT = (jnp.asarray(1e-4 * rng.standard_normal(s3)) for _ in range(3))
    f = lambda x: Field(data=x, name="x", units="1")  # noqa: E731
    tend = HydrostaticTendencies(du_dt=f(du), dv_dt=f(dv), dT_dt=f(dT),
                                 dp_s_dt=f(jnp.zeros(s3[:2])), dphis_dt=f(jnp.zeros(s3[:2])))
    kw = dict(grid=grid, sigma_coord=sigma, polar_mask=mask, polar_mask_v=mask_v)
    dp = sigma.layer_thickness_dp(st.p_s)

    def keep(x, m):
        return np.fft.irfft(np.fft.rfft(np.asarray(x), axis=1) * np.asarray(m)[..., None], n=s3[1], axis=1)

    def former_waves(x, to_face, m):
        x = DT * keep(np.asarray(to_face(x * dp))[:, :s3[1]], m) / np.asarray(to_face(dp))[:, :s3[1]]
        return x - keep(x, m)
    want = (former_waves(du, interp_cell_to_uface, mask),
            former_waves(dv, interp_cell_to_vface_halo, mask_v)[1:-1])
    assert min(np.abs(w).max() for w in want) > 1e-3
    w_u, w_v = face_energy_weights(model, st.p_s)
    area = np.asarray(grid.area)[..., None] / np.asarray(grid.area).sum()

    def increments(m):
        out = m._apply_physics_increment(st, tend, DT, **kw)
        np.testing.assert_array_equal(np.asarray(out.u)[:, 0], np.asarray(out.u)[:, -1])
        energy = (float(jnp.sum(w_u * out.u[:, :-1] ** 2) + jnp.sum(w_v * out.v ** 2)) / 2
                  + constants.c_pd / constants.g * float((area * np.asarray(dp) * np.asarray(out.T - st.T)).sum()))
        return np.asarray(out.u - st.u)[:, :-1], np.asarray(out.v - st.v)[1:-1], energy
    now = increments(model)
    for share in (0.5, 1.0, 2.0):
        m = _model()
        add_former_waves(m, share)
        got = increments(m)
        for a, b, w in zip(got, now, want):
            np.testing.assert_allclose(a - b, share * w, rtol=0, atol=1e-13)
        assert abs(got[2] - now[2]) < 1e-11 * now[2]


def test_figure_series_stops_at_the_last_finite_step_and_draws(tmp_path):
    from scripts.plot.plot_coupled_polar_wave_growth import main, series
    n = 6
    energy = np.array([1.0, 2.0, 4.0, 7.0, np.nan, np.nan])
    dynamics, physics = np.full(n, 0.25), np.array([0.25, 0.75, 1.75, 2.75, np.nan, np.nan])
    f = tmp_path / "a.npz"
    np.savez(f, status="BLOWUP at day 0.0", energy=energy, from_dynamics=dynamics, from_physics=physics,
             u_row=np.ones((n, 4)), v_row=2.0 * np.ones((n, 5)), u_max=np.full(n, 30.0), v_max=np.full(n, 20.0), dt_s=450.0)
    s = series(f)
    assert len(s["day"]) == 4 and s["start"] == 0.5
    assert (s["wind"] == 2.0).all() and (s["any_wind"] == 30.0).all()
    assert s["day"][-1] == 4 * 450.0 / 86400.0
    np.testing.assert_allclose(s["start"] + s["dynamics"] + s["physics"], energy[:4])
    assert main([str(tmp_path / "a.png"), "synthetic", f"x={f}"]) == 0
    assert (tmp_path / "a.png").stat().st_size > 1000
