"""ERA5 -> FV3 duo NON-hydrostatic IC (``nh_dyn=``, FV3 ``make_nh``) and the
3 h dynamics-only probe's instruments (``bench_fv3_duo_era5_nh_3h``).

C12, analytic km=5 table, synthetic isothermal ERA5 over a Gaussian
mountain (the hydrostatic ERA5-duo tests' fixture), fp64.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from legoesm.grids.factory import create_fv3_duo_grid  # noqa: E402
from legoesm.grids.fv3_native_gridstruct import (  # noqa: E402
    FV3_GRAV,
    FV3_OMEGA,
    FV3_RADIUS_M,
    FV3_RDGAS,
)

from tests.atmosphere.hydrostatic.unit.test_fv3_duo_era5_orography import (  # noqa: E402
    Q_CONST,
    _era5_phis_fn,
    _synthetic_era5,
)

N, NG, KM = 12, 3, 5
CI = slice(NG, NG + N)
T_ISO = 280.0          # the fixture's isothermal temperature
DT = 600.0

_p = Path(__file__).resolve().parents[4] / "scripts/bench/bench_fv3_duo_era5_nh_3h.py"
_spec = importlib.util.spec_from_file_location("bench_fv3_duo_era5_nh_3h", _p)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def _build(moist=False, n=N, u_solid=0.0, delta_t_k=0.0, **cfg):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoConfig, FV3DuoDynamicsModel
    from legoesm.training.era5_to_state import era5_to_fv3_duo_bundle
    e = _synthetic_era5(2000.0)
    e = e._replace(u=np.broadcast_to(
        u_solid * np.cos(e.lat)[:, None, None], e.u.shape).copy())
    grid = create_fv3_duo_grid(n, NG, phis_fn=_era5_phis_fn(e), phis_filter_iter=1)
    hydro = FV3DuoDynamicsModel(grid, FV3DuoConfig(km=KM, n_split=2))
    nh = FV3DuoDynamicsModel(grid, FV3DuoConfig(km=KM, n_split=2, hydrostatic=False,
                                                moist=moist, **cfg))
    b = era5_to_fv3_duo_bundle(e, FV3DuoColumnModel(hydro), n_tracers=1, nh_dyn=nh,
                               delta_t_k=delta_t_k)
    return nh, b


@pytest.fixture(scope="module")
def dry():
    return _build()


def _hypsometric_thickness(dyn, b, tv):
    """Analytic isothermal column depth ``R Tv/g ln(p_s/ptop)`` from the
    bundle's own layer masses."""
    ps = dyn.ptop + np.asarray(b["state"]["delp"])[:, CI, CI].sum(-1)
    return FV3_RDGAS / FV3_GRAV * tv * np.log(ps / dyn.ptop)


def test_nh_ic_delz_is_the_hydrostatic_column(dry):
    dyn, b = dry
    delz = np.asarray(b["state"]["delz"])
    assert b["nh"] is not None and delz.shape == (6, N, N, KM)
    assert (delz < 0.0).all()
    assert not np.asarray(b["state"]["w"]).any()
    np.testing.assert_allclose(-delz.sum(-1), _hypsometric_thickness(dyn, b, T_ISO),
                               rtol=1e-12, atol=0.0)


def test_nh_ic_delz_uses_virtual_temperature_when_moist():
    dyn, b = _build(moist=True)
    assert dyn.zvir > 0.0
    np.testing.assert_allclose(
        -np.asarray(b["state"]["delz"]).sum(-1),
        _hypsometric_thickness(dyn, b, T_ISO * (1.0 + dyn.zvir * Q_CONST)),
        rtol=1e-12, atol=0.0)


def test_nh_ic_refuses_a_foreign_model(dry):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoConfig, FV3DuoDynamicsModel
    from legoesm.training.era5_to_state import era5_to_fv3_duo_bundle
    dyn, b = dry
    e = _synthetic_era5(2000.0)
    other = create_fv3_duo_grid(N, NG, phis_fn=_era5_phis_fn(e), phis_filter_iter=1)
    col = FV3DuoColumnModel(FV3DuoDynamicsModel(other, FV3DuoConfig(km=KM, n_split=2)))
    with pytest.raises(ValueError, match="share"):
        era5_to_fv3_duo_bundle(e, col, n_tracers=1, nh_dyn=dyn)
    with pytest.raises(ValueError, match="already non-hydrostatic"):
        dyn.nh_from_hydrostatic_bundle(b)


def test_nh_ic_steps_finitely_and_conserves_mass(dry):
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, b = dry
    view = probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    b0 = probe.budgets(dyn, b, view)
    for _ in range(3):
        b = dyn.step(b, DT)
    for a in jax.tree_util.tree_leaves(b):
        assert np.isfinite(np.asarray(a)).all()
    assert float(np.abs(np.asarray(b["state"]["w"])).max()) > 0.0
    b1 = probe.budgets(dyn, b, view)
    for k in ("dry_mass", "vapour_mass"):
        rel = b1[k] / b0[k] - 1.0
        print(f"{k}: rel change over 3 steps {rel:+.3e}")
        assert abs(rel) < 1e-13, (k, rel)


def test_mass_instrument_sees_one_cell(dry):
    """Non-vacuity: +1 Pa in one cell moves the dry mass by area/g."""
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, b = dry
    view = probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    st = dict(b["state"])
    st["delp"] = st["delp"].at[2, NG + 4, NG + 5, 1].add(1.0)
    got = probe.budgets(dyn, {**b, "state": st}, view)["dry_mass"] \
        - probe.budgets(dyn, b, view)["dry_mass"]
    area = float(np.asarray(dyn.grid.ctx_np["gs6"][2]["area"])[NG + 4, NG + 5])
    np.testing.assert_allclose(got, area * (1.0 - Q_CONST) / FV3_GRAV, rtol=1e-6)


def test_energy_instrument_sees_vertical_motion_in_one_cell(dry):
    """Non-vacuity of the energy wiring: w = 3 m/s in one cell of a w = 0
    state adds exactly 0.5 w^2 delp area / g."""
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, b = dry
    view = probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    e0 = probe.budgets(dyn, b, view)["energy"]
    assert np.isfinite(e0) and e0 > 0.0
    st = dict(b["state"])
    st["w"] = st["w"].at[2, NG + 4, NG + 5, 1].set(3.0)
    got = probe.budgets(dyn, {**b, "state": st}, view)["energy"] - e0
    area = float(np.asarray(dyn.grid.ctx_np["gs6"][2]["area"])[NG + 4, NG + 5])
    dp = float(np.asarray(b["state"]["delp"])[2, NG + 4, NG + 5, 1])
    np.testing.assert_allclose(got, 4.5 * dp * area / FV3_GRAV, rtol=1e-6)
    # the parts: that energy is kinetic; internal is cv T mass for 280 K
    b0, b1 = probe.budgets(dyn, b, view), probe.budgets(dyn, {**b, "state": st}, view)
    np.testing.assert_allclose(b1["kinetic_energy"] - b0["kinetic_energy"], got, rtol=1e-6)
    assert b1["internal_energy"] == b0["internal_energy"]
    # lid term: raising one column's top layer by 10 m adds ptop * area * 10 m
    st2 = dict(b["state"])
    st2["delz"] = st2["delz"].at[2, 4, 5, 0].add(-10.0)
    np.testing.assert_allclose(
        probe.budgets(dyn, {**b, "state": st2}, view)["lid_pv"] - b0["lid_pv"],
        float(dyn._ak[0]) * area * 10.0, rtol=1e-6)
    from legoesm.grids.fv3_native_gridstruct import FV3_CP_AIR, FV3_RDGAS
    mass = b0["dry_mass"] / (1.0 - Q_CONST)
    np.testing.assert_allclose(b0["internal_energy"],
                               (FV3_CP_AIR - FV3_RDGAS) * 280.0 * mass, rtol=1e-3)


def test_hydrostatic_arm_energy_matches_the_nh_total_at_rest_start(dry):
    """The hydrostatic start state and its NH conversion are the same
    atmosphere: FV3's hydrostatic total (cp T + KE + boundary terms) equals
    the NH total (cv T + geopotential + KE) -- not NH + lid, which is 20 %
    larger on this 500 hPa-lid column -- and sees a wind (non-vacuity)."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoConfig, FV3DuoDynamicsModel
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    from legoesm.training.era5_to_state import era5_to_fv3_duo_bundle
    dyn, b = dry
    hydro = FV3DuoDynamicsModel(dyn.grid, FV3DuoConfig(km=KM, n_split=2))
    hb = era5_to_fv3_duo_bundle(_synthetic_era5(2000.0), FV3DuoColumnModel(hydro),
                                n_tracers=1)
    view = probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    eh, en = probe.budgets(hydro, hb, view), probe.budgets(dyn, b, view)
    print(f"hydrostatic vs NH total: rel {eh['energy'] / en['energy'] - 1:.3e} "
          f"(lid / NH total {en['lid_pv'] / en['energy']:.3f})")
    np.testing.assert_allclose(eh["energy"], en["energy"], rtol=1e-3)
    assert eh["dry_mass"] == en["dry_mass"]
    st = dict(hb["state"])
    st["u"] = st["u"] + 10.0
    assert probe.budgets(hydro, {**hb, "state": st}, view)["energy"] > eh["energy"]
    assert probe.health(hydro, hb, view, 100.0, top_pa=7.0e4)["max_w"] == 0.0
    # the lid term is the same p*V on both arms; a table with no layer above
    # 2 hPa reports NaN for the top-layer samples instead of failing
    np.testing.assert_allclose(eh["lid_pv"], en["lid_pv"], rtol=1e-3)
    low = probe.health(hydro, hb, view, 100.0)
    assert np.isnan(low["top_t_mean"]) and np.isnan(low["top_max_wind"]) and low["max_wind"] >= 0.0


def test_pre_remap_diag_changes_nothing_and_its_pre_remap_energy_closes():
    """pre_remap_diag is output-only (every prognostic leaf bitwise the default
    step), and on this near-rest column the energy of the pre-remap state
    (theta -> T through FV3's NH pkz) sits between the start and end totals
    to 1e-7: a wrong conversion would be off by tens of percent."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, b = _build()
    diag = FV3DuoDynamicsModel(dyn.grid, dyn.config._replace(pre_remap_diag=True))
    out, ref = diag.step(b, DT), dyn.step(b, DT)
    for x, y in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(ref)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert dyn.last_pre_remap is None and set(diag.last_pre_remap) == {
        "u", "v", "pt", "delp", "w", "delz", "w_limiter_removed"}
    # no hit at rest (the limiter's own arithmetic leaves round-off, measured 1e-23)
    assert np.abs(np.asarray(diag.last_pre_remap["w_limiter_removed"])).max() < 1e-15
    view = probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    e0 = probe.budgets(dyn, b, view)["energy"]
    e1 = probe.budgets(dyn, out, view)["energy"]
    ep = probe.budgets(dyn, probe.pre_remap_bundle(diag, out), view)["energy"]
    print(f"stage energies rel to start: pre-remap {ep / e0 - 1:+.3e} end {e1 / e0 - 1:+.3e}")
    assert abs(ep / e0 - 1.0) < 1e-7 and abs(e1 / e0 - 1.0) < 1e-7
    # on an evolving state the snapshot is neither the start nor the end
    # state: the remap moves mass between layers (codex LOW)
    mov, bm = _build(u_solid=20.0)
    mdiag = FV3DuoDynamicsModel(mov.grid, mov.config._replace(pre_remap_diag=True))
    end = mdiag.step(bm, DT)
    pre_delp = np.asarray(mdiag.last_pre_remap["delp"])
    assert not np.array_equal(pre_delp, np.asarray(bm["state"]["delp"]))
    assert not np.array_equal(pre_delp, np.asarray(end["state"]["delp"]))
    # non-vacuity: reading theta as temperature is far outside that
    wrong = {**out, "state": {**diag.last_pre_remap}}
    assert abs(probe.budgets(dyn, wrong, view)["energy"] / e0 - 1.0) > 1e-2


def test_w_limiter_diag_reports_what_the_limiter_took_and_changes_nothing(monkeypatch):
    """FV3's w bounds lowered to 30 % of this flow's largest pre-remap |w|
    (the solver damps any kick long before +-60/90 m/s on this column), so
    the limiter acts: the step is bitwise the same with and without the
    diagnostic, the kinetic energy and momentum reported are the difference
    to the unlimited step, and the face-batched arm reports what the face
    loop does."""
    import legoesm.core.fv3_mapz as mapz
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel
    free, b = _build(u_solid=30.0, pre_remap_diag=True)
    out_free = free.step(b, DT)
    wmax = float(np.abs(np.asarray(free.last_pre_remap["w"])[:, CI, CI]).max())
    dp_max = float(np.asarray(b["state"]["delp"]).max())
    # idle limiter: its own arithmetic leaves round-off, nothing more
    assert wmax > 0.0 and np.abs(np.asarray(
        free.last_pre_remap["w_limiter_removed"])).max() < 1e-12 * wmax ** 2 * dp_max
    monkeypatch.setattr(mapz, "W_MAX_MAPZ", 0.3 * wmax)
    monkeypatch.setattr(mapz, "W_MIN_MAPZ", -0.3 * wmax)
    cfg = free.config
    diag = FV3DuoDynamicsModel(free.grid, cfg)
    out = diag.step(b, DT)
    ref = FV3DuoDynamicsModel(free.grid, cfg._replace(pre_remap_diag=False)).step(b, DT)
    for x, y in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(ref)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert np.abs(np.asarray(out["state"]["w"])[:, CI, CI]).max() < wmax   # it did act
    rem = np.asarray(diag.last_pre_remap["w_limiter_removed"])
    # the amount: the unlimited step ends on the w the limiter started from
    ke = [0.5 * np.sum(np.asarray(o["state"]["w"])[:, CI, CI] ** 2
                       * np.asarray(o["state"]["delp"])[:, CI, CI], axis=-1)
          for o in (out_free, out)]
    np.testing.assert_allclose(rem[..., 0], ke[0] - ke[1], rtol=1e-9,
                               atol=1e-12 * ke[0].max())
    mom = [np.sum(np.asarray(o["state"]["w"])[:, CI, CI]
                  * np.asarray(o["state"]["delp"])[:, CI, CI], axis=-1)
           for o in (out_free, out)]
    np.testing.assert_allclose(rem[..., 1], mom[0] - mom[1], rtol=1e-9,
                               atol=1e-12 * wmax * dp_max)
    print(f"w limiter took KE {rem[..., 0].sum():.3e} in {np.count_nonzero(rem[..., 0])} "
          f"columns, momentum max {abs(rem[..., 1]).max():.3e} (bound {0.3 * wmax:.3e} m/s)")
    assert rem.shape == (6, N, N, 2) and rem[..., 0].sum() > 0.0
    assert diag.step_face_batched        # the default arm; now the face loop
    loop = FV3DuoDynamicsModel(free.grid, cfg, step_face_batched=False)
    loop.step(b, DT)
    np.testing.assert_allclose(np.asarray(loop.last_pre_remap["w_limiter_removed"]),
                               rem, rtol=1e-9, atol=1e-9 * np.abs(rem[..., 0]).max())


def test_nh_dissipative_heating_returns_the_damped_energy_and_only_warms(monkeypatch):
    """FV3 d_con on the non-hydrostatic core, one step of a sheared flow with
    grid-scale vertical motion (so both the wind and the w damping act):
    * the state the remap starts from is bitwise the unheated one except
      theta (mass, vapour, winds, w, delz: heating is applied after the
      acoustic loop), and dry mass / vapour end bitwise equal;
    * closure "energy" adds internal energy > 0 (damping only removes
      kinetic energy on this flow) and FV3's own line adds cp/cv times it;
    * the rate limiter withholds nothing here;
    * the face-loop arm gives the same heated theta as the batched one;
    * d_con = 0 with a closure named is bitwise the default step;
    * without a closure the model refuses to build."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    from legoesm.grids.fv3_native_gridstruct import FV3_KAPPA
    off, b = _build(u_solid=30.0, pre_remap_diag=True)
    rng = np.random.default_rng(2)
    w0 = np.asarray(b["state"]["w"])
    b = {**b, "state": {**b["state"], "w": jax.numpy.asarray(
        w0 + 0.2 * rng.standard_normal(w0.shape))}}
    view = probe.make_view(off, stack_held_suarez_metrics(off.grid.ctx_np)[0])

    def run(dyn):
        out = dyn.step(b, DT)
        pre = dyn.last_pre_remap
        ie = probe.budgets(dyn, probe.pre_remap_bundle(dyn, out), view)["internal_energy"]
        return out, pre, ie, probe.budgets(dyn, out, view)
    o0, p0, ie0, b0 = run(off)
    mk = lambda **kw: FV3DuoDynamicsModel(  # noqa: E731
        off.grid, off.config._replace(d_con=1.0, **kw))
    oe, pe, iee, be = run(mk(d_con_nh_closure="energy"))
    of, pf, ief, bf = run(mk(d_con_nh_closure="fortran"))
    for k in ("u", "v", "delp", "w", "delz"):
        assert np.array_equal(np.asarray(pe[k]), np.asarray(p0[k])), k
    assert not np.array_equal(np.asarray(pe["pt"]), np.asarray(p0["pt"]))
    assert be["dry_mass"] == b0["dry_mass"] and be["vapour_mass"] == b0["vapour_mass"]
    assert bf["dry_mass"] == b0["dry_mass"]
    ke_scale = b0["kinetic_energy"]
    print(f"heat returned / KE: energy {(iee - ie0) / ke_scale:.3e} fortran "
          f"{(ief - ie0) / ke_scale:.3e}; ratio {(ief - ie0) / (iee - ie0):.5f}; "
          f"end-of-step energy change rel: off {b0['energy']:.6e} on {be['energy']:.6e}")
    assert np.isfinite(iee) and np.isfinite(ief) and iee - ie0 > 1e-10 * ke_scale
    np.testing.assert_allclose((ief - ie0) / (iee - ie0), 1.0 / (1.0 - FV3_KAPPA),
                               rtol=2e-3)
    assert be["energy"] > b0["energy"]
    cut = np.asarray(pe["heat_limiter_removed"])
    assert cut.shape == (6, N, N, 2) and "heat_limiter_removed" not in p0
    assert not cut.any()                 # far inside the limit: exactly nothing withheld
    loop = FV3DuoDynamicsModel(off.grid, off.config._replace(
        d_con=1.0, d_con_nh_closure="energy"), step_face_batched=False)
    loop.step(b, DT)
    np.testing.assert_allclose(np.asarray(loop.last_pre_remap["pt"])[:, CI, CI],
                               np.asarray(pe["pt"])[:, CI, CI], rtol=1e-11)
    same = FV3DuoDynamicsModel(off.grid, off.config._replace(
        d_con=0.0, d_con_nh_closure="energy")).step(b, DT)
    for x, y in zip(jax.tree_util.tree_leaves(same), jax.tree_util.tree_leaves(o0)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    with pytest.raises(ValueError, match="d_con_nh_closure"):
        mk()
    with pytest.raises(ValueError, match="d_con_nh_closure"):
        mk(d_con_nh_closure="cp")
    # the w damping's heat (d_sw2) reaches theta on both arms: zeroing it at
    # its source lowers the heat returned (fails if the tail drops it)
    import legoesm.core.fv3_dsw_phase_3d as ph
    real = ph.d_sw2_duo

    def no_w_heat(*a, **k):
        r = real(*a, **k)
        return {**r, "heat_source": 0.0 * r["heat_source"]}
    monkeypatch.setattr(ph, "d_sw2_duo", no_w_heat)
    for batched in (True, False):
        _, _, ie_now, _ = run(FV3DuoDynamicsModel(off.grid, off.config._replace(
            d_con=1.0, d_con_nh_closure="energy"), step_face_batched=batched))
        print(f"w-damping share of the heat (batched={batched}): "
              f"{(iee - ie_now) / (iee - ie0):.3f}")
        assert iee - ie_now > 1e-6 * (iee - ie0)


def test_hord_dyn_is_the_deck_unless_set_and_then_changes_the_step():
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel, duo_sw_deck
    kw = dict(nord=1, d4_bg=0.05)
    deck = duo_sw_deck(**kw)
    assert duo_sw_deck(hord_dyn=None, **kw) == deck == duo_sw_deck(hord_dyn=6, **kw)
    five = duo_sw_deck(hord_dyn=5, **kw)
    assert (five.hord_mt, five.hord_vt, five.hord_tm, five.hord_dp) == (5, 5, 5, 5)
    assert five.hord_tr == deck.hord_tr and five._replace(
        hord_mt=6, hord_vt=6, hord_tm=6, hord_dp=6) == deck
    with pytest.raises(ValueError, match="hord_dyn"):
        duo_sw_deck(hord_dyn=7, **kw)
    dyn, b = _build(u_solid=20.0)
    ref = dyn.step(b, DT)
    out = FV3DuoDynamicsModel(dyn.grid, dyn.config._replace(hord_dyn=5)).step(b, DT)
    assert np.isfinite(np.asarray(out["state"]["u"])).all()
    assert not np.array_equal(np.asarray(out["state"]["u"]), np.asarray(ref["state"]["u"]))


def test_max_wind_and_cfl_on_a_solid_body_wind():
    """u = U cos(lat): the reported maximum is U and CFL = U dt / dx_min."""
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, b = _build(u_solid=20.0)
    view = probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    vmax, cfl, dx_min = probe.max_wind_cfl(dyn, b, view, 100.0)
    np.testing.assert_allclose(vmax, 20.0, rtol=2e-2)
    np.testing.assert_allclose(cfl, vmax * 100.0 / dx_min, rtol=1e-12)
    assert 2.0e5 < dx_min < 1.0e6        # C12: about 500 to 800 km
    # health: nothing in the 5-level column is above 2 hPa unless asked; the
    # isothermal column's top layers are 280 K and carry the solid-body wind
    h = probe.health(dyn, b, view, 100.0, top_pa=7.0e4)
    # where: one cell pushed past FV3's w limiter bound is found and counted
    spot = jax.numpy.asarray(b["state"]["w"]).at[2, NG + 1, NG + 2, 3].set(-61.0)
    hw = probe.health(dyn, {**b, "state": {**b["state"], "w": spot}}, view, 100.0, top_pa=7.0e4)
    gs = dyn.grid.ctx_np["gs6"][2]
    assert hw["max_w"] == 61.0 and hw["w_level"] == 3.0 and hw["w_cells_at_limiter"] == 1.0
    assert hw["w_lat"] == pytest.approx(np.rad2deg(np.asarray(gs["agrid_lat"])[NG + 1, NG + 2]))
    assert h["w_cells_at_limiter"] == 0.0 and h["top_wind_p99"] <= h["top_max_wind"]
    assert h["max_wind"] == vmax and h["cfl"] == cfl and h["max_w"] == 0.0
    np.testing.assert_allclose([h["top_t_min"], h["top_t_max"], h["top_t_mean"]], 280.0, rtol=1e-6)
    assert 0.9 * vmax < h["top_max_wind"] <= vmax
    # both components count: a (3, 4) m/s wind is 5 m/s
    ua = np.asarray(view(b["state"])[0])
    three_four = lambda st: (np.full_like(ua, 3.0), np.full_like(ua, 4.0), None)  # noqa: E731
    np.testing.assert_allclose(probe.max_wind_cfl(dyn, b, three_four, 100.0)[0], 5.0)


def test_aam_helper_converges_to_solid_body_analytic():
    """Uniform layer mass on the sphere: AAM = (2/3) R M (Omega R + U) for
    u_east = U cos(lat), to round-off at C12 and C24 (measured 1.4e-14 and
    6.0e-14; bound 1e-12 by vote)."""
    from legoesm.diagnostics.angular_momentum import aam_column_from_layer_mass
    U, dp = 20.0, 1.0e4
    errs = []
    for n in (12, 24):
        gs = create_fv3_duo_grid(n, NG).ctx_np["gs6"]
        ci = slice(NG, NG + n)
        lat = np.stack([np.asarray(g["agrid_lat"])[ci, ci] for g in gs])
        area = np.stack([np.asarray(g["area"])[ci, ci] for g in gs])
        aam = float(np.sum(aam_column_from_layer_mass(
            (U * np.cos(lat))[..., None], np.full(lat.shape + (1,), dp), lat, area,
            FV3_RADIUS_M, g=FV3_GRAV, omega=FV3_OMEGA)))
        mass = 4.0 * np.pi * FV3_RADIUS_M ** 2 * dp / FV3_GRAV
        exact = 2.0 / 3.0 * FV3_RADIUS_M * mass * (FV3_OMEGA * FV3_RADIUS_M + U)
        errs.append(abs(aam / exact - 1.0))
    print(f"AAM solid-body rel error C12 {errs[0]:.2e} C24 {errs[1]:.2e}")
    assert max(errs) < 1e-12, errs


def test_probe_aam_sees_a_solid_body_wind(dry):
    """The probe's AAM path end to end (ERA5 lift -> D grid -> c2l_ord2 ->
    compute_aam): a solid-body u = U cos(lat) adds
    ``sum(U R cos^2(lat) dm)`` to the rest-state AAM (same mass: the
    isothermal p_s does not depend on u)."""
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    U = 20.0
    dyn0, b0 = dry
    dyn1, b1 = _build(u_solid=U)
    m = lambda d: probe.make_view(d, stack_held_suarez_metrics(d.grid.ctx_np)[0])  # noqa: E731
    gain = probe.budgets(dyn1, b1, m(dyn1))["aam"] - probe.budgets(dyn0, b0, m(dyn0))["aam"]
    gs = dyn0.grid.ctx_np["gs6"]
    lat = np.stack([np.asarray(g["agrid_lat"])[CI, CI] for g in gs])
    area = np.stack([np.asarray(g["area"])[CI, CI] for g in gs])
    ps_dm = np.asarray(b0["state"]["delp"])[:, CI, CI].sum(-1) * area / FV3_GRAV
    want = float(np.sum(U * FV3_RADIUS_M * np.cos(lat) ** 2 * ps_dm))
    print(f"AAM solid-body gain ratio {gain / want:.4f}")
    assert abs(gain / want - 1.0) < 0.05, gain / want


def test_pressure_level_maps_on_the_isothermal_column(dry):
    """The analytic km=5 table's lid IS 500 hPa, so the maps are checked at
    700 hPa (inside every column: isothermal z is linear in ln p, so the
    interpolation is exact) and, at 500 hPa, z is the lid height while the
    layer-centre fields are NaN (no centre reaches the lid)."""
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, b = dry
    view = probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    zs = np.asarray(dyn.grid.ctx_np["hs6"])[:, CI, CI].reshape(-1) / FV3_GRAV
    for p_pa in (7.0e4, 5.0e4):
        f = probe.fields_500(dyn, b, view, p_pa=p_pa)
        want = zs + FV3_RDGAS / FV3_GRAV * T_ISO * np.log(f["ps"] / p_pa)
        np.testing.assert_allclose(f["z500"], want, rtol=1e-10)
    assert dyn.ptop == 5.0e4 and np.isnan(f["w500"]).all()
    f = probe.fields_500(dyn, b, view, p_pa=7.0e4)
    assert np.isfinite(f["w500"]).all() and not f["w500"].any()
    assert np.isfinite(f["u500"]).all() and np.isfinite(f["v500"]).all()


def test_plots_are_written(dry, tmp_path):
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, b = dry
    f = probe.fields_500(dyn, b, probe.make_view(
        dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0]))
    series = {"t_s": [0.0, DT], "dry_mass": [1.0, 1.0 + 1e-15],
              "vapour_mass": [1.0, 1.0], "energy": [1.0, 1.0 - 1e-7],
              "aam": [1.0, 1.0 + 1e-9]}
    paths = probe.plot(str(tmp_path), f, f, series)
    assert len(paths) == 3 and all(Path(p).stat().st_size > 0 for p in paths)


def test_l64_table_holds_high_terrain_where_l40_cannot():
    """Why the C384 probe runs the GFS L64 table: every hybrid layer stays
    >= 100 Pa down to p_s ~ 320 hPa, while FV3's default L40 needs 533 hPa
    (its second-lowest layer is 0.0157 p_s - 737 Pa) -- above the 505.5 hPa
    the 4-pass ERA5 terrain reaches over Tibet at C384 (job 29585251)."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import duo_eta_table
    from legoesm.grids.vertical import create_hybrid_coordinate
    from legoesm.training.era5_to_state import _hybrid_p_s_floor

    from legoesm import constants
    floors = {}
    for eta, km in (("fv3_l40", 40), ("fv3_l64_gfs", 64)):
        ak, bk, _ = duo_eta_table(eta, km)
        floors[eta] = _hybrid_p_s_floor(create_hybrid_coordinate(
            km, ak / constants.p_ref, bk, p_ref=constants.p_ref))
    print(f"p_s floors [Pa]: {floors}")
    assert floors["fv3_l40"] > 50550.0 > floors["fv3_l64_gfs"]


def test_withheld_heat_is_summed_over_the_remap_cycles(monkeypatch):
    """k_split = 2: each remap cycle's limiter-withheld heat is in the
    step's ``heat_limiter_removed`` (a stand-in of 1 per cycle sums to 2)."""
    import jax.numpy as jnp
    import legoesm.core.fv3_acoustic_3d as jac
    real = jac._apply_dissipative_heating_nh

    def ones(*a, **k):
        state, pkz, cut = real(*a, **k)
        return state, pkz, jnp.ones_like(cut)
    monkeypatch.setattr(jac, "_apply_dissipative_heating_nh", ones)
    for k_split in (1, 2):
        dyn, b = _build(u_solid=30.0, pre_remap_diag=True, k_split=k_split,
                        d_con=1.0, d_con_nh_closure="energy")
        dyn.step(b, DT)
        cut = np.asarray(dyn.last_pre_remap["heat_limiter_removed"])
        assert cut.shape == (6, N, N, 2) and (cut == float(k_split)).all()
        budget = np.asarray(dyn.last_pre_remap['heat_budget'])
        assert budget.shape == (6, N, N, 3)
        assert (budget[..., 2] == float(k_split)).all()


def test_withheld_heat_reaches_the_caller_of_every_kind_of_step(monkeypatch):
    """A rate limit of nearly zero withholds all heat.  No diagnostic is asked for,
    and it is still reported: by a step, by a compiled segment (the sum over its
    steps) and by a step whose column is too shallow for a remap."""
    import legoesm.core.fv3_acoustic_3d as acoustic
    import legoesm.core.fv3_dynamics as dynamics
    import legoesm.core.fv3_native_state_3d as native_state
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel
    monkeypatch.setattr(acoustic, "FV3_DELT_MAX", 1e-30)
    dyn, b = _build(u_solid=30.0, d_con=1.0, d_con_nh_closure="energy")
    cuts, state = [], b
    for _ in range(3):
        state = dyn.step(state, DT)
        cuts.append(np.asarray(dyn.last_heat_withheld))
    assert dyn.last_pre_remap is None and cuts[0].shape == (6, N, N, 2)
    assert (cuts[0][..., 1] > 0.0).all()
    dyn.make_segment_fn(3, DT)(b)
    close = dict(rtol=1e-6, atol=1e-9 * cuts[0].max())
    np.testing.assert_allclose(np.asarray(dyn.last_heat_withheld), sum(cuts), **close)
    assert dyn.last_pre_remap is None
    # with the diagnostic a segment also keeps the last pre-remap state and the budget
    diag = FV3DuoDynamicsModel(dyn.grid, dyn.config._replace(pre_remap_diag=True))
    diag.make_segment_fn(3, DT)(b)
    pre = {k: np.asarray(v) for k, v in diag.last_pre_remap.items()}
    assert {"u", "v", "pt", "delp", "w", "delz"} < set(pre)
    np.testing.assert_allclose(pre["heat_budget"][..., 0], sum(cuts)[..., 0], **close)
    np.testing.assert_allclose(pre["heat_budget"][..., 2], sum(cuts)[..., 0], **close)
    # none returned: the round-off of an internal energy of 1e9 Pa m2/s2
    assert np.abs(pre["heat_budget"][..., 1]).max() < 1e-7 * cuts[0].max()
    monkeypatch.setattr(dynamics, "REMAP_MIN_NPZ", KM)
    monkeypatch.setattr(native_state, "MAX_KM_WITHOUT_REMAP", KM)
    # the budgets close in the remap, so a column without one runs without them
    out = FV3DuoDynamicsModel(dyn.grid, dyn.config._replace(
        conserve_energy=False, conserve_momentum=False))._step_fn(
        b["state"], b["press"], b["q"], DT, b["omga"], b["nh"])
    assert out["pt_units"] == "theta_v"                      # the remap did not run
    np.testing.assert_allclose(np.asarray(out["heat_limiter_removed"]), cuts[0], rtol=1e-9)


def test_temperature_shift_holds_relative_humidity():
    from legoesm.thermo import (
        saturation_vapor_pressure_trans,
        vapor_pressure_from_specific_humidity,
    )
    from legoesm.training.era5_to_state import shift_temperature_fixed_rh
    T = np.array([200.0, 240.0, 263.0, 275.0, 300.0])
    p = np.array([5e3, 2e4, 5e4, 8.5e4, 1e5])
    q = np.array([3e-6, 1e-4, 1.2e-3, 4e-3, 1.8e-2])
    rh = lambda T, q: (vapor_pressure_from_specific_humidity(q, p)  # noqa: E731
                       / saturation_vapor_pressure_trans(T))
    for dT in (-4.0, -2.0, 2.0, 4.0):
        T1, q1 = shift_temperature_fixed_rh(T, q, p, dT)
        np.testing.assert_allclose(T1, T + dT, rtol=0, atol=1e-12)
        np.testing.assert_allclose(rh(T1, q1), rh(T, q), rtol=1e-12)
        assert np.all(np.sign(q1 - q) == np.sign(dT))


def test_shifted_bundle_keeps_layer_masses_and_shifts_temperature(dry):
    _, b0 = dry
    _, b1 = _build(delta_t_k=2.0)
    s0, s1 = b0["state"], b1["state"]
    np.testing.assert_array_equal(np.asarray(s1["delp"]), np.asarray(s0["delp"]))
    np.testing.assert_allclose(np.asarray(s1["pt"])[:, CI, CI] - np.asarray(s0["pt"])[:, CI, CI],
                               2.0, rtol=0, atol=1e-9)
    assert np.all(np.asarray(b1["q"][0])[:, CI, CI] > np.asarray(b0["q"][0])[:, CI, CI])
