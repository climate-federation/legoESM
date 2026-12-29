"""Host-interface choices of prognostic CLUBB (CLUBBConfig / CLUBB_HOST_CHOICES).

``mixing_length_thvm``: the environment theta_v of the parcel mixing length.
CLUBB builds it itself between the pre-advance PDF closure and the mixing
length (advance_clubb_core_module.F90: calculate_thvm, calc_pressure.F90);
"host" keeps the historical host theta_v.  Run with JAX_ENABLE_X64=1.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.turbulence import clubb as clubb_mod
from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
from tests.unit import test_clubb_column_budget as budget_t

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")

EP1 = (1.0 - constants.epsilon) / constants.epsilon
EP2 = 1.0 / constants.epsilon


def _cfg(**kw):
    return CLUBBConfig(prognostic=True, clubb_dt=budget_t.CLUBB_DT, trop_cloud_top_press=15000.0, **kw)


def _fields(out):
    return {f: np.asarray(getattr(out, f)) for f in ("dT_dt", "dq_v_dt", "dq_c_dt", "du_dt", "Kh")}


# --- friction_heating ------------------------------------------------------------
def test_friction_heat_moves_within_the_column():
    """"column" takes the heat of the lost wind energy out of the layers that lost it and gives
    the same amount evenly per mass to the layers the energy fixer reaches; nothing else moves
    in one call, and the column's energy closes."""
    from legoesm.atmosphere.physics._shared import ke_dissipation_heating
    kw, dt = budget_t._column(), budget_t.CLUBB_DT
    here, even = (budget_t._run(kw, dt=dt, cfg=_cfg(friction_heating=f)) for f in ("local", "column"))
    for f in ("du_dt", "dv_dt", "dq_v_dt"):
        np.testing.assert_array_equal(getattr(even, f), getattr(here, f), err_msg=f)
    m = np.asarray((kw["p_half"][:, 1:] - kw["p_half"][:, :-1]) / constants.g)
    ke = np.asarray(ke_dissipation_heating(kw["u"], kw["v"], here.du_dt, here.dv_dt, dt))
    given = np.asarray(even.dT_dt - here.dT_dt) + ke
    assert np.all((m * ke).sum(1) > 1e-6)
    np.testing.assert_allclose((m * given).sum(1), (m * ke).sum(1), rtol=1e-9)
    for g, k in zip(given, ke):
        level = g.max()
        assert np.all((np.abs(g - level) < 1e-9 * level + 1e-18) | (np.abs(g) < 1e-9 * level + 1e-18)), g
        assert np.abs(level - k).max() > 0.5 * level                      # it did move
    assert np.all(np.abs(budget_t._energy_residual(kw, even, dt)) < 1e-7)


def test_friction_heat_over_the_column_needs_the_fixer():
    """The bare call hands over a dT_dt without that heat; a driver without the column
    fixer would lose the wind energy, so it refuses the choice."""
    from legoesm.atmosphere.physics._shared import ke_dissipation_heating
    kw, dt = budget_t._column(), budget_t.CLUBB_DT
    here, even = (_step(kw, _bare(friction_heating=f)) for f in ("local", "column"))
    ke = np.asarray(ke_dissipation_heating(kw["u"], kw["v"], here[0], here[1], dt))
    assert ke.max() > 1e-7
    np.testing.assert_allclose(np.asarray(here[2] - even[2]), ke, atol=1e-9 * ke.max())
    with pytest.raises(ValueError, match="no column energy fixer"):
        clubb_mod.integrate_clubb_column(
            kw["u"], kw["v"], kw["T"], kw["q_v"], kw["p_full"], kw["p_half"], kw["z_full"], kw["z_half"],
            kw["T_sfc"], kw["q_sfc"], dt, 1, _bare(friction_heating="column"))


# --- surface_stress --------------------------------------------------------------
def _calm_column():
    """A cloud-free column with one wind at every height over ground 12 K colder than the air
    (the inversion under which January stopped), and the stress coefficient [kg/m3] at which
    |tau| = c U^2, held over 1800 s, would stop its lowest layer three times over."""
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho
    kw = dict(budget_t._column(nlev=60))
    T, q = kw["T"].at[:, -1].add(-12.0).at[:, -2].add(-4.0), 0.05 * kw["q_v"]
    kw["z_full"], kw["z_half"] = compute_heights_from_sigma(T, kw["p_half"], q_v=q)
    kw.update(T=T, q_v=q, q_c=0.0 * T, rho=compute_rho(T, kw["p_full"], q_v=q), T_sfc=T[:, -1],
              q_sfc=q[:, -1], u=8.0 + 0.0 * T, v=3.0 + 0.0 * T)
    mass = (kw["p_half"][:, 1:] - kw["p_half"][:, :-1]) / constants.g
    return kw, mass, 3.0 * mass[:, -1] / (1800.0 * np.hypot(8.0, 3.0))


def _under_stress(kw, form, dt, tau_x, tau_y):
    ncol, nlev = kw["T"].shape
    cfg, none = _cfg(surface_stress=form), jnp.zeros((ncol,))
    ustar = (jnp.hypot(tau_x, tau_y) / kw["rho"][:, -1]) ** 0.5
    return clubb_mod.clubb_turbulence_prognostic(
        kw["u"], kw["v"], kw["T"], kw["q_v"],
        clubb_mod.pack_clubb_moments(clubb_mod.init_clubb_moments(ncol, nlev, cfg)),
        kw["p_full"], kw["p_half"], kw["z_full"], kw["z_half"], kw["T_sfc"], kw["q_sfc"], kw["rho"],
        dt, cfg, q_c=kw["q_c"], lat=kw["lat"], surface_flux=(tau_x, tau_y, none, none, ustar))[0]


def test_a_stress_held_over_a_land_step_cannot_turn_the_wind():
    """A stress computed from the wind and held for 1800 s, as the land hands it over: the
    explicit form turns the lowest wind round and it grows; CLUBB's own form only slows it."""
    kw0, _, c = _calm_column()
    speed = {}
    for form in ("vector", "implicit"):
        kw, speed[form], along = dict(kw0), [], []
        step = jax.jit(lambda u, v, tx, ty: _under_stress({**kw0, "u": u, "v": v}, form, 1800.0, tx, ty)[:2])
        for _ in range(4):
            u, v = kw["u"][:, -1], kw["v"][:, -1]
            du, dv = step(kw["u"], kw["v"], -c * jnp.hypot(u, v) * u, -c * jnp.hypot(u, v) * v)
            kw["u"], kw["v"] = kw["u"] + 1800.0 * du, kw["v"] + 1800.0 * dv
            speed[form].append(float(jnp.hypot(kw["u"][:, -1], kw["v"][:, -1]).max()))
            along.append(float((kw["u"][:, -1] * 8.0 + kw["v"][:, -1] * 3.0).min()))
        if form == "implicit":
            assert min(along) > 0.0 and max(speed[form]) < np.hypot(8.0, 3.0), (along, speed[form])
    assert max(speed["vector"]) > 5.0 * np.hypot(8.0, 3.0), speed["vector"]


@pytest.mark.parametrize("strength", [1e-3, 1.0])
def test_momentum_the_air_loses_to_the_surface(strength):
    """One sub-step: "vector" takes exactly the stress handed in, "implicit" that stress times
    u(t+1)/|u(t)| of the lowest layer (the KNOWN DIFFERENCE); mixing itself conserves momentum."""
    kw, mass, c = _calm_column()
    speed, dt = np.hypot(8.0, 3.0), budget_t.CLUBB_DT
    tau = strength * np.asarray(c) * speed ** 2
    for form in ("vector", "implicit"):
        out = _under_stress(kw, form, dt, -tau * 8.0 / speed, -tau * 3.0 / speed)
        for d, w in ((out.du_dt, kw["u"]), (out.dv_dt, kw["v"])):
            new = np.asarray(w[:, -1] + dt * d[:, -1])
            share = new / speed if form == "implicit" else np.asarray(w[:, -1]) / speed
            np.testing.assert_allclose(np.asarray((mass * d).sum(1)), -tau * share, rtol=1e-5, err_msg=form)
            if strength < 0.01:
                np.testing.assert_allclose(new, np.asarray(w[:, -1]), rtol=1e-2)
        # the heat is that of the wind energy the column really lost
        assert np.all(np.abs(budget_t._energy_residual(kw, out, dt)) < 1e-7), form


def test_implicit_stress_has_a_gradient():
    kw, _, c = _calm_column()

    def low_wind(x):
        u = kw["u"].at[:, -1].multiply(x)
        s = jnp.hypot(u[:, -1], kw["v"][:, -1])
        out = _under_stress({**kw, "u": u}, "implicit", budget_t.CLUBB_DT,
                            -c * s * u[:, -1], -c * s * kw["v"][:, -1])
        return (u + budget_t.CLUBB_DT * out.du_dt)[:, -1].sum()

    g, h = float(jax.grad(low_wind)(1.0)), 1e-5
    assert np.isfinite(g) and abs(g) > 1e-3
    np.testing.assert_allclose(g, float((low_wind(1.0 + h) - low_wind(1.0 - h)) / (2 * h)), rtol=1e-4)


def test_unknown_surface_stress_is_refused():
    with pytest.raises(ValueError, match="surface_stress must be one of"):
        clubb_mod.surface_stress_form(CLUBBConfig(surface_stress="nonsense"))
    cfg = _cfg(surface_stress="implicit")
    with pytest.raises(ValueError, match="is applied whole: 'vector'"):
        budget_t._run(budget_t._column(), cfg=cfg._replace(
            surface=cfg.surface._replace(prescribed_tau_x_pa=0.1)))


# --- mixing_length_thvm --------------------------------------------------------
def test_mixing_length_default_is_host_and_unchanged():
    assert clubb_mod.MIXING_LENGTH_THVM == ("host", "clubb")
    assert CLUBBConfig().mixing_length_thvm == "host"
    kw = budget_t._column()
    ref = _fields(budget_t._run(kw, cfg=_cfg()))
    same = _fields(budget_t._run(kw, cfg=_cfg(mixing_length_thvm="host")))
    new = _fields(budget_t._run(kw, cfg=_cfg(mixing_length_thvm="clubb")))
    for f in ref:
        assert np.array_equal(ref[f], same[f]), f
    d = {f: np.abs(new[f] - ref[f]).max() / np.abs(ref[f]).max() for f in ref}
    print("mixing_length_thvm clubb vs host, max-norm relative:", d)
    assert d["Kh"] > 1e-3 and d["dT_dt"] > 1e-4, d
    for bad in ("pdf", "CLUBB", "", None, True):
        with pytest.raises(ValueError, match="mixing_length_thvm"):
            budget_t._run(kw, cfg=_cfg(mixing_length_thvm=bad))


@pytest.mark.parametrize("supersat", ["off", "cam21"])
def test_mixing_length_sees_clubbs_thvm_from_the_pre_advance_pdf_liquid(monkeypatch, supersat):
    """The second mixing-length evaluation gets calculate_thvm of the glue's
    thlm, rtm, thv_ds and the PRE-advance closure's in-layer rcm, after the
    condensation of the leftover supersaturation if that is on; the core's
    diffusivity is the one of that mixing length."""
    calls, pdfs, diags = [], [], []
    ml, pdf, dg = clubb_mod.compute_mixing_length, clubb_mod.compute_pdf_closure, clubb_mod.compute_clubb_diagnostics

    def ml_spy(thvm, thlm, rtm, em, Lmax, p, exner, thv_ds, *a, **k):
        out = ml(thvm, thlm, rtm, em, Lmax, p, exner, thv_ds, *a, **k)
        calls.append(dict(thvm=thvm, thlm=thlm, rtm=rtm, exner=exner, thv_ds=thv_ds, p=p, L=out[0]))
        return out

    def pdf_spy(*a, **k):
        out = pdf(*a, **k)
        pdfs.append(out["rcm"])
        return out

    def dg_spy(*a, **k):
        out = dg(*a, **k)
        diags.append((a[8], out["Kh_zt"]))
        return out

    monkeypatch.setattr(clubb_mod, "compute_mixing_length", ml_spy)
    monkeypatch.setattr(clubb_mod, "compute_pdf_closure", pdf_spy)
    monkeypatch.setattr(clubb_mod, "compute_clubb_diagnostics", dg_spy)
    jax.clear_caches()
    kw = budget_t._column()
    try:
        out = budget_t._run(kw, dt=budget_t.CLUBB_DT, cfg=_cfg(mixing_length_thvm="clubb", rcm_supersat=supersat))   # one sub-step, no scan
        n_clubb = (len(calls), len(pdfs), len(diags))
        c0, c1 = (dict((k, np.asarray(v)) for k, v in c.items()) for c in calls)
        rcm = np.asarray(pdfs[0])
        L_used = [np.asarray(d[0]) for d in diags]
        calls.clear(); pdfs.clear(); diags.clear()
        budget_t._run(kw, dt=budget_t.CLUBB_DT, cfg=_cfg())
        n_host = (len(calls), len(pdfs), len(diags))
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    assert n_clubb == (2, 2, 3) and n_host == (1, 2, 2), (n_clubb, n_host)
    if supersat == "cam21":
        stepped = np.asarray(clubb_mod.leftover_supersat_to_liquid(
            rcm, c1["rtm"], c1["thlm"], c1["exner"], c1["p"], _cfg()))
        assert (stepped - rcm).max() > 1e-6                            # kg/kg: the step acts in this column
        rcm = stepped
    want = (c1["thlm"] + EP1 * c1["thv_ds"] * c1["rtm"]
            + (constants.L_v / (constants.c_pd * c1["exner"]) - EP2 * c1["thv_ds"]) * rcm)
    np.testing.assert_allclose(c1["thvm"], want, rtol=1e-14)
    # first evaluation: the host theta_v, which is also the reference profile
    np.testing.assert_array_equal(c0["thvm"], c0["thv_ds"])
    clear = rcm == 0.0
    assert clear.sum() >= 3 and (rcm > 1e-5).sum() >= 3, (clear.sum(), (rcm > 1e-5).sum())
    # clear air: the two differ only at second order in the vapour (ep1^2 theta q^2)
    assert np.abs(c1["thvm"] / c0["thvm"] - 1.0)[clear].max() < 2e-4
    # with PDF liquid the two differ by its latent heat and loading
    assert np.abs(c1["thvm"] - c0["thvm"]).max() > 0.05
    # the diagnostics are rebuilt with the new length before the advances, and reused after them
    np.testing.assert_array_equal(L_used[0], c0["L"])
    np.testing.assert_array_equal(L_used[1], c1["L"])
    np.testing.assert_array_equal(L_used[2], c1["L"])
    assert np.abs(c1["L"] - c0["L"]).max() > 1.0                       # metres
    assert np.isfinite(np.asarray(out.dT_dt)).all()


def test_diagnostic_clubb_refuses_the_prognostic_only_choice():
    kw = budget_t._column()
    ncol, nlev = kw["T"].shape
    args = (kw["u"], kw["v"], kw["T"], kw["q_v"], jnp.full((ncol, nlev), 0.1), kw["p_full"], kw["p_half"],
            kw["z_full"], kw["z_half"], kw["T_sfc"], kw["q_sfc"], kw["rho"], budget_t.DT)
    out, _ = clubb_mod.clubb_turbulence(*args, CLUBBConfig())                      # the default still runs
    assert np.isfinite(np.asarray(out.dT_dt)).all()
    with pytest.raises(ValueError, match="mixing_length_thvm.*prognostic"):
        clubb_mod.clubb_turbulence(*args, CLUBBConfig(mixing_length_thvm="clubb"))
    with pytest.raises(ValueError, match="mixing_length_thvm must be one of"):
        clubb_mod.clubb_turbulence(*args, CLUBBConfig(mixing_length_thvm="pdf"))
    with pytest.raises(ValueError, match="host_thetal_form.*prognostic"):
        clubb_mod.clubb_turbulence(*args, CLUBBConfig(host_thetal_form="cam22"))
    with pytest.raises(ValueError, match="rcm_supersat.*prognostic"):
        clubb_mod.clubb_turbulence(*args, CLUBBConfig(rcm_supersat="cam21"))
    with pytest.raises(ValueError, match="hydrometeor_mixing.*prognostic"):
        clubb_mod.clubb_turbulence(*args, CLUBBConfig(hydrometeor_mixing="cam6"))
    # the form is the host map of the LIQUID exchange: without it the choice would be inert
    for choice in (dict(host_thetal_form="cam22"), dict(rcm_supersat="cam21")):
        cfg = _bare(**choice)
        with pytest.raises(ValueError, match=f"{next(iter(choice))}.*liquid partition"):
            clubb_mod.clubb_step(kw["u"], kw["v"], kw["T"], kw["q_v"], clubb_mod.init_clubb_moments(ncol, nlev, cfg),
                                 kw["p_full"], kw["p_half"], kw["z_full"], kw["z_half"], kw["T_sfc"], kw["q_sfc"],
                                 kw["rho"], budget_t.CLUBB_DT, cfg)


@pytest.mark.parametrize("p_top", [2.0e4, 2.0e3])
def test_mixing_length_clubb_closes_column_water_momentum_and_energy(p_top):
    kw = budget_t._column(p_top=p_top)
    out = budget_t._run(kw, cfg=_cfg(mixing_length_thvm="clubb"))
    m = np.asarray((kw["p_half"][:, 1:] - kw["p_half"][:, :-1]) / constants.g)
    dW = np.sum(m * np.asarray(out.dq_v_dt + out.dq_c_dt), axis=1)
    evap = np.asarray(out.evap_sfc)
    assert np.all(evap > 1e-6), evap
    np.testing.assert_allclose(dW, evap, rtol=1e-9, atol=0.0)
    res = budget_t._energy_residual(kw, out)
    print("mixing_length_thvm=clubb energy residual W/m2:", res, "surface supply", np.asarray(out.shflx + out.lhflx))
    assert np.all(np.abs(res) < 1e-7), res


def _run_no_stress(kw, cfg, dt=budget_t.DT):
    """The kernel with a prescribed tile flux of zero stress (heat and water kept)."""
    ncol, nlev = kw["T"].shape
    z = jnp.zeros((ncol,))
    carry = clubb_mod.pack_clubb_moments(clubb_mod.init_clubb_moments(ncol, nlev, cfg))
    out, _ = clubb_mod.clubb_turbulence_prognostic(
        kw["u"], kw["v"], kw["T"], kw["q_v"], carry, kw["p_full"], kw["p_half"], kw["z_full"], kw["z_half"],
        kw["T_sfc"], kw["q_sfc"], kw["rho"], dt, cfg, q_c=kw["q_c"], lat=kw["lat"],
        surface_flux=(z, z, z + 30.0, z + 80.0, z + 0.2))
    return out


@pytest.mark.parametrize("p_top", [2.0e4, 2.0e3])
def test_mixing_length_clubb_conserves_column_momentum(p_top):
    """With no surface stress the column momentum is unchanged to round-off."""
    kw = budget_t._column(p_top=p_top)
    out = _run_no_stress(kw, _cfg(mixing_length_thvm="clubb"))
    m = np.asarray((kw["p_half"][:, 1:] - kw["p_half"][:, :-1]) / constants.g)
    for d, w in ((out.du_dt, kw["u"]), (out.dv_dt, kw["v"])):
        assert np.abs(np.asarray(d)).max() > 1e-6                       # the winds do mix
        total = np.sum(m * np.asarray(d), axis=1)
        scale = np.sum(m * np.abs(np.asarray(d)), axis=1)
        assert np.all(np.abs(total) < 1e-11 * scale), (total, scale)


def test_mixing_length_clubb_is_differentiable():
    kw = budget_t._column(ncol=1)
    cfg = _cfg(mixing_length_thvm="clubb")
    rng = np.random.default_rng(3)
    dT = jnp.asarray(rng.standard_normal(kw["T"].shape))

    def f(T):
        out = budget_t._run(dict(kw, T=T), dt=budget_t.CLUBB_DT, cfg=cfg)
        return jnp.sum(out.Kh ** 2) + 1.0e6 * jnp.sum(out.dT_dt ** 2)

    # reverse mode only: the band solves are custom_vjp (no jvp), as on the default path
    g = jax.grad(f)(kw["T"])
    eps = 1.0e-4
    fd = (f(kw["T"] + eps * dT) - f(kw["T"] - eps * dT)) / (2.0 * eps)
    print("fd", float(fd), "vjp", float(jnp.sum(g * dT)))
    assert np.isfinite(np.asarray(g)).all() and float(jnp.abs(g).max()) > 0.0
    np.testing.assert_allclose(float(jnp.sum(g * dT)), float(fd), rtol=2e-3)


# --- host_thetal_form ------------------------------------------------------------
def _step(kw, cfg, dt=budget_t.CLUBB_DT):
    """One clubb_step (no cutoff, no sub-cycle, no fixer): the bare host maps."""
    ncol, nlev = kw["T"].shape
    return clubb_mod.clubb_step(
        kw["u"], kw["v"], kw["T"], kw["q_v"], clubb_mod.init_clubb_moments(ncol, nlev, cfg),
        kw["p_full"], kw["p_half"], kw["z_full"], kw["z_half"], kw["T_sfc"], kw["q_sfc"], kw["rho"], dt, cfg,
        q_c=kw["q_c"])


def _bare(**kw):
    return CLUBBConfig(prognostic=True, clubb_dt=budget_t.CLUBB_DT, trop_cloud_top_press=0.0, **kw)


def test_thetal_form_default_is_cam21_and_unchanged():
    assert clubb_mod.HOST_THETAL_FORMS == ("cam21", "cam22")
    assert CLUBBConfig().host_thetal_form == "cam21"
    kw = budget_t._column()
    ref = _fields(budget_t._run(kw, cfg=_cfg()))
    same = _fields(budget_t._run(kw, cfg=_cfg(host_thetal_form="cam21")))
    new = _fields(budget_t._run(kw, cfg=_cfg(host_thetal_form="cam22")))
    for f in ref:
        assert np.array_equal(ref[f], same[f]), f
    d = {f: np.abs(new[f] - ref[f]).max() / np.abs(ref[f]).max() for f in ref}
    print("host_thetal_form cam22 vs cam21, max-norm relative:", d)
    assert d["dT_dt"] > 1e-3 and d["dq_c_dt"] > 1e-4, d
    for bad in ("cam2.2", "CAM22", "", None, True):
        with pytest.raises(ValueError, match="host_thetal_form"):
            budget_t._run(kw, cfg=_cfg(host_thetal_form=bad))


@pytest.mark.parametrize("form", ["cam21", "cam22"])
def test_thetal_maps_are_the_cam_interface_lines(monkeypatch, form):
    """Inbound thlm and outbound T are the two clubb_intr.F90 lines of the named
    release, evaluated here in numpy from the core's own input and output."""
    seen = {}
    core = clubb_mod.advance_clubb_core

    def spy(state, forcing, **k):
        new_state, diags = core(state, forcing, **k)
        seen.update(thlm_in=np.asarray(state.thlm), rtm_in=np.asarray(state.rtm),
                    thlm_out=np.asarray(new_state.thlm), rtm_out=np.asarray(new_state.rtm),
                    rcm_out=np.asarray(diags["rcm_out"]))
        return new_state, diags

    monkeypatch.setattr(clubb_mod, "advance_clubb_core", spy)
    jax.clear_caches()
    kw = budget_t._column()
    try:
        du, dv, dT, dq, _, diags = _step(kw, _bare(host_thetal_form=form))
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    T, q_v, q_c = (np.asarray(kw[k]) for k in ("T", "q_v", "q_c"))
    pi = (np.asarray(kw["p_full"]) / constants.p_ref) ** constants.kappa
    lc = constants.L_v / constants.c_pd
    up = lambda x: x[:, ::-1]                                           # top-down <-> ascending
    assert (q_c > 0).sum() >= 3
    thlm_want = T / pi - lc * q_c if form == "cam21" else (T - lc * q_c) / pi
    np.testing.assert_allclose(up(seen["thlm_in"]), thlm_want, rtol=1e-14)
    np.testing.assert_allclose(up(seen["rtm_in"]), q_v + q_c, rtol=1e-14)
    thl, rc = up(seen["thlm_out"]), up(seen["rcm_out"])
    T_want = (thl + lc * rc) * pi if form == "cam21" else thl * pi + lc * rc
    dt = budget_t.CLUBB_DT
    ke = np.asarray(clubb_mod.ke_dissipation_heating(kw["u"], kw["v"], du, dv, dt))
    np.testing.assert_allclose(np.asarray(dT) - ke, (T_want - T) / dt, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(np.asarray(dq), (up(seen["rtm_out"]) - rc - q_v) / dt, rtol=1e-9, atol=1e-18)
    assert rc.max() > 1e-5                                              # the two forms differ where there is liquid
    other = (thl + lc * rc) * pi if form == "cam22" else thl * pi + lc * rc
    assert np.abs(other - T_want).max() > 0.01                          # K: the test can tell them apart


@pytest.mark.parametrize("form", ["cam21", "cam22"])
def test_thetal_maps_round_trip(monkeypatch, form):
    """A core that changes nothing must leave T and q_v unchanged: the inbound
    and outbound maps are inverses (a mixed pair is off by (1 - exner) L_v/c_pd q_c)."""
    def identity(state, forcing, **k):
        return state, {"rcm_out": state.rtm - jnp.maximum(state.rtm - _QC[0], 0.0)}

    kw = budget_t._column()
    _QC = [clubb_mod.flip_vertical(kw["q_c"])]
    monkeypatch.setattr(clubb_mod, "advance_clubb_core", identity)
    jax.clear_caches()
    try:
        du, dv, dT, dq, _, diags = _step(kw, _bare(host_thetal_form=form))
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    assert float(jnp.abs(dT).max()) * budget_t.CLUBB_DT < 1e-10, float(jnp.abs(dT).max())     # K
    assert float(jnp.abs(dq).max()) * budget_t.CLUBB_DT < 1e-17
    assert float(jnp.abs(diags["dq_c_dt"]).max()) * budget_t.CLUBB_DT < 1e-17


@pytest.mark.parametrize("form", ["cam21", "cam22"])
def test_thetal_maps_hold_on_every_sub_step(monkeypatch, form):
    """Two sub-steps (the production sub-cycle), run eagerly: each sub-step's
    inbound thlm is the named map of THAT sub-step's carried T and liquid, and
    its outbound T the named map of its own core output."""
    steps, cores = [], []
    step, core = clubb_mod.clubb_step, clubb_mod.advance_clubb_core

    def step_spy(u, v, T, q_v, *a, **k):
        out = step(u, v, T, q_v, *a, **k)
        steps.append(dict(T=np.asarray(T), q_v=np.asarray(q_v), q_c=np.asarray(k["q_c"]), u=u, v=v,
                          du=out[0], dv=out[1], dT=np.asarray(out[2]), dt=a[8]))
        return out

    def core_spy(state, forcing, **k):
        new_state, diags = core(state, forcing, **k)
        cores.append(dict(thlm_in=np.asarray(state.thlm), thlm_out=np.asarray(new_state.thlm),
                          rcm_out=np.asarray(diags["rcm_out"])))
        return new_state, diags

    monkeypatch.setattr(clubb_mod, "clubb_step", step_spy)
    monkeypatch.setattr(clubb_mod, "advance_clubb_core", core_spy)
    # the sub-step body is under jax.checkpoint, which traces it even with jit
    # disabled; the spies need concrete values (checkpoint leaves them unchanged)
    monkeypatch.setattr(jax, "checkpoint", lambda fun, **_: fun)
    jax.clear_caches()
    kw = budget_t._column()
    try:
        with jax.disable_jit():
            budget_t._run(kw, dt=budget_t.DT, cfg=_bare(host_thetal_form=form))
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    assert len(steps) == 2 and len(cores) == 2, (len(steps), len(cores))
    pi = (np.asarray(kw["p_full"]) / constants.p_ref) ** constants.kappa
    lc = constants.L_v / constants.c_pd
    up = lambda x: x[:, ::-1]
    for st, co in zip(steps, cores):
        dt = float(st["dt"])
        assert dt == budget_t.CLUBB_DT
        want = st["T"] / pi - lc * st["q_c"] if form == "cam21" else (st["T"] - lc * st["q_c"]) / pi
        np.testing.assert_allclose(up(co["thlm_in"]), want, rtol=1e-14)
        thl, rc = up(co["thlm_out"]), up(co["rcm_out"])
        T_want = (thl + lc * rc) * pi if form == "cam21" else thl * pi + lc * rc
        ke = np.asarray(clubb_mod.ke_dissipation_heating(st["u"], st["v"], st["du"], st["dv"], dt))
        np.testing.assert_allclose(st["dT"] - ke, (T_want - st["T"]) / dt, rtol=1e-9, atol=1e-13)
    # the second sub-step really starts from the first one's result
    np.testing.assert_allclose(steps[1]["T"], steps[0]["T"] + budget_t.CLUBB_DT * steps[0]["dT"], rtol=1e-14)
    assert np.abs(steps[1]["T"] - steps[0]["T"]).max() > 1e-3 and np.abs(steps[1]["q_c"] - steps[0]["q_c"]).max() > 1e-7


def test_both_choices_together_close_the_budgets_and_compose(monkeypatch):
    """mixing_length_thvm=clubb with host_thetal_form=cam22 (the CESM 2.2 pair):
    budgets close, and CLUBB's thvm is built from the cam22 thlm."""
    kw = budget_t._column()
    cfg = _cfg(mixing_length_thvm="clubb", host_thetal_form="cam22")
    out = budget_t._run(kw, cfg=cfg)
    m = np.asarray((kw["p_half"][:, 1:] - kw["p_half"][:, :-1]) / constants.g)
    np.testing.assert_allclose(np.sum(m * np.asarray(out.dq_v_dt + out.dq_c_dt), axis=1), np.asarray(out.evap_sfc),
                               rtol=1e-9, atol=0.0)
    assert np.all(np.abs(budget_t._energy_residual(kw, out)) < 1e-7)
    one = {k: _fields(budget_t._run(kw, cfg=_cfg(**c))) for k, c in
           (("M", dict(mixing_length_thvm="clubb")), ("T", dict(host_thetal_form="cam22")))}
    both = _fields(out)
    for k in one:                                                        # neither choice is masked by the other
        assert np.abs(both["dT_dt"] - one[k]["dT_dt"]).max() > 1e-9, k
    calls, pdfs, ml, pdf = [], [], clubb_mod.compute_mixing_length, clubb_mod.compute_pdf_closure

    def ml_spy(thvm, thlm, rtm, em, Lmax, p, exner, thv_ds, *a, **k):
        calls.append(tuple(np.asarray(x) for x in (thvm, thlm, exner, rtm, thv_ds)))
        return ml(thvm, thlm, rtm, em, Lmax, p, exner, thv_ds, *a, **k)

    def pdf_spy(*a, **k):
        out = pdf(*a, **k)
        pdfs.append(np.asarray(out["rcm"]))
        return out

    monkeypatch.setattr(clubb_mod, "compute_mixing_length", ml_spy)
    monkeypatch.setattr(clubb_mod, "compute_pdf_closure", pdf_spy)
    jax.clear_caches()
    try:
        _step(kw, _bare(mixing_length_thvm="clubb", host_thetal_form="cam22"))
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    assert len(calls) == 2
    T, q_c = np.asarray(kw["T"]), np.asarray(kw["q_c"])
    lc = constants.L_v / constants.c_pd
    np.testing.assert_allclose(calls[1][1][:, ::-1], (T - lc * q_c) / calls[1][2][:, ::-1], rtol=1e-14)
    thvm, thlm, exner, rtm, thv_ds = calls[1]
    want = thlm + EP1 * thv_ds * rtm + (constants.L_v / (constants.c_pd * exner) - EP2 * thv_ds) * pdfs[0]
    np.testing.assert_allclose(thvm, want, rtol=1e-14)
    assert (pdfs[0] > 1e-5).sum() >= 3


@pytest.mark.parametrize("p_top", [2.0e4, 2.0e3])
def test_thetal_cam22_closes_column_water_and_energy(monkeypatch, p_top):
    kw = budget_t._column(p_top=p_top)
    cfg = _cfg(host_thetal_form="cam22")
    out = budget_t._run(kw, cfg=cfg)
    m = np.asarray((kw["p_half"][:, 1:] - kw["p_half"][:, :-1]) / constants.g)
    dW = np.sum(m * np.asarray(out.dq_v_dt + out.dq_c_dt), axis=1)
    evap = np.asarray(out.evap_sfc)
    assert np.all(evap > 1e-6), evap
    np.testing.assert_allclose(dW, evap, rtol=1e-9, atol=0.0)
    res = budget_t._energy_residual(kw, out)
    assert np.all(np.abs(res) < 1e-7), res
    # what the fixer removes, per form (reported; no sign or size is required)
    monkeypatch.setattr(clubb_mod, "column_energy_fixer_heating", lambda r, mm, w: jnp.zeros_like(w * r[..., None]))
    jax.clear_caches()
    try:
        off22 = budget_t._energy_residual(kw, budget_t._run(kw, cfg=cfg))
        off21 = budget_t._energy_residual(kw, budget_t._run(kw, cfg=_cfg()))
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    print("energy residual W/m2 without the fixer: cam22", off22, "cam21", off21, "p_top", p_top)
    assert np.max(np.abs(off22)) > 1e-6                                 # the fixer is doing real work


def test_thetal_cam22_is_differentiable():
    kw = budget_t._column(ncol=1)
    cfg = _cfg(host_thetal_form="cam22")
    rng = np.random.default_rng(4)
    dT = jnp.asarray(rng.standard_normal(kw["T"].shape))

    def f(T):
        out = budget_t._run(dict(kw, T=T), dt=budget_t.CLUBB_DT, cfg=cfg)
        return 1.0e6 * jnp.sum(out.dT_dt ** 2) + 1.0e12 * jnp.sum(out.dq_c_dt ** 2)

    g = jax.grad(f)(kw["T"])
    eps = 1.0e-4
    fd = (f(kw["T"] + eps * dT) - f(kw["T"] - eps * dT)) / (2.0 * eps)
    print("fd", float(fd), "vjp", float(jnp.sum(g * dT)))
    assert np.isfinite(np.asarray(g)).all() and float(jnp.abs(g).max()) > 0.0
    np.testing.assert_allclose(float(jnp.sum(g * dT)), float(fd), rtol=2e-3)


# --- the flat switches reach CLUBBConfig, or are refused -------------------------
_BASE = ["--convection", "zhang_mcfarlane", "--turbulence", "clubb", "--clubb-prognostic",
         "--clubb-liquid-partition", "--clouds", "cam6_clubb"]


def _exp(argv, base=_BASE):
    from tests.unit.test_zm_clubb_scalar_fields import _mpas, _parse
    return _mpas(_parse(base + argv))


def _errors(cfg, name):
    try:
        cfg.validate_strict()
    except ValueError as exc:
        return [e for e in str(exc).split("\n") if name in e]
    return []


@pytest.mark.parametrize("flag,field,leaf,value,default", [
    ("--clubb-mixing-length-thvm", "clubb_mixing_length_thvm", "mixing_length_thvm", "clubb", "host"),
    ("--clubb-host-thetal-form", "clubb_host_thetal_form", "host_thetal_form", "cam22", "cam21"),
    ("--clubb-rcm-supersat", "clubb_rcm_supersat", "rcm_supersat", "cam21", "off"),
    ("--clubb-hydrometeor-mixing", "clubb_hydrometeor_mixing", "hydrometeor_mixing", "cam6", "off"),
    ("--clubb-levels", "clubb_levels", "levels", "cesm", "release"),
    ("--clubb-friction-heating", "clubb_friction_heating", "friction_heating", "column", "local"),
    ("--clubb-surface-stress", "clubb_surface_stress", "surface_stress", "implicit", "vector"),
])
def test_cli_reaches_clubb_or_is_refused(flag, field, leaf, value, default):
    from legoesm.atmosphere.physics.turbulence.integration import materialize_sub_config
    from legoesm.driver.config import CLUBB_HOST_CHOICES, CLUBB_LIQUID_CHOICES
    from legoesm.driver.physics_pipeline import turbulence_config_for
    assert CLUBB_HOST_CHOICES[field] == (leaf, (default, value))
    cfg = _exp([flag, value])
    assert getattr(cfg, field) == value and not _errors(cfg, field)
    assert getattr(turbulence_config_for(cfg).clubb, leaf) == value
    unset = _exp([])
    assert getattr(unset, field) is None
    assert getattr(materialize_sub_config(turbulence_config_for(unset)).clubb, leaf) == default
    assert getattr(turbulence_config_for(_exp([flag, default])).clubb, leaf) == default
    with pytest.raises(SystemExit):
        _exp([flag, "nonsense"])
    for bad in (cfg._replace(**{field: "nonsense"}),
                cfg._replace(turbulence="louis", clubb_prognostic=False, clubb_liquid_partition=False),
                cfg._replace(clubb_prognostic=False, clubb_liquid_partition=False)):
        assert _errors(bad, field), bad
        with pytest.raises(ValueError, match=field):
            turbulence_config_for(bad)
    # all but the mixing of the host's own tracers act on the closure's cloud liquid
    assert (field in CLUBB_LIQUID_CHOICES) == (field not in (
        "clubb_hydrometeor_mixing", "clubb_levels", "clubb_friction_heating",
        "clubb_surface_stress"))
    bare = cfg._replace(clubb_liquid_partition=False)
    if field in CLUBB_LIQUID_CHOICES:
        assert _errors(bare, field)
        with pytest.raises(ValueError, match=field):
            turbulence_config_for(bare)
    else:
        assert not _errors(bare, field)
        assert getattr(turbulence_config_for(bare).clubb, leaf) == value
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    with pytest.raises(ValueError, match=field):
        turbulence_config_for(cfg._replace(turbulence_override=TurbulenceConfig(
            scheme="clubb", clubb=CLUBBConfig(prognostic=True), liquid_partition=True)))


def test_supersat_width_reaches_clubb_or_is_refused():
    """The RULE 5 width of the CESM 2.1 condensation step, its hard limit 0 included."""
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.atmosphere.physics.turbulence.integration import materialize_sub_config
    from legoesm.driver.physics_pipeline import turbulence_config_for
    name, on = "clubb_rcm_supersat_rel_width", ["--clubb-rcm-supersat", "cam21"]
    leaf = lambda c: materialize_sub_config(turbulence_config_for(c)).clubb.rcm_supersat_rel_width  # noqa: E731
    assert leaf(_exp(on)) == CLUBBConfig().rcm_supersat_rel_width
    for w in (0.0, 5.0e-3):
        cfg = _exp([*on, "--clubb-rcm-supersat-rel-width", str(w)])
        assert leaf(cfg) == w and not _errors(cfg, name)
    for bad in (cfg._replace(clubb_rcm_supersat="off"), cfg._replace(clubb_rcm_supersat=None),
                cfg._replace(**{name: -1.0}), cfg._replace(**{name: False})):
        assert _errors(bad, name), bad
        with pytest.raises(ValueError, match=name):
            turbulence_config_for(bad)
    with pytest.raises(ValueError, match=name):
        turbulence_config_for(cfg._replace(clubb_rcm_supersat=None, turbulence_override=TurbulenceConfig(
            scheme="clubb", clubb=CLUBBConfig(prognostic=True), liquid_partition=True)))
