"""The exact energy diagnostics the NH and ocean conservation probes gate
(``energy_diagnostic: "exact"``): each matches an independent reference
evaluation, keeps its pre-existing default path bit-identical, and the probes
route through the SHARED implementation (no probe-local re-derivation)."""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64,
                                reason="fp64 diagnostics (the gate runs "
                                       "JAX_ENABLE_X64=1)")


def _f(x):
    return SimpleNamespace(data=jnp.asarray(x, jnp.float64))


def _nh_fixture(seed=0, shape=(6, 3, 3), nlev=5):
    from legoesm.grids.vertical import create_height_coordinate
    rng = np.random.default_rng(seed)
    hc = create_height_coordinate(nlev, H=20000.0)
    st = SimpleNamespace(
        u=_f(rng.normal(0, 10, shape + (nlev,))),
        v=_f(rng.normal(0, 10, shape + (nlev,))),
        w=_f(rng.normal(0, 1, shape + (nlev + 1,))),
        theta_prime=_f(rng.normal(0, 2, shape + (nlev,))),
        rho_prime=_f(rng.normal(0, 1e-3, shape + (nlev,))))
    tm = SimpleNamespace(jacobian=jnp.ones(shape, jnp.float64))
    grid = SimpleNamespace(area=jnp.asarray(rng.uniform(1, 2, shape)))
    return st, grid, hc, tm


def test_compute_nh_energy_exact_form_matches_the_eos():
    """Exact form = sum rho J dz A (K + c_v T + g z) with T = theta * pi,
    pi = (R_d rho theta / p_0)^(R_d/c_v) (the cores' EOS), and the
    staggered-w KE 0.25 (w_lo^2 + w_hi^2)."""
    from legoesm import constants as C
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        compute_exner_perturbation,
    )
    from legoesm.core.conservation import compute_nh_energy
    st, grid, hc, tm = _nh_fixture()
    pi_p = compute_exner_perturbation(st.rho_prime.data, st.theta_prime.data,
                                      hc)
    got = compute_nh_energy(st, grid, hc, tm, exner_prime=pi_p,
                            w_ke="mean_of_squares")["total_energy"]
    rho = np.asarray(hc.rho_ref) + np.asarray(st.rho_prime.data)
    th = np.asarray(hc.theta_ref) + np.asarray(st.theta_prime.data)
    pi = (C.R_d * rho * th / C.p_ref) ** (C.R_d / C.c_vd)
    w = np.asarray(st.w.data)
    ke = 0.5 * (np.asarray(st.u.data) ** 2 + np.asarray(st.v.data) ** 2) \
        + 0.25 * (w[..., :-1] ** 2 + w[..., 1:] ** 2)
    e = ke + C.c_vd * th * pi + C.g * np.asarray(hc.z_full)
    want = np.sum(rho * np.asarray(hc.dz) * e
                  * np.asarray(grid.area)[..., None])
    assert float(got) == pytest.approx(want, rel=1e-12)


def test_compute_nh_energy_default_is_unchanged():
    """The default (approximate) form is the original formula: T = theta *
    exner_ref and 0.5 (mean of w)^2 (bitwise vs the base: the next test)."""
    from legoesm import constants as C
    from legoesm.core.conservation import compute_nh_energy
    st, grid, hc, tm = _nh_fixture(1)
    got = compute_nh_energy(st, grid, hc, tm)["total_energy"]
    rho = np.asarray(hc.rho_ref) + np.asarray(st.rho_prime.data)
    th = np.asarray(hc.theta_ref) + np.asarray(st.theta_prime.data)
    w = np.asarray(st.w.data)
    wf = 0.5 * (w[..., :-1] + w[..., 1:])
    e = 0.5 * (np.asarray(st.u.data) ** 2 + np.asarray(st.v.data) ** 2
               + wf ** 2) + C.c_vd * th * np.asarray(hc.exner_ref) \
        + C.g * np.asarray(hc.z_full)
    want = np.sum(rho * np.asarray(hc.dz) * e
                  * np.asarray(grid.area)[..., None])
    assert float(got) == pytest.approx(want, rel=1e-12)
    with pytest.raises(ValueError, match="w_ke"):
        compute_nh_energy(st, grid, hc, tm, w_ke="bogus")


def test_compute_nh_energy_default_is_bitwise_the_base():
    """The default call returns EXACTLY what the ratchet base's
    compute_nh_energy returns (its source loaded from git, run on the same
    arrays)."""
    import os
    import subprocess
    import types
    from pathlib import Path
    from legoesm.core import conservation as cons
    ref = os.environ.get("DYCORE_GATE_BASE_REF")
    if not ref:
        pytest.skip("DYCORE_GATE_BASE_REF unset (CI sets it)")
    rel = "packages/core/legoesm/core/conservation.py"
    src = subprocess.run(["git", "show", f"{ref}:{rel}"],
                         cwd=Path(__file__).resolve().parents[2],
                         capture_output=True, text=True, check=True).stdout
    base = types.ModuleType("_base_conservation")
    base.__dict__["__name__"] = "_base_conservation"
    exec(compile(src, rel, "exec"), base.__dict__)
    st, grid, hc, tm = _nh_fixture(4)
    # uneven terrain: a Jacobian of one would hide its use
    tm.jacobian = jnp.asarray(np.random.default_rng(6).uniform(0.5, 2.0, tm.jacobian.shape))
    got = cons.compute_nh_energy(st, grid, hc, tm)
    want = base.compute_nh_energy(st, grid, hc, tm)
    for k in want:
        assert np.asarray(got[k]).tobytes() == np.asarray(want[k]).tobytes(), k


def test_compute_nh_energy_uses_the_supplied_arrays():
    """The function's own temperature, height and horizontal kinetic energy,
    supplied, give the default result (pinned to the base above); random
    changes of one of them, or of all, change its own term, and the total, by
    the mass-weighted sum of the change."""
    from legoesm import constants as C
    from legoesm.core import conservation as cons
    st, grid, hc, tm = _nh_fixture(4)
    rng = np.random.default_rng(5)
    tm.jacobian = jnp.asarray(rng.uniform(0.5, 2.0, tm.jacobian.shape))
    f = {k: np.asarray(getattr(st, k).data, np.float64)
         for k in ("u", "v", "rho_prime", "theta_prime")}
    own = dict(
        temperature=(np.asarray(hc.theta_ref) + f["theta_prime"]) * np.asarray(hc.exner_ref),
        physical_height=np.broadcast_to(np.asarray(hc.z_full), f["u"].shape),
        horizontal_kinetic_energy=0.5 * (f["u"] ** 2 + f["v"] ** 2))
    mass = ((np.asarray(hc.rho_ref) + f["rho_prime"]) * np.asarray(hc.dz)
            * (np.asarray(tm.jacobian) * np.asarray(grid.area))[..., None])
    want = cons.compute_nh_energy(st, grid, hc, tm)
    terms = dict(temperature=("internal_energy", C.c_vd, 100.0),
                 physical_height=("potential_energy", C.g, 1e4),
                 horizontal_kinetic_energy=("kinetic_energy", 1.0, 50.0))
    for names in ((), *((n,) for n in own), tuple(own)):      # none, each, all
        kw, exp = dict(own), {k: float(x) for k, x in want.items()}
        for name in names:
            term, coef, size = terms[name]
            change = size * rng.uniform(-1.0, 1.0, mass.shape)
            kw[name] = own[name] + change
            for k in (term, "total_energy"):
                exp[k] += coef * float(np.sum(mass * change))
        got = cons.compute_nh_energy(
            st, grid, hc, tm, **{k: jnp.asarray(a) for k, a in kw.items()})
        for k in exp:
            np.testing.assert_allclose(float(got[k]), exp[k], rtol=1e-13, err_msg=f"{names} {k}")


def test_fv3_nh_total_energy_matches_the_fortran_loop():
    """main's total_energy_2d_nonhydrostatic_jax (#2978) == compute_total_
    energy's NH branch (fv_mapz.F90:1154-1183) written as its literal
    k-loop (``include_lid=False``), and the lid form adds ptop*Phi_top."""
    from legoesm.core.fv3_dynamics import total_energy_2d_nonhydrostatic_jax
    rng = np.random.default_rng(2)
    n, ng, km = 3, 1, 4
    m = n + 2 * ng
    pt = rng.uniform(200, 300, (6, m, m, km))
    delp = rng.uniform(1e3, 3e3, (6, m, m, km))
    u = rng.normal(0, 10, (6, m, m + 1, km))
    v = rng.normal(0, 10, (6, m + 1, m, km))
    w = rng.normal(0, 1, (6, m, m, km))
    delz = -rng.uniform(100, 2000, (6, n, n, km))
    hs = rng.uniform(0, 5e3, (6, m, m))
    rsin2 = rng.uniform(0.9, 1.1, (6, m, m))
    cosa = rng.uniform(-0.1, 0.1, (6, m, m))
    cv, grav = 717.55, 9.80665
    ptop = 300.0
    args = tuple(jnp.asarray(x) for x in (pt, delp, u, v, delz, w, hs,
                                          rsin2, cosa))
    te = total_energy_2d_nonhydrostatic_jax(
        *args, cv=cv, grav=grav, ptop=ptop, n=n, ng=ng, include_lid=False)
    h = total_energy_2d_nonhydrostatic_jax(
        *args, cv=cv, grav=grav, ptop=ptop, n=n, ng=ng)
    want = np.zeros((6, n, n))
    want_top = np.zeros((6, n, n))
    for t in range(6):
        for i in range(n):
            for j in range(n):
                a, b = i + ng, j + ng
                phiz = np.zeros(km + 1)
                phiz[km] = hs[t, a, b]
                for k in range(km - 1, -1, -1):
                    phiz[k] = phiz[k + 1] - grav * delz[t, i, j, k]
                acc = 0.0
                for k in range(km):
                    u0, u1 = u[t, a, b, k], u[t, a, b + 1, k]
                    v0, v1 = v[t, a, b, k], v[t, a + 1, b, k]
                    acc += delp[t, a, b, k] * (
                        cv * pt[t, a, b, k] + 0.5 * (
                            phiz[k] + phiz[k + 1] + w[t, a, b, k] ** 2
                            + 0.5 * rsin2[t, a, b] * (
                                u0 ** 2 + u1 ** 2 + v0 ** 2 + v1 ** 2
                                - (u0 + u1) * (v0 + v1) * cosa[t, a, b])))
                want[t, i, j] = acc
                want_top[t, i, j] = phiz[0]
    np.testing.assert_allclose(np.asarray(te), want, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(h), want + ptop * want_top,
                               rtol=1e-13)


def _ocean_fixture(seed=3, shape=(4, 5), nlev=6):
    from legoesm.ocean.vertical import create_ocean_z_star
    rng = np.random.default_rng(seed)
    z = create_ocean_z_star(nlev, H_max=4000.0)
    st = SimpleNamespace(
        eta=_f(rng.normal(0, 0.1, shape)),
        H_bathy=_f(np.full(shape, 4000.0)),
        land_mask=_f(np.ones(shape)),
        T=_f(rng.uniform(2, 25, shape + (nlev,))),
        S=_f(rng.uniform(34, 36, shape + (nlev,))),
        u=_f(rng.normal(0, 0.1, shape + (nlev,))),
        v=_f(rng.normal(0, 0.1, shape + (nlev,))))
    grid = SimpleNamespace(area=jnp.asarray(rng.uniform(1e9, 2e9, shape)))
    return st, z, grid


def _thickness(st, z):
    from legoesm.ocean.vertical import compute_layer_thickness
    return np.asarray(compute_layer_thickness(st.eta.data, st.H_bathy.data,
                                              z))


def test_boussinesq_energy_linear_eos_is_the_potential_energy():
    """Pressure-independent EOS: rho_0 h_dagger = g (rho - rho_0) z, so
    E = KE + 0.5 rho_0 g eta^2 A + g sum (rho - rho_0) z_c vol."""
    from legoesm.ocean.budgets import compute_boussinesq_total_energy
    from legoesm.ocean.eos import make_eos_fn
    st, z, grid = _ocean_fixture()
    eos = make_eos_fn("linear")
    rho0, g = 1025.0, 9.81
    e = compute_boussinesq_total_energy(st, z, grid_type="cubed_sphere",
                                        grid=grid, eos_fn=eos, rho_0=rho0,
                                        g_val=g)
    h = _thickness(st, z)
    a = np.asarray(grid.area)
    eta = np.asarray(st.eta.data)
    ztop = eta[..., None] - np.concatenate(
        [np.zeros_like(h[..., :1]), np.cumsum(h, -1)[..., :-1]], -1)
    zc = ztop - 0.5 * h
    rho = np.asarray(eos(st.T.data, st.S.data, jnp.zeros_like(st.T.data)))
    vol = a[..., None] * h
    pe_i = np.sum(g * (rho - rho0) * zc * vol)
    ke = 0.5 * rho0 * np.sum((np.asarray(st.u.data) ** 2
                              + np.asarray(st.v.data) ** 2) * vol)
    pe_s = 0.5 * rho0 * g * np.sum(eta ** 2 * a)
    assert e.PE_interior == pytest.approx(pe_i, rel=1e-12)
    assert e.KE == pytest.approx(ke, rel=1e-12)
    assert e.PE_surface == pytest.approx(pe_s, rel=1e-12)
    assert e.total == pytest.approx(ke + pe_s + pe_i, rel=1e-12)


def test_boussinesq_energy_wright_dynamic_enthalpy_converges():
    """Pressure-dependent EOS: each layer's int_{z_b}^{z_t} rho_0 h_dagger dz
    with rho_0 h_dagger(z) = -g int_z^0 (rho(T, S, -rho_0 g z') - rho_0)
    dz' -- the nested Gauss-Legendre value agrees with a fine composite
    Simpson rule of the same double integral (no midpoint rule in z)."""
    from scipy.integrate import simpson
    import scripts.matrix.conservation_probes as cp
    from legoesm.ocean.budgets import compute_boussinesq_total_energy
    from legoesm.ocean.eos import make_eos_fn
    st, z, grid = _ocean_fixture(4, shape=(2, 2), nlev=4)
    eos = make_eos_fn("wright")
    rho0, g = 1025.0, 9.81
    e = compute_boussinesq_total_energy(st, z, grid_type="cubed_sphere",
                                        grid=grid, eos_fn=eos, rho_0=rho0,
                                        g_val=g)
    h = _thickness(st, z)
    a = np.asarray(grid.area)
    eta = np.asarray(st.eta.data)
    ztop = eta[..., None] - np.concatenate(
        [np.zeros_like(h[..., :1]), np.cumsum(h, -1)[..., :-1]], -1)
    so = np.linspace(0.0, 1.0, 201)
    si = np.linspace(0.0, 1.0, 1201)
    zo = ztop[..., None] - h[..., None] * so            # layer nodes
    zq = zo[..., None] * si                              # z_j .. 0
    T = np.broadcast_to(np.asarray(st.T.data)[..., None, None], zq.shape)
    S = np.broadcast_to(np.asarray(st.S.data)[..., None, None], zq.shape)
    with cp._run_policy():
        rho = np.asarray(eos(jnp.asarray(T), jnp.asarray(S),
                             jnp.asarray(-rho0 * g * zq)))
    hdag = -g * simpson(rho - rho0, x=si, axis=-1) * (-zo)
    layer_mean = simpson(hdag, x=so, axis=-1)
    pe_i = np.sum(layer_mean * a[..., None] * h)
    assert e.PE_interior == pytest.approx(pe_i, rel=1e-10)


def test_native_ke_sees_opposing_face_velocities():
    """The C-grid and TRiSK KE norms are positive definite: opposite face
    velocities that cancel in a cell-centre average still carry energy."""
    from legoesm.grids.latlon import create_latlon_grid, ensure_geometry
    from legoesm.ocean.budgets import _native_cell_ke
    nlat, nlon, nlev = 3, 4, 2
    u = np.zeros((nlat, nlon + 1, nlev))
    u[:, 1::2] = 1.0
    u[:, 0::2] = -1.0            # u_w = -u_e in every cell
    st = SimpleNamespace(u=_f(u), v=_f(np.zeros((nlat + 1, nlon, nlev))),
                         u_mask=_f(np.ones((nlat, nlon + 1))),
                         v_mask=_f(np.ones((nlat + 1, nlon))))
    g = ensure_geometry(create_latlon_grid(n_lat=nlat, n_lon=nlon))
    ke = _native_cell_ke(st, "latlon", g)
    # 0.25 * (1 + 1), each face with its own area
    np.testing.assert_allclose(ke, np.broadcast_to(
        0.5 * (g.dx_u * g.dy_u)[:, 1:, None] / g.area_T[..., None], ke.shape), rtol=1e-12)
    from legoesm.ocean.budgets import _cell_velocity
    uc, vc = _cell_velocity(st, "latlon", None)
    assert np.allclose(uc, 0.0) and np.allclose(vc, 0.0)   # the blind spot


def test_probes_use_the_shared_energy_functions(monkeypatch):
    """The probes' energies route through the shared diagnostics: replacing
    the shared symbol changes the probe energy (no probe-local copy)."""
    import legoesm.core.conservation as cons
    import legoesm.core.fv3_dynamics as fdyn
    import legoesm.ocean.budgets as bud
    import scripts.matrix.conservation_probes as cp

    calls = []

    def spy_nh(*a, **k):
        calls.append(("nh", k.get("w_ke"), k.get("exner_prime") is not None))
        return {"total_energy": jnp.asarray(7.0)}
    monkeypatch.setattr(cons, "compute_nh_energy", spy_nh)
    st, grid, hc, tm = _nh_fixture(5, shape=(2, 3), nlev=4)
    e = cp._nh_energy(st.u.data[0], st.v.data[0], st.w.data[0],
                      st.theta_prime.data[0], st.rho_prime.data[0], hc,
                      tm.jacobian[0], grid.area[0], 1)
    assert float(e) == 7.0 and calls == [("nh", "mean_of_squares", True)]

    def spy_oc(*a, **k):
        return SimpleNamespace(total=11.0)
    monkeypatch.setattr(bud, "compute_boussinesq_total_energy", spy_oc)
    cfg = SimpleNamespace(eos="wright", eos_linear=None, rho_0=1025.0,
                          g=9.81)
    fn = cp._ocean_total_energy_fn(cfg, None, grid_type="latlon", grid=None)
    assert fn(None) == 11.0
    with pytest.raises(ValueError, match="eos"):
        cp._ocean_total_energy_fn(
            SimpleNamespace(**{**vars(cfg), "eos": "nemo_seos"}), None,
            grid_type="latlon", grid=None)

    def spy_fv3(*a, include_lid=True, **k):
        n = k["n"]
        return jnp.full((6, n, n), 2.0 + (k["ptop"] * 3.0 if include_lid
                                          else 0.0))
    monkeypatch.setattr(fdyn, "total_energy_2d_nonhydrostatic_jax", spy_fv3)
    n, ng = 2, 1
    gs = {"rsin2": np.ones((4, 4)), "cosa_s": np.zeros((4, 4)),
          "area": np.ones((4, 4))}
    duo = SimpleNamespace(
        grid=SimpleNamespace(ctx_np={"n": n, "ng": ng, "gs6": [gs] * 6}),
        model=SimpleNamespace(ptop=100.0))
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    b = {"state": {k: None for k in ("pt", "delp", "u", "v", "w", "delz")}}
    H, te = cp._duo_nh_energy_fn(duo)(b)
    assert te == pytest.approx(24 * 2.0 / FV3_GRAV)
    assert H == pytest.approx(24 * (2.0 + 100.0 * 3.0) / FV3_GRAV)


def test_native_ke_mpas_is_the_trisk_edge_norm():
    """MPAS branch: per-cell KE = sum over the cell's wet edges of
    dc*dv*u^2/4 / area (a literal loop), so a land-adjacent edge carries
    none and a cell-averaged reconstruction is not used."""
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.budgets import _native_cell_ke
    mesh = create_voronoi_mesh(subdivision_level=1)
    rng = np.random.default_rng(7)
    nE, nC, nlev = int(mesh.nEdges), int(mesh.nCells), 2
    u = rng.normal(0, 1, (nE, nlev))
    mask = np.ones(nC)
    mask[0] = 0.0
    st = SimpleNamespace(u=_f(u), land_mask=_f(mask))
    ke = _native_cell_ke(st, "mpas", mesh)
    coe = np.asarray(mesh.cellsOnEdge)
    eoc = np.asarray(mesh.edgesOnCell)
    dc, dv = np.asarray(mesh.dcEdge), np.asarray(mesh.dvEdge)
    area = np.asarray(mesh.areaCell)
    want = np.zeros((nC, nlev))
    for c in range(nC):
        for e in eoc[:, c]:
            if e < 0 or mask[coe[0, e]] < 0.5 or mask[coe[1, e]] < 0.5:
                continue
            want[c] += 0.25 * dc[e] * dv[e] * u[e] ** 2 / area[c]
    np.testing.assert_allclose(ke, want, rtol=1e-12)


def test_nh_mpas_probe_uses_the_staggered_w_norm(monkeypatch):
    """The nh_mpas probe builds its energy from the matrix's MPAS NH
    helper WITH the staggered-w KE (``w_ke="mean_of_squares"``), and its
    ``diags`` reports exactly that helper's energy."""
    import scripts.matrix.conservation_probes as cp
    m = cp._matrix()
    seen = {}
    sentinel = 1.2345e24

    def spy(*a, **k):
        seen.update(k)
        return lambda s: sentinel

    monkeypatch.setattr(m, "_mpas_nh_dry_energy_fn", spy)
    monkeypatch.setattr(cp, "integrate", lambda name, **k: k)
    k = cp.probe_nh_mpas(n_steps=1)
    assert seen.get("w_ke") == "mean_of_squares", seen
    mass, e = k["diags"](k["state"])
    assert e == sentinel and float(mass) > 0


def test_matrix_mpas_nh_helper_forwards_its_w_ke(monkeypatch):
    """The matrix's _mpas_nh_dry_energy_fn hands its ``w_ke`` to the shared
    compute_nh_energy (default: the matrix rows' averaged-w form)."""
    import legoesm.atmosphere.dynamics.gcm.compressible_euler as ce
    import legoesm.core.conservation as cons
    import legoesm.core.operators_voronoi as ov
    import scripts.matrix.conservation_probes as cp
    m = cp._matrix()
    seen = []
    monkeypatch.setattr(cons, "compute_nh_energy",
                        lambda *a, **k: seen.append(k.get("w_ke"))
                        or {"total_energy": 0.0})
    monkeypatch.setattr(ov, "kinetic_energy_cell_3d", lambda u, mesh: u)
    monkeypatch.setattr(ce, "compute_exner_perturbation",
                        lambda r, t, h: r)
    one = jnp.ones((2, 3))
    hc = SimpleNamespace(theta_ref=one, exner_ref=one)
    tm = SimpleNamespace(jacobian=jnp.ones(2), z_full_3d=one)
    mesh = SimpleNamespace(areaCell=jnp.ones(2))
    st = SimpleNamespace(**{k: SimpleNamespace(data=one) for k in
                            ("u", "w", "theta_prime", "rho_prime")})
    m._mpas_nh_dry_energy_fn(mesh, hc, tm, None)(st)
    m._mpas_nh_dry_energy_fn(mesh, hc, tm, None,
                             w_ke="mean_of_squares")(st)
    assert seen == ["average_then_square", "mean_of_squares"], seen

