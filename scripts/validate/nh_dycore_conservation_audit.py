#!/usr/bin/env python
"""Conservation audit of every non-hydrostatic dycore (measurement only).

For each NH core the dispatch offers (spectral Gaussian, MPAS Voronoi,
FV3-duo cube with ``hydrostatic=False``, doubly-periodic plane) this runs
an idealised case the core already builds, fp64, with every fixer and
sponge OFF, and records over time: global dry mass, per-tracer mass,
total energy (IE + KE + PE) and axial angular momentum (plane: horizontal
momentum).  ``--fixer-arm`` reruns with the core's mass fixer ON and logs,
every sampled step, how much mass the fixer moved (fixer-on step minus
fixer-off step from the SAME state).

Instruments (votes 2026-12-07, author + GLM + codex):

* z*-height cores (spectral, MPAS, plane): cell mass
  ``m = area * J * dz * rho`` (the cores' own dry-mass weighting);
  ``E = sum m (c_v T + KE + g z)`` with ``T = theta * Pi`` and the cores'
  EOS ``Pi = (R_d rho theta / p_ref)^(R_d/c_v)`` (``compute_exner_
  perturbation``); ``z`` is the core's physical full-level height
  (``TerrainMetric.z_full_3d``).  KE: spectral from the SH vor/div wind
  synthesis plus w averaged to full levels; MPAS the core's native
  ``kinetic_energy_cell_3d`` (edge-normal) plus w; plane face winds
  averaged to cells plus w.
* FV3-duo: the NH branch of FV3 ``compute_total_energy``
  (fv_mapz.F90:1154-1183): ``sum delp (cv T + (phis_k + phis_k+1)/2 +
  w^2/2 + KE_dgrid) * area / grav`` with interface geopotential from
  ``delz`` upward from ``hs`` and the D-grid KE of the existing JAX twin.
  FV3's own constants.
* AAM ``sum m a cos(lat) (u_east + Omega a cos(lat))``, reported as change
  over the fixed scale ``Omega a^2 M`` (relative AAM starts ~0).

Nothing here prints a verdict; the numbers go to ``<out>/<core>_*.npz``
and ``.json`` with git SHA, flags and resolved config.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# pure instrument pieces (unit-tested on analytic states)
# --------------------------------------------------------------------------

def exner_from_rho_theta(rho, theta, *, R_d, c_v, p_ref):
    """The NH cores' EOS: ``Pi = (R_d rho theta / p_ref)^(R_d/c_v)``."""
    import jax.numpy as jnp
    return jnp.exp((R_d / c_v) * jnp.log(R_d * rho * theta / p_ref))


def zstar_budgets(*, mass, theta, rho, ke, z, cos_lat, u_east, radius,
                  omega, c_v, g, R_d, p_ref):
    """Integrals over cells of mass ``m`` (any shape, all args broadcast).

    Returns dict of fp64 scalars: M, IE, KE, PE, E, AAM.
    """
    import jax.numpy as jnp
    pi = exner_from_rho_theta(rho, theta, R_d=R_d, c_v=c_v, p_ref=p_ref)
    T = theta * pi
    ie = jnp.sum(mass * c_v * T)
    kin = jnp.sum(mass * ke)
    pe = jnp.sum(mass * g * z)
    out = {"M": jnp.sum(mass), "IE": ie, "KE": kin, "PE": pe,
           "E": ie + kin + pe}
    if u_east is not None:
        arm = radius * cos_lat
        out["AAM"] = jnp.sum(mass * arm * (u_east + omega * arm))
    return out


def fv3_nh_column_energy(pt, delp, delz, w, hs, ke_col_fn, *, cv, grav):
    """FV3 ``compute_total_energy`` NH branch, compute window, face-stacked.

    ``pt, delp, delz, w`` are ``(6, n, n, km)`` compute-window arrays (k=0
    top), ``hs`` ``(6, n, n)`` surface geopotential.  ``ke_col_fn(cp_times)``
    returns ``sum_k delp * (cp_times + KE_dgrid)`` (the existing twin).
    Returns te_2d ``(6, n, n)`` in the oracle's delp-weighted units.
    """
    import jax.numpy as jnp
    # phis(km+1) = hs ; phis(k) = phis(k+1) - grav*delz(k), k = km..1
    rise = jnp.cumsum((-grav * delz)[..., ::-1], axis=-1)[..., ::-1]
    phis_top = hs[..., None] + rise                       # interface above k
    phis_bot = jnp.concatenate([phis_top[..., 1:], hs[..., None]], axis=-1)
    cp_times = cv * pt + 0.5 * (phis_top + phis_bot) + 0.5 * w * w
    return ke_col_fn(cp_times)


# --------------------------------------------------------------------------
# per-core drivers
# --------------------------------------------------------------------------

def _consts():
    from legoesm import constants as c
    return dict(c_v=c.c_vd, g=c.g, R_d=c.R_d, p_ref=c.p_ref)


def _add_tracers_q(lat, lon, shape):
    """Two passengers: uniform 1e-3 and 1e-3 (1 + 0.5 sin(lon) cos(lat))."""
    import jax.numpy as jnp
    q1 = jnp.full(shape, 1.0e-3)
    mod = (1.0 + 0.5 * jnp.sin(lon) * jnp.cos(lat))
    q2 = 1.0e-3 * jnp.broadcast_to(mod[..., None], shape)
    return jnp.stack([q1, q2], axis=-1)


def _sponge(a):
    """Top sponge override: off for the budget runs, config default if asked."""
    return {} if a.default_damping else {"sponge_coeff": 0.0}


class _Spectral:
    name = "spectral"

    def __init__(self, a):
        import jax.numpy as jnp
        from legoesm.grids.gaussian import (create_gaussian_grid,
                                            sh_analysis_3d)
        from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
            SpectralCompressibleEulerModel, SpectralNHConfig,
            dcmip25_tc1_init_spectral)
        self.grid = create_gaussian_grid(a.spectral_nmax)
        st, hc, tm = dcmip25_tc1_init_spectral(
            self.grid, n_levels=a.nlev,
            params={"mountain_height": a.mountain_m})
        self.hc, self.tm = hc, tm
        g = self.grid
        J = tm.jacobian
        rho = hc.rho_ref + _synth(g, st.jrho_prime_hat.data) / J[..., None]
        q = _add_tracers_q(g.lat2d, g.lon2d, rho.shape)
        jrq = (J[..., None, None] * rho[..., None] * q)
        n_sh = st.jrho_prime_hat.data.shape[0]
        jrq_hat = sh_analysis_3d(
            g, jrq.reshape(g.n_lat, g.n_lon, -1)).reshape(n_sh, a.nlev, 2)
        self.state0 = st._replace(
            tracers_hat=st.tracers_hat.replace(data=jrq_hat))
        base = dict(n_acoustic_substeps=a.n_sub_zstar,
                    semi_implicit_acoustic=True, **_sponge(a))
        self.cfg = SpectralNHConfig(**base)
        self.model = SpectralCompressibleEulerModel(
            g, hc, tm, self.cfg, allow_unsupported_backend=True)
        self.model_fix = SpectralCompressibleEulerModel(
            g, hc, tm, SpectralNHConfig(**base, fix_mass=True,
                                        anchor_mass_to_initial=True),
            allow_unsupported_backend=True)
        self.dt = a.dt_zstar
        self.omega_radius = (_omega(g), g.radius)

    def budgets(self, s):
        import jax.numpy as jnp
        from legoesm.grids.gaussian import uv_from_vordiv_3d
        g, hc, tm = self.grid, self.hc, self.tm
        J = tm.jacobian[..., None]
        rho = hc.rho_ref + _synth(g, s.jrho_prime_hat.data) / J
        th = hc.theta_ref + _synth(g, s.theta_prime_hat.data)
        w = _synth(g, s.w_hat.data)
        wf = 0.5 * (w[..., :-1] + w[..., 1:])
        uc, vc = uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data)
        cl = g.cos_lat[:, None, None]
        u, v = uc / cl, vc / cl
        mass = g.grid_area[..., None] * J * hc.dz * rho
        out = zstar_budgets(
            mass=mass, theta=th, rho=rho, ke=0.5 * (u * u + v * v + wf * wf),
            z=tm.z_full_3d, cos_lat=cl, u_east=u, radius=g.radius,
            omega=_omega(g), **_consts())
        out["M_core"] = self.model.compute_dry_mass(s)
        out["Q"] = self.model.compute_tracer_mass(s)
        self._last_mass, self._cl = mass, cl
        return out

    def t0_checks(self, b0):
        return _tc1_t0_checks(self._last_mass, self._cl, self.grid.radius,
                              _omega(self.grid), b0)


def _synth(g, coeffs):
    import jax.numpy as jnp
    from legoesm.grids.gaussian import sh_synthesis_3d
    return jnp.real(sh_synthesis_3d(g, coeffs))


def _omega(g):
    # grid.f = 2 Omega sin(lat); recover the grid's own Omega
    s = g.sin_lat[-1]
    return float(g.f[-1, 0] / (2.0 * s))


def _tc1_t0_checks(mass, cos_lat, radius, omega, b0):
    """t=0 adapter check on TC1: u = u0 cos(lat), v = w = 0 analytically.

    Returns instrument/analytic ratios for KE and AAM (1 = adapter right:
    wind synthesis / edge reconstruction / rotation / weighting)."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import TC1_PARAMS
    u0 = TC1_PARAMS["u0"]
    u = u0 * cos_lat
    ke = float(jnp.sum(mass * 0.5 * u * u))
    arm = radius * cos_lat
    aam = float(jnp.sum(mass * arm * (u + omega * arm)))
    return {"KE_ratio": float(b0["KE"]) / ke,
            "AAM_rel_ratio": (float(b0["AAM"])
                              - float(jnp.sum(mass * omega * arm * arm)))
            / (aam - float(jnp.sum(mass * omega * arm * arm)))}


class _MPAS:
    name = "mpas"

    def __init__(self, a):
        import jax.numpy as jnp
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
            MPASCompressibleEulerModel, MPASCompressibleEulerConfig)
        from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (  # noqa: E501
            dcmip25_tc1_init_mpas)
        self.mesh = m = create_voronoi_mesh(a.mpas_level)
        st, hc, tm = dcmip25_tc1_init_mpas(
            m, n_levels=a.nlev, params={"mountain_height": a.mountain_m})
        self.hc, self.tm = hc, tm
        q = _add_tracers_q(m.latCell, m.lonCell,
                           (m.nCells, a.nlev))
        self.state0 = st._replace(tracers=st.tracers.replace(data=q))
        base = dict(n_acoustic_substeps=a.n_sub_zstar, **_sponge(a))
        self.model = MPASCompressibleEulerModel(
            m, hc, tm, MPASCompressibleEulerConfig(**base))
        self.model_fix = MPASCompressibleEulerModel(
            m, hc, tm, MPASCompressibleEulerConfig(
                **base, fix_mass=True, anchor_mass_to_initial=True))
        self.dt = a.dt_zstar
        self.omega_radius = (float(_mpas_omega(m)), float(m.radius))

    def budgets(self, s):
        import jax.numpy as jnp
        from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
        from legoesm.grids.voronoi import reconstruct_cell_velocity
        m, hc, tm = self.mesh, self.hc, self.tm
        J = tm.jacobian[:, None]
        rho = hc.rho_ref + s.rho_prime.data
        th = hc.theta_ref + s.theta_prime.data
        w = s.w.data
        wf = 0.5 * (w[:, :-1] + w[:, 1:])
        ke = kinetic_energy_cell_3d(s.u.data, m) + 0.5 * wf * wf
        ue, _ = reconstruct_cell_velocity(s.u.data, m)
        mass = m.areaCell[:, None] * J * hc.dz * rho
        out = zstar_budgets(
            mass=mass, theta=th, rho=rho, ke=ke, z=tm.z_full_3d,
            cos_lat=jnp.cos(m.latCell)[:, None], u_east=ue,
            radius=m.radius, omega=float(_mpas_omega(m)), **_consts())
        out["M_core"] = self.model.compute_dry_mass(s)
        out["Q"] = jnp.sum(mass[..., None] * s.tracers.data, axis=(0, 1))
        self._last_mass, self._cl = mass, jnp.cos(m.latCell)[:, None]
        return out

    def t0_checks(self, b0):
        return _tc1_t0_checks(self._last_mass, self._cl, self.mesh.radius,
                              float(_mpas_omega(self.mesh)), b0)


def _mpas_omega(m):
    import numpy as np
    lat = np.asarray(m.latVertex)
    i = int(np.argmax(np.abs(np.sin(lat))))
    f = np.asarray(m.fVertex)
    return f[i] / (2.0 * np.sin(lat[i]))


class _FV3:
    name = "fv3"

    def __init__(self, a):
        from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
            FV3DuoConfig, FV3DuoDynamicsModel, ORACLE_DAMPING)
        from legoesm.grids.factory import create_fv3_duo_grid
        from legoesm.core.fv3_native_physics_coupling import (
            stack_held_suarez_metrics)
        self.grid = create_fv3_duo_grid(a.fv3_res)
        if a.fv3_undamped and a.default_damping:
            raise SystemExit("--fv3-undamped and --default-damping conflict")
        damping = ({} if a.default_damping else
                   dict(ORACLE_DAMPING, d4_bg=0.0, vtdm4=0.0)
                   if a.fv3_undamped else ORACLE_DAMPING)
        self.cfg = FV3DuoConfig(**damping, km=a.fv3_km, hydrostatic=False)
        self.model = FV3DuoDynamicsModel(self.grid, self.cfg)
        self.state0 = self.model.dcmip16_initial_state(do_pert=True,
                                                       n_tracers=2)
        self.model_fix = None             # the duo lane has no mass fixer
        self.dt = a.dt_fv3
        self._amat6 = stack_held_suarez_metrics(self.grid.ctx_np)[0]
        from legoesm.grids.fv3_native_gridstruct import (FV3_OMEGA,
                                                         FV3_RADIUS_M)
        self.omega_radius = (FV3_OMEGA, FV3_RADIUS_M)

    def budgets(self, b):
        import jax.numpy as jnp
        from legoesm.core.fv3_dynamics import _ke_column_jax
        from legoesm.core.fv3_native_physics_coupling import (
            column_view_sixface_jax)
        from legoesm.grids.fv3_native_gridstruct import (
            FV3_CP_AIR, FV3_GRAV, FV3_OMEGA, FV3_RADIUS_M, FV3_RDGAS)
        ctx = self.grid.ctx_np
        n, ng, km = self.grid.n, self.grid.ng, self.cfg.km
        ci = slice(ng, ng + n)
        gs = ctx["gs6"]
        stk = lambda k: jnp.stack([jnp.asarray(gs[t][k]) for t in range(6)])  # noqa: E731
        area = stk("area")[:, ci, ci]
        lat = stk("agrid_lat")[:, ci, ci]
        rsin2, cosa_s = stk("rsin2"), stk("cosa_s")
        st = b["state"]
        cw = lambda a_: (a_[:, ci, ci] if a_.shape[1] == n + 2 * ng  # noqa: E731
                         else a_)
        pt, delp = cw(st["pt"]), cw(st["delp"])
        delz, w = cw(st["delz"]), cw(st["w"])
        hs = jnp.zeros((6, n, n)) if ctx.get("hs6") is None else jnp.stack(
            [jnp.asarray(ctx["hs6"][t])[ci, ci] for t in range(6)])
        cv = FV3_CP_AIR - FV3_RDGAS
        te2 = fv3_nh_column_energy(
            pt, delp, delz, w, hs,
            lambda cpt: _ke_column_jax(delp, st["u"], st["v"], rsin2, cosa_s,
                                       cp_times=cpt, n=n, ng=ng),
            cv=cv, grav=FV3_GRAV)
        mass = delp * area[..., None] / FV3_GRAV
        view = column_view_sixface_jax(st, self.model.sixface_halo_tables,
                                       self._amat6, n=n, ng=ng, km=km)
        ua = cw(view[2])
        arm = FV3_RADIUS_M * jnp.cos(lat)[..., None]
        out = {"M": jnp.sum(mass),
               "E": jnp.sum(te2 * area) / FV3_GRAV,
               "IE": jnp.sum(mass * cv * pt),
               "AAM": jnp.sum(mass * arm * (ua + FV3_OMEGA * arm))}
        out["Q"] = jnp.stack([jnp.sum(mass * cw(qq)) for qq in b["q"]])
        out["M_core"] = out["M"]
        return out


class _Plane:
    name = "plane"

    def __init__(self, a):
        import jax.numpy as jnp
        from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
            CompressibleEulerConfig)
        from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
            PlaneCompressibleEulerModel, make_flat_plane_terrain_metric,
            make_rest_state)
        from legoesm.grids.plane import create_plane_grid
        from legoesm.grids.vertical import create_height_coordinate
        g = create_plane_grid(nx=20, ny=4, nlev=20, dx=200.0, dy=200.0,
                              dtype=jnp.float64)
        hc = create_height_coordinate(g.nlev, H=4000.0)
        tm = make_flat_plane_terrain_metric(g, hc)
        self.grid, self.hc, self.tm = g, hc, tm
        base = make_rest_state(g, hc, dtype=jnp.float64)
        r = jnp.sqrt(((g.xc[None, :, None] - 2000.0) / 1000.0) ** 2
                     + ((hc.z_full[None, None, :] - 2000.0) / 1000.0) ** 2)
        thp = jnp.broadcast_to(2.0 * jnp.cos(0.5 * jnp.pi * r) ** 2
                               * (r < 1.0), (g.ny, g.nx, g.nlev))
        xx = jnp.broadcast_to(g.xc[None, :], (g.ny, g.nx))
        q = _add_tracers_q(jnp.zeros_like(xx), 2.0 * jnp.pi * xx / (g.nx * 200.0),
                           (g.ny, g.nx, g.nlev))
        self.state0 = base._replace(
            theta_prime=base.theta_prime.replace(data=thp),
            rho_prime=base.rho_prime.replace(
                data=-hc.rho_ref * thp / hc.theta_ref),
            tracers=base.tracers.replace(data=q))
        common = dict(sponge_coeff=0.0, hyperdiff_coeff=0.0,
                      hyperdiff_rho_coeff=0.0, hyperdiff_w_coeff=0.0,
                      semi_implicit_acoustic=False, use_coriolis=False,
                      moist_buoyancy=False, acoustic_moist_buoyancy=False)
        self.model = PlaneCompressibleEulerModel(
            g, hc, tm, CompressibleEulerConfig(**common))
        self.model_fix = PlaneCompressibleEulerModel(
            g, hc, tm, CompressibleEulerConfig(
                **common, fix_mass=True, anchor_mass_to_initial=True))
        self.dt = 0.5
        self.omega_radius = None

    def budgets(self, s):
        import jax.numpy as jnp
        from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
            compute_dry_mass_plane)
        g, hc, tm = self.grid, self.hc, self.tm
        rho = hc.rho_ref + s.rho_prime.data
        th = hc.theta_ref + s.theta_prime.data
        u, v, w = s.u.data, s.v.data, s.w.data
        uc = 0.5 * (u + jnp.roll(u, -1, axis=1))     # x-faces -> cells
        vc = 0.5 * (v + jnp.roll(v, -1, axis=0))
        wf = 0.5 * (w[..., :-1] + w[..., 1:])
        area = g.area_T if g.area_T.ndim == 2 else g.area_T * jnp.ones(
            (g.ny, g.nx))
        mass = area[..., None] * tm.jacobian[..., None] * hc.dz * rho
        out = zstar_budgets(
            mass=mass, theta=th, rho=rho,
            ke=0.5 * (uc * uc + vc * vc + wf * wf),
            z=tm.z_full_3d, cos_lat=None, u_east=None, radius=None,
            omega=None, **_consts())
        out["MOMX"] = jnp.sum(mass * uc)
        out["MOMY"] = jnp.sum(mass * vc)
        out["M_core"] = compute_dry_mass_plane(s, g, hc, tm)
        out["Q"] = jnp.sum(mass[..., None] * s.tracers.data, axis=(0, 1, 2))
        return out


_CORES = {"spectral": _Spectral, "mpas": _MPAS, "fv3": _FV3, "plane": _Plane}


# --------------------------------------------------------------------------
# run loop
# --------------------------------------------------------------------------

def _sha():
    try:
        return subprocess.check_output(
            ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent, text=True).strip()
    except Exception as e:  # provenance must never be silently "unknown"
        raise SystemExit(f"cannot read git SHA: {e}")


def _finite(tree):
    import jax
    import jax.numpy as jnp
    return all(bool(jnp.all(jnp.isfinite(x)))
               for x in jax.tree_util.tree_leaves(tree)
               if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact))


def _to_host(d):
    return {k: np.asarray(v, dtype=np.float64) for k, v in d.items()}


def run(core, a):
    import jax
    if core in ("fv3", "plane") and a.mountain_m != 0.0:
        raise SystemExit(f"{core}: --mountain-m is not supported (flat case)")
    c = _CORES[core](a)
    fix = a.fixer_arm
    if fix and c.model_fix is None:
        raise SystemExit(f"{core}: no mass fixer in this lane; "
                         f"--fixer-arm is not applicable")
    n_steps = int(round(a.duration_s / c.dt)) if core != "plane" \
        else a.plane_steps
    s = c.state0
    b0 = c.budgets(s)
    t0_checks = c.t0_checks(b0) if hasattr(c, "t0_checks") else None
    rec = {"t": [0.0], **{k: [v] for k, v in _to_host(b0).items()}}
    steps_done = 0
    fixer_dm = []
    t0 = time.perf_counter()
    status = "ok"
    for i in range(1, n_steps + 1):
        if fix:
            s_off = c.model.step(s, c.dt)
            s = c.model_fix.step(s, c.dt)
            if i % a.every == 0 or i == n_steps:
                fixer_dm.append(float(c.budgets(s)["M_core"])
                                - float(c.budgets(s_off)["M_core"]))
        else:
            s = c.model.step(s, c.dt)
        steps_done = i
        if i % a.every == 0 or i == n_steps:
            if not _finite(s):
                status = f"non-finite at step {i} (t={i * c.dt:.0f} s)"
                break
            b = _to_host(c.budgets(s))
            rec["t"].append(i * c.dt)
            for k, v in b.items():
                rec[k].append(v)
    wall = time.perf_counter() - t0
    arrs = {k: np.asarray(v) for k, v in rec.items()}
    if fix:
        arrs["fixer_dM"] = np.asarray(fixer_dm)
    tag = (f"{core}_h{int(a.mountain_m)}" + ("_fix" if fix else "")
           + ("_undamped" if core == "fv3" and a.fv3_undamped else "")
           + ("_defdamp" if a.default_damping else ""))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{tag}.npz", **arrs)
    aam_scale = None
    if c.omega_radius is not None:
        om, rad = c.omega_radius
        aam_scale = float(om * rad ** 2 * arrs["M"][0])
    m_vs_core = float(np.max(np.abs(arrs["M"] / arrs["M_core"] - 1.0)))
    meta = {"core": core, "status": status, "aam_scale": aam_scale,
            "M_vs_core_rel_max": m_vs_core,
            "steps_run": steps_done, "samples": len(rec["t"]) - 1,
            "t0_checks": t0_checks,
            "dt_s": c.dt, "wall_s": wall, "git_sha": _sha(),
            "argv": sys.argv, "jax_enable_x64": bool(jax.config.jax_enable_x64),
            "devices": [str(d) for d in jax.devices()],
            "config_trajectory": repr((c.model_fix if fix else c.model).config),
            "config_fixer_off": repr(c.model.config),
            "state_dtypes": sorted({str(x.dtype) for x in
                                    jax.tree_util.tree_leaves(c.state0)
                                    if hasattr(x, "dtype")}),
            "env": {k: v for k, v in os.environ.items()
                    if k.startswith(("JAX_", "XLA_", "LEGOESM_"))}}
    (out / f"{tag}.json").write_text(json.dumps(meta, indent=1))
    print(f"[AUDIT] {tag} status={status} steps={meta['steps_run']} "
          f"wall={wall:.1f}s -> {out / (tag + '.npz')}", flush=True)
    return arrs, meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--core", choices=sorted(_CORES), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mountain-m", type=float, default=0.0)
    p.add_argument("--fixer-arm", action="store_true")
    p.add_argument("--duration-s", type=float, default=86400.0)
    p.add_argument("--every", type=int, default=60)
    p.add_argument("--nlev", type=int, default=30)
    p.add_argument("--spectral-nmax", type=int, default=42)
    p.add_argument("--mpas-level", type=int, default=5)
    p.add_argument("--dt-zstar", type=float, default=5.0)
    p.add_argument("--n-sub-zstar", type=int, default=10)
    p.add_argument("--fv3-res", type=int, default=24)
    p.add_argument("--fv3-km", type=int, default=10)
    p.add_argument("--dt-fv3", type=float, default=120.0)
    p.add_argument("--plane-steps", type=int, default=400)
    p.add_argument("--fv3-undamped", action="store_true",
                   help="d4_bg = vtdm4 = 0 (divergence/vorticity damping off)")
    p.add_argument("--default-damping", action="store_true",
                   help="spectral/MPAS: config-default top sponge; FV3: "
                        "FV3DuoConfig default (production) damping")
    a = p.parse_args(argv)
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64())     # mesh geometry follows the policy
    run(a.core, a)


if __name__ == "__main__":
    main()
