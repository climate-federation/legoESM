#!/usr/bin/env python
"""Growth of numerical modes in the global non-hydrostatic cores (#2823).

``march``  runs the spectral or MPAS NH core on flat ground from solid-body
           flow (``tc1``: zero pressure perturbation, NOT balanced; ``balanced``:
           gradient-wind balance), or from rest plus noise (``rest``), and
           records often enough to see which mode grows first: spectral power
           by total wavenumber and level, MPAS level rms, max |w| and its place.
``modes``  spectral core only: one full step linearised (exact ``jax.jvp``)
           about a non-rotating rest state.  Zonal modes of different total
           wavenumber n decouple, so each n gives one real matrix over (div, w,
           theta', J rho') whose eigenvalues are the growth per step.

Every field of the model config can be set with ``--set name=value``.  No
verdict is printed.  Run through SLURM; float64 only.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def growth_rates(matrix, dt):
    """Growth rates ``ln|lambda| / dt`` [1/s], largest first, and eigenvalues."""
    lam = np.linalg.eigvals(matrix)
    lam = lam[np.argsort(-np.abs(lam))]
    return np.log(np.maximum(np.abs(lam), 1e-300)) / dt, lam


def solid_body_shift(sin_lat, u0, radius, omega, g):
    """Height shift [m] that balances ``u = u0 cos(lat)`` at every level.

    ``p(z, lat) = p0(z + shift)`` is hydrostatic and its horizontal force
    ``+grad(g shift)`` cancels ``-(2 Omega u0 + u0^2 / a) sin(lat) cos(lat)``.
    Zero global mean.
    """
    return (omega * radius * u0 + 0.5 * u0 ** 2) * (sin_lat ** 2 - 1.0 / 3.0) / g


def _config_kwargs(pairs):
    out = {}
    for pair in pairs:
        key, val = pair.split("=", 1)
        try:
            out[key] = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            out[key] = val
    return out


def _balanced(hc, tm, sin_lat, u0, radius):
    from legoesm import constants as c
    from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import (
        TC1_PARAMS as p, piecewise_lapse_theta_ref)
    from legoesm.grids.vertical import compute_base_state_3d
    shift = solid_body_shift(sin_lat, u0, radius, c.Omega, c.g)
    theta_fn = piecewise_lapse_theta_ref(
        T_s=p["T_s"], lapse_tropo=p["lapse_tropo"],
        lapse_strato=p["lapse_strato"], z_tropopause=p["z_tropopause"])
    # z_s only switches on the per-column integration of the base state
    lifted = tm._replace(z_s=shift, z_full_3d=tm.z_full_3d + shift[..., None])
    base = compute_base_state_3d(hc, lifted, theta_fn)
    return base.theta - hc.theta_ref, base.rho - hc.rho_ref


def conserving_vertical_advection(rho_ref):
    """Test-arm replacement of the spectral core's upwind momentum advection:
    ``-(F (u_above - u_below)) / (rho dz)`` averaged over the two interfaces,
    ``F = rho w``, which conserves column momentum and kinetic energy under
    continuity (the MPAS core's form, here with the reference density)."""
    import jax.numpy as jnp
    rho_half = 0.5 * (rho_ref[:-1] + rho_ref[1:])

    def tendency(field, w, dz, dz_half, jacobian):
        work = rho_half * w[..., 1:-1] * (field[..., :-1] - field[..., 1:])
        work = jnp.pad(work, ((0, 0),) * (work.ndim - 1) + ((1, 1),))
        return -0.5 * (work[..., :-1] + work[..., 1:]) / (
            rho_ref * dz * jacobian[..., None])
    return tendency


def _energy(mass, theta, rho, ke, z):
    """Total energy ``sum m (c_v theta Pi + KE + g z)`` [J]."""
    import jax.numpy as jnp
    from legoesm import constants as c
    exner = (c.R_d * rho * theta / c.p_ref) ** (c.R_d / c.c_vd)
    return jnp.sum(mass * (c.c_vd * theta * exner + ke + c.g * z))


class Spectral:
    def __init__(self, a):
        import jax
        import jax.numpy as jnp
        from legoesm.atmosphere.dynamics.gcm import spectral_nh as nh
        from legoesm.grids.gaussian import (
            create_gaussian_grid, dealiasing_mask, sh_analysis_3d)
        self.grid = g = create_gaussian_grid(a.size or 42)
        cfg = {"n_acoustic_substeps": 10, "semi_implicit_acoustic": True,
               "sponge_coeff": 0.0, **_config_kwargs(a.set)}
        s, self.hc, self.tm = nh.dcmip25_tc1_init_spectral(
            g, n_levels=a.nlev, params={"mountain_height": 0.0, "u0": a.u0})
        if a.ic == "balanced":
            th, rho = _balanced(self.hc, self.tm, jnp.sin(g.lat2d), a.u0, g.radius)
            s = s._replace(
                theta_prime_hat=s.theta_prime_hat.replace(data=sh_analysis_3d(g, th)),
                jrho_prime_hat=s.jrho_prime_hat.replace(data=sh_analysis_3d(g, rho)))
        if a.vertical_advection != "model":
            nh.vertical_advection_height = {
                "conserving": conserving_vertical_advection(self.hc.rho_ref),
                "none": lambda f, *_: jnp.zeros_like(f)}[a.vertical_advection]
        if a.ic == "rest":
            cfg.setdefault("rotating", False)
            s = nh.nh_rest_state_spectral(g, self.hc)
            noise = a.noise * jax.random.normal(
                jax.random.PRNGKey(0), (g.n_lat, g.n_lon, a.nlev))
            s = s._replace(theta_prime_hat=s.theta_prime_hat.replace(
                data=sh_analysis_3d(g, noise)))
        self.config = nh.SpectralNHConfig(**cfg)
        self.model = nh.SpectralCompressibleEulerModel(
            g, self.hc, self.tm, self.config, allow_unsupported_backend=True)
        cut = dealiasing_mask(g, self.config.dealiasing_fraction)
        self.state0 = jax.tree.map(
            lambda x: x * cut.reshape((-1,) + (1,) * (x.ndim - 1)), s)

    def sample(self, s):
        import jax
        import jax.numpy as jnp
        from legoesm.grids.gaussian import sh_synthesis_3d, uv_from_vordiv_3d
        g, hc = self.grid, self.hc
        twice = jnp.where(g.ms == 0, 1.0, 2.0)[:, None]

        def power(f):                                    # (n, level)
            return jax.ops.segment_sum(
                twice * jnp.abs(f.data) ** 2, g.ls, num_segments=g.n_max + 1)

        uc, vc = uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data)
        cos = g.cos_lat[:, None, None]
        w = sh_synthesis_3d(g, s.w_hat.data)
        th = hc.theta_ref + sh_synthesis_3d(g, s.theta_prime_hat.data)
        rho = hc.rho_ref + sh_synthesis_3d(g, s.jrho_prime_hat.data)
        ke = 0.5 * ((uc ** 2 + vc ** 2) / cos ** 2
                    + (0.5 * (w[..., 1:] + w[..., :-1])) ** 2)
        mass = g.grid_area[..., None] * hc.dz * rho
        return {"P_vor": power(s.vor_hat), "P_div": power(s.div_hat),
                "P_w": power(s.w_hat), "P_theta": power(s.theta_prime_hat),
                "umax": jnp.max(jnp.abs(uc / cos)), "vmax": jnp.max(jnp.abs(vc / cos)),
                "wmax": jnp.max(jnp.abs(w)), "wmax_at": jnp.argmax(jnp.abs(w)),
                "M": jnp.sum(mass), "E": _energy(mass, th, rho, ke, hc.z_full)}


class MPAS:
    def __init__(self, a):
        import jax
        import jax.numpy as jnp
        from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh
        from legoesm.grids.voronoi import create_voronoi_mesh
        from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
            dcmip25_tc1_init_mpas)
        self.mesh = m = create_voronoi_mesh(
            a.size or 5, **({"omega": 0.0} if a.ic == "rest" else {}))
        cfg = {"n_acoustic_substeps": 10, "sponge_coeff": 0.0,
               **_config_kwargs(a.set)}
        s, self.hc, self.tm, base = dcmip25_tc1_init_mpas(
            m, n_levels=a.nlev, params={"mountain_height": 0.0, "u0": a.u0})
        if a.ic == "balanced":
            th, rho = _balanced(self.hc, self.tm, jnp.sin(m.latCell), a.u0, m.radius)
            s = s._replace(theta_prime=s.theta_prime.replace(data=th),
                           rho_prime=s.rho_prime.replace(data=rho))
        if a.ic == "rest":
            s = s._replace(
                u=s.u.replace(data=0.0 * s.u.data),
                theta_prime=s.theta_prime.replace(data=a.noise * jax.random.normal(
                    jax.random.PRNGKey(0), s.theta_prime.data.shape)))
        self.config = nh.MPASCompressibleEulerConfig(**cfg)
        self.model = nh.MPASCompressibleEulerModel(
            m, self.hc, self.tm, self.config, base_state=base)
        self.state0 = s

    def sample(self, s):
        import jax.numpy as jnp
        from legoesm.core.operators_voronoi import (
            curl_vertex_3d, divergence_cell_3d, gradient_edge_3d,
            kinetic_energy_cell_3d)
        from legoesm.grids.voronoi import reconstruct_cell_velocity
        m, hc = self.mesh, self.hc
        area = m.areaCell[:, None]
        w, u = s.w.data, s.u.data

        def rms(f, a_=area):
            return jnp.sqrt(jnp.sum(a_ * f ** 2, 0) / jnp.sum(a_))

        ue, un = reconstruct_cell_velocity(u, m)
        th = hc.theta_ref + s.theta_prime.data
        rho = hc.rho_ref + s.rho_prime.data
        ke = kinetic_energy_cell_3d(u, m) + 0.25 * (w[:, 1:] ** 2 + w[:, :-1] ** 2)
        mass = area * hc.dz * rho
        lap = divergence_cell_3d(gradient_edge_3d(w, m), m)
        return {"R_div": rms(divergence_cell_3d(u, m)),
                "R_vor": rms(curl_vertex_3d(u, m), m.areaTriangle[:, None]),
                "R_w": rms(w), "R_lapw": rms(lap), "R_theta": rms(s.theta_prime.data),
                "umax": jnp.max(jnp.abs(ue)), "vmax": jnp.max(jnp.abs(un)),
                "wmax": jnp.max(jnp.abs(w)), "wmax_at": jnp.argmax(jnp.abs(w)),
                "M": jnp.sum(mass), "E": _energy(mass, th, rho, ke, hc.z_full)}


CORES = {"spectral": Spectral, "mpas": MPAS}


def _meta(a, core):
    import jax
    import legoesm
    sha, dirty = (subprocess.check_output(
        ["git", "-c", "safe.directory=*", *cmd],
        cwd=Path(__file__).resolve().parent, text=True).strip()
        for cmd in (["rev-parse", "HEAD"], ["status", "--porcelain", "-uno"]))
    return {"argv": sys.argv, "git_sha": sha, "dirty": dirty,
            "config": repr(core.config), "legoesm": list(legoesm.__path__),
            "devices": [str(d) for d in jax.devices()]}


def march(a):
    import jax
    import jax.numpy as jnp
    core = CORES[a.core](a)
    every = int(round(a.sample_s / a.dt))
    n_samples = int(round(a.days * 86400.0 / a.sample_s))

    sample = jax.jit(core.sample)

    # A Python loop over the core's jitted step: a scan over the spectral step
    # did not get through compilation on the GPU in 10 minutes.
    def chunk(s):
        for _ in range(every):
            s = core.model.step(s, a.dt)
        return s, sample(s)

    s, rec, t = core.state0, [jax.device_get(sample(core.state0))], [0.0]
    snaps, status, tic = {}, "ok", time.perf_counter()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        np.savez(out, t=np.asarray(t), z_full=np.asarray(core.hc.z_full),
                 **{k: np.stack([np.asarray(r[k]) for r in rec]) for k in rec[0]},
                 meta=json.dumps({**_meta(a, core), "status": status,
                                  "wall_s": time.perf_counter() - tic}))

    prev = s
    for i in range(1, n_samples + 1):
        new, r = chunk(s)
        if not all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(new)):
            status = f"non-finite between {t[-1]:.0f} and {i * a.sample_s:.0f} s"
            break
        prev, s = s, new
        rec.append(jax.device_get(r))
        t.append(i * a.sample_s)
        if i % a.save_every == 0:
            save()
            print(f"t={t[-1] / 86400:.3f} d wmax={float(r['wmax']):.3e} "
                  f"umax={float(r['umax']):.3f} vmax={float(r['vmax']):.3f} "
                  f"wall={time.perf_counter() - tic:.0f}s", flush=True)
    save()
    for tag, st in (("last", s), ("before_last", prev)):
        snaps.update({f"{tag}_{k}": np.asarray(getattr(st, k).data)
                      for k in st._fields if k not in ("phis", "phis_hat")})
    np.savez(out.with_name(out.stem + "_state.npz"), **snaps)
    print(f"[MARCH] {out.name} status={status} wall={time.perf_counter() - tic:.0f}s "
          f"dM={float(rec[-1]['M'] / rec[0]['M'] - 1):.2e} "
          f"dE={float(rec[-1]['E'] / rec[0]['E'] - 1):.2e}", flush=True)


def step_matrices(core, dt, batch=16):
    """``(n, matrices)``: the linearised step per total wavenumber (m = 0)."""
    import jax
    import jax.numpy as jnp
    names = ("div_hat", "w_hat", "theta_prime_hat", "jrho_prime_hat")
    scale = (1e-6, 1e-2, 1.0, 1e-2)                  # only for conditioning
    s0, g = core.state0, core.grid
    frac = core.config.dealiasing_fraction
    n_cut = int(np.floor(frac * g.n_max)) if frac > 0 else g.n_max
    ls, ms = np.asarray(g.ls), np.asarray(g.ms)
    rows = np.array([np.flatnonzero((ls == n) & (ms == 0))[0]
                     for n in range(1, n_cut + 1)])
    nlev = s0.div_hat.data.shape[1]
    # the lid and the ground carry no w, so only inner interfaces are unknowns
    cols = [(f, k) for f, name in enumerate(names)
            for k in range(getattr(s0, name).data.shape[1])
            if not (name == "w_hat" and k in (0, nlev))]

    def tangent(f, k):
        z = jax.tree.map(jnp.zeros_like, s0)
        x = getattr(z, names[f])
        return z._replace(**{names[f]: x.replace(
            data=x.data.at[rows, k].set(scale[f]))})

    @jax.jit
    def push(ts):
        def one(t):
            d = jax.jvp(lambda s: core.model.step(s, dt), (s0,), (t,))[1]
            return jnp.concatenate(
                [jnp.real(getattr(d, nm).data[rows][
                    :, 1:-1] if nm == "w_hat" else getattr(d, nm).data[rows]) / sc
                 for nm, sc in zip(names, scale)], axis=1)
        return jax.vmap(one)(ts)

    out = []
    for i in range(0, len(cols), batch):
        ts = [tangent(*c) for c in cols[i:i + batch]]
        out.append(np.asarray(push(jax.tree.map(lambda *x: jnp.stack(x), *ts))))
    return np.arange(1, n_cut + 1), np.concatenate(out).transpose(1, 2, 0)


def modes(a):
    a.ic, a.noise = "rest", 0.0
    core = Spectral(a)
    n, mats = step_matrices(core, a.dt)
    rates = np.stack([growth_rates(m, a.dt)[0] for m in mats])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, n=n, matrices=mats, rates=rates, z_full=np.asarray(core.hc.z_full),
             dt=a.dt, meta=json.dumps(_meta(a, core)))
    top = int(np.argmax(rates[:, 0]))
    print(f"[MODES] {out.name} max rate {rates[top, 0]:.3e} 1/s at n={n[top]} "
          f"unstable per n: {(rates > 1e-9).sum(1).tolist()}", flush=True)


def energy(a):
    """Which operator of the spectral core makes total energy, on saved states.

    Terms [W/m^2], zero for an energy-conserving discretisation:
    ``u_horizontal`` rho u.(du/dt) + K drho/dt of the horizontal rotational and
    KE-gradient terms; ``u_vertical`` the same for vertical advection;
    ``theta_*`` c_p Pi (rho dtheta/dt + theta drho/dt + div(rho theta v)).
    ``step`` is the energy change of one model step, ``step_small`` the same
    with dt / 50 (the space discretisation alone).
    """
    import jax.numpy as jnp
    from legoesm import constants as c
    from legoesm.atmosphere.dynamics.gcm import spectral_nh as nh
    from legoesm.grids.gaussian import (
        dealiasing_mask, sh_synthesis_3d, uv_from_vordiv_3d)
    core = Spectral(a)
    g, hc, cfg = core.grid, core.hc, core.config
    model_advection, area = nh.vertical_advection_height, g.grid_area[..., None]
    mask = dealiasing_mask(g, cfg.dealiasing_fraction)[:, None]
    cos = g.cos_lat[:, None, None]
    total = lambda f: float(jnp.sum(area * hc.dz * f) / jnp.sum(g.grid_area))  # noqa: E731
    no_pgf = cfg._replace(substep_horizontal_acoustic=True)
    saved, out = np.load(a.state), {}
    for tag in ("before_last", "last"):
        s = core.state0._replace(**{
            k: getattr(core.state0, k).replace(data=jnp.asarray(saved[f"{tag}_{k}"]))
            for k in core.state0._fields if f"{tag}_{k}" in saved.files})

        def uv(x):
            u, v = uv_from_vordiv_3d(g, x.vor_hat.data, x.div_hat.data)
            return u / cos, v / cos

        def flux_div(f):
            return sh_synthesis_3d(g, mask * nh._flux_divergence_hat(
                g, f * u * cos, f * v * cos))

        def slow(advection):
            nh.vertical_advection_height = advection
            try:
                return nh.spectral_nh_slow_tendencies(s, g, hc, core.tm, no_pgf)
            finally:
                nh.vertical_advection_height = model_advection

        (u, v), w = uv(s), sh_synthesis_3d(g, s.w_hat.data)
        theta = hc.theta_ref + sh_synthesis_3d(g, s.theta_prime_hat.data)
        rho = hc.rho_ref + sh_synthesis_3d(g, s.jrho_prime_hat.data)
        exner = (c.R_d * rho * theta / c.p_ref) ** (c.R_d / c.c_vd)
        half = lambda f: jnp.pad(0.5 * (f[..., :-1] + f[..., 1:]),  # noqa: E731
                                 ((0, 0), (0, 0), (1, 1)))
        dz_flux = lambda f: (f[..., :-1] - f[..., 1:]) / hc.dz  # noqa: E731
        drho_h, drho_v = -flux_div(rho), -dz_flux(half(rho) * w)
        kin = 0.5 * (u ** 2 + v ** 2)
        none = slow(lambda f, *_: jnp.zeros_like(f))
        full = slow(model_advection)
        du_h, dv_h = uv(none)
        du_a, dv_a = uv(full)
        inner = (theta[..., :-2] - theta[..., 2:]) / (hc.dz_half[:-1] + hc.dz_half[1:])
        dtheta_v = -0.5 * (w[..., 1:] + w[..., :-1]) * jnp.pad(
            inner, ((0, 0), (0, 0), (1, 1)))
        dtheta_h = sh_synthesis_3d(g, none.theta_prime_hat.data)

        def step_rate(dt):
            e = [core.sample(x)["E"] for x in (s, core.model.step(s, dt))]
            return float((e[1] - e[0]) / dt / jnp.sum(g.grid_area))

        profile = area * hc.dz * (rho * (u * (du_a - du_h) + v * (dv_a - dv_h))
                                  + kin * drho_v)
        res = {
            "u_horizontal": total(rho * (u * du_h + v * dv_h) + kin * drho_h),
            "u_vertical": float(jnp.sum(profile) / jnp.sum(g.grid_area)),
            "theta_horizontal": total(c.c_pd * exner * (
                rho * dtheta_h + theta * drho_h + flux_div(rho * theta))),
            "theta_vertical": total(c.c_pd * exner * (
                rho * dtheta_v + theta * drho_v + dz_flux(half(rho) * half(theta) * w))),
            "step": step_rate(a.dt), "step_small": step_rate(a.dt / 50)}
        out.update({f"{tag}_{k}": v_ for k, v_ in res.items()})
        out[f"{tag}_u_vertical_by_level"] = np.asarray(
            jnp.sum(profile, (0, 1)) / jnp.sum(g.grid_area))
        print(f"[ENERGY] {tag} " + " ".join(f"{k}={x:.3e}" for k, x in res.items()),
              flush=True)
    np.savez(a.out, meta=json.dumps(_meta(a, core)), **out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=("march", "modes", "energy"))
    p.add_argument("--core", choices=sorted(CORES), default="spectral")
    p.add_argument("--out", required=True)
    p.add_argument("--state", help="energy: *_state.npz of a march")
    p.add_argument("--ic", choices=("tc1", "balanced", "rest"), default="tc1")
    p.add_argument("--noise", type=float, default=1e-6, help="theta' noise [K], rest")
    p.add_argument("--u0", type=float, default=20.0)
    p.add_argument("--size", type=int, default=0, help="T number or mesh level")
    p.add_argument("--nlev", type=int, default=30)
    p.add_argument("--dt", type=float, default=5.0)
    p.add_argument("--days", type=float, default=5.0)
    p.add_argument("--sample-s", type=float, default=3600.0)
    p.add_argument("--save-every", type=int, default=6)
    p.add_argument("--vertical-advection", default="model",
                   choices=("model", "conserving", "none"),
                   help="spectral core, momentum: test arms, not model options")
    p.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    a = p.parse_args(argv)
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64())
    {"march": march, "modes": modes, "energy": energy}[a.mode](a)


if __name__ == "__main__":
    main()
