"""Winds in the waves the polar filter removes, and what puts them there, in a
coupled lat-lon run.  Numbers only.

  python scripts/validate/coupled_polar_wave_growth.py --deck config/cmip/cmip_ocean_3D.yaml \
      --days 12 --out DIR/label.npz <paths for run_coupled>

The polar filter keeps, on each latitude row, the zonal waves the time step can
carry.  It acts on the increments of the dynamics and of the physics, never on the
state, so a wave above a row's cutoff that gets into the winds stays in them.
This probe follows the kinetic energy of those waves [J/m2, global mean, layer
masses of the first state, the core's own face weights]:

  energy    of the winds after every atmosphere step
  dynamics, physics   its change in the step, split by a second dynamics-only step
            from the same state; ``energy(n+1) - energy(n) = dynamics + physics``

``--residual-wind A`` and ``--residual-heat B`` add A and B times what the
physics wind increment and the physics heating carried above the cutoff before
the repair: 1 and 1 give the former model back; A alone (0.5, 1, 2) scales the
suspected cause.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np


def above_cutoff(x, mask):
    """The part of ``x`` (lat, lon, lev) in the zonal waves ``mask`` (lat, wave)
    removes."""
    import jax.numpy as jnp
    hat = jnp.fft.rfft(x, axis=1)
    return jnp.fft.irfft(hat * (1.0 - jnp.asarray(mask, x.dtype))[:, :, None],
                         n=x.shape[1], axis=1)


def face_energy_weights(dyn, p_s):
    """``(w_u, w_v)`` [kg/m2]: ``sum(w u^2) / 2`` is the core's own kinetic energy
    ``sum_f A_f h_f u_f^2 / 2`` per unit area of the sphere, u without the copied
    east face."""
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as M
    A_u, A_v = M.latlon_face_ke_weights(dyn.grid)
    dp = dyn.sigma_coord.layer_thickness_dp(p_s) / constants.g / jnp.sum(jnp.asarray(dyn.grid.area))
    return (A_u[:, None, None] * M.interp_cell_to_uface(dp)[:, :-1],
            A_v[:, None, None] * M.interp_cell_to_vface_halo(dp))


def step_energy(u0, u1, u2, w):
    """``(energy of u2, dynamics, physics)`` for one wind component: ``u0`` before
    the step, ``u1`` after the dynamics alone, ``u2`` after the whole step; the
    last two are the energy changes of the two stages."""
    import jax.numpy as jnp
    e0, e1, e2 = (0.5 * jnp.sum(w * u * u) for u in (u0, u1, u2))
    return jnp.stack([e2, e1 - e0, e2 - e1])


def add_former_residuals(dyn, wind=0.0, heat=0.0):
    """Give ``dyn`` back ``wind`` / ``heat`` times what the physics increments
    carried above the polar filter's cutoff before the repair (1 and 1: the
    former model).  ``wind`` scales that share of the winds exactly, and the
    lift's heating always closes the energy of the winds applied; ``heat``
    scales what the projection takes out of the heating at hand, so a scaling
    test changes ``wind`` alone."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as M
    import jax.numpy as jnp
    lift, apply = dyn.lift_wind_increment, dyn._apply_physics_increment

    def former_faces(du_cell, dv_cell, dp, grid, mask, mask_v, walls):
        m = M.fourier_filter_3d(
            M.interp_cell_to_uface(du_cell * dp)[:, :-1, :], grid, mask)
        m = jnp.concatenate([m, m[:, :1, :]], axis=1)
        n = M.fourier_filter_3d(
            M.interp_cell_to_vface_halo(dv_cell * dp), grid, mask_v)
        return (m / M.interp_cell_to_uface(dp),
                dyn.wall_v(n / M.interp_cell_to_vface_halo(dp), walls))

    def lift_with(du_cell, dv_cell, u_face, v_face, p_s, **kw):
        du, dv, dT = lift(du_cell, dv_cell, u_face, v_face, p_s, **kw)
        if kw.get("polar_mask") is None or not wind:
            return du, dv, dT
        grid = kw["grid"]
        dp = kw["sigma_coord"].layer_thickness_dp(p_s).astype(du_cell.dtype)
        fu, fv = former_faces(du_cell, dv_cell, dp, grid, kw["polar_mask"],
                              kw["polar_mask_v"], kw.get("pole_v_bc_masks"))
        du2, dv2 = du + wind * (fu - du), dv + wind * (fv - dv)

        def closing_heat(a, b):
            return M.latlon_frictional_heating(
                u_face + 0.5 * a, v_face + 0.5 * b, a, b, grid)
        return du2, dv2, dT + closing_heat(du2, dv2) - closing_heat(du, dv)

    def apply_with(state, tend, dt, *, grid, sigma_coord, polar_mask=None, **kw):
        out = apply(state, tend, dt, grid=grid, sigma_coord=sigma_coord,
                    polar_mask=polar_mask, **kw)
        if polar_mask is None or not heat:
            return out
        dT = dt * tend.dT_dt.data
        dT_lift = dyn.lift_wind_increment(
            dt * tend.du_dt.data, dt * tend.dv_dt.data, state.u, state.v, state.p_s,
            grid=grid, sigma_coord=sigma_coord, polar_mask=polar_mask, **kw)[2].astype(dT.dtype)
        former = M.fourier_filter_3d(dT, grid, polar_mask) + dT_lift
        dm = (sigma_coord.layer_thickness_dp(state.p_s) * grid.area[..., None]).astype(dT.dtype)
        now = M.polar_band_limit_heat(dT + dT_lift, dm, grid, polar_mask)
        return out._replace(T=out.T + heat * (former - now))

    dyn.lift_wind_increment, dyn._apply_physics_increment = lift_with, apply_with


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deck", required=True)
    ap.add_argument("--days", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--residual-wind", type=float, default=0.0)
    ap.add_argument("--residual-heat", type=float, default=0.0)
    args, deck_argv = ap.parse_known_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import jax
    import jax.numpy as jnp
    from scripts.run.run_coupled import main as run_coupled_main
    d = run_coupled_main(["--config", args.deck, "--days", str(args.days),
                          "--output", tempfile.mkdtemp(), *deck_argv], build_only=True)
    d.setup()
    model = d._atm.model
    dyn = getattr(model, "dyn", None)
    if getattr(dyn, "_polar_mask", None) is None:
        raise SystemExit("needs the lat-lon column lane with the polar filter on")
    add_former_residuals(dyn, args.residual_wind, args.residual_heat)
    mask, mask_v, grid = dyn._polar_mask, dyn._polar_mask_v, dyn.grid
    w_u, w_v = face_energy_weights(dyn, d._atm.state.native.p_s)

    @jax.jit
    def measure(n0, target, dt, n2):
        n1, _ = dyn._step_cgrid_impl(n0, dt, target, None, None)
        hu = [above_cutoff(n.u[:, :-1, :], mask) for n in (n0, n1, n2)]
        hv = [above_cutoff(n.v, mask_v) for n in (n0, n1, n2)]
        hT = above_cutoff(n2.T, mask)
        top = lambda x: jnp.max(jnp.abs(x), axis=(1, 2))  # noqa: E731
        return dict(energy=step_energy(*hu, w_u) + step_energy(*hv, w_v),
                    u_row=top(hu[2]), v_row=top(hv[2]), T_row=top(hT),
                    u_max=jnp.max(jnp.abs(n2.u)), v_max=jnp.max(jnp.abs(n2.v)),
                    T_low_min=jnp.min(n2.T[..., -1]),
                    T_low_at=jnp.argmin(n2.T[..., -1].ravel()))

    rows, inner = [], model.step

    def step(state, dt, **kw):
        n0 = model._native_of(state)
        new = inner(state, dt, **kw)
        rows.append(jax.device_get(
            measure(n0, model._target_mass, float(dt), new.native)))
        if len(rows) % 100 == 0:
            r = rows[-1]
            print(f"step {len(rows)}: energy above the cutoff {r['energy'][0]:.3e} J/m2, "
                  f"winds {max(r['u_row'].max(), r['v_row'].max()):.2f} m/s, lowest-level "
                  f"minimum {r['T_low_min']:.1f} K", flush=True)
        return new
    model.step = step

    status = d.run()
    table = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    e = table.pop("energy")
    closure = np.diff(e[:, 0]) - e[1:, 1] - e[1:, 2]
    good = np.isfinite(closure)
    print("status", status, "steps", len(rows), "former share, wind", args.residual_wind,
          "heat", args.residual_heat)
    print(f"energy above the cutoff, last finite {e[np.isfinite(e[:, 0]), 0][-1]:.6e} J/m2; "
          f"sums: dynamics {np.nansum(e[:, 1]):.6e}, physics {np.nansum(e[:, 2]):.6e}; "
          f"largest closure error {np.abs(closure[good]).max():.2e}")
    np.savez(args.out, status=status, energy=e[:, 0], from_dynamics=e[:, 1],
             from_physics=e[:, 2], dt_s=d._atm.config.dycore.dt, lat=np.asarray(grid.lat), lat_v=np.asarray(grid.lat_v),
             residual_wind=args.residual_wind, residual_heat=args.residual_heat, **table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
