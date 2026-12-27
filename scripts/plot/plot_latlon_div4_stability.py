"""Issue #2820 figure: lat-lon div-4 damping stability vs dt.

Left: max amplification per RK step of the polar-filtered div-4 damping
(``div4_filtered_spectrum``, the model's construction check) vs dt on the
96x48 grid, filter from 35.9041 deg, scale 1, for SSP-RK3 and SSP-RK54.
Right: max |u| over 15 dry steps from a 1 m/s random wind (the issue's
reproducer), dt 225 vs 150 s, SSP-RK3 with the new check bypassed (the
pre-fix behaviour) to show what the refused configuration does.

Usage: python scripts/plot/plot_latlon_div4_stability.py OUT.png
"""
from __future__ import annotations

import sys

import numpy as np

OKABE = ("#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7")


def spectrum_vs_dt(n_lat, dts, integrators, cutoff=35.9041, scale=1.0):
    """{integrator: [max|R| per dt]} from the model's own check."""
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        div4_filtered_spectrum)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.polar_filter import compute_polar_filter_mask
    g = create_latlon_grid(n_lat=n_lat, radius=constants.R_earth,
                           omega=constants.Omega, dtype=jnp.float64)
    out = {name: [] for name in integrators}
    for dt in dts:
        masks = [compute_polar_filter_mask(g, dt=dt, cutoff_lat_deg=cutoff,
                                           is_v_face=f) for f in (False, True)]
        for name in integrators:
            out[name].append(div4_filtered_spectrum(g, dt, scale, *masks, name)[1])
    return out


def smoke_umax(dt, n_steps=15):
    """max|u| per step, 96x48 L32 dry, check bypassed (pre-fix behaviour)."""
    import jax.numpy as jnp
    from unittest import mock
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pe
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    g = create_latlon_grid(n_lat=48, radius=constants.R_earth,
                           omega=constants.Omega, dtype=jnp.float64)
    rng = np.random.default_rng(0)
    u0 = rng.standard_normal((48, 97, 32)); u0[:, -1] = u0[:, 0]
    v0 = rng.standard_normal((49, 96, 32)); v0[0] = v0[-1] = 0.0
    st = pe.CGridLatLonHydrostaticState(
        u=jnp.asarray(u0), v=jnp.asarray(v0), T=jnp.full((48, 96, 32), 250.0),
        p_s=jnp.full((48, 96), 1.0e5), phis=jnp.zeros((48, 96)), tracers={})
    dx_min = 0.5 * float(np.min(np.asarray(g.dx)))
    cfg = pe.CGridLatLonPrimitiveEquationConfig(
        A_h=0.375 * 3.0e-3 * dx_min ** 2 / dt, nu_div4_scale=1.0,
        use_polar_filter=True, polar_filter_cutoff_deg=35.9041,
        vertical_form="as83", energy_fixer=True, frictional_heating=False)
    with mock.patch.multiple(pe, DIV4_MAX_AMPLIFICATION=np.inf,
                             DIV4_MAX_AMPLIFICATION_FP32=np.inf):
        m = pe.CGridLatLonPrimitiveEquationModel(g, make_cam6_l32_levels(), cfg, dt=dt)
    umax = []
    for _ in range(n_steps):
        st = m.step(st, dt)
        umax.append(float(np.max(np.abs(np.asarray(st.u)))))
    return umax


def main(out_png):
    import jax
    jax.config.update("jax_enable_x64", True)   # fp64 grid and spectrum
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dts = [600.0, 450.0, 375.0, 300.0, 250.0, 225.0, 200.0, 175.0, 150.0, 120.0, 100.0]
    amp = spectrum_vs_dt(48, dts, ("ssp_rk3", "ssp_rk54"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for c, (name, a) in zip(OKABE, amp.items()):
        ax[0].plot(dts, a, "o-", color=c, label=name)
        print(name, ["%.0f:%.4f" % (d, x) for d, x in zip(dts, a)])
    ax[0].axhline(1.0, color="k", lw=0.8, ls="--", label="|R| = 1 (refusal above)")
    ax[0].axvline(450.0, color=OKABE[2], lw=0.8, ls=":", label="production dt 450 s")
    ax[0].set_yscale("log"); ax[0].invert_xaxis()
    ax[0].set_xlabel("dt [s]"); ax[0].set_ylabel("max |R(dt*eig)| per step [-]")
    ax[0].set_title("div-4 + polar filter (35.9 deg), 96x48, scale 1\n"
                    "linear spectrum, all zonal wavenumbers")
    ax[0].legend(fontsize=8)
    for c, dt in zip((OKABE[4], OKABE[3]), (225.0, 150.0)):
        u = smoke_umax(dt)
        print("smoke dt", dt, ["%.3g" % x for x in u])
        u = np.where(np.isfinite(u), u, np.nan)
        ax[1].semilogy(range(1, len(u) + 1), u, "o-", color=c,
                       label="dt %.0f s (%s)" % (dt, "accepted" if dt == 225 else "now refused"))
    ax[1].set_xlabel("step"); ax[1].set_ylabel("max |u| [m/s] (gaps = NaN)")
    ax[1].set_title("dry 96x48 L32, SSP-RK3, 15 steps, random 1 m/s wind\n"
                    "synthetic IC, check bypassed (pre-fix behaviour)")
    ax[1].legend(fontsize=8)
    fig.suptitle("Issue #2820: smaller dt destabilises lat-lon div-4 (2026-12-14)")
    fig.tight_layout(); fig.savefig(out_png, dpi=120)
    print("wrote", out_png)


if __name__ == "__main__":
    main(sys.argv[1])
