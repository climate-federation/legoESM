"""Before/after figure for #2862: lat-lon C-grid physics wind lift closure.

Runs the closure test's fixture (16x32 L8 lat-lon, fp64, one 600 s ZM CMT
on-minus-off step, synthetic state) and compares, per column,
  * the energy residual sum_k dp/g (c_pd dT + dK_face) [W/m2] and
  * the face column-momentum residual |sum_k dp_f du_f| / sum_k dp_f |du_f|
for the old lift (2-point average + pole wall, no heating; reproduced with
the same interpolators) and the fixed lift.  Polar filter off.

Usage: JAX_ENABLE_X64=1 python scripts/plot/plot_latlon_wind_lift_closure.py OUT.png
"""
import sys
from pathlib import Path

import jax

import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (  # noqa: E402
    latlon_trisk_kinetic_energy)
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (  # noqa: E402
    latlon_face_ke_weights)
from legoesm.grids.operators_latlon_cgrid import (  # noqa: E402
    interp_cell_to_uface, interp_cell_to_vface_halo)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
jax.config.update("jax_enable_x64", True)
from scripts.validate.shared.pipeline_profile import (  # noqa: E402
    DT, zm_cmt_latlon_lift_case)

OKABE = {"before": "#E69F00", "after": "#0072B2"}


def residuals(cs, du_f, dv_f, heat):
    grid, dp = cs.grid, cs.sigma.layer_thickness_dp(cs.p_s)
    A_u, A_v = latlon_face_ke_weights(grid)

    def ke(uu, vv):
        return latlon_trisk_kinetic_energy(uu, vv, A_u, A_v, grid.area)

    dke = (ke(cs.u_f + DT * du_f, cs.v_f + DT * dv_f) - ke(cs.u_f, cs.v_f)) / DT
    col_e = jnp.sum(dp / constants.g * (heat + dke), axis=-1)
    dp_u, dp_v = interp_cell_to_uface(dp), interp_cell_to_vface_halo(dp)
    mom = [jnp.abs(jnp.sum(d * m, -1)) / jnp.maximum(jnp.sum(jnp.abs(d) * m, -1), 1e-300)
           for d, m in ((du_f, dp_u), (dv_f, dp_v))]
    return np.asarray(col_e), max(float(jnp.max(x)) for x in mom)


def main(out):
    # fp64 storage policy, as the closure test's fixture (x64 alone keeps fp32)
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        _plot(out)
    finally:
        set_policy(prev)


def _plot(out):
    cs = zm_cmt_latlon_lift_case(False)
    m = cs.model
    old = (interp_cell_to_uface(cs.du), m.wall_v(interp_cell_to_vface_halo(cs.dv)))
    e_old, mo_old = residuals(cs, *old, cs.heat)
    du_f, dv_f, dT = m.lift_wind_increment(DT * cs.du, DT * cs.dv, cs.u_f, cs.v_f, cs.p_s)
    e_new, mo_new = residuals(cs, du_f / DT, dv_f / DT, cs.heat + constants.c_pd * dT / DT)
    lat = np.degrees(np.asarray(cs.grid.lat))
    lon = np.degrees(np.asarray(cs.grid.lon))
    stats = {"energy col max |res| [W/m2]": (np.abs(e_old).max(), np.abs(e_new).max()),
             "momentum face max rel": (mo_old, mo_new)}
    for k, (a, b) in stats.items():
        print(f"{k}: before {a:.3e}  after {b:.3e}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    vmax = np.abs(e_old).max()
    for a, e, t in ((ax[0], e_old, "before (2-pt average, no heating)"),
                    (ax[1], e_new, "after (mass-weighted + face-KE heating)")):
        pc = a.pcolormesh(lon, lat, e, cmap="PuOr_r", vmin=-vmax, vmax=vmax, shading="nearest")
        a.set(title=f"{t}\nmax |res| = {np.abs(e).max():.2e} W/m$^2$",
              xlabel="longitude [deg]", ylabel="latitude [deg]")
    fig.colorbar(pc, ax=ax[:2], label="column energy residual [W/m$^2$]")
    x = np.arange(2)
    for i, key in enumerate(("before", "after")):
        ax[2].bar(x + (i - 0.5) * 0.38, [stats[k][i] for k in stats], 0.38,
                  color=OKABE[key], label=key)
    ax[2].set_yscale("log")
    ax[2].set_xticks(x, ["energy: col max |res|\n[W/m$^2$]", "momentum: face max\nrelative [-]"])
    ax[2].set_title("worst column, before vs after")
    ax[2].legend()
    fig.suptitle("#2862 lat-lon C-grid wind lift, synthetic 16x32 L8 state, one 600 s "
                 "ZM CMT step (on - off), fp64, 512 columns, polar filter off")
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main(sys.argv[1])
