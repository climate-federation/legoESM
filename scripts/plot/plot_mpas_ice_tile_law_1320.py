#!/usr/bin/env python
"""#1320 stage 2: the MPAS ice tile under the ocean law vs its own (tiled) law.

Runs the real MPAS turbulence bridge (``_make_mpas_turbulence``) with the
sea_ice_flux_split forcing on a small SCVT test mesh (SYNTHETIC: Held-Suarez
initial state, 260 K isothermal, q_v = 1.5 g/kg, 8 m/s eastward wind,
SST 304 K), with the turbulence
config RESOLVED from ``config/amip/amip_production.yaml`` (not reconstructed),
and sweeps the ice-skin temperature.  Plots the cell-mean ice-tile sensible and
latent heat exported to the ice skin, per unit ice area, for
``sea_ice_tile_law`` = "ocean" (as #2610 shipped) and "tiled" (the tiled
surface's ice law: constant-coefficient scheme, fresh saturation).

Usage: plot_mpas_ice_tile_law_1320.py OUT.png [N_SWEEP]
"""
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "run"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))

from run_amip import (  # noqa: E402
    _postprocess_args, build_arg_parser, build_config_from_args)
from test_run_amip_cli import _AMIP_DUMMY_PATHS  # noqa: E402

from legoesm.atmosphere.forcing.idealized.held_suarez import (  # noqa: E402
    held_suarez_init_mpas)
from legoesm.atmosphere.physics.turbulence.integration import (  # noqa: E402
    _make_mpas_turbulence)
from legoesm.driver.physics_pipeline import turbulence_config_for  # noqa: E402
from legoesm.driver.run_config_yaml import load_yaml_config  # noqa: E402
from legoesm.grids.vertical import create_sigma_coordinate  # noqa: E402
from legoesm.grids.voronoi import create_voronoi_mesh  # noqa: E402

OKABE = {"ocean": "#E69F00", "tiled": "#0072B2"}
U_WIND = 8.0  # m/s, imposed eastward wind
T_AIR = 260.0  # K, isothermal air: the sweep spans stable and unstable ice
Q_AIR = 0.0015  # kg/kg


def main(out, n_sweep=32):
    jax.config.update("jax_enable_x64", True)
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(
        str(ROOT / "config/amip/amip_production.yaml"), parser))
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    tc = turbulence_config_for(cfg)
    sub = getattr(tc, tc.scheme)

    mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
    sigma = create_sigma_coordinate(8, sigma_top=0.05)
    st = held_suarez_init_mpas(mesh, sigma, T_init=T_AIR,
                               perturbation_amplitude=0.0)
    nc, nl = st.T.data.shape
    # Uniform 8 m/s eastward wind (edge-normal component), so the exchange
    # is not the near-calm floor of the resting initial state.
    u_e = U_WIND * jnp.cos(jnp.asarray(mesh.angleEdge))[:, None]
    st = st._replace(u=st.u.replace(data=jnp.broadcast_to(
        u_e, st.u.data.shape).astype(st.u.data.dtype)))
    # q_c carried (zero): production CLUBB's liquid partition needs it.
    st = st._replace(tracers={"q_v": jnp.full((nc, nl), Q_AIR),
                              "q_c": jnp.zeros((nc, nl))})
    st = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64)
        if getattr(x, "dtype", None) == jnp.float32 else x, st)
    f_land = jnp.zeros((nc,))
    sic = jnp.full((nc,), 0.5)
    T_w = jnp.full((nc,), 304.0)
    zeros = jnp.zeros((nc,))
    T_ice_sweep = np.linspace(240.0, 271.0, n_sweep)
    res = {}
    for law in ("ocean", "tiled"):
        tcl = tc._replace(**{tc.scheme: sub._replace(
            surface=sub.surface._replace(sea_ice_tile_law=law))})
        fn = _make_mpas_turbulence(tcl, 300.0, f_land=f_land)

        # One compile per law (an eager loop over fresh closures exhausts
        # LLVM's code memory).
        @jax.jit
        def ice_flux(Ti, fn=fn):
            T_i = jnp.full((nc,), Ti)
            forcing = dict(
                T_sfc=sic * T_i + (1 - sic) * T_w,
                T_sfc_ocean=sic * T_i + (1 - sic) * T_w,
                shflx_land=zeros, lhflx_land=zeros, evap_land=zeros,
                sea_ice_frac=sic, T_sfc_ice=T_i, T_sfc_water=T_w)
            o = fn(st, mesh, sigma, forcing=forcing)
            o = o[0] if isinstance(o, tuple) else o
            return jnp.mean(o.shflx_ice.data), jnp.mean(o.lhflx_ice.data)

        sh, lh = [], []
        for Ti in T_ice_sweep:
            a, b = ice_flux(jnp.asarray(Ti))
            sh.append(float(a))
            lh.append(float(b))
        res[law] = (np.array(sh), np.array(lh))
        print(law, "SH", res[law][0][[0, -1]], "LH", res[law][1][[0, -1]])
    for i in (0, len(T_ice_sweep) // 2, -1):
        print(f"T_ice={T_ice_sweep[i]:.1f} K  dSH(tiled-ocean)="
              f"{res['tiled'][0][i] - res['ocean'][0][i]:+.2f}  dLH="
              f"{res['tiled'][1][i] - res['ocean'][1][i]:+.2f} W/m2")

    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short",
                          "HEAD"], capture_output=True, text=True).stdout.strip()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, k, name in ((axes[0], 0, "sensible"), (axes[1], 1, "latent")):
        for law in ("ocean", "tiled"):
            ax.plot(T_ice_sweep, res[law][k], color=OKABE[law], lw=2,
                    label={"ocean": "ocean law (as shipped, #2610)",
                           "tiled": "own ice law (tiled surface)"}[law])
        ax.set_xlabel("ice skin temperature [K]")
        ax.set_ylabel(f"ice-tile {name} heat, up [W m$^{{-2}}$ of ice]")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(
        "#1320 stage 2, MPAS ice tile law, SYNTHETIC: SCVT level-1 mesh "
        f"({nc} cells, mean), {T_AIR:.0f} K air, q {1e3*Q_AIR:.1f} g/kg, {U_WIND:.0f} m/s wind,\nsic 0.5, SST 304 K; "
        f"production turbulence ({tc.scheme}, {sub.surface.bulk_scheme}); "
        f"git {sha}", fontsize=9)
    fig.savefig(out, dpi=120)
    print("wrote", out)
    return T_ice_sweep, res


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:3]))
