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
surface's ice law: constant-coefficient scheme, fresh saturation), plus the
B2 "ice_most" candidate (fixed ice roughness, SHEBA stability, ice humidity,
and sublimation heat). None of these synthetic comparisons is a realism score.

Usage: plot_mpas_ice_tile_law_1320.py OUT.png [N_SWEEP]
       plot_mpas_ice_tile_law_1320.py --checkpoint CHECKPOINT.npz OUT.png
"""
import hashlib
import json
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

OKABE = {"ocean": "#E69F00", "tiled": "#0072B2", "ice_most": "#009E73"}
U_WIND = 8.0  # m/s, imposed eastward wind
T_AIR = 260.0  # K, isothermal air: the sweep spans stable and unstable ice
Q_AIR = 0.0015  # kg/kg


def production_turbulence_config():
    """Resolve the committed production deck through the AMIP CLI owner."""
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(
        str(ROOT / "config/amip/amip_production.yaml"), parser))
    cfg = build_config_from_args(_postprocess_args(
        parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    return turbulence_config_for(cfg)


def main(out, n_sweep=32):
    jax.config.update("jax_enable_x64", True)
    tc = production_turbulence_config()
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
    for law in ("ocean", "tiled", "ice_most"):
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
        for law in ("ocean", "tiled", "ice_most"):
            ax.plot(T_ice_sweep, res[law][k], color=OKABE[law], lw=2,
                    label={"ocean": "ocean law (as shipped, #2610)",
                           "tiled": "constant ice law (tiled surface)",
                           "ice_most": "candidate ice MOST/SHEBA"}[law])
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
    np.savez(Path(out).with_suffix(".npz"), ice_skin_K=T_ice_sweep,
             **{f"{law}_{name}": v for law, vals in res.items()
                for name, v in zip(("SH", "LH"), vals)})
    Path(out).with_suffix(".json").write_text(json.dumps(dict(
        source_sha=sha,
        tracked_diff_sha256=hashlib.sha256(subprocess.check_output(
            ["git", "-C", str(ROOT), "diff", "HEAD"])).hexdigest(),
        protocol="synthetic 42-cell ice-skin sweep",
        air_K=T_AIR, humidity_kg_kg=Q_AIR, wind_m_s=U_WIND,
        n_cells=nc, n_skin_temperatures=n_sweep,
        turbulence=tc.scheme, ocean_bulk_scheme=sub.surface.bulk_scheme), indent=2))
    plt.close(fig)
    print("wrote", out)
    return T_ice_sweep, res


def checkpoint_main(checkpoint, out):
    """Saved-state sensitivity, with recorded forcing; not an observed score.

    The checkpoint cell order must be global identity because winds are edge
    fields. Ice-area weights are (1 - land fraction) * SIC * cell area.
    No supported nonfinite flux may be silently dropped.
    """
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.forcing.amip import (
        AMIPForcingConfig, load_amip_forcing, get_forcing_at_time)
    from legoesm.grids.factory import create_grid
    from legoesm.grids.topography import load_land_fraction
    from legoesm.grids.vertical import create_hybrid_coordinate

    set_policy(PrecisionPolicy.fp64())
    jax.config.update("jax_enable_x64", True)
    path = Path(checkpoint)
    exp_path = path.parent / "experiment_config.json"
    exp = json.loads(exp_path.read_text())
    if exp["grid"]["grid_type"] != "mpas" or exp["dataset"] != "custom":
        raise ValueError("checkpoint probe requires a custom-forcing MPAS run")
    mesh = create_grid("mpas", resolution=int(exp["grid"]["resolution"]))
    with np.load(path, allow_pickle=False) as z:
        nc, nl = z["T"].shape
        if nc != mesh.nCells or not np.array_equal(
                z["physstate_col_index"], np.arange(nc)):
            raise ValueError("checkpoint is not in global mesh order")
        sigma = create_hybrid_coordinate(nl, z["meta_vgrid"][0],
                                          z["meta_vgrid"][1], dtype=jnp.float64)
        state = held_suarez_init_mpas(mesh, sigma, perturbation_amplitude=0.0)
        state = state._replace(
            T=state.T.replace(data=jnp.asarray(z["T"], dtype=jnp.float64)),
            u=state.u.replace(data=jnp.asarray(z["u"], dtype=jnp.float64)),
            p_s=state.p_s.replace(data=jnp.asarray(z["p_s"], dtype=jnp.float64)),
            phis=state.phis.replace(data=jnp.asarray(z["phis"], dtype=jnp.float64)),
            tracers={"q_v": jnp.asarray(z["trc_q_v"], dtype=jnp.float64),
                     "q_c": jnp.asarray(z["trc_q_c"], dtype=jnp.float64)})
        Ti = jnp.asarray(z["ice_T_skin"], dtype=jnp.float64).reshape(nc)
        day = float(z["day"])
    fc = AMIPForcingConfig(
        dataset="custom", path=exp["forcing_path"], sic_path=exp["sic_path"],
        sst_var=exp["sst_var"], sic_var=exp["sic_var"],
        time_var=exp["time_var"] or "time", lat_var=exp["lat_var"] or "lat",
        lon_var=exp["lon_var"] or "lon", sst_offset=exp["sst_offset"],
        sic_scale=exp["sic_scale"], T_ice=exp["T_ice"])
    loaded = load_amip_forcing(fc, mesh, start_year=exp["start_year"],
                               run_days=exp["days"])
    Tw, sic = get_forcing_at_time(loaded, day)
    Tw, sic = Tw.reshape(nc), sic.reshape(nc)
    fl = load_land_fraction(mesh, exp["land_mask_path"]).reshape(nc)
    weights = np.asarray((1.0 - fl) * sic * mesh.areaCell)
    keep = weights > 0.0
    if not keep.any() or not np.isfinite(weights).all():
        raise ValueError("checkpoint has no finite positive ice area")
    tc = production_turbulence_config()
    sub = getattr(tc, tc.scheme)
    zero = jnp.zeros((nc,))
    forcing = dict(T_sfc=sic * Ti + (1 - sic) * Tw,
        T_sfc_ocean=sic * Ti + (1 - sic) * Tw,
        shflx_land=zero, lhflx_land=zero, evap_land=zero,
        sea_ice_frac=sic, T_sfc_ice=Ti, T_sfc_water=Tw)
    results = {}
    for law in OKABE:
        tcl = tc._replace(**{tc.scheme: sub._replace(
            surface=sub.surface._replace(sea_ice_tile_law=law))})
        fn = _make_mpas_turbulence(tcl, 300.0, f_land=fl)
        output = jax.jit(lambda st, f: fn(st, mesh, sigma, forcing=f))(state, forcing)
        output = output[0] if isinstance(output, tuple) else output
        results[law] = (np.asarray(output.shflx_ice.data),
                        np.asarray(output.lhflx_ice.data))
        if not all(np.isfinite(v[keep]).all() for v in results[law]):
            raise ValueError(f"nonfinite supported ice flux: {law}")
        jax.clear_caches()
    means = {law: [float(np.sum(v[keep] * weights[keep]) / weights[keep].sum())
                   for v in values] for law, values in results.items()}
    provenance = dict(checkpoint=str(path), day=day, n_ice=int(keep.sum()),
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        experiment_sha256=hashlib.sha256(exp_path.read_bytes()).hexdigest(),
        production_deck_sha256=hashlib.sha256(
            (ROOT / "config/amip/amip_production.yaml").read_bytes()).hexdigest(),
        source_sha=subprocess.check_output(["git", "-C", str(ROOT),
            "rev-parse", "HEAD"], text=True).strip(),
        tracked_diff_sha256=hashlib.sha256(subprocess.check_output(
            ["git", "-C", str(ROOT), "diff", "HEAD"])).hexdigest(),
        dtype="float64", JAX_PLATFORMS="cpu", means_W_m2=means,
        interpretation="saved-state sensitivity, not observed-flux validation")
    Path(out).with_suffix(".json").write_text(json.dumps(provenance, indent=2))
    np.savez(Path(out).with_suffix(".npz"), weights=weights, ice_skin_K=np.asarray(Ti),
             air_K=np.asarray(state.T.data[:, -1]),
             **{f"{law}_{name}": v for law, vals in results.items()
                for name, v in zip(("SH", "LH"), vals)})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    labels = ("sensible", "latent")
    for k, ax in enumerate(axes):
        for law, vals in results.items():
            ax.scatter(np.asarray(Ti - state.T.data[:, -1])[keep], vals[k][keep],
                       s=2, alpha=0.3, color=OKABE[law],
                       label=f"{law}: mean {means[law][k]:.2f} W/m²")
        ax.set_xlabel("ice skin minus lowest air temperature [K]")
        ax.set_ylabel(f"ice {labels[k]} heat, up [W/m² ice]")
        ax.legend(markerscale=3, fontsize=8)
    fig.suptitle(f"Real model checkpoint day {day:g}, {keep.sum()} ice cells; "
                 "saved-state sensitivity (no observed-flux verdict)")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(json.dumps(provenance, indent=2))
    return means


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--checkpoint":
        checkpoint_main(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], *(int(a) for a in sys.argv[2:3]))
