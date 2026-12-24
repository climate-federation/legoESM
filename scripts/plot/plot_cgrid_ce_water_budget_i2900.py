"""Issue #2900 item 1: water vs air mass drift on the _future lat-lon
C-grid compressible-Euler step (no tracer transport).

Run on the pre-fix code it integrates a divergent-flow test case with water
tracers and writes the relative drift of (total) air mass sum(J rho dV) and water
mass sum(J rho q dV) per step; with the fix the step refuses water-carrying
states, which the script records.  Usage: python <this> OUT_PREFIX [label]
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere._future import compressible_euler_latlon_cgrid as cg
from legoesm.atmosphere.dynamics.gcm import compressible_euler as ce
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate

N_STEPS, DT = 40, 2.0


def run(moist):
    grid = create_latlon_grid(n_lat=12, n_lon=24)
    hc = create_height_coordinate(n_levels=8, H=30000.0)
    tm = compute_terrain_metric(jnp.zeros((12, 24)), hc)
    lon = np.linspace(0, 2 * np.pi, 25)
    u = jnp.asarray(5.0 * np.sin(lon)[None, :, None] * np.ones((12, 25, 8)))  # divergent
    # NON-uniform vapour: a uniform q stays proportional to air mass, so a
    # frozen tracer would hide the missing transport whenever air mass is
    # conserved (codex r1)
    lon_c = 0.5 * (lon[:-1] + lon[1:])
    qv = jnp.asarray(8e-3 * (1.0 + 0.5 * np.cos(lon_c))[None, :, None] * np.ones((12, 24, 8)))
    st = cg.CGridLatLonNonHydrostaticState(
        u=u, v=jnp.zeros((13, 24, 8)), w=jnp.zeros((12, 24, 9)),
        theta_prime=jnp.zeros((12, 24, 8)), rho_prime=jnp.zeros((12, 24, 8)),
        phis=jnp.zeros((12, 24)), tracers={"q_v": qv})
    cfg = cg.CGridLatLonCompressibleEulerConfig(
        euler=ce.CompressibleEulerConfig(moist_buoyancy=moist))
    dV = (tm.jacobian[..., None] * grid.area[..., None]
          * (hc.z_half[:-1] - hc.z_half[1:])[None, None, :])
    step = jax.jit(lambda s: cg.cgrid_latlon_nh_step(s, grid, hc, tm, DT, cfg))
    dry, wat = [], []
    try:
        for _ in range(N_STEPS + 1):
            rho = hc.rho_ref + st.rho_prime
            dry.append(float(jnp.sum(rho * dV)))
            wat.append(float(jnp.sum(rho * st.tracers["q_v"] * dV)))
            st = step(st)
    except ValueError as e:
        if "would not be conserved" not in str(e):
            raise
        return {"refused": str(e)}
    d, q = np.array(dry), np.array(wat)
    return {"air_rel": list(d / d[0] - 1), "water_rel": list(q / q[0] - 1)}


if __name__ == "__main__":
    out = sys.argv[1]
    from legoesm.io.git_provenance import git_provenance
    gp = git_provenance(cg.__file__)   # the code actually imported
    sha = gp.commit + ("-dirty" if gp.dirty else "")
    res = {"sha": sha, "x64": bool(jax.config.jax_enable_x64), "n_steps": N_STEPS,
           "dt": DT, "moist_on": run(True), "moist_off": run(False)}
    json.dump(res, open(out + ".json", "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else
                          {kk: (vv[-1] if isinstance(vv, list) else vv) for kk, vv in v.items()})
                      for k, v in res.items()}))
    if len(sys.argv) > 2:  # plot: argv[2] = pre-fix json
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pre = json.load(open(sys.argv[2]))
        t = np.arange(N_STEPS + 1) * DT
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(t, np.array(pre["moist_on"]["water_rel"]) * 100, color="#D55E00",
                label="before fix: water mass, moist buoyancy on")
        ax.plot(t, np.array(pre["moist_off"]["water_rel"]) * 100, color="#E69F00", ls="--",
                label="before fix: water mass, water passive")
        ax.plot(t, np.array(pre["moist_on"]["air_rel"]) * 100, color="#0072B2",
                label="before fix: air mass (total density)")
        ref = res["moist_on"].get("refused")
        if not (ref and res["moist_off"].get("refused")):
            raise SystemExit("post-fix run did not refuse the water-carrying state")
        ax.axhline(0.0, color="#009E73", lw=2,
                   label="after fix: step refuses any water-carrying state (no water change)")
        ax.set_xlabel("model time [s]")
        ax.set_ylabel("relative mass change [%]")
        ax.set_title(f"Lat-lon C-grid CE, synthetic divergent flow, 12x24x8, "
                     f"{N_STEPS} steps of {DT:g} s\n(pre-fix {pre['sha'][:10]}, post-fix {sha[:10]})",
                     fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out + ".png", dpi=130)
