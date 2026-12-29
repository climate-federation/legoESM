"""Two measurements of ICON TMX on the ICON-NH lane (numbers in RULES.md). From the repo root, x64:

    python probe_lane.py energy                     # budget in the lane's energy c_vd T + L_v q_v + g z + K
    python probe_lane.py cold <turbulence> <dt>     # 230 K air, 10 m/s, analytical SST: does T_low overshoot?
"""
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, "tests/atmosphere/nonhydrostatic/unit")
if sys.argv[1] == "energy":
    import test_icon_nh_tmx as t
    from legoesm import constants as c
    case = t.case._get_wrapped_function()()
    g, m, nat, sfc = case
    area, mz = np.asarray(g.cell_area), np.asarray(m.z_mc)

    def E(n):
        T = np.asarray(n.theta_v * n.exner / t.tv_factor(n.tracers, t.NAMES))
        k = np.asarray(t.cell_kinetic_energy_h(n.vn, g) + t.cell_kinetic_energy_w(n.w))
        return float((area[:, None] * np.asarray(n.rho * m.ddqz_z_full)
                      * (c.c_vd * T + c.L_v * np.asarray(n.tracers[:, :, 0]) + c.g * mz + k)).sum())
    T0 = np.asarray(nat.theta_v * nat.exner / t.tv_factor(nat.tracers, t.NAMES))[:, -1]
    for name, s in (("evap", sfc), ("no evap", sfc._replace(evap=0 * sfc.evap)),
                    ("no flux", type(sfc)(*(0 * x for x in sfc)))):
        for cn, cfg in (("default", t.DEFAULT), ("exact", t.EXACT)):
            new = t._step(case, cfg, sfc=s)
            want = float((area * (np.asarray(s.shflx) + np.asarray(s.evap) * (c.L_v + c.c_vd * T0 + c.g * mz[:, -1]))).sum())
            r = (E(new) - E(nat)) / t.DT - want
            sh, evap = (float((area * np.asarray(x)).sum() / area.sum()) for x in (s.shflx, s.evap))
            print(f"{name:8s} {cn:8s} lane energy residual {r / area.sum():+.4f} W/m2; "
                  f"mean sh {sh:.2f}, mean L_v E {c.L_v * evap:.2f}")
else:
    import test_icon_nh_driver_lane as t
    import jax.numpy as jnp
    turb, dt = sys.argv[2], float(sys.argv[3])
    drv = t._driver(pathlib.Path(tempfile.mkdtemp()), microphysics="kessler", turbulence=turb, dt=dt, T_init=230.0,
                    days=12 * dt / 86400.0)
    col, g = drv.model, drv.model.grid
    nat = drv.state.native
    east = np.cross([0.0, 0.0, 10.0], np.asarray(g.edge_xyz))
    drv.state = col._view(nat._replace(vn=nat.vn + jnp.sum(g.primal_normal_xyz * east, axis=1)[:, None]))
    print("bottom layer dz", float(col.dyn.metrics.ddqz_z_full[0, -1]))
    orig, log = col.step, []

    def step(*a, **k):
        out = orig(*a, **k)
        log.append(np.asarray(out.T.data)[:, -1])
        return out
    col.step = step
    print(drv.run())
    for i, T in enumerate(log):
        print(f"{turb} dt={dt:.0f} step {i + 1}: T_low {T.min():.1f} .. {T.max():.1f} K (SST 273..303)")
