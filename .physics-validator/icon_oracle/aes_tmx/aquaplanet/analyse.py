"""Everything the ICON TMX aquaplanet comparison measures, from the files run_arm.py wrote.

    python analyse.py check                     # known-answer checks of the instrument; no run needed
    python analyse.py config RUN RUN ...        # resolved settings that differ between runs
    python analyse.py start RUN RUN ...         # same member = same start; member 2 = member 1 plus the stored field
    python analyse.py same RUN RUN              # the last checkpoint both runs have, compared bit by bit
    python analyse.py verify RUN                # one run: two ways to the same number, signs, files complete
    python analyse.py stability RUN             # time-step limits on the run's grid, levels and last state
    python analyse.py series RUN LAST           # budgets of every step and the plan's gates; the run must reach day LAST
    python analyse.py means RUN FIRST LAST      # means over days FIRST..LAST -> means_FIRST_LAST.npz and a summary

A run is a directory <arm>_m<member>. From the repo root, x64. Units SI unless a name says otherwise.
"""
import json
import pathlib
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import run_arm
from legoesm import constants as c
from legoesm.atmosphere.dynamics.gcm import icon_nh_tmx as lane
from legoesm.atmosphere.dynamics.gcm.icon_nh import ICONNHState
from legoesm.atmosphere.dynamics.gcm.icon_nh_column import ICONColumnModel, ICONPressureCoord, cell_wind
from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import ICONVerticalConfig, build_icon_metrics
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx
from legoesm.atmosphere.physics.turbulence import icon_tmx_horizontal as tmxh
from legoesm.core import operators_icon as op
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.grids.icon_grid import create_icon_grid

BANDS = {"tropics": (-15.0, 15.0), "north": (30.0, 60.0), "south": (-60.0, -30.0)}
LOW_KM = 3.0
DRY_MASS_GATE, WATER_GATE, NEGATIVE_WATER = 1.0e-10, 1.0e-6, -1.0e-15        # plan, plan, vote P9
TMX_RANGE = 1.0e-2                                                           # [K], vote P7
LAT_BINS = 36                                                                # vote P12
MIN_WATER = [f"min_{k}" for k in ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g")]


# ------------------------------------------------------------------ run files
def geometry(level, nlev):
    g = create_icon_grid(level)
    return g, build_icon_metrics(g, ICONVerticalConfig(num_levels=nlev))


def run_geometry(run):
    """The run's own grid and levels, rebuilt and proven the same by the digest its checkpoints carry."""
    s = np.load(run / "start_state.npz")
    n, nlev = s["rho"].shape
    g, m = geometry(round(np.log(n / 20) / np.log(4)), nlev)
    digest = ICONColumnModel.grid_digest(SimpleNamespace(grid=g, dyn=SimpleNamespace(metrics=m)))
    if digest != str(s["grid_digest"]):
        raise RuntimeError(f"{run}: rebuilt grid differs from the run's")
    return g, m, tuple(str(k) for k in s["tracer_names"])


def checkpoint(run, day):
    d = np.load(run / f"checkpoint_day_{day:04d}.npz")
    return ICONNHState(**{k: jnp.asarray(d[f"iconcol_{k}"]) if f"iconcol_{k}" in d.files else None
                          for k in ICONNHState._fields})


def days_of(run, first=1, last=None):
    """The daily files of days first..last (default: all), without a gap; a day starts where the last one ended."""
    have = sorted(int(p.stem[-4:]) for p in run.glob("daily_[0-9][0-9][0-9][0-9].npz"))
    want = list(range(first, (last or max(have, default=0)) + 1))
    if not want or not set(want) <= set(have):
        raise RuntimeError(f"{run}: days {sorted(set(want) - set(have)) or 'none'} are missing")
    files = [np.load(run / f"daily_{d:04d}.npz") for d in want]
    dt = json.loads((run / "runtime.json").read_text())["dt_in_use"]
    if any(int(f["day"]) != d or float(f["dt"]) != dt or len(f["wall"]) * dt != 86400.0 for d, f in zip(want, files)):
        raise RuntimeError(f"{run}: a daily file has another day, time step or number of steps")
    for a, b in zip(files, files[1:]):
        for k in b.files:
            # a new process recomputes the start with other operation order: equal to round-off, not bit by bit
            if k.startswith("start_") and abs(a[k[6:]][-1] - b[k]) > 1e-12 * abs(b[k]):
                raise RuntimeError(f"{run}: day {int(b['day'])} does not start where the day before ended ({k})")
    return files


# ------------------------------------------------------------------ reductions
def zonal(f, g):
    """Area-weighted mean over bins of equal area in sin(latitude): (bin centres [deg], bins x levels)."""
    s, a = np.sin(np.asarray(g.cell_lat)), np.asarray(g.cell_area)
    edges = np.linspace(-1.0, 1.0, LAT_BINS + 1)
    idx = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, LAT_BINS - 1)
    f = np.asarray(f, dtype=np.float64).reshape(len(s), -1)
    out = np.stack([np.average(f[idx == b], axis=0, weights=a[idx == b]) for b in range(LAT_BINS)])
    return np.degrees(np.arcsin(0.5 * (edges[1:] + edges[:-1]))), out


def band_mean(f, g, lo, hi):
    lat = np.degrees(np.asarray(g.cell_lat))
    on = (lat >= lo) & (lat <= hi)
    return np.average(np.asarray(f, dtype=np.float64)[on], axis=0, weights=np.asarray(g.cell_area)[on])


def side_noise(w, c2e2c):
    """Per level, rms over cells of (value minus the mean of the 3 side neighbours) / rms of the value; NaN for no value."""
    w = np.asarray(w)
    rms = np.sqrt((w ** 2).mean(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(rms > 0, np.sqrt(((w - w[np.asarray(c2e2c)].mean(axis=1)) ** 2).mean(axis=0)) / rms, np.nan)


def largest_eigenvalue(apply, shape, n=300):
    """Of a linear operator with a real spectrum of one sign, by power iteration."""
    x = jnp.asarray(np.random.default_rng(0).normal(size=shape))
    f = jax.jit(lambda x: apply(x / jnp.sqrt((x * x).sum())))
    for _ in range(n):
        x = f(x)
    return float(jnp.sqrt((x * x).sum()))


def diffusivity(nat, cfg, g, m, names):
    """TMX's own viscosities of a state, and where its limiters act (half levels inside the column). A limiter
    counts as acting where ICON's unsmoothed form takes the limit: ``louis`` the Louis tail holds the mixing above
    the classic Smagorinsky value, ``off`` that classic value is zero (Ri above Pr), ``length`` the 300 m cap on the
    length scale, ``floor`` the smallest viscosity (cells)."""
    Tv = nat.theta_v * nat.exner
    zero = jnp.zeros_like(nat.rho[:, 0])

    def viscosity(cfg):
        return lane._diagnostics(nat, Tv / lane.tv_factor(nat.tracers, names), Tv, g, m, cfg, 1.0 / m.ddqz_z_half,
                                 zero, zero)[2]
    hard = cfg._replace(**tmx.ICON_TMX_HARD_LIMIT)
    d, sharp, classic = (viscosity(k) for k in (cfg, hard, hard._replace(use_louis=False)))
    uncapped = tmx.mixing_length_sq(m.ddqz_z_half, c.g_icon * (m.z_ifc - m.z_ifc[:, -1:]), g.cell_area,
                                    cfg.smag_constant, 1.0e30)
    capped = tmx.mixing_length_sq(m.ddqz_z_half, c.g_icon * (m.z_ifc - m.z_ifc[:, -1:]), g.cell_area,
                                  cfg.smag_constant, cfg.max_turb_scale)
    inside = np.s_[:, 1:-1]
    return dict(km=d["km_ic"] / d["rho_ic"], kh=d["kh_ic"] / d["rho_ic"], km_ic=d["km_ic"], rho_ic=d["rho_ic"],
                louis=(sharp["km_ic"] > (1.0 + 1.0e-9) * classic["km_ic"])[inside], off=(classic["km_ic"] <= 0.0)[inside],
                length=(uncapped > capped)[inside], floor=0.5 * (sharp["km_ic"][:, :-1] + sharp["km_ic"][:, 1:]) < cfg.km_min)


# ------------------------------------------------------------------ commands
def report(name, ok, text):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}")
    return ok


def check():
    """A state whose integrals are known by hand, reductions with known answers, and controls that must be caught."""
    g, m = geometry(4, 40)
    names, H, rho, T = ("q_v", "q_c", "q_r"), 23500.0, 1.2, 280.0
    q = jnp.broadcast_to(jnp.array([1.0e-2, 1.0e-3, 2.0e-3]), (g.n_cells, 40, 3))
    ones = jnp.ones((g.n_cells, 40))
    east = np.cross([0.0, 0.0, 20.0], np.asarray(g.edge_xyz) / np.linalg.norm(np.asarray(g.edge_xyz), axis=1)[:, None])
    vn = jnp.broadcast_to(jnp.asarray((np.asarray(g.primal_normal_xyz) * east).sum(axis=1))[:, None], (g.n_edges, 40))
    nat = ICONNHState(vn=vn, w=2.0 * jnp.ones((g.n_cells, 41)), rho=rho * ones, exner=ones,
                      theta_v=T * ones * lane.tv_factor(q, names), exner_pr=0 * ones, ddt_w_adv=None, initial=None, tracers=q)
    b = {k: float(v) for k, v in run_arm.budgets(nat, names, g, m)[0].items()}
    column = rho * H
    known = dict(m_dry=column * (1 - 0.013), m_water=column * 0.013, m_q_r=column * 2.0e-3, e_internal=c.c_vd * T * column,
                 e_latent=c.L_v * 0.01 * column,  # latent-ok: reference energy definition
                 e_height=c.g * rho * H * H / 2)
    good = [report("area", abs(float(g.cell_area.sum()) / (4 * np.pi * g.radius ** 2) - 1) < 1e-12, "cells add up to the sphere")]
    good += [report(k, abs(b[k] / v - 1) < 1e-12, f"{b[k]:.10g}, by hand {v:.10g}") for k, v in known.items()]
    ke = column * (20.0 ** 2 / 3 + 2.0)
    good.append(report("e_kinetic", abs(b["e_kinetic"] / ke - 1) < 5e-3, f"{b['e_kinetic']:.7g}, by hand {ke:.7g} (20 m/s rotation, w 2 m/s)"))
    # the same masses through the column physics' pressures, and the dycore's own totals (which know no water)
    from legoesm.atmosphere.dynamics.gcm import icon_nh_column as column_lane
    from legoesm.diagnostics.column_integrals import column_mass_integral
    pc = ICONPressureCoord(None, *column_lane._pressures(nat, m))
    dp = jnp.diff(pc._ph, axis=1)
    water = float((g.cell_area * column_mass_integral(q.sum(axis=2), None, None, dp=dp)).sum() / g.cell_area.sum())
    good.append(report("water two ways", abs(water / b["m_water"] - 1) < 1e-12, f"{water:.10g} from pressure, {b['m_water']:.10g} from density"))
    dry = nat._replace(tracers=0 * q)
    a = {k: float(v) for k, v in run_arm.budgets(dry, names, g, m)[0].items()}
    from legoesm.atmosphere.dynamics.gcm.icon_nh import total_energy
    e = float(total_energy(dry, g, m) / g.cell_area.sum())
    good.append(report("energy two ways", abs((a["e_internal"] + a["e_height"] + a["e_kinetic"]) / e - 1) < 1e-12, f"{e:.10g} from the dycore"))
    # reductions
    lat, z = zonal(np.sin(np.asarray(g.cell_lat)) ** 2, g)
    s = np.linspace(-1, 1, LAT_BINS + 1)
    exact = (s[1:] ** 2 + s[1:] * s[:-1] + s[:-1] ** 2) / 3
    good.append(report("zonal mean", np.abs(z[:, 0] - exact).max() < 0.02, f"sin^2(lat): largest bin error {np.abs(z[:, 0] - exact).max():.4f}"))
    spike = np.zeros((g.n_cells, 1)); spike[7] = 1.0
    good.append(report("noise, one cell", abs(side_noise(spike, g.c2e2c)[0] - np.sqrt(4 / 3)) < 1e-12, "sqrt(4/3)"))
    wave = np.sin(np.asarray(g.cell_lat))[:, None]
    good.append(report("noise, planetary wave", side_noise(wave, g.c2e2c)[0] < 0.05, f"{side_noise(wave, g.c2e2c)[0]:.4f}"))
    good.append(report("noise, no field", np.isnan(side_noise(0 * wave, g.c2e2c)[0]), "NaN"))
    # the largest eigenvalue against a direct one: the Laplacian of the 80-cell grid as a matrix
    g1 = create_icon_grid(1)
    lap = lambda x: -op.divergence(op.normal_gradient(x, g1), g1)            # noqa: E731
    direct = np.abs(np.linalg.eigvals(np.asarray(jax.vmap(lap, 1, 1)(jnp.eye(g1.n_cells))))).max()
    good.append(report("power iteration", abs(largest_eigenvalue(lap, (g1.n_cells,), 3000) / direct - 1) < 1e-3, f"{direct:.5g} 1/m2"))
    # range of the turbulence step: nothing for no change, 1 K for a planted 1 K, the right cell
    T0 = np.full((g.n_cells, 40), T) - 6.5e-3 * np.asarray(m.z_mc)
    T1 = T0.copy(); T1[11, 20] += 25.0
    args = dict(ke_heat=0.0, T_sfc=np.full(g.n_cells, T), z=np.asarray(m.z_mc), c2e2c=np.asarray(g.c2e2c), dry_lapse=c.g_icon / c.c_pd)
    x, y = run_arm.tmx_excess(T0, T0, **args), run_arm.tmx_excess(T0, T1, **args)
    good.append(report("range, no change", all(x[f"tmx_{k}_max"] == 0 for k in "ABC"), "0 K"))
    want = 25.0 - 6.5e-3 * float(m.z_mc[11, 20] - m.z_mc[11, 21])
    good.append(report("range, planted", abs(y["tmx_A_max"] - want) < 1e-9 and (y["tmx_A_cell"], y["tmx_A_level"]) == (11, 20)
                       and y["tmx_A_count"][0] == 1, f"{y['tmx_A_max']:.4f} K, by hand {want:.4f} K"))
    # where TMX's limiters act: warm air above in the south, below in the north. The shear is weak (at most 0.2 m/s
    # over the column): the Louis tail is scaled by 9.8e7 m2 / cell area = 1e-3 here and reaches km_min only in weak shear
    south, z = np.asarray(g.cell_lat)[:, None] < 0, np.asarray(m.z_mc)
    sheared = nat._replace(vn=0.01 * vn * z[0] / H, theta_v=nat.theta_v * jnp.where(south, 1.0 + 1.0e-5 * z, 1.0 - 1.0e-5 * z))
    d = diffusivity(sheared, tmx.IconTmxConfig(), g, m, names)
    low = np.abs(np.asarray(g.cell_lat)) < np.radians(60.0)
    for k in ("louis", "off", "floor"):
        hit = np.asarray(d[k])[low]
        good.append(report(f"limiter {k}", (hit == south[low]).all(), f"acts at {hit[south[low, 0]].mean():.3f} of the stable points, "
                           f"{hit[~south[low, 0]].mean():.3f} of the unstable ones, by hand 1 and 0"))
    print("CHECK", "PASS" if all(good) else "FAIL")
    return all(good)


def config(runs):
    """Every setting that differs between runs: the driver's own record (its settings and the scheme settings it
    handed to the physics) and runtime.json, which holds what that record leaves out."""
    def flat(x, name=""):
        if isinstance(x, dict):
            return {k2: v2 for k, v in x.items() for k2, v2 in flat(v, f"{name}.{k}" if name else k).items()}
        return {name: x}
    records = []
    for r in runs:
        cfg = json.loads((r / "run_manifest.json").read_text())["config"]
        records.append(flat(dict(run=cfg["resolved_config"], physics=cfg["resolved_physics"],
                                 runtime=json.loads((r / "runtime.json").read_text()))))
    print("| setting | " + " | ".join(r.name for r in runs) + " |\n|" + "---|" * (len(runs) + 1))
    keys = set().union(*records)
    prefixes = {k.rsplit(".", i)[0] for k in keys for i in range(1, k.count(".") + 1)}
    blocks = {}                                            # a whole scheme that one run has and another has not
    for k in sorted(keys - prefixes):
        values = [rec.get(k, "absent") for rec in records]
        present = [v for v in values if v != "absent"]
        block = next((p for p in (k.rsplit(".", i)[0] for i in range(1, k.count(".") + 1)) if p in keys), None)
        if block and all(v == present[0] for v in present):
            blocks.setdefault(block, [0, ["absent" if v == "absent" else "set" for v in values]])[0] += 1
        elif any(v != values[0] for v in values):
            print(f"| {k} | " + " | ".join(str(v) for v in values) + " |")
    for k, (n, values) in blocks.items():
        print(f"| {k}: {n} more settings, equal where set | " + " | ".join(values) + " |")
    return True


def start(runs):
    s = {r.name: np.load(r / "start_state.npz") for r in runs}
    good = []
    for member in "12":
        same = [r.name for r in runs if r.name.endswith("m" + member)]
        for other in same[1:]:
            a, b = s[same[0]], s[other]
            good.append(report(f"{same[0]} = {other}", sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files),
                               f"{len(a.files)} arrays compared bit by bit"))
    for r in runs:
        twin = r.name[:-1] + "1"
        if r.name.endswith("m2") and twin in s:
            a, b = s[twin], s[r.name]
            names = tuple(str(k) for k in a["tracer_names"])
            T = [np.asarray(x["theta_v"] * x["exner"] / lane.tv_factor(jnp.asarray(x["tracers"]), names)) for x in (a, b)]
            moved = [k for k in a.files if a[k].dtype.kind == "f" and not np.array_equal(a[k], b[k])]
            good.append(report(f"{r.name} - {twin}", np.abs(T[1] - T[0] - b["field"]).max() < 1e-10
                               and set(moved) == {"field", "exner", "theta_v", "exner_pr"},
                               f"temperature differs by the stored field (std {b['field'].std():.4f} K) to {np.abs(T[1] - T[0] - b['field']).max():.1e} K; changed: {moved}"))
    print("START", "PASS" if good and all(good) else "FAIL")
    return all(good)


def same(runs):
    """Two runs that must be one: with and without the recorder, or one piece and several links."""
    a, b = runs
    day = max({p.name for p in a.glob("checkpoint_day_*.npz")} & {p.name for p in b.glob("checkpoint_day_*.npz")})
    x, y = np.load(a / day), np.load(b / day)
    keys = sorted(set(x.files) | set(y.files))
    off = {k: "absent" if k not in x.files or k not in y.files else f"{np.abs(x[k] - y[k]).max():.2e}" if x[k].dtype.kind == "f" else "differs"
           for k in keys if k not in x.files or k not in y.files or not np.array_equal(x[k], y[k])}
    return report(f"{a} = {b}, {day}", not off, f"{len(keys)} arrays, different: {off or 'none'}")


def closure(files):
    """Series over all steps: water residual [kg m-2, since the start] and energy residual [W m-2, per step].

    The energy expectation is the same for every arm: what physically crosses the top and the surface. What a form
    of TMX leaves out by design (ICON's fixed air mass, its latent heat constant) is part of the residual. The
    stress has no term: the surface is at rest, so the kinetic energy that drag takes stays in the air as heat."""
    dt = float(files[0]["dt"])
    v = {k: np.concatenate([f[k] for f in files]) for k in files[0].files if files[0][k].ndim and not k.startswith("mean_")}
    first = {k[6:]: float(files[0][k]) for k in files[0].files if k.startswith("start_")}
    water = v["m_water"] - first["m_water"] - np.cumsum(dt * (v["evap_sfc"] - v["precip"]))
    parts = ("e_internal", "e_latent", "e_height", "e_kinetic")
    energy = sum(v[k] for k in parts)
    gain = np.diff(energy, prepend=sum(first[k] for k in parts)) / dt
    top = v["sw_down_toa"] - v["sw_up_toa"] - v["lw_up_toa"]
    surface = v["shflx_sfc"] + v["lhflx_sfc"] - v["sw_net_sfc"] - v["lw_net_sfc"]
    into = top + surface + v["h_evap"] - v["h_rain"] - v["rad_absorbed_above_top"]
    return v, first, dict(dt=dt, water=water, energy=energy, gain=gain, top=top, surface=surface, into=into, residual=gain - into)


def series(run, last):
    files = days_of(run, 1, last)
    v, first, b = closure(files)
    n = len(files[0]["wall"])
    dry = v["m_dry"] / first["m_dry"] - 1.0

    def day(x):
        return x.reshape(-1, n).mean(axis=1)
    print("day | dry mass rel | water kg/m2 | water residual rel | energy change | expected | residual W/m2 | top net | SH | LH | rain mm/d | T_min | T_max | vn_max | w_max")
    for d in range(len(files)):
        e = (d + 1) * n - 1
        print(f"{d + 1:3d} | {dry[e]:+.3e} | {v['m_water'][e]:8.4f} | {b['water'][e] / v['m_water'][e]:+.2e} | {day(b['gain'])[d]:+9.3f} | {day(b['into'])[d]:+9.3f} | "
              f"{day(b['residual'])[d]:+8.3f} | {day(b['top'])[d]:+8.2f} | {day(v['shflx_sfc'])[d]:7.2f} | {day(v['lhflx_sfc'])[d]:7.2f} | "
              f"{86400 * day(v['precip'])[d]:6.3f} | {v['T_min'][e]:.2f} | {v['T_max'][e]:.2f} | {v['vn_max'][e]:.2f} | {v['w_max'][e]:.4f}")
    finite = all(np.isfinite(x).all() for x in v.values()) and all(np.isfinite(f[k]).all() for f in files for k in f.files if k.startswith("mean_"))
    good = [report("GATE finite", finite, f"{len(files)} days, {len(dry)} steps")]
    good.append(report("GATE dry mass", np.abs(dry).max() < DRY_MASS_GATE, f"largest relative change {np.abs(dry).max():.3e} (gate {DRY_MASS_GATE:.0e})"))
    if (json.loads((run / "runtime.json").read_text())["tmx"] or {}).get("icon_exact"):
        left = v["m_dry"] - first["m_dry"] + np.cumsum(b["dt"] * v["evap_sfc"])
        print(f"     ICON's form keeps the air mass, so evaporation pushes out dry air and this gate is missed by design; "
              f"the rest is {np.abs(left / first['m_dry']).max():.3e}")
    rel = np.abs(b["water"] / v["m_water"]).max()
    good.append(report("GATE water budget", rel < WATER_GATE, f"largest residual / water in the air {rel:.3e} (gate {WATER_GATE:.0e})"))
    lows = {k: float(v[k].min()) for k in MIN_WATER if k in v}
    good.append(report("GATE negative water", min(lows.values()) >= NEGATIVE_WATER, f"minima {lows} (gate {NEGATIVE_WATER:.0e})"))
    if "tmx_A_max" in v:
        # B is the gate (vote P6, second round 3 of 3). A is the plan's wording taken literally: it is left by right physics, because air
        # that is mixed down warms by g/c_p. C is the exact bound of an implicit solve, which reaches the whole column.
        for kind, text in (("A", "temperature, neighbours"), ("B", "height-corrected, neighbours"), ("C", "height-corrected, columns")):
            x = v[f"tmx_{kind}_max"]
            i = int(x.argmax())
            told = (f"largest excess {x[i]:.3e} K at step {i + 1} cell {v[f'tmx_{kind}_cell'][i]} level {v[f'tmx_{kind}_level'][i]}; steps with an "
                    f"excess above 1e-6 / 1e-2 K: {(v[f'tmx_{kind}_count'] > 0).sum(axis=0)}; cell-steps: {v[f'tmx_{kind}_count'].sum(axis=0)}")
            if kind == "B":
                good.append(report("GATE TMX makes no new temperature extreme", x[i] <= TMX_RANGE, f"{text}: {told} (gate {TMX_RANGE} K)"))
            else:
                print(f"     for information, {text}: {told}")
    else:
        print("     TMX step: not in this arm")
    print(f"     seconds per day {[round(float(f['wall'].sum()), 1) for f in files]}; median step {np.median(v['wall']):.3f} s")
    print("GATES", "PASS" if all(good) else "MISSED")
    return all(good)


def verify(run):
    """The same number by independent routes, and signs, on the last day of a run."""
    files = days_of(run)
    f, day = files[-1], len(files)
    g, m, names = run_geometry(run)
    nat = checkpoint(run, day)
    good = []
    again = run_arm.budgets(nat, names, g, m)[0]
    worst = max(abs(float(again[k]) - float(f[k][-1])) / max(abs(float(f[k][-1])), 1e-30) for k in again)
    good.append(report("checkpoint = last recorded step", worst < 1e-12, f"largest relative difference {worst:.1e} over {len(again)} budgets"))
    model = SimpleNamespace(grid=g, dyn=SimpleNamespace(metrics=m), tracer_names=names)
    dry = float(ICONColumnModel.compute_dry_mass(model, SimpleNamespace(native=nat)) / g.cell_area.sum())
    good.append(report("dry mass, model's own", abs(dry / float(f["m_dry"][-1]) - 1) < 1e-13, f"{dry:.9g} kg/m2"))
    t = np.load(run / "timeseries.npz")
    for ours, theirs in (("shflx_sfc", "hfss"), ("lhflx_sfc", "hfls"), ("sw_net_sfc", "sw_net_sfc"), ("lw_net_sfc", "lw_net_sfc"), ("T_min", "T_min"), ("T_max", "T_max")):
        if theirs in t.files:
            good.append(report(f"driver's {theirs}", abs(float(t[theirs][-1]) - float(f[ours][-1])) < 1e-5 * max(1, abs(float(f[ours][-1]))),
                               f"{float(t[theirs][-1]):.6g}, recorded {float(f[ours][-1]):.6g}"))
    v, _, b = closure(files)
    flip = np.abs(b["water"] + 2 * np.cumsum(b["dt"] * v["evap_sfc"])).max() / v["m_water"][-1]
    good.append(report("control: evaporation with the wrong sign", flip > 100 * WATER_GATE, f"water residual would be {flip:.2e}"))
    good.append(report("first step from rest closes the energy budget", abs(b["residual"][0]) < 1.0e-3 * np.abs(b["surface"][0]),
                       f"residual {b['residual'][0]:+.4f} W/m2, surface {b['surface'][0]:+.2f}, top {b['top'][0]:+.2f}, change {b['gain'][0]:+.2f}"))
    area = np.asarray(g.cell_area)
    warm = f["mean_T_sfc"] - f["mean_T"][:, -1]
    good.append(report("sensible heat leaves the warmer side", (area * f["mean_shflx_sfc"] * warm).sum() > 0, "area sum of flux x (surface - air)"))
    good.append(report("sun and heat radiation", f["mean_sw_net_sfc"].min() >= 0 and f["mean_lw_up_toa"].min() > 0 and abs(float(f["sw_down_toa"][-1]) - c.S_0 / 4) < 10,
                       f"sun at the top {float(f['sw_down_toa'][-1]):.2f} W/m2, S0/4 = {c.S_0 / 4:.2f}"))
    good.append(report("rain", f["mean_precip"].min() >= 0, f"mean {86400 * float(f['precip'].mean()):.4f} mm/d"))
    if "mean_taux_sfc" in f.files:
        work = f["mean_taux_sfc"] * f["mean_u"][:, -1] + f["mean_tauy_sfc"] * f["mean_v"][:, -1]
        good.append(report("stress along the wind", (area * work).sum() > 0, "surface gains the momentum the wind loses"))
    else:
        print("     no surface stress in this arm")
    print("VERIFY", "PASS" if all(good) else "FAIL")
    return all(good)


def stability(run):
    """Largest stable step of each explicit part, with the run's grid, levels, settings and last state."""
    g, m, names = run_geometry(run)
    rt = json.loads((run / "runtime.json").read_text())
    dt, nsub = rt["dt_in_use"], rt["dycore"]["ndyn_substeps"]
    files = days_of(run)
    nat = checkpoint(run, len(files))
    u, v = cell_wind(nat.vn, g)
    speed = jnp.sqrt(u ** 2 + v ** 2)
    Tv = float((nat.theta_v * nat.exner).max())
    sound = (c.c_pd / c.c_vd * c.R_d * Tv) ** 0.5
    lam = largest_eigenvalue(lambda x: -op.divergence(op.normal_gradient(x, g), g), (g.n_cells,))
    print(f"state of day {len(files)}; dt {dt} s, {nsub} substeps; smallest cell distance {float(g.dual_edge_length.min()) / 1e3:.0f} km, "
          f"smallest edge {float(g.primal_edge_length.min()) / 1e3:.0f} km; lowest layer {float(m.ddqz_z_full[0, -1]):.1f} m")
    wave = (sound + float(speed.max())) * lam ** 0.5
    print(f"acoustic, sideways: omega {wave:.3e} 1/s at sound {sound:.0f} + wind {float(speed.max()):.1f} m/s; omega dt/{nsub} = {wave * dt / nsub:.3f} of 2; largest dt {2 * nsub / wave:.0f} s")
    courant = float((jnp.abs(nat.w[:, 1:-1]) / m.ddqz_z_half[:, 1:-1]).max())
    print(f"vertical wind: |w| dt/{nsub} / dz = {courant * dt / nsub:.2e} of 1")
    physics = json.loads((run / "run_manifest.json").read_text())["config"]["resolved_physics"]["turbulence"]
    dz, low = float(m.ddqz_z_full[0, -1]), float(speed[:, -1].max())
    if rt["tmx"] is None:
        print("no TMX: the bulk surface exchange is one implicit step (surface_layer.implicit_bulk_surface_fluxes), no limit; no drag")
        return True
    cfg = tmx.IconTmxConfig(**rt["tmx"])
    worst = dict(kh=0.0, k=0.0, vertical=0.0)
    for day in range(1, len(files) + 1):
        s = checkpoint(run, day)
        d = diffusivity(s, cfg, g, m, names)
        ie = tmxh.viscosity_at_vertex_and_edge(cfg, d["km_ic"], g)[1]
        rate = largest_eigenvalue(lambda x: -tmxh.scalar_tendency(cfg, x, ie, s.rho, m.ddqz_z_full, g), s.rho.shape)
        worst["k"], worst["kh"] = max(worst["k"], rate), max(worst["kh"], float(d["kh"].max()))
        worst["vertical"] = max(worst["vertical"], float((d["kh"][:, 1:-1] / m.ddqz_z_half[:, 1:-1] ** 2).max()))
    print(f"sideways TMX mixing, explicit: largest K_h {worst['kh']:.2f} m2/s; rate {worst['k']:.3e} 1/s, dt x rate = {worst['k'] * dt:.2e} of 2; "
          f"the limit needs K_h = {2 / (dt * lam):.1e} m2/s")
    print(f"vertical TMX mixing: solver_type {cfg.solver_type} (2 = implicit tridiagonal), no limit; dt K_h/dz2 = {worst['vertical'] * dt:.2f} (an explicit step would need < 0.5)")
    sl = physics["icon_tmx"]["surface"]
    heat, drag = (sl[k] * low / dz * f for k, f in (("Ch_neutral", c.c_pd / c.c_vd), ("Cd_neutral", 1.0)))
    print(f"surface exchange, explicit, {sl['bulk_scheme']} coefficients {sl['Ch_neutral']} / {sl['Cd_neutral']}: strongest lowest wind {low:.1f} m/s; dt x rate = {heat * dt:.3f} (heat), {drag * dt:.3f} (drag); "
          f"1 = no overshoot, 2 = stable; overshoot only above {dz / (dt * sl['Ch_neutral'] * c.c_pd / c.c_vd):.0f} m/s")
    return True


def means(run, first, last):
    files = days_of(run, first, last)
    g, m, names = run_geometry(run)
    mean = {k[5:]: np.mean([f[k] for f in files], axis=0, dtype=np.float64) for k in files[0].files if k.startswith("mean_")}
    z = np.asarray(m.z_mc)[0] / 1e3
    out = dict(z_km=z, z_half_km=np.asarray(m.z_ifc)[0] / 1e3)
    for k, f in mean.items():
        out["lat"], out[f"zonal_{k}"] = zonal(f, g)
        out[f"global_{k}"] = band_mean(f, g, -90, 90)
        for b, lim in BANDS.items():
            out[f"{b}_{k}"] = band_mean(f, g, *lim)
    j, k = np.unravel_index(np.argmax(out["zonal_u"]), out["zonal_u"].shape)
    cfg = json.loads((run / "runtime.json").read_text())["tmx"]
    noise, square, lows = [], [], {}
    for day in range(first, last + 1):
        nat = checkpoint(run, day)
        noise.append(side_noise(nat.w, g.c2e2c))
        square.append(band_mean(nat.w ** 2, g, -90, 90))
        if cfg is not None:
            d = diffusivity(nat, tmx.IconTmxConfig(**cfg), g, m, names)
            for name in ("km", "kh", "louis", "off", "length", "floor"):
                for b, lim in {"global": (-90, 90), **BANDS}.items():
                    lows.setdefault(f"{b}_{name}", []).append(band_mean(d[name], g, *lim))
    out["w_noise"] = np.mean(noise, axis=0)
    out.update({f"tmx_{k}": np.mean(v, axis=0) for k, v in lows.items()})
    out["w_rms"] = np.sqrt(np.mean(square, axis=0))
    np.savez(run / f"means_{first:04d}_{last:04d}.npz", **out)
    print(f"{run.name}, days {first}-{last}")
    print(f"strongest zonal-mean west wind {out['zonal_u'][j, k]:.2f} m/s at {out['lat'][j]:.0f} deg, {z[k]:.1f} km")
    for b in ("global", *BANDS):
        q, T = out[f"{b}_q_v"], out[f"{b}_T"]
        stress = " no stress" if f"{b}_taux_sfc" not in out else f" stress {out[f'{b}_taux_sfc']:+.4f} {out[f'{b}_tauy_sfc']:+.4f} Pa"
        print(f"{b:8s} SH {out[f'{b}_shflx_sfc']:7.2f} LH {out[f'{b}_lhflx_sfc']:7.2f} W/m2, rain {86400 * out[f'{b}_precip']:.3f} mm/d,{stress}; "
              f"two lowest layers: T {T[-1] - T[-2]:+.3f} K, q_v {1e3 * (q[-1] - q[-2]):+.4f} g/kg")
        low = z <= LOW_KM
        print("         z km " + " ".join(f"{x:8.3f}" for x in z[low]) + "\n         T K  " + " ".join(f"{x:8.2f}" for x in T[low])
              + "\n         q g/kg " + " ".join(f"{1e3 * x:8.3f}" for x in q[low]))
        if cfg is not None:
            print("         K_h m2/s on half levels " + " ".join(f"{x:.3g}" for x in out[f"tmx_{b}_kh"][out["z_half_km"] <= LOW_KM]))
            print("         share of points: " + ", ".join(f"{n} {out[f'tmx_{b}_{n}'].mean():.3f}" for n in ("louis", "off", "length", "floor")))
    print("w noise (2 = checkerboard, 0 = smooth) by half level: " + " ".join(f"{x:.2f}" for x in out["w_noise"]))
    return True


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())            # as --precision fp64: the grid is stored in the policy's precision
    command, args = sys.argv[1], sys.argv[2:]
    if command == "check":
        ok = check()
    elif command in ("config", "start", "same"):
        ok = {"config": config, "start": start, "same": same}[command]([pathlib.Path(a) for a in args])
    else:
        ok = {"verify": verify, "stability": stability, "series": series, "means": means}[command](
            pathlib.Path(args[0]), *map(int, args[1:]))
    sys.exit(0 if ok else 1)
