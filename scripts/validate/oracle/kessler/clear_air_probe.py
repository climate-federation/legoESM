"""Clear-air condensation of the ESCOMP Kessler saturation adjustment, single cells.

Measures, for ``kessler_step_states`` at a given ``saturation_sharpness`` and at
the hard limit (1e30):

* the condensate one call leaves in a cloud-free, rain-free cell at relative
  humidity ``RH_K`` measured against Kessler's OWN saturation (KW78 2.11, as the
  kernel evaluates it);
* the extra condensate one call leaves in a saturated cell that already holds
  cloud (``RH_K = 1``, several ``q_c``);
* the cloud left after ``N`` repeated calls (state carried, no rain) starting
  cloud-free at ``RH_K < 1`` (the equilibrium residual).

Kessler's saturation ``q_vs`` and the DK83 denominator ``D`` are NOT recomputed
here: at the hard limit a cloud-free cell condenses ``(q_v - q_vs)/D`` exactly
when ``q_v > q_vs``, so two supersaturated hard-limit calls give both (the
relation is linear in ``q_v`` at fixed ``T, p``).  The instrument check prints
the softplus prediction ``q_vs/k * log1p(exp(k x))``, ``x = (q_v - q_vs)/(D
q_vs)``, next to the measured clear-air value; it applies to the main-branch
form only (other forms print their own measured value against it).

Each case is one column of two identical levels (the kernel needs >= 2 levels
for its level spacing; with no rain the levels do not interact), fp64.

usage: JAX_ENABLE_X64=1 python clear_air_probe.py [--sharpness 100] [--dt 1]
           [--calls 2000] [--json out.json]
       JAX_ENABLE_X64=1 python clear_air_probe.py --write-gaps PATH
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import jax.numpy as jnp
import numpy as np

FIXTURE = Path(__file__).resolve().parents[4] / "tests/atmosphere/oracle_fixtures/kessler.npz"
STATES = ("T", "q_v", "q_c", "q_r")
HARD = 1.0e30
CELL_DT = 1.0
TEMPS_K = (280.0, 290.0, 300.0)
P_PA = 9.0e4
RH_CLEAR = (0.5, 0.8, 0.9, 0.94, 0.97, 0.99, 0.999)
QC_SATURATED = (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3)
RH_EQUILIBRIUM = (0.8, 0.9, 0.94, 0.99)
DZ_M = 100.0


def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    return jax, jnp


def _cells(T, qv, qc):
    """Columns of two identical levels from per-case 1-D arrays."""
    _, jnp = _jax()
    from legoesm import constants
    T, qv, qc = (jnp.repeat(jnp.asarray(a, jnp.float64)[:, None], 2, axis=1)
                 for a in (T, qv, qc))
    p = jnp.full_like(T, P_PA)
    rho = p / (constants.R_d * T)
    return T, qv, qc, jnp.zeros_like(T), p, rho, jnp.full_like(T, DZ_M)


def step(T, qv, qc, sharpness, dt, autoconversion_rel_width=None):
    """One Kessler call on single-cell columns; returns (T, q_v, q_c, q_r) of level 1."""
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_step_states
    cfg = KesslerConfig(saturation_sharpness=sharpness)
    if autoconversion_rel_width is not None:
        cfg = cfg._replace(autoconversion_rel_width=autoconversion_rel_width)
    out = kessler_step_states(*_cells(T, qv, qc), dt, cfg)
    return tuple(o[:, 1] for o in out[:4])


def kessler_saturation(T, dt):
    """(q_vs, D) of the kernel at (T, P_PA) from two supersaturated hard-limit calls."""
    _, jnp = _jax()
    T = jnp.asarray(T, jnp.float64)
    q1, q2 = jnp.full_like(T, 0.05), jnp.full_like(T, 0.06)
    zero = jnp.zeros_like(T)
    c1 = step(T, q1, zero, HARD, dt, autoconversion_rel_width=0.0)[2]
    c2 = step(T, q2, zero, HARD, dt, autoconversion_rel_width=0.0)[2]
    D = (q2 - q1) / (c2 - c1)
    return q1 - c1 * D, D


def fixture_inputs(fx, dtype=jnp.float64):
    return [jnp.asarray(fx[k], dtype=dtype) for k in
            ("col_T", "col_q_v", "col_q_c", "col_q_r", "col_p_full",
             "col_rho", "col_dz")]


def fixture_oracle(fx, dt):
    t = f"ora_dt{dt:g}_"
    rho_w = json.loads(str(fx["meta"]))["rho_water"]
    return dict(T=fx[t + "theta"] * fx["ora_in_pk"], q_v=fx[t + "q_v"],
                q_c=fx[t + "q_c"], q_r=fx[t + "q_r"],
                precip=fx[t + "precl_m_s"] * rho_w)


def band_cells(targets, cloud_fraction):
    """Set k*(prod + q_c)/q_vs to targets with q_c = cloud_fraction*q_vs/k."""
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig

    _, jnp = _jax()
    targets = jnp.asarray(targets, dtype=jnp.float64)
    temperature = jnp.full_like(targets, 290.0)
    qvs, denominator = kessler_saturation(temperature, CELL_DT)
    width = qvs / KesslerConfig().saturation_sharpness
    qc = cloud_fraction * width
    qv = qvs + denominator * (targets * width - qc)
    return temperature, qv, qc, width


def default_gaps():
    """Absolute gaps by fixture column and by single-cell band target."""
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_step_states

    _jax()
    with np.load(FIXTURE) as fx:
        inputs = fixture_inputs(fx)
        cfg = KesslerConfig(conserving_sedimentation=False)
        fixture = {}
        for dt in (1200, 300):
            out = kessler_step_states(*inputs, dt, cfg)
            oracle = fixture_oracle(fx, dt)
            fixture[str(dt)] = {}
            for field, actual in zip(STATES + ("precip",), out[:5]):
                gap = np.abs(np.asarray(actual) - oracle[field])
                if field != "precip":
                    gap = gap.max(axis=-1)
                fixture[str(dt)][field] = gap.tolist()

    targets = (0.25, 0.5, 0.75)
    band = {}
    for label, fraction in (("clear", 0.0), ("cloudy", 0.5)):
        temperature, qv, qc, _ = band_cells(targets, fraction)
        default = step(temperature, qv, qc, cfg.saturation_sharpness, CELL_DT)[2]
        hard = step(temperature, qv, qc, HARD, CELL_DT, autoconversion_rel_width=0.0)[2]
        band[label] = dict(zip(map(str, targets), np.abs(default - hard).tolist()))

    temperature = jnp.full((len(targets),), 290.0, dtype=jnp.float64)
    qv, _ = kessler_saturation(temperature, CELL_DT)
    qc = cfg.autoconversion_threshold * (1.0 + jnp.asarray(targets) * cfg.autoconversion_rel_width)
    default = step(temperature, qv, qc, cfg.saturation_sharpness, CELL_DT)
    hard = step(temperature, qv, qc, HARD, CELL_DT, autoconversion_rel_width=0.0)
    autoconversion_band = {
        str(target): {field: float(np.abs(default[i][j] - hard[i][j]))
                      for i, field in enumerate(("q_c", "q_r"), start=2)}
        for j, target in enumerate(targets)
    }
    return {"fixture": fixture, "band": band, "autoconversion_band": autoconversion_band}


def probe(sharpness, dt, calls):
    jax, jnp = _jax()
    res = {"sharpness": sharpness, "dt_s": dt, "p_Pa": P_PA, "calls": calls}
    for T0 in TEMPS_K:
        Tv = jnp.full((1,), T0)
        qvs, D = (float(a[0]) for a in kessler_saturation(Tv, dt))
        row = {"q_vs": qvs, "D": D, "clear": [], "saturated_cloudy": [], "equilibrium": []}
        # clear air: one call, no cloud, no rain
        rh = jnp.asarray(RH_CLEAR)
        T = jnp.full_like(rh, T0)
        zero = jnp.zeros_like(rh)
        for k in (sharpness, HARD):
            qc1 = step(T, rh * qvs, zero, k, dt)[2]
            row["clear"].append([float(v) for v in qc1])
        x = (rh * qvs - qvs) / (D * qvs)
        pred = qvs / sharpness * jnp.log1p(jnp.exp(sharpness * x))
        row["clear"].append([float(v) for v in pred])
        # saturated with cloud: extra condensate beyond the hard limit
        qc0 = jnp.asarray(QC_SATURATED)
        T = jnp.full_like(qc0, T0)
        qv = jnp.full_like(qc0, qvs)
        for k in (sharpness, HARD):
            row["saturated_cloudy"].append([float(v) for v in step(T, qv, qc0, k, dt)[2] - qc0])
        # equilibrium: repeated calls, state carried
        rh = jnp.asarray(RH_EQUILIBRIUM)
        for k in (sharpness, HARD):
            f = jax.jit(lambda T, qv, qc, k=k: step(T, qv, qc, k, dt)[:3])
            st = (jnp.full_like(rh, T0), rh * qvs, jnp.zeros_like(rh))
            for _ in range(calls):
                st = f(*st)
            row["equilibrium"].append({"q_c": [float(v) for v in st[2]],
                                       "dT_K": [float(v) for v in st[0] - T0]})
        res[f"T{T0:g}"] = row
    return res


def report(res):
    k = res["sharpness"]
    print(f"Kessler clear-air probe: sharpness {k:g} vs hard {HARD:g}, p {res['p_Pa']:g} Pa, "
          f"dt {res['dt_s']:g} s, equilibrium after {res['calls']} calls")
    for key, row in res.items():
        if not key.startswith("T"):
            continue
        print(f"== {key} K: q_vs {row['q_vs']:.6e} kg/kg, D {row['D']:.4f}")
        print("  clear air, one call, q_c after [kg/kg]:  "
              "RH_K, smooth, hard, softplus-pred, rel(smooth-pred)")
        for i, rh in enumerate(RH_CLEAR):
            s, h, p = row["clear"][0][i], row["clear"][1][i], row["clear"][2][i]
            rel = abs(s - p) / p if p > 0 else math.nan
            print(f"    {rh:6.3f}  {s:.4e}  {h:.4e}  {p:.4e}  {rel:.1e}")
        print("  saturated, cloudy, one call, dq_c [kg/kg]:  q_c0, smooth, hard")
        for i, qc in enumerate(QC_SATURATED):
            smooth, hard = (row["saturated_cloudy"][j][i] for j in (0, 1))
            print(f"    {qc:.0e}  {smooth:+.4e}  {hard:+.4e}")
        print("  equilibrium from clear air, q_c [kg/kg] / dT [K]:  RH_K0, smooth, hard")
        e_s, e_h = row["equilibrium"]
        for i, rh in enumerate(RH_EQUILIBRIUM):
            print(f"    {rh:5.2f}  {e_s['q_c'][i]:.4e} / {e_s['dT_K'][i]:+.2e}"
                  f"  {e_h['q_c'][i]:.4e} / {e_h['dT_K'][i]:+.2e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sharpness", type=float, default=100.0)
    ap.add_argument("--dt", type=float, default=CELL_DT)
    ap.add_argument("--calls", type=int, default=2000)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--write-gaps", type=Path)
    a = ap.parse_args(argv)
    if a.write_gaps:
        gaps = default_gaps()
        a.write_gaps.write_text(json.dumps(gaps, indent=2) + "\n")
        return gaps
    res = probe(a.sharpness, a.dt, a.calls)
    here = Path(__file__).resolve().parent
    res["git"] = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    res["dirty"] = bool(subprocess.run(["git", "-C", str(here), "status", "--porcelain",
                                        "--untracked-files=no"],
                                       capture_output=True, text=True).stdout.strip())
    report(res)
    print(f"git {res['git']} dirty {res['dirty']}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    main()
