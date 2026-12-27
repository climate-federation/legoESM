"""Fixture of CESM2's sea-ice flux law: RUN the compiled CICE 5 routine
``atmo_boundary_layer`` (``build.sh``) on synthetic polar states and store its
inputs and outputs; then store, per state, what our smooth defaults change.

    bash build.sh <CESM_CICE5>/src <cime> /tmp/cice_build
    python make_fixture.py --drv /tmp/cice_build/drv --out tests/core/oracle_fixtures
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

KEYS = ("zlvl", "uatm", "vatm", "potT", "Qa", "rhoa", "Tskin")
OUT = ("ssq", "sen", "lat", "strx", "stry")


def states(n=1000, seed=20261227):
    """Winds 0-20 m/s, skin 225-273.15 K, air minus skin -25 to +15 K, humidity
    40-125 % over ice (deposition included), 930-1040 hPa, height 10-70 m."""
    r = np.random.default_rng(seed)
    w, a = 20.0 * r.random(n) ** 1.5, 2 * np.pi * r.random(n)
    ts, dt = 225.0 + 48.15 * r.random(n), -25.0 + 40.0 * r.random(n)
    near = r.random(n) < 0.3                       # a third close to neutral
    dt = np.where(near, 0.05 * dt, dt)
    z, p, rh = 10 + 60 * r.random(n), 1e2 * (930 + 110 * r.random(n)), 0.4 + 0.85 * r.random(n)
    lab = ["random"] * n
    edge = [("calm", 0.0, 0.0, 250.0, -2.0, 0.8), ("below_floor", 0.2, 0.1, 250.0, -2.0, 0.8),
            ("below_floor_outbreak", 0.3, 0.0, 268.0, -18.0, 0.7),
            ("outbreak_onset", 6.0, 0.0, 263.0, -10.0, 0.8),
            ("outbreak_ramp", 6.0, 0.0, 263.0, -10.05, 0.8),
            ("outbreak_strong", 12.0, -6.0, 271.0, -24.0, 0.7),
            ("cap_stable", 0.6, 0.0, 240.0, 14.0, 0.9), ("cap_unstable", 0.6, 0.0, 268.0, -9.0, 0.7),
            ("neutral_zero", 5.0, 1.0, 260.0, 0.0, 1.0), ("deposition", 7.0, 2.0, 240.0, 6.0, 1.3)]
    for name, u_, v_, t_, d_, h_ in edge:
        lab.append(name)
        w, a = np.append(w, np.hypot(u_, v_)), np.append(a, np.arctan2(v_, u_))
        ts, dt, rh = np.append(ts, t_), np.append(dt, d_), np.append(rh, h_)
        z, p = np.append(z, 60.0), np.append(p, 1.0e5)
    th = ts + dt
    e = 611.2 * np.exp(22.46 * (th - 273.15) / (th - 0.53))  # satcurve-ok: synthetic input humidity only  # const-ok: same
    q = rh * 0.622 * e / p  # const-ok: synthetic input humidity only
    x = dict(zlvl=z, uatm=w * np.cos(a), vatm=w * np.sin(a), potT=th, Qa=q,
             rhoa=p / (287.05 * th), Tskin=ts, p=p)  # const-ok: synthetic input density only
    return x, np.array(lab)


def ours(d, **widths):
    """The model's fluxes in CICE's signs (heat positive down, stress on the ice)."""
    import jax.numpy as jnp
    from legoesm.core.bulk_flux import compute_sam_oceflx_fluxes
    j = {k: jnp.asarray(d[k]) for k in (*(f"in_{k}" for k in KEYS), "oracle_ssq")}
    tx, ty, sh, lh, _ = compute_sam_oceflx_fluxes(
        j["in_uatm"], j["in_vatm"], j["in_potT"], j["in_Qa"], j["in_Tskin"],
        j["oracle_ssq"], j["in_rhoa"], z_bot=j["in_zlvl"], variant="cice", **widths)
    return {"sen": -np.asarray(sh), "lat": -np.asarray(lh), "strx": -np.asarray(tx), "stry": -np.asarray(ty)}


HARD = dict(zeta_cap_width=0.0, neutral_width=0.0, outbreak_width=0.0)


def main():
    import jax
    jax.config.update("jax_enable_x64", True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--drv", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    x, lab = states()
    with tempfile.TemporaryDirectory() as td:
        fin, fout = Path(td) / "in.txt", Path(td) / "out.txt"
        fin.write_text(f"{lab.size}\n" + "".join(
            " ".join(repr(float(x[k][i])) for k in KEYS) + "\n" for i in range(lab.size)))
        log = subprocess.run([a.drv, str(fin), str(fout)], check=True, capture_output=True, text=True).stdout
        assert "ORACLE_OK" in log, log
        o = np.loadtxt(fout, comments="#")
    meta = ("oracle=CESM_CICE5 cice5_cesm2_1_1_20231220 source/ice_atmo.F90 sha1=6abf65be08011dc6c0b0a3c76114833590d4c073; "
            "legoESM's R_d, R_v, c_pv; highfreq=.true. ice at rest, flux_max_iteration=5, flux_convergence=0, "
            "coldair_outbreak_mod=.true.; heat positive down, stress on the ice")
    d = {f"in_{k}": v for k, v in x.items()} | {f"oracle_{k}": o[:, i] for i, k in enumerate(OUT)}
    np.savez_compressed(a.out / "cice_atmo_boundary_layer.npz", labels=lab, meta=np.array(meta), **d)
    soft, hard = ours(d), ours(d, **HARD)
    np.savez_compressed(a.out / "cice_atmo_default_gap.npz", **{k: soft[k] - hard[k] for k in soft})
    for k in hard:
        b = d[f"oracle_{k}"]
        nz = b != 0
        print(k, "hard limit, largest relative error", float((np.abs(hard[k] - b)[nz] / np.abs(b[nz])).max()),
              "| default minus hard, largest", float(np.abs(soft[k] - hard[k]).max()),
              "| states moved", int((soft[k] != hard[k]).sum()), "of", b.size)
    print("FIXTURE_OK")


if __name__ == "__main__":
    main()
