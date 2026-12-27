"""Localise the first port-vs-oracle divergence with the traced oracle's snapshots.

    python localize.py TRACED_FIXTURE_DIR BRANCH_MAP VARIANT [--libm-exp] [--input INPUT_NC]

Runs the port on one variant with every local of ``_level`` captured (the
function's source is re-executed with its return extended by ``locals()``),
then compares, level by level top-down, the oracle snapshot variables (stages
1-5 of branch_map.json) with the port's locals of the same name.  Prints the
first (k, cell) where each stage differs and the differing variables there.
CAVEAT: a port local rebound after the snapshot point (e.g. the s* rates
after the section-7 corrections, zvz* replaced by next-level speeds) is
compared at its FINAL value, so only the earliest diverging stage is trusted.
Used 2026-12-14 to find the A/(B/C) reassociation (stage 1, zzag).
"""
import inspect
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_port as cp  # noqa: E402

# oracle snapshot name -> port local name (stage-specific where the port renames)
ALIAS = {"zpkr(iv)": "zpkr", "zpks(iv)": "zpks", "zpkg(iv)": "zpkg", "zpki(iv)": "zpki",
         "zvzr(iv)": "zvzr", "zvzs(iv)": "zvzs", "zvzg(iv)": "zvzg", "zvzi(iv)": "zvzi",
         "zprvr(iv)": "zprvr", "zprvs(iv)": "zprvs", "zprvg(iv)": "zprvg", "zprvi(iv)": "zprvi",
         "dist_cldtop(iv)": "dist", "zlhv(iv)": "zlhv", "zlhs(iv)": "zlhs",
         "t(iv,k)": "out_t", "qv(iv,k)": "out_qv", "qc(iv,k)": "out_qc"}


def capture_level():
    src = textwrap.dedent(inspect.getsource(ig._level))
    src = src.replace("    return new, out\n",
                      "    loc = {k: v for k, v in locals().items() if isinstance(v, jax.Array) and k not in ('c', 'x', 'carry')}\n"
                      "    loc.update({'out_' + k: v for k, v in out.items()})\n"
                      "    return new, dict(out, dbg=loc)\n")
    ns = dict(vars(ig))
    exec(compile(src, "<_level_dbg>", "exec"), ns)
    ig._level = ns["_level"]


def main():
    tdir, bmap, variant = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), sys.argv[3]
    if "--libm-exp" in sys.argv:
        ig._exp = cp.glibc_exp_hook()
    capture_level()
    meta = json.loads((tdir / "meta.json").read_text())[variant]
    z = np.load(tdir / f"{variant}.npz")
    arrays = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    if not arrays:  # icon_input_graupel_2: inputs not banked, rebuilt from the driver input file
        arrays = cp.orc.driver_arrays(cp.orc.read_driver_input(sys.argv[sys.argv.index("--input") + 1]))
    init, opts = meta["init"], meta["opts"]
    coefs = ig.icon_graupel_coefficients(cp.config_of(init))
    # call the column kernel directly to get the per-level locals
    i0, i1, k0 = opts["ivstart"] - 1, opts["ivend"], opts["kstart"] - 1
    c = {k: jnp.asarray(v) for k, v in coefs.items()}
    c.update(zdt=jnp.asarray(opts["zdt"]), qi0=jnp.asarray(opts["qi0"]), qc0=jnp.asarray(opts["qc0"]))
    c["zdtr"] = 1.0 / c["zdt"]
    c["z_heat_cap_r"] = c["cvdr"] if opts["l_cv"] else c["cpdr"]
    o = dict(lvariable_lh=opts["ithermo_water"] != 0, lvariable_rain_n0=bool(init["lvariable_rain_n0"]),
             use3dcdnc=bool(opts["use3dcdnc"]), ldass_lhn=bool(opts["ldass_lhn"]))
    col = {k: jnp.asarray(arrays[k][i0:i1, k0:]) for k in ("t", "p", "rho", "dz", "qv", "qc", "qi", "qr",
                                                          "qs", "qg", "zninc", "qnc3d", "qrsflux")}
    col["qnc"] = jnp.broadcast_to(jnp.asarray(arrays["qnc"][i0:i1, None]), col["t"].shape)
    run = jax.jit(lambda c, col: jax.vmap(lambda cl: ig._column(c, o, cl))(col))
    dbg = {k: np.asarray(v) for k, v in run(c, col)["dbg"].items()}
    snaps = z["trace_snaps"]  # (max_var, max_stage, nvec, ke)
    nk = col["t"].shape[1]
    for st, s in sorted(bmap["snaps"].items(), key=lambda kv: int(kv[0])):
        first = None
        for k in range(nk):
            bad = {}
            for j, name in enumerate(s["vars"]):
                pn = ALIAS.get(name, name)
                if pn not in dbg:
                    continue
                a = dbg[pn][:, k]
                b = snaps[j, int(st) - 1, i0:i1, k0 + k]
                ne = np.flatnonzero(a.view(np.int64) != b.view(np.int64))
                if ne.size:
                    bad[pn] = ne
            if bad:
                first = (k, bad)
                break
        if first is None:
            print(f"RESULT stage {st} ({s['position']} line {s['line']}): all compared vars bitwise "
                  f"(not compared: {[n for n in s['vars'] if ALIAS.get(n, n) not in dbg]})")
            continue
        k, bad = first
        cells = sorted(set(np.concatenate(list(bad.values())).tolist()))[:3]
        print(f"RESULT stage {st} ({s['position']} line {s['line']}): first divergence at level {k0 + k}, "
              f"vars {sorted(bad)} ({len(cells)}+ cells)")
        for iv in cells:
            for j, name in enumerate(s["vars"]):
                pn = ALIAS.get(name, name)
                if pn in bad and iv in bad[pn]:
                    print(f"    cell {i0 + iv} {pn}: port {dbg[pn][iv, k]!r} oracle {snaps[j, int(st) - 1, i0 + iv, k0 + k]!r}")
            print(f"    cell {i0 + iv} inputs: " + ", ".join(f"{q}={arrays[q][i0 + iv, k0 + k]!r}" for q in
                  ("t", "p", "rho", "qv", "qc", "qi", "qr", "qs", "qg", "dz")))


if __name__ == "__main__":
    main()
