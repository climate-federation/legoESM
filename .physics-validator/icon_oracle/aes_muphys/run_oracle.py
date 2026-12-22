"""ICON AES muphys graupel compiled-oracle harness (run on a compute node via
scripts/cluster/icon_physics/build_run_aes_oracle.sbatch).

Subcommands
  fixtures LIB OUT_DIR [--input INPUT]
      Runs every graupel_run variant (fixtures.py) and, for the sequence-gap
      measurement, ICON's AES saturation adjustment and the full cloud_mig call
      on the base fixture; with --input also graupel_run and cloud_mig on ICON's
      muphys test input (the NWP graupel oracle's reader, same time index).
      Banks inputs before and outputs after each call in OUT_DIR/<name>.npz.
  selfcheck LIB [--input INPUT]
      cloud_mig (one compiled call) vs satad -> graupel -> satad composed from the
      entry points, bitwise.
  compare DIR_A DIR_B
      Bitwise comparison of every output array of every banked call in two runs.
  thermo-fixtures LIB OUT_DIR --input INPUT
      Runs the seven AES thermodynamic helpers on synthetic and real columns.

Every verdict line printed starts with 'RESULT'.  Bitwise = identical bytes.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from legoesm import constants

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as fx  # noqa: E402
import oracle as orc  # noqa: E402

nwp_orc = fx.load_nwp("oracle")   # driver-input reader and calc_dz replica

THERMO_ARGS = {
    "potential_temperature": ("t", "p"),
    "dewpoint_temperature": ("t", "qv", "p"),
    "specific_humidity": ("pvapor", "p"),
    "dqsatdT": ("qs", "t"),
    "dqsatdT_ice": ("qs_ice", "t"),
    "vaporization_energy": ("t",),
    "sublimation_energy": ("t",),
}


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def graupel_arrays(a, qnc_key="qnc"):
    g = {k: a[k] for k in orc.G_ARRAYS if k != "qnc"}
    g["qnc"] = a[qnc_key]
    return g


def input_arrays(path):
    f = nwp_orc.read_driver_input(path)
    n, nlev = f["t"].shape
    a = {k: f[k] for k in ("t", "p", "rho", "qv", "qc", "qi", "qr", "qs", "qg")}
    a["dz"] = nwp_orc.calc_dz(f["z"])
    a["qnc"] = np.full(n, orc.AES_CLOUD_NUM, order="F")
    for k in ("prr_gsp", "pri_gsp", "prs_gsp", "prg_gsp", "pre_gsp"):
        a[k] = np.zeros(n, order="F")
    a["pflx"] = np.zeros((n, nlev), order="F")
    return a


def mig_arrays(a):
    return dict(dz=a["dz"], rho=a["rho"], pf=a["p"], ta=a["t"], qv=a["qv"], qc=a["qc"],
                qi=a["qi"], qr=a["qr"], qs=a["qs"], qg=a["qg"])


def thermo_inputs(inp):
    tmelt = constants.T_freeze  # ICON mo_granules_phys.f90:22, bitwise equal
    temperatures = np.sort(np.r_[np.linspace(180.0, 330.0, 16),
                                 tmelt + np.array([-0.1, 0.0, 0.05, 0.1])])
    grid = np.meshgrid(temperatures, np.geomspace(1.0e3, 1.1e5, 5),
                       np.geomspace(1.0e-6, 3.0e-2, 9), indexing="ij")
    yield "synthetic", dict(zip(("t", "p", "qv"), (a.ravel() for a in grid)))
    real = input_arrays(inp)
    yield "icon_input", {key: real[key] for key in ("t", "p", "qv")}


def thermo_fixture(oracle, inputs):
    # ICON's pressure-based qsat uses specific_humidity(sat_pres_*(T), p)
    # (mo_tmx_surface.f90:697-699).
    pvapor, pvapor_ice = oracle.thermo("saturation_pressures", inputs["t"], nout=2)
    p = inputs["p"]
    arrays = dict(inputs, pvapor=pvapor,
                  qs=oracle.thermo("specific_humidity", pvapor, p),
                  qs_ice=oracle.thermo("specific_humidity", pvapor_ice, p))
    record = {f"in_{key}": value for key, value in arrays.items()}
    for name, keys in THERMO_ARGS.items():
        record[f"out_{name}"] = oracle.thermo(name, *(arrays[key] for key in keys))
    return record


def cmd_thermo_fixtures(lib, out_dir, inp):
    oracle = orc.Oracle(lib)
    # Resolve every entry point before writing either fixture.
    for name in (*THERMO_ARGS, "saturation_pressures"):
        if not hasattr(oracle.lib, f"oracle_{name}"):
            raise RuntimeError(f"The compiled AES oracle is missing oracle_{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, inputs in thermo_inputs(inp):
        record = thermo_fixture(oracle, inputs)
        if any(not np.isfinite(value).all() for value in record.values()):
            raise FloatingPointError(f"Non-finite AES thermodynamic fixture {name}")
        np.savez_compressed(out_dir / f"thermo_helpers_{name}.npz", **record)
        print(f"RESULT thermo_helpers_{name}: {len(THERMO_ARGS)} outputs, {inputs['t'].size} points each")
    return 0


def cmd_fixtures(lib, out_dir, inp):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    arr = fx.synthetic()
    ncol, ke = arr["t"].shape
    base, variants = fx.variants(ncol)
    meta = {}
    for name, over in variants:
        opts = dict(base, **over)
        before, out = o.graupel(graupel_arrays(arr, opts["qnc"]), opts["ivstart"], opts["ivend"],
                                opts["kstart"], opts["dt"], opts["cia"])
        rec = {f"in_{k}": v for k, v in before.items()}
        rec.update({f"out_{k}": v for k, v in out.items()})
        np.savez_compressed(out_dir / f"{name}.npz", **rec)
        meta[name] = opts
    # ICON AES satad, as cloud_mig calls it first (qti = qg + qs + qi), base fixture
    s_in = dict(te=arr["t"], qve=arr["qv"], qce=arr["qc"], qre=arr["qr"],
                qti=arr["qg"] + arr["qs"] + arr["qi"], rho=arr["rho"])
    s_out = o.satad(s_in, 1, ncol, 1, ke)
    np.savez_compressed(out_dir / "satad_base.npz", **{f"in_{k}": v for k, v in s_in.items()},
                        **{f"out_{k}": v for k, v in s_out.items()})
    meta["satad_base"] = dict(ilo=1, iup=ncol, klo=1, kup=ke)
    for name, a, dt in [("cloud_mig_base", arr, 30.0), ("cloud_mig_dt180", arr, 180.0)]:
        m_in = mig_arrays(a)
        out = o.cloud_mig(m_in, 1, ncol, dt, 1.0)
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in m_in.items()},
                            **{f"out_{k}": v for k, v in out.items()})
        meta[name] = dict(jcs=1, jce=ncol, pdtime=dt, cia=1.0)
    if inp:
        a = input_arrays(inp)
        n, nlev = a["t"].shape
        before, out = o.graupel(graupel_arrays(a), 1, n, 1, 30.0, 1.0)
        rec = {f"in_{k}": v for k, v in before.items()}
        rec.update({f"out_{k}": v for k, v in out.items()})
        np.savez_compressed(out_dir / "icon_input.npz", **rec)
        meta["icon_input"] = dict(ivstart=1, ivend=n, kstart=1, dt=30.0, cia=1.0,
                                  sha256={k: sha(v) for k, v in rec.items()})
        m_in = mig_arrays(a)
        out = o.cloud_mig(m_in, 1, n, 30.0, 1.0)
        np.savez_compressed(out_dir / "cloud_mig_icon_input.npz",
                            **{f"in_{k}": v for k, v in m_in.items()},
                            **{f"out_{k}": v for k, v in out.items()})
        meta["cloud_mig_icon_input"] = dict(jcs=1, jce=n, pdtime=30.0, cia=1.0)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    bad = [n for n in meta if any(not np.isfinite(np.load(out_dir / f"{n}.npz")[k]).all()
                                  for k in np.load(out_dir / f"{n}.npz").files if k.startswith("out_"))]
    print(f"RESULT fixtures {out_dir}: {len(meta)} calls banked; non-finite outputs in: {bad or 'none'}")
    return 0


def cmd_selfcheck(lib, inp):
    """Harness self-check: ICON's cloud_mig (compiled, one call) vs the same sequence
    composed in Python from the oracle's satad and graupel entry points, replicating
    mo_cloud_mig.f90:108-235 in its operation order.  Bitwise = the entry points and
    their argument roles are wired as ICON wires them."""
    o = orc.Oracle(lib)
    cases = [("base", fx.synthetic(), 30.0)]
    if inp:
        cases.append(("icon_input", input_arrays(inp), 30.0))
    bad = 0
    for name, a, dt in cases:
        n, ke = a["t"].shape
        ref = o.cloud_mig(mig_arrays(a), 1, n, dt, 1.0)
        s = o.satad(dict(te=a["t"], qve=a["qv"], qce=a["qc"], qre=a["qr"],
                         qti=a["qg"] + a["qs"] + a["qi"], rho=a["rho"]), 1, n, 1, ke)
        g = graupel_arrays(a)
        g.update(t=s["te"], qv=s["qve"], qc=s["qce"])
        g = {k: np.array(v, order="F", copy=True) for k, v in g.items()}
        _, go = o.graupel(g, 1, n, 1, dt, 1.0)
        s2 = o.satad(dict(te=go["t"], qve=go["qv"], qce=go["qc"], qre=go["qr"],
                          qti=go["qg"] + go["qs"] + go["qi"], rho=a["rho"]), 1, n, 1, ke)
        zdtr = 1.0 / dt
        new = dict(ta=s2["te"], qv=s2["qve"], qc=s2["qce"], qi=go["qi"], qr=go["qr"], qs=go["qs"],
                   qg=go["qg"])
        old = dict(ta=a["t"], qv=a["qv"], qc=a["qc"], qi=a["qi"], qr=a["qr"], qs=a["qs"], qg=a["qg"])
        comp = {"tend_ta": (new["ta"] - old["ta"]) * zdtr}
        for q in ("qv", "qc", "qi", "qr", "qs", "qg"):
            # MAX(a, b) of gfortran 8: b where b > a (NaN-free inputs here)
            x, y = (new[q] - old[q]) * zdtr, -old[q] * zdtr
            comp[f"tend_{q}"] = np.where(y > x, y, x)
        comp.update(pr_rain=go["prr_gsp"], pr_ice=go["pri_gsp"], pr_snow=go["prs_gsp"],
                    pr_grpl=go["prg_gsp"], pr_eflx=go["pre_gsp"])
        diff = [k for k in ref if not same(ref[k], comp[k])]
        bad += bool(diff)
        print(f"RESULT selfcheck {name}: cloud_mig vs composed satad->graupel->satad "
              f"{'BITWISE_EQUAL' if not diff else 'DIFFER ' + ','.join(diff)}")
    return 1 if bad else 0


def cmd_compare(a, b):
    bad, n = 0, 0
    names_a, names_b = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not names_a or names_a != names_b:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER or empty")
        return 1
    for fa in sorted(a.glob("*.npz")):
        za, zb = np.load(fa), np.load(b / fa.name)
        ka = {k for k in za.files if k.startswith("out_")}
        if ka != {k for k in zb.files if k.startswith("out_")} or not ka:
            print(f"  {fa.stem}: output key sets differ or empty")
            n += 1
            bad += 1
            continue
        for k in sorted(ka):
            n += 1
            if not same(za[k], zb[k]):
                bad += 1
                print(f"  {fa.stem} {k}: NOT bitwise; max|diff|={np.nanmax(np.abs(za[k] - zb[k])):.3e}")
    print(f"RESULT compare {a.name} vs {b.name}: {n - bad}/{n} output arrays bitwise equal")
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir"); s.add_argument("--input")
    s = sp.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    s = sp.add_parser("selfcheck"); s.add_argument("lib"); s.add_argument("--input")
    s = sp.add_parser("thermo-fixtures"); s.add_argument("lib"); s.add_argument("out_dir")
    s.add_argument("--input", required=True)
    a = ap.parse_args()
    if a.cmd == "selfcheck":
        return cmd_selfcheck(a.lib, a.input)
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir), a.input)
    if a.cmd == "thermo-fixtures":
        return cmd_thermo_fixtures(a.lib, Path(a.out_dir), a.input)
    return cmd_compare(Path(a.a), Path(a.b))


if __name__ == "__main__":
    sys.exit(main())
