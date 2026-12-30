"""Fixture for CLM5's snow brightness and grain growth
(tests/land/unit/oracle_fixtures/clm5_snow_optics.npz).

Brightness: snow columns as CESM 2.1 left them in its land restart files, with the
brightness its SNICAR_RT gave them there (``albsnd_hst``, ``albsni_hst``) and what each layer and
the soil beneath absorb (``flx_abs*``): the layers' water,
grain radius, soot and dust, the sun's height and the soil's brightness are in the same
file.  Grain growth: SnowSnicarMod.F90 of CESM 2.1, compiled unmodified with
snow_age_driver.F90 and the stub modules of scripts/validate/clm50_snicar_oracle.F90.

usage: python make_fixture.py --restarts R1.nc R2.nc ... --clm <SnowSnicarMod.F90>
           --tables <dir> --nf-config <nf-config built with FC, default gfortran> --build <empty dir> --out <npz>
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import netCDF4
import numpy as np

HERE = Path(__file__).resolve().parent
OPTICS, AGING = "snicar_optics_5bnd_c090915.nc", "snicar_drdt_bst_fit_60_c070416.nc"
AEROSOLS = ("bcphi", "bcpho", "ocphi", "ocpho", "dst1", "dst2", "dst3", "dst4")
LAYERS, PER_CHOICE, DT = 5, 4, 1800.0
LAND_ICE = (1, 2, 4)            # land units: natural vegetation, crops, ice sheets


def columns_of_restart(path, layers=LAYERS, per_choice=PER_CHOICE):
    """Columns with ``layers`` snow layers in the sun: ``per_choice`` spread evenly over the
    ranks of each of sun height, snow mass, soot, dust and radius of the top layer."""
    with netCDF4.Dataset(path) as r:
        def read(v):
            return np.ma.filled(r[v][:].astype(float), np.nan)
        sno = r["snw_rds"].shape[1]
        k = np.flatnonzero((-read("SNLSNO") == layers) & (read("coszen") > 1e-3)
                           & np.isin(read("cols1d_ityplun"), LAND_ICE))
        lying = slice(sno - layers, sno)
        water = (read("H2OSOI_ICE") + read("H2OSOI_LIQ"))[k][:, :sno][:, lying]
        out = dict(water=water, radius=read("snw_rds")[k][:, lying], mu=read("coszen")[k],
                   ground=read("albsoi")[k],
                   soot=np.stack([read("mss_" + s)[k][:, lying] for s in AEROSOLS], -1) / water[..., None],
                   albedo=np.stack([read("albsnd_hst")[k], read("albsni_hst")[k]], -1),
                   absorbed=np.stack([np.stack([read(f"flx_abs{light}{band}")[k][:, sno - layers:sno + 1]
                                                for light in "di"], 1) for band in "vn"], 1))
    out["soot"][..., 2:4] = 0.0                 # CLM5 leaves organic carbon out (DO_SNO_OC)
    order = (out["mu"], water.sum(1), out["soot"][:, 0, :2].sum(-1), out["soot"][:, 0, 4:].sum(-1),
             out["radius"][:, 0])
    at = np.linspace(0, k.size - 1, per_choice).astype(int)
    take = np.unique(np.concatenate([np.argsort(x, kind="stable")[at] for x in order]))
    return {name: v[take] for name, v in out.items()}


def growth_columns(n=24, layers=4, seed=0):
    """Snow columns over the whole range of the growth table and beyond its ends."""
    rng = np.random.default_rng(seed)
    flat = lambda lo, hi, *shape: rng.uniform(lo, hi, shape)  # noqa: E731
    density, dz, cover = flat(30.0, 600.0, n, layers), 10.0 ** flat(-3.0, 0.0, n, layers), flat(0.05, 1.0, n)
    liquid = flat(0.0, 0.2, n, layers) * (rng.random((n, layers)) < 0.5)
    radius = np.where(rng.random((n, layers)) < 0.2, 54.526, flat(54.526, 1600.0, n, layers))
    return dict(dz=dz, density=density, cover=cover, liquid_share=liquid, radius=radius,
                T=flat(215.0, 273.15, n, layers), dz_ground=flat(0.01, 0.1, n), T_ground=flat(240.0, 280.0, n))  # const-ok: range of drawn test cases


def grown_by_clm5(source, tables, nf_config, build, columns):
    """The radii after one step of :data:`DT`, from the compiled SnowAge_grain."""
    build.mkdir(parents=True, exist_ok=True)
    (build / "shr_assert.h").write_text("".join(f"#define {m}(a, b)\n" for m in (
        "SHR_ASSERT", "SHR_ASSERT_ALL", "SHR_ASSERT_ALL_EXT")))
    stubs = (HERE.parents[1] / "clm50_snicar_oracle.F90").read_text().split("program clm50_snicar_oracle")[0]
    (build / "stubs.F90").write_text(stubs)
    include, libs = (subprocess.check_output([nf_config, f], text=True).split() for f in ("--fflags", "--flibs"))
    prefix = subprocess.check_output([nf_config, "--prefix"], text=True).strip()
    exe = build / "snow_age_driver"
    subprocess.check_call([os.environ.get("FC", "gfortran"), "-O0", "-cpp", "-ffree-line-length-none", "-J", str(build), f"-I{build}",
                           *include, str(build / "stubs.F90"), str(source), str(HERE / "snow_age_driver.F90"),
                           "-o", str(exe), *libs, f"-Wl,-rpath,{prefix}/lib"])
    c = columns
    mass = c["dz"] * c["cover"][:, None] * c["density"]              # per area of the cell
    lines = [str(tables / OPTICS), str(tables / AGING), f"{DT} {len(mass)}"]
    for k in range(len(mass)):
        lines.append(f"{mass.shape[1]} " + " ".join(f"{c[v][k]:.17e}" for v in ("dz_ground", "T_ground", "cover")))
        for j in range(mass.shape[1]):
            liquid = mass[k, j] * c["liquid_share"][k, j]
            lines.append(" ".join(f"{x:.17e}" for x in (
                c["dz"][k, j], mass[k, j] - liquid, liquid, c["T"][k, j], c["radius"][k, j])))
    run = subprocess.run([str(exe)], input="\n".join(lines) + "\n",
                         text=True, capture_output=True, check=True)
    return np.array([[float(x) for x in row.split()] for row in run.stdout.splitlines()])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--restarts", nargs="+", required=True)
    p.add_argument("--clm", type=Path, required=True, help="SnowSnicarMod.F90 of CESM 2.1")
    p.add_argument("--tables", type=Path, required=True, help="folder with CESM's two snow tables")
    p.add_argument("--nf-config", required=True)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    parts = [columns_of_restart(r) for r in a.restarts]
    columns = growth_columns()
    grown = grown_by_clm5(a.clm, a.tables, a.nf_config, a.build, columns)
    np.savez_compressed(a.out, dt=DT, grown=grown,
                        source=f"{[Path(r).name for r in a.restarts]}; SnowSnicarMod.F90 of CESM 2.1",
                        **{f"albedo_{k}": np.concatenate([x[k] for x in parts]) for k in parts[0]},
                        **{f"growth_{k}": v for k, v in columns.items()})
    print(f"wrote {a.out}: {sum(len(x['mu']) for x in parts)} columns of brightness, {grown.shape} radii")


if __name__ == "__main__":
    main()
