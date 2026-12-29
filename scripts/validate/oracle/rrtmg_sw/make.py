"""Tables and test columns of CAM6's shortwave gas absorption, from CESM 2.1's unchanged RRTMG_SW Fortran.

    python make.py build   <CESM source tree> <build dir>        gfortran as $FC
    python make.py tables  <build dir> <rrtmg-gas-sw-g112.nc>     the package's table file
    python make.py columns <build dir> <in.npz> <out.npz>         test fixture: optical depths, sun per g-point, fluxes

The Fortran reduces 224 g-points to 112 at start-up (rrtmg_sw_init.f90 cmbgb*); the tables are read out after that.  Which
gases belong to which table is transcribed from taumol16 ... taumol29 (rrtmg_sw_taumol.f90); every number comes from the
compiled modules.  One layout for the fourteen bands, solver band order (RRTMG's last band, 820-2600 1/cm, first).
"""
import hashlib
import os
import subprocess
import sys

import numpy as np

NG = {16: 6, 17: 12, 18: 8, 19: 8, 20: 10, 21: 10, 22: 2, 23: 10, 24: 8, 25: 6, 26: 6, 27: 8, 28: 6, 29: 12}
BANDS = [29, *range(16, 29)]                                    # the solver's order
GASES = ("h2o", "co2", "o3", "ch4", "o2")
# key gases below and above 95.6 hPa, side whose reference layer sets the sun
KEYS = {16: (("h2o", "ch4"), ("ch4",), 1), 17: (("h2o", "co2"), ("h2o", "co2"), 1), 18: (("h2o", "ch4"), ("ch4",), 0),
        19: (("h2o", "co2"), ("co2",), 0), 20: (("h2o",), ("h2o",), 0), 21: (("h2o", "co2"), ("h2o", "co2"), 0),
        22: (("h2o", "o2"), ("o2",), 0), 23: (("h2o",), (), 0), 24: (("h2o", "o2"), ("o2",), 0), 25: (("h2o",), (), 0),
        26: ((), (), 0), 27: (("o3",), ("o3",), 1), 28: (("o3", "o2"), ("o3", "o2"), 1), 29: (("h2o",), ("co2",), 1)}
# gases with one absorption coefficient per g-point, below and above
FIXED = {20: (("ch4", "absch4"), ("ch4", "absch4")), 24: (("o3", "abso3a"), ("o3", "abso3b")),
         25: (("o3", "abso3a"), ("o3", "abso3b")), 29: (("co2", "absco2"), ("h2o", "absh2o"))}
FOREIGN_ABOVE = (17, 20, 21)
O2_ADJ, O2_CONT = 1.6, 4.35e-4 / (350.0 * 2.0)                  # taumol22: o2adj, o2cont per unit of O2


def arrays(b):
    """Names and Fortran shapes of the module variables of band ``b``."""
    n, (low, up, _) = NG[b], KEYS[b]
    out = [("absa", (9, 5, 13, n) if len(low) == 2 else (5, 13, n))] if low else []
    out += [("absb", (5, 5, 47, n) if len(up) == 2 else (5, 47, n))] if up else []
    if low and low[0] == "h2o" and b != 25:
        out += [("selfref", (10, n)), ("forref", (4 if b in (17, 20, 21, 29) else 3, n))]
    eta = {17: 5, 28: 5, 18: 9, 19: 9, 21: 9, 22: 9, 24: 9}.get(b)
    out += [("sfluxref", (n, eta) if eta else (n,))]
    out += [(v, (n,)) for v in dict.fromkeys(name for _, name in FIXED.get(b, ()))]
    out += [("rayla", (n, 9)), ("raylb", (n,))] if b == 24 else [("rayl", (n,) if b in (23, 25, 26, 27) else ())]
    out += [("strrat1" if b == 16 else "strrat", ())] if len(low) == 2 else []
    out += [("givfac", ())] if b == 23 else [("scalekur", ())] if b == 27 else []
    return out


def build(src, work):
    rrtmg, util = f"{src}/components/cam/src/physics/rrtmg/aer_src", f"{src}/cime/src/share/util"
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(work, exist_ok=True)
    lines = ["subroutine write_tables(u)", "integer, intent(in) :: u"] + [f"call band{b}(u)" for b in BANDS]
    lines += ["end subroutine write_tables"]
    for b in BANDS:
        level = ", layreffr" if b != 26 else ""
        lines += [f"subroutine band{b}(u)", f"use rrsw_kg{b}", "integer, intent(in) :: u",
                  *(f"write(u) {name}" for name, _ in arrays(b)),
                  f"write(u) real({level[2:]}, r8)" if level else "write(u) 1._r8", f"end subroutine band{b}"]
    open(f"{work}/write_tables.inc", "w").write("\n".join(lines) + "\n")
    text = open(f"{rrtmg}/rrtmg_sw_spcvmc.f90").read().splitlines()
    at = next(i for i, line in enumerate(text) if "ztaur(iplon,:,:))" in line)
    assert text[at + 1].strip() == "enddo"
    text.insert(at + 2, "open(77, file='tau.bin', access='stream', form='unformatted', status='replace')\n"
                        "write(77) colh2o, colmol, ztaug, ztaur, zsflxzen\nclose(77)")
    open(f"{work}/spcvmc.f90", "w").write("\n".join(text) + "\n")
    files = [f"{util}/shr_kind_mod.F90", f"{util}/shr_const_mod.F90", f"{here}/stubs.f90", f"{rrtmg}/parrrsw.f90",
             *(f"{rrtmg}/rrsw_{m}.f90" for m in ("con", "ref", "tbl", "wvn")), *(f"{rrtmg}/rrsw_kg{b}.f90" for b in range(16, 30)),
             *(f"{rrtmg}/rrtmg_sw_{m}.f90" for m in ("cldprmc", "k_g", "reftra", "setcoef", "taumol", "vrtqdr", "init")),
             f"{work}/spcvmc.f90", f"{rrtmg}/rrtmg_sw_rad.f90", f"{here}/driver.f90"]
    fc = os.environ.get("FC", "gfortran")
    subprocess.run([fc, "-O2", "-cpp", "-ffree-line-length-none", "-fno-range-check", "-static-libgfortran",
                    "-static-libgcc", f"-I{work}", *files, "-o", "driver"],
                   cwd=work, check=True)
    digest = hashlib.sha256(b"".join(open(f"{rrtmg}/rrtmg_sw_{m}.f90", "rb").read() for m in ("k_g", "init", "taumol", "setcoef")))
    open(f"{work}/source.txt", "w").write(digest.hexdigest())


def read_tables(work):
    subprocess.run(["./driver", "tables"], cwd=work, check=True)
    raw, at, out = np.fromfile(f"{work}/tables.bin", "f8"), 0, {}
    for b in BANDS:
        out[b] = {}
        for name, shape in [*arrays(b), ("layreffr", ())]:
            size = int(np.prod(shape, dtype=int))
            out[b][name] = raw[at:at + size].reshape(shape, order="F") if shape else float(raw[at])
            at += size
    assert at == raw.size, (at, raw.size)
    return out


def uniform(raw):
    """The fourteen bands in one layout: g-point first, then pressure row, temperature, binary parameter."""
    n = sum(NG.values())
    t = {"k": np.zeros((n, 60, 5, 9)), "self_continuum": np.zeros((n, 10)), "foreign_below": np.zeros((n, 3)),
         "foreign_above": np.zeros((n, 2)), "fixed_below": np.zeros((n, 5)), "fixed_above": np.zeros((n, 5)),
         "rayleigh_below": np.zeros((n, 9)), "rayleigh_above": np.zeros(n), "sun": np.zeros((n, 9)),
         "key_below": np.zeros((14, 2), int), "key_above": np.zeros((14, 2), int), "ratio_below": np.zeros(14),
         "ratio_above": np.zeros(14), "sun_above": np.zeros(14, int), "sun_level": np.zeros(14)}
    start = 0
    for i, b in enumerate(BANDS):
        r, (low, up, side) = raw[b], KEYS[b]
        g = slice(start, start + NG[b])
        start += NG[b]
        ratio = r.get("strrat", r.get("strrat1", 0.0)) * (O2_ADJ if b == 22 else 1.0)
        for where, keys in (("below", low), ("above", up)):
            index = [GASES.index(x) for x in keys] or [0]
            t[f"key_{where}"][i] = index if len(index) == 2 else index * 2
            t[f"ratio_{where}"][i] = ratio if len(keys) == 2 else 0.0
        if low:
            a = np.moveaxis(r["absa"], -1, 0) * r.get("givfac", 1.0)                 # (g, [eta,] T, p)
            t["k"][g, :13] = np.moveaxis(a, 1, -1).swapaxes(1, 2) if len(low) == 2 else a.swapaxes(1, 2)[..., None]
        if up:
            a = np.moveaxis(r["absb"], -1, 0) * (O2_ADJ if b == 22 else 1.0)
            if len(up) == 2:
                a = np.moveaxis(a, 1, -1).swapaxes(1, 2)                             # five points of the binary parameter
                t["k"][g, 13:] = a[..., np.minimum(np.arange(9), 4)]
            else:
                t["k"][g, 13:] = a.swapaxes(1, 2)[..., None]
        if "selfref" in r:
            t["self_continuum"][g], t["foreign_below"][g] = r["selfref"].T, r["forref"].T[:, :3]
        if b in FOREIGN_ABOVE:
            t["foreign_above"][g] = r["forref"].T[:, 2:]
        for where, item in zip(("below", "above"), FIXED.get(b, ())):
            t[f"fixed_{where}"][g, GASES.index(item[0])] = r[item[1]]
        if b == 22:
            t["fixed_below"][g, 4] = t["fixed_above"][g, 4] = O2_CONT
        t["rayleigh_below"][g] = r["rayla"] if b == 24 else np.reshape(r["rayl"], (-1, 1))
        t["rayleigh_above"][g] = r["raylb"] if b == 24 else r["rayl"]
        sun = r["sfluxref"] * r.get("scalekur", 1.0)
        t["sun"][g] = sun[:, None] if sun.ndim == 1 else sun[:, np.minimum(np.arange(9), sun.shape[1] - 1)]
        t["sun_above"][i], t["sun_level"][i] = side, r["layreffr"]
    return t


def tables(work, path):
    import netCDF4
    t, ends = uniform(read_tables(work)), np.cumsum([NG[b] for b in BANDS])
    edges = [2600, 3250, 4000, 4650, 5150, 6150, 7700, 8050, 12850, 16000, 22650, 29000, 38000, 50000]
    dims = {"gpt": 112, "bnd": 14, "pair": 2, "pressure": 60, "temperature": 5, "binary": 9, "self": 10, "foreign3": 3, "gas": 5}
    names = {"k": ("gpt", "pressure", "temperature", "binary"), "self_continuum": ("gpt", "self"), "foreign_below": ("gpt", "foreign3"),
             "foreign_above": ("gpt", "pair"), "fixed_below": ("gpt", "gas"), "fixed_above": ("gpt", "gas"),
             "rayleigh_below": ("gpt", "binary"), "rayleigh_above": ("gpt",), "sun": ("gpt", "binary"),
             "key_below": ("bnd", "pair"), "key_above": ("bnd", "pair"), "ratio_below": ("bnd",), "ratio_above": ("bnd",),
             "sun_above": ("bnd",), "sun_level": ("bnd",)}
    with netCDF4.Dataset(path, "w") as d:
        d.title = "Shortwave gas optics of CAM6 (RRTMG_SW, 112 g-points)"
        d.source = ("CESM 2.1 components/cam/src/physics/rrtmg/aer_src after rrtmg_sw_ini; "
                    "scripts/validate/oracle/rrtmg_sw/make.py")
        d.source_sha256 = open(f"{work}/source.txt").read()
        d.copyright = ("Copyright 2002-2007, Atmospheric & Environmental Research, Inc. (AER). This software may be used, copied, or "
                       "redistributed as long as it is not sold and this copyright notice is reproduced on each copy made. This model "
                       "is provided as is without any express or implied warranties.")
        d.gases = " ".join(GASES)
        for name, size in dims.items():
            d.createDimension(name, size)
        for name, axes in names.items():
            v = d.createVariable(f"rrtmg_{name}", "i4" if t[name].dtype.kind == "i" else "f8", axes, zlib=True, shuffle=True)
            v[:] = t[name]
        d.createVariable("bnd_limits_gpt", "i4", ("bnd", "pair"))[:] = np.stack([np.r_[1, ends[:-1] + 1], ends], 1)
        d.createVariable("bnd_limits_wavenumber", "f8", ("bnd", "pair"))[:] = np.stack([np.r_[820, edges[:-1]], edges], 1)
        d.createVariable("solar_source_quiet", "f8", ("gpt",))[:] = t["sun"][:, 4]


def columns(work, source, path):
    """``in.npz`` as the Fortran takes it, surface first: play, plev [hPa], tlay, tlev, h2o, o3 (ncol, nlay), gases
    (co2, ch4, n2o, o2), albedo (ncol, 4: visible beam, visible diffuse, near-infrared beam, diffuse), mu, band_sun (14).

    Run twice: gases alone, then with particles in every layer and two overcast cloud decks (five layers) of random properties
    (haze: tau, w, g; cloud: tau, w, g, forward fraction; band 16 first)."""
    x = {k: np.asarray(v, "f8") for k, v in np.load(source).items()}
    n, k = x["play"].shape
    rng, shape = np.random.default_rng(0), (14, n, k)
    haze = np.stack([0.02 * rng.lognormal(0.0, 1.0, shape), rng.uniform(0.7, 1.0, shape), rng.uniform(0.3, 0.9, shape)])
    g = rng.uniform(0.3, 0.9, shape)
    cloud = np.stack([rng.lognormal(0.0, 1.0, shape), rng.uniform(0.6, 1.0, shape), g, g**2 + rng.uniform(0.0, 0.5, shape) * (g - g**2)])
    haze[0, :, :, -1] = cloud[0, :, :, -1] = 0.0                 # nothing in the extra layer above the model top
    cloud[0, :, :, [i for i in range(k) if i not in (4, 5, 6, 14, 15)]] = 0.0
    out = dict(x, haze=haze, cloud=cloud)
    for name, amount in (("", 0.0), ("_haze_cloud", 1.0)):
        with open(f"{work}/in.bin", "wb") as f:
            np.array([n, k], "i4").tofile(f)
            for a in ("play", "plev", "tlay", "tlev", "h2o", "o3"):
                x[a][:, ::-1].T.tofile(f)                        # the Fortran takes them from the top down
            for a in (x["gases"], *x["albedo"].T, x["mu"], x["band_sun"]):
                np.ascontiguousarray(a).tofile(f)
            for a in (amount * haze[0], *haze[1:], amount * cloud[0], *cloud[1:]):
                np.roll(a[..., ::-1], -1, axis=-1).swapaxes(1, 2).tofile(f)      # likewise, without the extra layer
        subprocess.run(["./driver", "columns"], cwd=work, check=True)
        raw = np.fromfile(f"{work}/out.bin", "f8")
        faces = raw[:4 * n * (k + 1)].reshape(4, k + 1, n).swapaxes(1, 2)
        out.update({"down" + name: faces[0], "up" + name: faces[1]})
        if amount:
            out.update(down_all=faces[2], up_all=faces[3], ground_all=raw[4 * n * (k + 1):].reshape(4, n))
            continue
        raw, m, order = np.fromfile(f"{work}/tau.bin", "f8"), n * k, np.concatenate([np.arange(100, 112), np.arange(100)])
        colh2o, colmol = raw[:2 * m].reshape(2, k, n).swapaxes(1, 2)
        gas, rayleigh = raw[2 * m:2 * m + 224 * m].reshape(2, 112, k, n).swapaxes(2, 3)
        assert np.isfinite(raw).all() and gas.min() >= 0.0 and rayleigh.min() > 0.0, "negative depths: columns upside down?"
        out.update(colh2o=colh2o, colmol=colmol, tau_gas=gas[order], tau_rayleigh=rayleigh[order],
                   sun=raw[226 * m:].reshape(112, n)[order])
    np.savez_compressed(path, **out)


if __name__ == "__main__":
    {"build": build, "tables": tables, "columns": columns}[sys.argv[1]](*map(os.path.abspath, sys.argv[2:]))
