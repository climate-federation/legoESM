"""JAX port (radiation/icon_radheat.py, radiation/icon_zenith.py) vs the banked compiled-ICON
fixtures of this directory, fp64, hard form.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py FIXTURE_DIR [--mutant NAME] [--no-libm]

Every kernel runs under ``jax.jit`` with glibc ``exp``/``log``/``sin``/``cos``/``asin``/``atan2``
(host callbacks; ICON at -O0 calls libm, XLA's own functions are not glibc's).  One line per
(case, array):

  BITWISE        the port equals ICON bit for bit where ICON wrote (radheat: columns jcs..jce)
  DIFF           it does not (max abs / rel difference, number of differing elements)
  UNWRITTEN-OK   ICON leaves the field unwritten or undefined and the port returns None
  NOT-COMPARED   the two per-tile outputs of radheat, which are not ported (RULES.md)
  HELPER MISMATCH  a constant, a sub-step count or a sub-step time of the port is not the bank's

Zenith cases are call sequences: the port carries ICON's SAVE state from call to call and is
fed ICON's own date decoding (``dgn_time``); the sub-step count and the sub-step times of the
port's helpers are checked against the bank as well.
--mutant NAME  control: ONE operation of the port changed (MUTANTS); exit 4 when not bitwise.
Exit 0 = every compared array bitwise, 4 = at least one DIFF, 1 = schema or helper error.
"""
import argparse
import ctypes
import ctypes.util
import functools
import inspect
import math
import os
import pathlib
import platform
import subprocess
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.radiation import icon_radheat as rh
from legoesm.atmosphere.physics.radiation import icon_zenith as iz

from legoesm import constants

MISMATCH_EXIT = 4
HARD = rh.IconRadheatConfig(**rh.ICON_RADHEAT_HARD_LIMIT)
# banked radheat output -> field of IconRadheatOutput
RADHEAT_OUT = dict(
    pdtdtradsw="dT_dt_sw", pdtdtradlw="dT_dt_lw", swflxall="sw_net", pflxsfcsw="sw_net_sfc",
    pflxtoasw="sw_net_toa", pflxsfclw="lw_net_sfc", pflxtoalw="lw_net_toa", lwflx_up_sfc="lw_up_sfc",
    swflx_up_toa="sw_up_toa", swflx_up_sfc="sw_up_sfc", swflx_dn_sfc_diff="sw_dn_sfc_diff",
    swflx_nir_sfc="sw_nir_sfc", swflx_vis_sfc="sw_vis_sfc", swflx_par_sfc="sw_par_sfc",
    swflx_clr_sfc="sw_clr_sfc", pflxsfcsw_os="sw_net_sfc_os", pflxsfcsw_tan_os="sw_net_sfc_tan_os",
    swflx_up_sfc_os="sw_up_sfc_os", swflx_up_sfc_tan_os="sw_up_sfc_tan_os",
    swflx_par_sfc_tan_os="sw_par_sfc_tan_os")
TILE_OUT = ("pflxsfcsw_t", "pflxsfclw_t")           # not ported
# port keyword -> banked radheat input
RADHEAT_IN = dict(
    air_mass="pmair", qv="pqv", toa_insolation="pi0", sw_transmissivity="ptrmsw", lw_net_flux="pflxlw",
    emissivity="pemiss", T_sfc="ptsfc", T_sfc_rad="ptsfctrad", qc="pqc", qi="pqi", p_half="ppres_ifc",
    lw_up_sfc_rad="lwflx_up_sfc_rs", trsol_up_toa="trsol_up_toa", trsol_up_sfc="trsol_up_sfc",
    trsol_nir_sfc="trsol_nir_sfc", trsol_vis_sfc="trsol_vis_sfc", trsol_par_sfc="trsol_par_sfc",
    trsol_dn_sfc_diff="trsol_dn_sfc_diff", trsol_clr_sfc="trsol_clr_sfc", albedo="albedo",
    cos_zenith="cosmu0", cos_zenith_slope="cosmu0_slp", shading_mask="shading_mask")
# one-site mutants: (module, function, exact text, replacement)
MUTANTS = {
    "heating": (rh, "icon_radheat", "dT_dt_sw=(zflxsw[..., :-1] - zflxsw[..., 1:]) * zconv,",
                "dT_dt_sw=(zflxsw[..., :-1] - zflxsw[..., 1:]) / (air_mass * (c_dry + (c_vapor - c_dry) * qv)),"),
    "hour_angle_steps": (iz, "icon_cos_zenith_interval",
                         "zeit0 = _PI * (hour[j] - _NOON_HOUR) / _NOON_HOUR + eq_time",
                         "zeit0 = (hour[j] - _NOON_HOUR) * (_PI / _NOON_HOUR) + eq_time"),
    "hour_angle_heat": (iz, "icon_cos_zenith_heat", "zeit0 = _PI * (hour - _NOON_HOUR) / _NOON_HOUR + ",
                        "zeit0 = (hour - _NOON_HOUR) * (_PI / _NOON_HOUR) + "),
}


def glibc_hook(name, nargs):
    fn = getattr(ctypes.CDLL(ctypes.util.find_library("m")), name)
    fn.restype, fn.argtypes = ctypes.c_double, [ctypes.c_double] * nargs
    vf = np.frompyfunc(fn, nargs, 1)

    def host(*a):
        a = np.broadcast_arrays(*(np.asarray(x, np.float64) for x in a))
        return np.asarray(vf(*a), dtype=np.float64).reshape(a[0].shape)

    def hook(*x):
        x = jnp.broadcast_arrays(*(jnp.asarray(v, jnp.float64) for v in x))
        return jax.pure_callback(host, jax.ShapeDtypeStruct(x[0].shape, x[0].dtype), *x,
                                 vmap_method="expand_dims")
    return hook


def install_glibc():
    rh._exp, rh._log = glibc_hook("exp", 1), glibc_hook("log", 1)
    iz._sin, iz._cos = glibc_hook("sin", 1), glibc_hook("cos", 1)
    iz._asin, iz._atan2 = glibc_hook("asin", 1), glibc_hook("atan2", 2)


def plant(name):
    """Redefine the one port function holding the mutant site with that operation changed."""
    mod, fn, old, new = MUTANTS[name]
    src = textwrap.dedent(inspect.getsource(getattr(mod, fn)))
    assert src.count(old) == 1, (fn, old, src.count(old))
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), vars(mod))


def bits_equal(o, p):
    """NaN compared by position (payloads are not), every other element bitwise."""
    o, p = np.asarray(o, np.float64), np.asarray(p, np.float64)
    nan = np.isnan(o)
    return o.shape == p.shape and np.array_equal(nan, np.isnan(p)) and \
        np.array_equal(o[~nan].view(np.uint64), p[~nan].view(np.uint64))


class Report:
    def __init__(self):
        self.n = self.bad = self.unwritten = self.tile = self.schema = self.helpers = 0

    def array(self, tag, o, p, where=..., require_finite=True):
        """``o``: the banked ICON array, ``p``: the port's; both whole, compared at ``where``
        (the part ICON wrote)."""
        self.n += 1
        o, p = np.asarray(o), np.asarray(p)
        if o.shape != p.shape or o.dtype != p.dtype:
            self.schema += 1
            print(f"{tag}: SHAPE/DTYPE {o.shape} {o.dtype} vs {p.shape} {p.dtype}")
            return
        o, p = o[where], p[where]
        if require_finite and not (np.isfinite(o).all() and np.isfinite(p).all()):
            self.schema += 1
            print(f"{tag}: NON-FINITE (oracle {int((~np.isfinite(o)).sum())}, port {int((~np.isfinite(p)).sum())})")
        elif bits_equal(o, p):
            print(f"{tag}: BITWISE")
        else:
            self.bad += 1
            d = np.abs(o - p)
            print(f"{tag}: DIFF max_abs {np.nanmax(d):.3e} max_rel "
                  f"{np.nanmax(d / np.maximum(np.abs(o), 1e-300)):.3e} n_diff {int((d > 0).sum())}/{d.size}")

    def none(self, tag, p, why, banked=None):
        """ICON does not write / define the field: the port must return None, and what is
        banked for it (``None`` = nothing) must be the untouched NaN prefill."""
        if banked is not None and not np.isnan(banked).all():
            self.schema += 1
            print(f"{tag}: BANK HOLDS A VALUE where ICON should not write ({why})")
        elif p is None:
            self.unwritten += 1
            print(f"{tag}: UNWRITTEN-OK ({why})")
        else:
            self.schema += 1
            print(f"{tag}: PORT WRITES what ICON does not ({why})")

    def check(self, tag, ok, detail=""):
        """A constant or a helper of the port (sub-step count, sub-step times) against the bank."""
        self.helpers += 1
        if not ok:
            self.schema += 1
            print(f"{tag}: HELPER MISMATCH {detail}")


def check_constants(z, rep):
    got = dict(pi=iz._PI, rpi=iz._RPI, rad2deg=iz._RAD2DEG, grav=constants.g_icon, stbo=constants.sigma_sb_icon)
    for key, v in got.items():
        rep.check(f"const_{key}", float(z[f"const_{key}"]).hex() == float(v).hex(),
                  f"bank {float(z[f'const_{key}'])!r} port {v!r}")


def radheat_inputs(z):
    """``(arrays, static)``: the keyword arguments of ``icon_radheat`` for one banked case."""
    fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    return ({kw: jnp.asarray(fx[b]) for kw, b in RADHEAT_IN.items() if b in fx},
            dict(c_dry=float(z["set_pcd"]), c_vapor=float(z["set_pcv"]), islope_rad=int(z["set_islope_rad"]),
                 nh_corr=bool(fx["opt_nh_corr"]) if "opt_nh_corr" in fx else False))


def run_radheat(name, z, rep):
    arrays, static = radheat_inputs(z)
    out = jax.jit(lambda a: rh.icon_radheat(**a, **static, config=HARD))(arrays)
    r = slice(int(z["set_jcs"]) - 1, int(z["set_jce"]))
    undefined = set(z["set_undefined"].tolist())
    for b, field in RADHEAT_OUT.items():
        p = getattr(out, field)
        if b in undefined:
            rep.none(f"{name}/{b}", p, "ICON leaves it undefined without opt_nh_corr", z.get(f"out_{b}"))
        elif f"out_{b}" not in z.files:
            continue                                    # OPTIONAL output not passed to ICON: nothing banked
        elif np.isnan(z[f"out_{b}"][r]).all():
            rep.none(f"{name}/{b}", p, "not written in this configuration", z[f"out_{b}"])
        elif p is None:
            rep.schema += 1
            print(f"{name}/{b}: PORT RETURNS None where ICON wrote")
        else:
            rep.array(f"{name}/{b}", z[f"out_{b}"], p, r, not name.startswith("nan_"))
    for b in TILE_OUT:
        if f"out_{b}" in z.files:
            rep.tile += 1
            print(f"{name}/{b}: NOT-COMPARED (per-tile surface flux, not ported)")


@functools.lru_cache(maxsize=None)
def zenith_fn(kind, izenith, islope, with_zsct, recalc, dark, fixed, zenithang):
    if kind == "steps":
        def f(lat, lon, tsi, year, doy, hour, carry, geom):
            return iz.icon_cos_zenith_interval(
                lat, lon, izenith=izenith, cosmu0_dark=dark, tsi_radt=tsi, with_zsct=with_zsct, carry=carry,
                tsi_recalculated=recalc, cos_zenith_fixed=fixed, zenithang=zenithang, year=year,
                day_of_year=doy, hour=hour)
    else:
        def f(lat, lon, tsi, year, doy, hour, carry, geom):
            return iz.icon_cos_zenith_heat(
                lat, lon, izenith=izenith, islope_rad=islope, tsi_radt=tsi, with_zsct=with_zsct, carry=carry,
                tsi_recalculated=recalc, cos_zenith_fixed=fixed, zenithang=zenithang, year=year,
                day_of_year=doy, hour=hour, **geom)
    return jax.jit(f)


def run_zenith(name, z, rep):
    kind = str(z["set_kind"])
    carry = iz.icon_zenith_steps_carry() if kind == "steps" else iz.icon_zenith_heat_carry()
    geom = {} if kind == "steps" else dict(slope_angle=jnp.asarray(z["in_slope_ang"][:, 0]),
                                           slope_azimuth=jnp.asarray(z["in_slope_azi"][:, 0]),
                                           horizon=jnp.asarray(z["in_horizon"][:, 0, :]))
    for c in range(z["in_t"].shape[0]):
        tag = f"{name}[{c}]"
        izen, with_zsct = int(z["set_izenith"][c]), bool(z["set_with_zsct"][c])
        t, inc_rad, inc_heat = (float(z[k][c]) for k in ("in_t", "in_inc_rad", "in_inc_heat"))
        lat, lon = jnp.asarray(z["in_lat"]), jnp.asarray(z["in_lon"])
        if int(z["set_scm"][c]):
            la, lo = iz.icon_scm_center(float(z["set_lat_scm"][c]), float(z["set_lon_scm"][c]))
            lat, lon = jnp.full_like(lat, la), jnp.full_like(lon, lo)
        nsub = int(z["dgn_nsteps"][c])                  # sub-steps ICON decoded a date for
        if kind == "steps":
            mine = iz.icon_zenith_substeps(inc_rad, inc_heat) if izen in (3, 4) else 0
            rep.check(f"{tag}/nsteps", mine == nsub, f"bank {nsub} port {mine}")
            times = iz.icon_zenith_substep_times(t, inc_heat, nsub)
        else:
            times = iz.icon_zenith_substep_times(t, inc_rad, nsub)
        dgn = z["dgn_time"][c, :nsub]                    # ICON's (time, year, day of year, hour)
        rep.check(f"{tag}/times", bits_equal(dgn[:, 0], np.asarray(times, np.float64)),
                  f"bank {dgn[:, 0].tolist()} port {times}")
        year, doy, hour = dgn[:, 1].astype(np.int32), dgn[:, 2].astype(np.int32), dgn[:, 3]
        if kind == "heat":                              # one time: scalars (None for the static modes)
            year, doy, hour = ((v[0] if nsub else None) for v in (year, doy, hour))
        elif nsub == 0:
            year = doy = hour = None
        f = zenith_fn(kind, izen, int(z["set_islope_rad"][c]), with_zsct, int(z["set_isolrad"][c]) == 2,
                      float(z["set_cosmu0_dark"]), float(z["set_cos_zenith_fixed"][c]), float(z["set_zenithang"][c]))
        out = f(lat, lon, float(z["set_tsi_radt"][c]), year, doy, hour, carry, geom)
        if kind == "steps":
            zsmu0, zsct, carry = out
            fields = dict(zsmu0=zsmu0)
        else:
            zsmu0, zsct, carry = out.cos_zenith, out.zsct, out.carry
            fields = dict(zsmu0=zsmu0, cosmu0_slp=out.cos_zenith_slope, shading_mask=out.shading_mask)
        for key, p in fields.items():
            w = z[f"wrt_{key}"][c]
            if w.all():
                if p is None:
                    rep.schema += 1
                    print(f"{tag}/{key}: PORT RETURNS None where ICON wrote")
                else:
                    rep.array(f"{tag}/{key}", z[f"out_{key}"][c], p)
            elif not w.any():
                rep.none(f"{tag}/{key}", p, "not written for these settings", z[f"out_{key}"][c])
            else:
                rep.schema += 1
                print(f"{tag}/{key}: partly written mask")
        if with_zsct:
            rep.array(f"{tag}/zsct", z["out_zsct"][c], np.asarray(zsct) if zsct is not None else np.nan)
        else:
            rep.none(f"{tag}/zsct", zsct, "zsct not passed", z["out_zsct"][c])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir")
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--no-libm", action="store_true", help="XLA's own exp/log/sin/cos/asin/atan2 (measurement)")
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    if not a.no_libm:
        install_glibc()
    if a.mutant:
        plant(a.mutant)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=pathlib.Path(__file__).parent).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={not a.no_libm} mutant={a.mutant} node {platform.node()} pi {math.pi!r}")
    rep = Report()
    files = sorted(pathlib.Path(a.fixdir).glob("*.npz"))
    for f in files:
        z = np.load(f)
        check_constants(z, rep)
        (run_zenith if "set_kind" in z.files else run_radheat)(f.stem, z, rep)
    if rep.schema or not files:
        print(f"RESULT SCHEMA/HELPER MISMATCH: {rep.schema} ({len(files)} cases)")
        raise SystemExit(1)
    print(f"RESULT port-vs-oracle (hard, libm={not a.no_libm}, mutant={a.mutant}): {len(files)} cases, "
          f"{rep.n} arrays compared, {rep.n - rep.bad} BITWISE, {rep.bad} differ; {rep.unwritten} fields ICON "
          f"does not write are None in the port; {rep.tile} per-tile arrays NOT COMPARED (not ported); "
          f"{rep.helpers} constant and time-helper checks equal")
    if rep.bad:
        raise SystemExit(MISMATCH_EXIT)


if __name__ == "__main__":
    main()
