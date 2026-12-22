"""Compare JIT-compiled Cariolle kernels to the banked ICON hard-limit oracle."""
import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.radiation import ozone_cariolle as oc

from legoesm import constants

OUT = ("geometry", "delta_lat", "padded", "lat_weights", "lat_indices", "p_weights", "p_indices",
       "vmr", "vmr2molm2", "init_o3", "column", "column_up", "source", "tendency")


def cases(directory):
    for name in ("real", "synthetic"):
        with np.load(directory / f"{name}.npz") as z:
            yield name, dict(z)


@partial(jax.jit, static_argnames=("width", "mutant"))
def evaluate(coeff, lat, geometry, delta_lat, l_lat_sn, p_full, p_half, plev, temperature, ozone,
             mu0, g, month1, month2, w1, w2, *, width, mutant=False):
    padded = oc.read_fill_array(coeff)
    lw = oc.lcariolle_lat_intp_li(lat, geometry, delta_lat, l_lat_sn)
    pw = oc.lcariolle_pres_intp_li(p_full, plev)
    interp = oc.lcariolle_interpolate(padded, p_full, plev, lw, month1, month2, w1, w2)
    if mutant:
        interp = interp.at[..., -1].set(0)
    vmr, vmr2molm2 = oc.icon_cariolle_aux(ozone, p_half, g)
    source = oc.lcariolle_do3dt(
        vmr, temperature, vmr2molm2, interp, mu0 > oc.ICON_DAYLIGHT_COSINE,
        temperature_width_K=width)
    return dict(
        padded=padded,
        lat_weights=jnp.stack(lw[:2], axis=-1), lat_indices=jnp.stack(lw[2:], axis=-1),
        p_weights=jnp.stack(pw[:2], axis=-1),
        p_indices=jnp.stack(pw[2:], axis=-1).astype(jnp.int32),
        vmr=vmr, vmr2molm2=vmr2molm2,
        init_o3=oc.lcariolle_init_o3(padded, p_full, plev, lw, month1, month2, w1, w2),
        column=oc.lcariolle_o3_column(vmr, vmr2molm2),
        column_up=oc.lcariolle_o3_column(vmr, vmr2molm2, ldown=False),
        source=source, tendency=source * constants.M_gas_ecrad["o3"] / constants.M_air_ecrad)


def outputs(z, *, width=0.0, mutant=False):
    geometry, delta_lat, l_lat_sn = oc.lcariolle_init_geometry(z["lat_deg"])
    result = evaluate(z["coeff"], z["lat"], geometry, delta_lat, l_lat_sn,
                      *(z[k] for k in ("p_full", "p_half", "plev", "T", "ozone", "mu0", "g",
                                       "month1", "month2", "w1", "w2")),
                      width=width, mutant=mutant)
    return dict(result, geometry=geometry, delta_lat=delta_lat)


def mismatches(z, result):
    bad = []
    for key in OUT:
        ref = z[f"out_{key}"]
        # Only pressure indices are one-based in Fortran. Latitude includes 0.
        if key == "p_indices":
            ref = ref - 1
        got = np.asarray(result[key])
        if got.shape != ref.shape or got.dtype != ref.dtype or got.tobytes() != ref.tobytes():
            bad.append(key)
    return bad


def column_gap(actual, ref):
    """Maximum absolute difference normalized by peak reference in each column."""
    peak = np.max(np.abs(ref), axis=1)
    gap = np.max(np.abs(actual - ref), axis=1)
    return np.divide(gap, peak, out=gap.copy(), where=peak > 0)


def smooth_gaps(z):
    width = oc.OzoneCariolleConfig().temperature_width_K
    smooth = np.asarray(outputs(z, width=width)["tendency"])
    hard = np.asarray(outputs(z)["tendency"])
    return column_gap(smooth, hard), float(np.abs(smooth - hard).max())


def _report(label, actual, ref):
    print(f"RESULT {label}: max abs {np.max(np.abs(actual - ref)):.12e} kg/kg/s, "
          f"max column-relative {column_gap(actual, ref).max():.12e}")


def differences(name, z):
    if name == "synthetic":
        _report("a8 removed (synthetic)", np.asarray(outputs(z, mutant=True)["tendency"]),
                z["out_tendency"])
        return
    k = oc.load_cariolle_coefficients(z["plev"], np.rad2deg(z["lat"]))
    k_day = oc.cariolle_daily_coefficients(k, 1.0)
    a_day = oc.cariolle_daily_coefficients(oc.icon_cariolle_coefficients(k), 1.0)
    state = tuple(jnp.asarray(z[key]) for key in ("ozone", "T", "p_full", "p_half"))
    plev = jnp.asarray(z["plev"])
    day = jnp.asarray(z["mu0"] > oc.ICON_DAYLIGHT_COSINE)

    def wired(a):
        return np.asarray(oc.icon_cariolle_tendency(*state, jnp.asarray(a), plev, day))

    icon = wired(a_day)
    _report("Gaussian latitude vs ICON uniform formula (real)", icon, z["out_tendency"])
    ifs = np.asarray(oc.cariolle_tendency(*state, jnp.asarray(k_day), 600.0))
    _report("explicit ICON vs implicit IFS at dt=600 s (real)", icon, ifs)

    # mo_bcs_time_interpolation.f90:57-78 at Jan 15 00 UTC, noleap year.
    from legoesm.forcing.time_utils import NOLEAP_DAYS_PER_MONTH
    jan_half = NOLEAP_DAYS_PER_MONTH[0] / 2
    dec_half = NOLEAP_DAYS_PER_MONTH[11] / 2
    icon_w1 = (jan_half - 14) / (jan_half + dec_half)
    a = oc.icon_cariolle_coefficients(k)
    icon_month = wired(icon_w1 * a[11] + (1 - icon_w1) * a[0])
    ifs_month = wired(oc.cariolle_daily_coefficients(a, 15.0))
    print(f"RESULT January 15 00 UTC month weights: ICON December {icon_w1:.12e}, IFS December 0")
    _report("IFS month weights vs ICON month weights (real)", ifs_month, icon_month)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--mutant", action="store_true")
    parser.add_argument("--gaps", type=Path)
    args = parser.parse_args()
    tested = passed = 0
    gaps = {}
    for name, z in cases(args.fixtures):
        bad = mismatches(z, outputs(z, mutant=args.mutant))
        tested += len(OUT)
        passed += len(OUT) - len(bad)
        print(f"RESULT {name}: {len(OUT) - len(bad)}/{len(OUT)} arrays bitwise (0 ULP); "
              f"mismatches: {', '.join(bad) or 'none'}")
        if not args.mutant and not bad and args.gaps is not None:
            rel, absolute = smooth_gaps(z)
            gaps[name] = rel.tolist()
            print(f"RESULT {name} smooth gap: max abs {absolute:.12e} kg/kg/s, "
                  f"max column-relative {rel.max():.12e}, {np.count_nonzero(rel)} nonzero columns")
            differences(name, z)
    if args.gaps is not None and passed == tested:
        args.gaps.write_text(json.dumps(gaps, indent=2) + "\n")
    print(f"RESULT {'mutant a8' if args.mutant else 'hard port'}: {passed}/{tested} arrays bitwise")
    return 0 if passed == tested else 4


if __name__ == "__main__":
    raise SystemExit(main())
