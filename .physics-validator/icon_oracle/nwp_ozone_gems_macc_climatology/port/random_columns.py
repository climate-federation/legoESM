"""Random rough columns for the ICON NWP ozone port: levels crowded around every pressure threshold of
the tropopause coupling, many lapse rates next to -2 K/km.  Not banked; the generator is seeded.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python random_columns.py LIBORACLE.SO

compares the port at the hard limit with the compiled ICON routine on 2000 of them, bitwise
(LIBORACLE.SO: build/oracle of the oracle job); then 400 columns without a 100 hPa level, handed to
ICON one at a time: the port must be NaN where ICON calls finish and bitwise equal elsewhere, at the
hard limit and at the default widths.  tests/atmosphere/test_icon_nwp_ozone_oracle.py uses ``columns``
for the weights of the smooth coupling.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

from legoesm import constants

KEYS = ("pres_ifc", "dpres_mc", "pres", "temp", "k850")
# irad_o3, itune_o3, icpl_o3_tp, index into fixtures.DATES
CASES = ((79, 2, 1, 5), (79, 2, 2, 5), (7, 1, 1, 0), (97, 3, 2, 7), (9, 0, 2, 3))


def columns(n, seed, nlev=50, low_top=False):
    """``n`` columns of ``nlev`` levels, top first, surface pressure 500 to 1085 hPa.  The top two and
    the lowest four levels are fixed, so a 100 hPa level always exists and ``dtdz(nlev)``, which ICON
    leaves unassigned, is never read.  ``low_top``: pressures squeezed below the 100 hPa level, in
    every second column but for the top one, so that ICON's search for it fails."""
    rng = np.random.default_rng(seed)
    ps = rng.uniform(50000.0, 108500.0, (n, 1))
    near = [t * (1.0 + rng.uniform(-0.005, 0.015, (n, 2))) for t in (10000.0, 22500.0, 37500.0)]
    start = rng.uniform(10000.0, 25000.0, (n, 4))                       # pairs 125 hPa apart
    pairs = start + 12500.0 * (1.0 + rng.uniform(-0.005, 0.015, (n, 4)))
    fixed = [np.full((n, 1), 20.0), np.full((n, 1), 60.0), ps * np.array([0.9, 0.93, 0.96, 0.99])]
    rest = np.exp(rng.uniform(np.log(100.0), np.log(0.9 * ps), (n, nlev - 20)))
    pres = np.sort(np.concatenate([*near, start, pairs, *fixed, rest], axis=1), axis=1)
    if low_top:
        pres = 10050.0 + pres * (1.0 - 10050.0 / ps)
        pres[::2, 0] = 9000.0
    pres_ifc = np.concatenate((np.zeros((n, 1)), np.sqrt(pres[:, :-1] * pres[:, 1:]), ps), axis=1)
    # dT/dz: about -6 K/km below a random pressure, about +1 K/km above, one in six next to -2 K/km
    rate = np.where(pres[:, 1:] > rng.uniform(9000.0, 40000.0, (n, 1)), rng.normal(-6e-3, 2e-3, (n, nlev - 1)),
                    rng.normal(1e-3, 2.5e-3, (n, nlev - 1)))
    threshold = -2.0e-3 * (1.0 + rng.uniform(-0.02, 0.02, rate.shape))
    rate = np.where(rng.uniform(size=rate.shape) < 1.0 / 6.0, threshold, rate)
    half_dz_per_k = constants.R_d_icon / constants.g_icon * np.diff(pres) / (pres[:, 1:] + pres[:, :-1])
    growth = (1.0 + rate * half_dz_per_k) / (1.0 - rate * half_dz_per_k)
    temp = np.empty_like(pres)
    temp[:, -1] = rng.uniform(250.0, 305.0, n)
    for k in range(nlev - 2, -1, -1):
        temp[:, k] = np.maximum(temp[:, k + 1] * growth[:, k], 150.0)
    return dict(pres_ifc=pres_ifc, dpres_mc=np.diff(pres_ifc), pres=pres, temp=temp,
                k850=(np.argmax(pres > 0.84 * ps, axis=1) + 1).astype(np.int32),
                lat=np.arcsin(rng.uniform(-1.0, 1.0, n)), lon=np.zeros(n), lat_scm=0.0, lon_scm=0.0,
                vct_a=75000.0 * np.linspace(1.0, 0.0, nlev + 1) ** 2)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same_bits(a, b):
    """Per column: the same float64 bits, or NaN in both."""
    return ((a.view(np.int64) == b.view(np.int64)) | (np.isnan(a) & np.isnan(b))).all(axis=1)


def main():
    here = Path(__file__).resolve().parent
    cp = _load("ozone_compare_port", here / "compare_port.py")
    ro = _load("ozone_run_oracle", here.parent / "run_oracle.py")
    port, lib = cp.glibc_libm(cp.PORT), ro.load(sys.argv[1])
    kernel, bad = cp.gems_kernel(port), 0
    for i, (irad, itune, icpl, d) in enumerate(CASES):
        fx = columns(400, i)
        date = ro.fixtures.DATES[d]
        it, fac, shape, maxinc = ro.tune(lib, irad, itune, fx["vct_a"], fx["lat"])
        ref, nfinish = ro.gems(lib, fx, date, irad, it, icpl, 0, fac, shape, maxinc)
        free, _ = ro.gems(lib, fx, date, irad, it, 0, 0, fac, shape, maxinc)
        tuning = port.ozone_tuning_setup(irad, itune, fx["vct_a"], fx["lat"])
        zo3 = port.climatology_ozone_columns(
            port.climatology_ozone_table(irad, tuning.itune_o3, *(int(x) for x in date[1:5])), fx["lat"])
        args = (zo3, tuning, *(fx[k] for k in KEYS), fx["lat"])
        hard = np.asarray(kernel(*args, icpl_o3_tp=icpl, cfg=cp.hard(port)))
        soft = np.asarray(kernel(*args, icpl_o3_tp=icpl, cfg=port.IconOzoneConfig()))
        ref = np.ascontiguousarray(ref)
        same = same_bits(hard, ref)
        gap = np.abs(soft - hard).max(axis=1) / hard.max(axis=1)
        bad += not (nfinish == 0 and same.all())
        print(f"RESULT irad_o3 {irad} itune_o3 {itune} icpl_o3_tp {icpl}: {int(same.sum())}/{same.size} columns "
              f"bitwise, finish count {nfinish}, coupling acts in {int((ref != free).any(axis=1).sum())} columns, "
              f"least ozone ICON {ref.min():.3e} default {soft.min():.3e}, "
              f"default differs in {int((gap > 0).sum())} columns, at most {gap.max():.2e} of the column maximum")
    # no 100 hPa level; irad_o3 = 9: no increment, so the default widths do not touch uncoupled ozone
    fx, date = columns(400, 9, low_top=True), ro.fixtures.DATES[5]
    it, fac, shape, maxinc = ro.tune(lib, 9, 0, fx["vct_a"], fx["lat"])
    tuning = port.ozone_tuning_setup(9, 0, fx["vct_a"], fx["lat"])
    zo3 = port.climatology_ozone_columns(port.climatology_ozone_table(9, 0, *(int(x) for x in date[1:5])), fx["lat"])
    for icpl in (1, 2):
        ref = np.empty_like(fx["pres"])
        for c in range(len(ref)):
            one = {k: v[c:c + 1] if k in KEYS or k in ("lat", "lon") else v for k, v in fx.items()}
            o3, nfinish = ro.gems(lib, one, date, 9, it, icpl, 0, fac, shape[c:c + 1], maxinc)
            ref[c] = np.nan if nfinish else o3[0]
        for label, cfg in (("hard limit", cp.hard(port)), ("default widths", port.IconOzoneConfig())):
            o3 = np.asarray(kernel(zo3, tuning, *(fx[k] for k in KEYS), fx["lat"], icpl_o3_tp=icpl, cfg=cfg))
            same = same_bits(o3, ref)
            bad += not same.all()
            print(f"RESULT no 100 hPa level, icpl_o3_tp {icpl}, {label}: ICON aborts in "
                  f"{int(np.isnan(ref[:, 0]).sum())} of {same.size} columns, port the same (NaN there, bitwise elsewhere) in {int(same.sum())}")
    print(f"RESULT random columns: {'BITWISE' if bad == 0 else f'{bad} cases differ'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
