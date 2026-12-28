"""Generate the aerosol-aware Thompson fixtures (WRF v4.8.0, mp_physics=28) by
RUNNING the oracle: the same unmodified ``phys/module_mp_thompson.F`` in fp64
as ``make_fixture.py`` (mp_physics=8), called through ``thompson_init`` and
``mp_gt_driver`` with ``nc``, ``nwfa``, ``nifa`` and their surface sources, see
``thompson_aero_driver.F90``.  ``wif_input_opt = 1`` throughout: no black
carbon (``nbca = 0``).  Units and level order are the oracle's own (mixing
ratios, numbers per kg, level 0 = bottom).

``thompson_wrf_aerosol_functions.npz``: arguments and results of ``Eff_aero``,
``activ_ncloud``, ``iceDeMott``, ``iceKoop`` and of ``delta_p`` (no longer called
by the scheme); the activation table
``tnccn_act``; samples of the droplet evaporation table ``tnc_wev``; the
profiles and surface emission ``thompson_init`` fills in when none are given.

``thompson_wrf_aerosol.npz``: sets of columns, keys ``<set>_<name>``:

* inputs ``T p dz w qv qc qi qr qs qg ni nr nc nwfa nifa`` (ncol, nz),
  ``nwfa2d nifa2d`` (ncol), ``dt``, ``aer_init_opt``, ``names``;
* results ``out_<state>`` and ``ten_<tendency>`` (mp_thompson's tendencies
  before its final update), ``pptrain pptsnow pptgraul pptice`` and what
  mp_gt_driver itself returns, ``rainncv snowncv graupelncv``;
* set ``seq`` runs many steps: before EVERY step ``T = T + dTdt*dt``; results
  have a leading axis over ``steps`` (state after that many steps, tendencies
  of that step, precipitation summed since the start).

The dump build must return the same bits as the unpatched build (checked for
every set).  ``meta`` holds the provenance and, per aerosol path, the number of
columns and levels in which it acts (from the dump; in any step of ``seq``).

DEFECT of WRF v4.8.0 that the reference contains: without the hail-aware option
(mp_physics = 8 and 28) the rain-graupel tables are allocated with ONE graupel
density, ``tcg_racg(37, 37, 1, 37, 37)``, but mp_thompson reads them at
``idx_bg(k) = idx_bg1 = 5`` (lines 2527-2545).  In memory that is the entry four
rows further in the rain intercept (``idx_r1 + 4``, carrying into the next rain
content), and for ``idx_r = 37`` with ``idx_r1 > 33`` it lies past the end of the
array: with rain above 1e-2 kg/m^3 and graupel the result can be anything.  No
column here reads past the end (checked in every step, ``racg_row``).

Usage (CPU node; needs gfortran, the WRF files and the package on the path)::

    python scripts/validate/oracle/thompson/make_aerosol_fixture.py --wrf <WRF> \\
        --build <bld> --run <scratch dir> --out <fixture dir>

``<scratch dir>`` may hold the table caches (``*.dat``) an earlier run wrote:
the scheme reads them instead of computing for a quarter of an hour.  Only
files with the recorded checksum are accepted, others are computed again.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _sibling(name):
    """A script of this directory; other oracles have a make_fixture.py too."""
    spec = importlib.util.spec_from_file_location(f"thompson_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mf, patch_dump = _sibling("make_fixture"), _sibling("patch_dump")

NZ = 32
FIN = mf.FIN + ("nc", "nwfa", "nifa")
STATE = mf.FOUT + ("nc", "nwfa", "nifa")
PPT = ("pptrain", "pptsnow", "pptgraul", "pptice")
CCN_FILE = "CCN_ACTIVATE.BIN"
CCN_SHA256 = "f2b8d3916560f9046f89f8ac5f32c5292a1800498fd75301e422f147c82a3dbd"
# the scheme's table caches as a from-scratch run of this build wrote them
TABLES_SHA256 = {
    "qr_acr_qg_V4.dat": "3d382bcce3e66c3256feb13864415b0c00b4f19b8e5127e98f62e3a4ae8df98c",
    "qr_acr_qsV2.dat": "831a00d29cd663c7cb2a3cae29425987599da4103293c71bbe05e3fc03cc8c0f",
    "freezeH2O.dat": "2dfe1e870cd18c64ca2fd93163e0cab3a9ed6b06b6d92afb417725060cd10c50"}
CCN_SHAPE = (7, 9, 7, 5, 4)         # aerosol number, updraught, T, radius, kappa
WEV_SHAPE = (100, 37, 100)          # idx_d, idx_c, idx_n of tnc_wev
# The nodes of activ_ncloud's table (ta_Na [1/cm^3], ta_Ww [m/s], ta_Tk [K])
TA_NA = (10.0, 31.6, 100.0, 316.0, 1000.0, 3160.0, 10000.0)
TA_WW = (0.01, 0.0316, 0.1, 0.316, 1.0, 3.16, 10.0, 31.6, 100.0)
TA_TK = (243.15, 253.15, 263.15, 273.15, 283.15, 293.15, 303.15)  # const-ok: table nodes
RHO_NOT0 = 101325.0 / (287.05 * 273.15)  # const-ok: iceDeMott's own literals


# ---------------------------------------------------------------- the oracle

def _run(build, run, payload, tag):
    """Run both builds on one input; the results must be the same bytes.
    Returns (results, dump) as raw fp64 arrays."""
    fin = run / f"{tag}.in"
    with open(fin, "wb") as f:
        for x in payload:
            np.asarray(x).ravel(order="F").tofile(f)
    # unit 20 is table_ccnAct's: WRF itself is compiled big-endian
    env = dict(os.environ, THOMPSON_WRITE_TABLES="1", GFORTRAN_CONVERT_UNIT="big_endian:20")
    raw = {}
    for b in ("orig", "dump"):
        out = run / f"{tag}.{b}.out"
        subprocess.run([str(Path(build) / b / "thompson_aero_driver"), str(fin), str(out)],
                       cwd=run, env=env, check=True)
        raw[b] = out.read_bytes()
    if raw["orig"] != raw["dump"]:
        raise SystemExit(f"{tag}: dump build differs from the unpatched oracle")
    res = np.frombuffer(raw["orig"], np.float64)
    if not np.all(np.isfinite(res)):
        raise SystemExit(f"{tag}: non-finite oracle output")
    dmp = run / f"{tag}.dump.out.dmp"
    return res, (np.fromfile(dmp, np.float64) if dmp.exists() else None)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _i4(*x):
    return np.array(x, dtype=np.int32)


# ------------------------------------------------------------- the functions

def function_samples():
    """Arguments per function: wide random samples plus the edges of every IF.
    (RandomState: its stream does not change between NumPy versions.)"""
    rng = np.random.RandomState(28)

    def lg(lo, hi, n):
        return 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), n)

    def near(x):                      # x and its neighbours on both sides
        x = np.asarray(x, dtype=np.float64)
        return np.concatenate([x * (1 - 1e-12), np.nextafter(x, 0), x, np.nextafter(x, 1e99),
                               x * (1 + 1e-12)])

    out = {}
    n = 1200
    for sp, dlo, dhi in (("r", 5.0e-5, 9.0e-3), ("s", 1.0e-5, 3.0e-2), ("g", 1.0e-5, 5.0e-2)):
        Da = lg(1e-9, 5e-5, n)
        Da[: n // 3] = 0.04e-6        # the two sizes mp_thompson passes (CCN, dust)
        Da[n // 3: 2 * n // 3] = 0.8e-6
        out[f"eff_aero_{sp}"] = (("D", "Da", "visc", "rhoa", "temp"),
                                 (lg(dlo, dhi, n), Da, rng.uniform(1.0e-5, 1.9e-5, n),
                                  rng.uniform(0.05, 1.5, n), rng.uniform(180.0, 310.0, n)))
    # activ_ncloud: random, all table nodes, both sides of every bound
    n = 1500
    T, w, na = rng.uniform(225.0, 320.0, n), lg(1e-3, 300.0, n), lg(1e6, 5e10, n)
    w[::10] = -w[::10]
    g = np.meshgrid(TA_TK, TA_WW, np.array(TA_NA) * 1e6, indexing="ij")
    T, w, na = (np.concatenate([a, b.ravel()]) for a, b in zip((T, w, na), g))
    for i, e in enumerate((near(np.array(TA_TK)[:-1] + 5.0), near(TA_WW),
                           near(np.array(TA_NA) * 1e6))):
        k = np.tile(e, 6)
        x = [rng.uniform(235.0, 310.0, k.size), lg(5e-3, 150.0, k.size), lg(5e6, 2e10, k.size)]
        x[i] = k
        T, w, na = (np.concatenate([a, b]) for a, b in zip((T, w, na), x))
    out["activ_ncloud"] = (("temp", "w", "nccn"), (T, w, na))
    # iceDeMott: only tempc, rho, nifa matter; MAX(0.5, ...) on nifa
    n = 1500
    tc = -np.concatenate([lg(1e-6, 1.0, n // 5), rng.uniform(1e-3, 90.0, n - n // 5)])
    rho, ni = rng.uniform(0.05, 1.5, n), lg(1.0, 3e10, n)
    e = near([0.5])
    ni[-5 * 40:] = np.tile(e, 40) * rho[-5 * 40:] / (RHO_NOT0 * 1.0e-6)
    qvs = lg(1e-6, 1e-2, n)
    out["ice_demott"] = (("tempc", "qv", "qvs", "qvsi", "rho", "nifa"),
                         (tc, qvs * rng.uniform(0.9, 1.1, n), qvs, qvs * 0.8, rho, ni))
    # iceKoop: water activity minus the critical one from below any freezing to
    # the MIN(20., log_J_rate) cap, probabilities from 0 to 1, number cap 1e6
    n = 2000
    T = np.concatenate([rng.uniform(178.0, 240.0, n - 300), rng.uniform(240.0, 273.0, 300)])
    awi = np.exp((210368.0 + 131.438 * T - 3.32373e6 / T - 41729.1 * np.log(T)) / (8.314 * T))
    da = rng.uniform(0.24, 0.36, n)
    da[::5] = rng.uniform(-0.4, 0.6, da[::5].size)
    qvs = lg(1e-7, 4e-3, n)
    out["ice_koop"] = (("temp", "qv", "qvs", "naero", "dt"),
                       (T, (awi + da) * qvs, qvs, lg(1e6, 1e10, n),
                        rng.choice([5.0, 20.0, 60.0, 300.0, 1800.0], n)))
    # delta_p: the four argument sets of the commented Phillips et al. code in
    # iceDeMott, plus random ones; inside, outside and at the ends
    n = 100
    lims = [(-40.0, -35.0, 1.0, 0.15), (1.05, 1.15, 0.0, 1.0), (0.97, 1.0, 0.0, 1.0),
            (-35.0, -25.0, 1.0, 0.0)] + [tuple(x) for x in rng.uniform(-1, 1, (4, 4)).cumsum(axis=1)]
    a = np.repeat(np.array(lims), n, axis=0)
    f = np.tile(np.concatenate([[0.0, 1.0], rng.uniform(-0.3, 1.3, n - 2)]), len(lims))
    yy = np.where(f == 0, a[:, 0], np.where(f == 1, a[:, 1], a[:, 0] + f * (a[:, 1] - a[:, 0])))
    out["delta_p"] = (("yy", "y1", "y2", "aa", "bb"), (yy, *a.T))
    return out


def terrain_heights():
    """Interface heights over terrain on both sides of thompson_init's IFs."""
    zs = np.array([0.0, 500.0, 1000.0, 1000.001, 1500.0, 2499.999, 2500.0, 3000.0])
    return zs[:, None] + _grid(60.0, 18000.0)[None, :-1]


def functions_fixture(build, run, meta):
    data = {}
    args = function_samples()
    payload = [_i4(2)]
    for names, a in args.values():
        payload += [_i4(a[0].size), np.stack(a, axis=1)]
    res, _ = _run(build, run, payload, "functions")
    i = 0
    for f, (names, a) in args.items():
        for n, x in zip(names, a):
            data[f"{f}_{n}"] = x
        data[f"{f}_out"] = res[i:i + a[0].size]
        i += a[0].size
    m = int(np.prod(WEV_SHAPE))
    wev = res[i:i + m].reshape(WEV_SHAPE, order="F")
    act = res[i + m:].reshape(CCN_SHAPE, order="F")
    data["tnccn_act"] = act.astype(np.float32)          # REAL(KIND=4) in the scheme
    assert np.array_equal(data["tnccn_act"], act)
    raw = np.frombuffer((run / CCN_FILE).read_bytes()[4:-4], ">f4").reshape(CCN_SHAPE, order="F")
    assert np.array_equal(raw, act)                     # the file's own numbers
    data["tnc_wev_idx_d"] = np.array([0, 1, 4, 9, 19, 49, 99])
    data["tnc_wev_slices"] = wev[data["tnc_wev_idx_d"]]  # all (idx_c, idx_n)
    pick = np.random.RandomState(1).choice(wev.size, 2000, replace=False)
    idx = np.stack(np.unravel_index(pick, WEV_SHAPE), axis=-1)
    data["tnc_wev_idx"], data["tnc_wev_val"] = idx.astype(np.int16), wev[tuple(idx.T)]
    data["tnc_wev_sum"] = wev.sum(axis=(0, 2))           # one number per idx_c
    hgt = terrain_heights()
    prof, _ = _run(build, run, [_i4(3, *hgt.shape), hgt], "profiles")
    data["profile_hgt"] = hgt
    for j, v in enumerate(("nwfa", "nifa")):
        data[f"profile_{v}"] = prof[j * hgt.size:(j + 1) * hgt.size].reshape(hgt.shape, order="F")
    data["profile_nwfa2d"] = prof[2 * hgt.size:]
    meta = dict(meta, functions={f: list(n) for f, (n, _) in args.items()},
                tnc_wev_sha256=hashlib.sha256(wev.tobytes(order="F")).hexdigest())
    return data, meta


# --------------------------------------------------------------- the columns

def _grid(dz0, top):
    """NZ+1 interface heights [m], layers growing geometrically from dz0."""
    lo, hi = 1.0, 2.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        lo, hi = (r, hi) if dz0 * np.sum(r ** np.arange(NZ)) < top else (lo, r)
    return np.concatenate([[0.0], np.cumsum(dz0 * r ** np.arange(NZ))])


def _profile(zf, n0, n1):
    """The shape thompson_init gives nwfa and nifa over low terrain."""
    h = np.concatenate([zf[1:2], zf[1:-1]]) / 1000.0
    return n1 + n0 * np.exp(-h * (-np.log(n1 / n0) / 0.8))


def build_columns():
    """[(name, column dict)]: the mp_physics=8 columns with aerosols and
    updraughts, then columns aimed at the aerosol paths."""
    from legoesm import constants as C
    cols = []
    z0 = np.zeros(NZ)

    def add(name, c, nwfa, nifa, nwfa2d=None, nifa2d=0.0, dTdt=None):
        c = {k: np.array(v, dtype=np.float64) for k, v in c.items()}
        c["nwfa"], c["nifa"] = np.broadcast_to(nwfa, NZ).copy(), np.broadcast_to(nifa, NZ).copy()
        # thompson_init's emission: 0.000196 nwfa per 50 m of the lowest layer
        c["nwfa2d"] = c["nwfa"][0] * 0.000196 * 50.0 / c["dz"][0] if nwfa2d is None else nwfa2d
        c["nifa2d"] = nifa2d
        c["dTdt"] = z0 if dTdt is None else np.broadcast_to(dTdt, NZ)
        cols.append((name, c))

    # --- the ten columns of the mp_physics=8 fixture
    #        name             w    nc[/m3] nwfa  nifa (factors on WRF's profile)
    knobs = {"trop_deep": (2.0, 60e6, 0.3, 0.1), "midlat_frontal": (0.1, 150e6, 1.0, 1.0),
             "arctic_mpsc": (0.3, 40e6, 0.2, 0.3), "trop_cirrus": (0.2, 100e6, 1.0, 1.0),
             "edge": (0.5, 300e6, 3.0, 3.0), "riming": (1.0, 200e6, 1.0, 10.0),
             "dry": (0.0, 0.0, 1.0, 1.0), "warm_rain": (None, 50e6, 0.3, 0.1),
             "melting": (0.05, 100e6, 1.0, 1.0), "sc_drizzle": (0.1, 30e6, 0.5, 30.0)}
    for name, c in mf.build_columns():
        w, nc, fw, fi = knobs[name]
        rho = c["p"] / (C.R_d * c["T"])
        zf = np.concatenate([[0.0], np.cumsum(c["dz"])])
        c = dict(c, w=c["w"] if w is None else np.full(NZ, w),
                 nc=np.where(c["qc"] > 0, nc / rho, 0.0))
        add(name, c, fw * _profile(zf, 300e6, 50e6), fi * _profile(zf, 1.5e6, 0.5e6),
            nifa2d=10.0 * fi)

    # --- columns built here: heights, temperature, then what is in the layers
    def col(zf, T, ps=101300.0, rhl=0.7, rhi=0.0, w=0.0, qc=0.0, nc=0.0, qr=0.0, Dr=300e-6,
            qi=0.0, Di=60e-6, qs=0.0, qg=0.0, ni=None, nr=None):
        """Numbers nc per m^3; ni, nr from volume diameters unless given (per kg)."""
        dz = np.diff(zf)
        pf = ps * np.exp(-np.concatenate([[0.0], np.cumsum(C.g * dz / (C.R_d * T))]))
        p = np.sqrt(pf[1:] * pf[:-1])
        rho = p / (C.R_d * T)
        b = lambda x: np.broadcast_to(np.asarray(x, dtype=np.float64), NZ)  # noqa: E731
        num = lambda q, D, r: b(q) / (np.pi / 6.0 * r * b(D) ** 3)          # noqa: E731
        qv = np.where(b(rhi) > 0, b(rhi) * mf._sat(p, T, True), b(rhl) * mf._sat(p, T, False))
        return dict(T=T, p=p, dz=dz, w=b(w), qv=qv, qc=b(qc), qi=b(qi), qr=b(qr), qs=b(qs),
                    qg=b(qg), ni=num(qi, Di, 890.0) if ni is None else b(ni),
                    nr=num(qr, Dr, 1000.0) if nr is None else b(nr),
                    nc=np.where(b(qc) > 0, b(nc) / rho, 0.0))

    # Arctic mixed-phase stratus: cloud 400-900 m under an inversion, light ice
    zf = _grid(50.0, 6000.0)
    z = 0.5 * (zf[1:] + zf[:-1])
    cloud = (z > 400.0) & (z < 900.0)

    def stratus(Ts, zf=zf, z=z, cloud=cloud, **kw):
        T = np.where(z < 900.0, Ts - 8.0e-3 * z,
                     np.minimum(Ts - 7.2 + 0.05 * (z - 900.0), Ts - 2.2 - 4.0e-3 * (z - 1000.0)))
        d = dict(rhl=np.where(cloud, 1.002, np.where(z < 400.0, 0.92, 0.6)),
                 w=np.where(cloud, 0.3, 0.05), qc=np.where(cloud, 5e-7 * (z - 380.0), 0.0),
                 nc=60e6, qi=np.where(z < 900.0, 2e-6, 0.0), Di=150e-6,
                 qs=np.where(z < 700.0, 5e-6, 0.0))
        return col(zf, T, **dict(d, **kw))
    cool = np.where((z > 800.0) & (z < 900.0), -5.0 / 3600.0, np.where(z < 800.0, -0.5 / 3600.0, 0))
    ccn = _profile(zf, 100e6, 30e6)
    for tag, nifa in (("lo", 1e4), ("mid", 1e6), ("hi", 1e8)):
        add(f"arctic_sc_{tag}", stratus(261.0), ccn, nifa, nifa2d=1e-3 * nifa, dTdt=cool)
        add(f"arctic_cold_{tag}", stratus(249.0), ccn, nifa, nifa2d=1e-3 * nifa, dTdt=cool)
    # seeding plume of ice-nucleating particles in and above the cloud top
    add("arctic_seeded", stratus(257.0), ccn, np.where((z > 750) & (z < 1100), 5e8, 1e5), dTdt=cool)
    # supercooled liquid without any ice, polluted, weak and downward motion
    add("arctic_liquid", stratus(259.0, qi=0.0, qs=0.0, nc=300e6, w=np.where(z < 650, -0.2, 0.02)),
        1500e6, 1e5, dTdt=cool)

    # Deep grid: cirrus, deep convection
    zd = _grid(120.0, 17000.0)
    z = 0.5 * (zd[1:] + zd[:-1])
    Td = np.maximum(300.0 - 6.3e-3 * z, 198.0)
    ci = (z > 9500.0) & (z < 13500.0)
    for tag, nwfa, w in (("clean", 60e6, 0.05), ("polluted", 3000e6, 0.6)):
        add(f"cirrus_koop_{tag}", col(zd, Td, rhl=0.4, w=w, rhi=np.where(
            ci, np.linspace(1.42, 1.72, NZ), 0.0)), nwfa, 1e4)
    add("cirrus_koop_ice", col(zd, Td, rhl=0.4, w=0.3, rhi=np.where(ci, 1.62, 0.0),
                               qi=np.where(ci, 1e-6, 0.0), Di=np.where(z > 11500, 15e-6, 40e-6),
                               qs=np.where(ci & (z < 11000), 2e-5, 0.0)), 300e6, 1e6)
    for tag, nifa in (("lo", 1e4), ("hi", 3e8)):
        add(f"cirrus_dust_{tag}", col(zd, Td, rhl=0.4, w=0.1, rhi=np.where(
            z > 6500.0, np.where(z < 13500.0, 1.33, 0.7), 0.0)), 200e6, nifa)
    mixed = (Td < 273.0) & (Td > 238.0)
    deep = dict(rhl=np.where(z < 1000, 0.8, np.where(z < 9500, 1.01, 0.0)),
                rhi=np.where(z >= 9500, np.where(z < 13000, 1.05, 0.4), 0.0),
                qc=np.where((z > 900) & (Td > 234), 1.5e-3, 0.0),
                qr=np.where(Td > 262, 1.5e-3, np.where(Td > 250, 1e-4, 0.0)), Dr=1.0e-3,
                qi=np.where((Td < 268) & (z < 13000), 1e-4, 0.0), Di=50e-6,
                qs=np.where(Td < 270, np.where(z < 12500, 1e-3, 0.0), 0.0),
                qg=np.where((Td < 278) & (Td > 225), 3e-3, 0.0),
                w=12.0 * np.sin(np.pi * np.clip(z / 13000.0, 0, 1)))
    add("deep_clean", col(zd, Td, nc=40e6, **deep), _profile(zd, 80e6, 40e6),
        _profile(zd, 0.2e6, 0.05e6), dTdt=np.where(mixed, -2e-3, -1e-3))
    add("deep_polluted", col(zd, Td, nc=900e6, **dict(deep, w=2.5 * deep["w"])),
        _profile(zd, 6000e6, 2000e6), _profile(zd, 80e6, 30e6), dTdt=np.where(mixed, -2e-3, -1e-3))
    # heavy snow and graupel sweeping dirty air
    add("storm_scavenging", col(zd, Td - 18.0, rhl=0.9, rhi=np.where(z > 1500, 1.02, 0.0),
                                qs=np.where(z < 9000, 4e-3, 0.0), qg=np.where(z < 7000, 8e-3, 0.0),
                                qr=np.where(z < 800, 4e-3, 0.0), Dr=2.0e-3), 2000e6, 100e6)
    # supercooled rain and cloud, dust from 1e3 to 1e10 per kg over the column
    add("dust_freezing", col(zd, np.maximum(272.5 - 1.5 * np.arange(NZ), 230.0), rhl=1.0, w=0.2,
                             qc=4e-4, nc=np.logspace(7, 9.2, NZ), qr=np.where(z < 9000, 3e-4, 5e-7),
                             Dr=np.linspace(120e-6, 900e-6, NZ)), 500e6, np.logspace(3, 10, NZ)[::-1])
    # droplets below the homogeneous freezing temperature, numbers must follow
    add("homogeneous", col(zd, np.linspace(243.0, 226.0, NZ), rhl=0.99, w=1.0,
                           qc=np.logspace(-9, -3, NZ), nc=np.linspace(20e6, 1200e6, NZ),
                           qr=np.where(np.arange(NZ) % 3 == 0, 3e-7, 0.0), Dr=100e-6), 800e6, 2e6)

    # Low-level warm cloud, fog, evaporation
    zf = _grid(40.0, 4000.0)
    z = 0.5 * (zf[1:] + zf[:-1])
    Tw = np.where(z < 800, 288.0 - 9.0e-3 * z, 284.0 - 5.0e-3 * (z - 800))
    sc = (z > 250) & (z < 800)
    add("marine_sc", col(zf, Tw, rhl=np.where(sc, 1.003, np.where(z < 250, 0.9, 0.4)), w=0.05,
                         qc=np.where(sc, 1.0e-6 * (z - 200), 0.0), nc=35e6,
                         qr=np.where(z < 800, 2e-5, 0.0), Dr=130e-6), _profile(zf, 60e6, 20e6), 1e5,
        dTdt=np.where((z > 700) & (z < 800), -4.0 / 3600.0, 0.0))
    add("marine_sc_seeded", col(zf, Tw, rhl=np.where(sc, 1.003, np.where(z < 250, 0.9, 0.4)), w=0.4,
                                qc=np.where(sc, 1.0e-6 * (z - 200), 0.0), nc=35e6), 2000e6, 1e5)
    fog = z < 300
    add("fog", col(zf, 279.0 + 2.0e-3 * z, rhl=np.where(fog, 1.0005, 0.7), w=np.where(z < 90, -0.02, 0.0),
                   qc=np.where(fog, 3e-4, 0.0), nc=np.where(z < 150, 15e6, 200e6)), 800e6, 1e6)
    add("activation_sweep", col(zf, Tw + 8.0, rhl=np.where(z > 400, 1.01, 0.85),
                           w=np.logspace(-2.5, 2.2, NZ), qc=np.where(z > 400, 1e-3, 0.0), nc=1500e6),
        np.logspace(6.5, 10.5, NZ), 5e6)
    # cloud in dry air: partial and complete evaporation of droplets
    add("evaporating_cloud", col(zf, Tw, rhl=np.tile([0.9999, 0.998, 0.98, 0.9], NZ // 4), w=0.2,
                                 qc=np.repeat(np.logspace(-6, -2.7, NZ // 4), 4),
                                 nc=np.logspace(6.3, 9.3, NZ)), 300e6, 1e6)
    # rain shafts below cloud base: numbers go back to nwfa
    add("rain_shaft", col(zf, Tw + 6.0, rhl=np.linspace(0.55, 0.97, NZ),
                          qr=np.where(z < 2500, np.logspace(-8.5, -2.5, NZ), 0.0),
                          Dr=np.linspace(2.0e-3, 200e-6, NZ)), 100e6, 1e6)
    # cloud ice, snow, graupel falling through 0 C; ni becomes nc
    Tm = 278.0 - 6.0e-3 * z
    add("ice_melting", col(zf, Tm, rhl=np.where(Tm > 274.5, 0.97, 1.001), w=0.3,
                           qi=np.where(Tm < 275.5, 5e-5, 0.0), Di=40e-6,
                           qc=np.where(np.abs(Tm - 273.15) < 2, 1e-4, 0.0), nc=80e6,  # const-ok: 0 C
                           qs=np.where(Tm < 276, 3e-4, 0.0), qg=np.where(Tm < 277, 2e-4, 0.0),
                           qr=np.where(Tm > 274, 2e-4, 0.0)), 400e6, 3e6)
    # aerosols outside the bounds, also below zero as advection can leave them:
    # with cloud, in clear ice-supersaturated air and in dry air (mp_thompson
    # returns early and only the emission acts)
    odd_w = np.tile([0.0, -2e5, 1e6, 2e7, 9.5e9, 1.2e10, 4e10, 3e8], NZ // 8)
    odd_i = np.tile([0.0, -3.0, 4e3, 2e4, 1e6, 9.9e9, 2e10, 5e10], NZ // 8)
    add("bounds_cloud", stratus(261.0), odd_w, odd_i, nwfa2d=5e4, nifa2d=300.0)
    add("bounds_clear_ice", stratus(247.0, qc=0.0, qi=0.0, qs=0.0, rhl=0.0, rhi=1.03), odd_i, odd_w,
        nwfa2d=5e4, nifa2d=300.0)
    add("bounds_dry", col(zf, Tw, rhl=0.3), odd_w, odd_i, nwfa2d=5e4, nifa2d=300.0)
    # numbers unset (a start from an analysis has mass but no number)
    add("unset_numbers", stratus(255.0, nc=0.0, ni=0.0, qr=np.where(cloud, 1e-6, 0.0), nr=0.0), ccn, 1e6)
    # high terrain, thin air
    add("mountain_cap", col(zf, 262.0 - 6.0e-3 * z, ps=62000.0, rhl=np.where(z < 1200, 1.004, 0.5),
                            w=2.0, qc=np.where(z < 1200, 3e-4, 0.0), nc=250e6,
                            qi=np.where(z < 1200, 1e-6, 0.0), qs=np.where(z < 1500, 1e-4, 0.0)),
        _profile(zf, 50e6, 45e6), 0.5e6)
    return cols


def build_points(ncol=40):
    """Random levels, 1e9 m deep so that what falls into the next one is about
    1e-8 of it: wide coverage of species, temperature, saturation, updraught
    and aerosol numbers."""
    from legoesm import constants as C
    rng = np.random.RandomState(280)
    n = ncol * NZ

    def lg(lo, hi):
        return 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), n)

    def some(p, x):
        return np.where(rng.rand(n) < p, x, 0.0)

    def f4(x):                        # 24-bit numbers: half the size once compressed
        return np.asarray(x, dtype=np.float32).astype(np.float64)

    T = f4(rng.uniform(200.0, 303.0, n))
    p = f4(np.maximum(1.0e5 * (T / 288.0) ** (C.g / (C.R_d * 0.0065)), 1.0e4))  # coeff-ok: std lapse
    kind = rng.rand(n)
    near = 1.0 + rng.choice([-1.0, 1.0], n) * lg(1e-7, 2e-2)
    rhl = np.where(kind < 0.4, near, rng.uniform(0.3, 1.0, n))
    qsl, qsi = mf._sat(p, T, False), mf._sat(p, T, True)
    ice = (kind > 0.7) & (T < C.T_freeze)
    qv = np.where(ice, np.minimum(rng.uniform(0.7, 1.75, n) * qsi, 1.02 * qsl), rhl * qsl)
    qc, qi = some(0.5, lg(1e-8, 3e-3)), np.where(T < 279.0, some(0.5, lg(1e-9, 6e-3)), 0.0)
    qr = np.where(T > 233.0, some(0.5, lg(1e-9, 1.5e-2)), 0.0)
    qs, qg = np.where(T < 281.0, some(0.5, lg(1e-9, 5e-3)), 0.0), some(0.4, lg(1e-9, 2e-2))
    qg = np.where(T < 285.0, qg, 0.0)
    # below the last rain content of the tables, see DEFECT in the module docstring
    qr = np.minimum(qr, 0.99e-2 / (0.622 * p / (287.04 * T * (qv + 0.622))))  # const-ok: WRF's density
    v = dict(T=T, p=p, dz=np.full(n, 1.0e9), w=lg(3e-3, 150.0) * rng.choice([1, 1, 1, 1, -1], n),
             qv=qv, qc=qc, qi=qi, qr=qr, qs=qs, qg=qg,
             ni=np.where(qi > 0, qi / (np.pi / 6 * 890.0 * lg(4e-6, 4e-4) ** 3), 0.0),
             nr=np.where(qr > 0, qr / (np.pi / 6 * 1000.0 * lg(1.2e-5, 3e-3) ** 3), 0.0),
             nc=np.where(qc > 0, some(0.95, lg(1e6, 2.5e9)), 0.0), nwfa=lg(3e6, 3e10),
             nifa=lg(1e3, 3e10), dTdt=np.zeros(n))
    cols = []
    for i in range(ncol):
        c = {k: x[i * NZ:(i + 1) * NZ] if k == "qv" else f4(x[i * NZ:(i + 1) * NZ]) for k, x in v.items()}
        cols.append((f"points_{i:02d}", dict(c, nwfa2d=0.0, nifa2d=0.0)))
    return cols


def build_limits():
    """Cells that do not feed each other (dz = 1e9 m) at two limits which the
    other columns miss: solution drops freeze while deposition uses up the
    vapour (ratio of line 2862), and droplets evaporate to between 99 and 100
    per cent (the 0.99 of the evaporation branch)."""
    from legoesm import constants as C
    zero, one = np.zeros(NZ), np.ones(NZ)
    base = dict({v: zero for v in ("qc", "qi", "qr", "qs", "qg", "ni", "nr", "nc", "dTdt")},
                dz=1.0e9 * one, w=0.3 * one, nwfa2d=0.0, nifa2d=0.0)
    T, p = np.linspace(222.0, 190.0, NZ), np.geomspace(3.0e4, 1.0e4, NZ)
    ni = np.tile([1e5, 8e5], NZ // 2) / (p / (C.R_d * T))        # per kg, below 999e3 per m^3
    cols = [("koop_vapour_limit", dict(
        base, T=T, p=p, qv=np.linspace(1.55, 1.75, NZ) * mf._sat(p, T, True), ni=ni,
        qi=np.pi / 6.0 * 890.0 * 60e-6 ** 3 * ni, nwfa=1e9 * one, nifa=1e5 * one))]
    for T0, rh in ((290.0, 0.75), (268.0, 0.8)):
        T, p = T0 * one, 9.0e4 * one
        qs = mf._sat(p, T, False)
        a = (2.5e6 - 2112.0 * (T - C.T_freeze)) ** 2 / (1004.0 * 461.5 * T * T)  # const-ok: WRF's values
        gone = (1.0 - rh) * qs                      # solves qs*exp(-a*gone) + gone = rh*qs
        for _ in range(8):
            gone -= (qs * np.exp(-a * gone) - gone - rh * qs) / (-a * qs * np.exp(-a * gone) - 1.0)
        cols.append((f"cloud_edge_{T0:.0f}", dict(
            base, T=T, p=p, qv=rh * qs, qc=gone * np.linspace(0.97, 1.05, NZ), nc=5e8 * one,
            nwfa=1e8 * one, nifa=1e5 * one)))
    return cols


SEQ = ("arctic_sc_mid", "arctic_seeded", "arctic_cold_hi", "cirrus_koop_polluted", "riming",
       "deep_polluted", "marine_sc", "ice_melting")


def column_sets():
    """{set: (columns, dt, aer_init_opt, nstep, nout)}"""
    cols, pts = build_columns(), build_points()
    still = [(n, dict(c, dTdt=np.zeros(NZ))) for n, c in cols]
    by = dict(cols)
    return {"dt300": (still, 300.0, 1, 1, 1), "dt60": (still, 60.0, 1, 1, 1),
            "guess": (still, 60.0, 2, 1, 1), "points": (pts, 60.0, 1, 1, 1),
            "points_guess": (pts[: len(pts) // 2], 1200.0, 2, 1, 1),
            "limits": (build_limits(), 300.0, 1, 1, 1),
            "seq": ([(n, by[n]) for n in SEQ], 20.0, 1, 60, 20)}


def run_columns(build, run, tag, cols, dt, opt, nstep, nout):
    """Returns (inputs, results every nout steps, process rates of every step)."""
    ncol = len(cols)
    x = {v: np.stack([np.asarray(c[v], dtype=np.float64) for _, c in cols])
         for v in FIN + ("dTdt", "nwfa2d", "nifa2d")}
    payload = ([_i4(1, ncol, NZ, nstep, 1, opt), np.float64(dt)] +
               [x[v] for v in FIN + ("dTdt", "nwfa2d", "nifa2d")])
    res, dmp = _run(build, run, payload, tag)
    m = ncol * NZ
    res = res.reshape(nstep, len(STATE) * m + 3 * ncol)
    dmp = dmp.reshape(nstep, len(patch_dump.NAMES) * m + 4 * ncol)
    kept = slice(nout - 1, None, nout)

    def fields(a, names, shape):
        k = int(np.prod(shape))
        f = {n: np.stack([r[j * k:(j + 1) * k].reshape(shape, order="F") for r in a])
             for j, n in enumerate(names)}
        return {n: (v if nstep > 1 else v[0]) for n, v in f.items()}

    out = {f"out_{n}": v for n, v in fields(res[kept], STATE, (ncol, NZ)).items()}
    out |= fields(res[kept, len(STATE) * m:], mf.PPT, (ncol,))
    out |= {f"ten_{n}": v for n, v in fields(dmp[kept], patch_dump.TEN, (ncol, NZ)).items()}
    out |= fields(dmp[kept, len(patch_dump.NAMES) * m:], PPT, (ncol,))
    # the four amounts make up what mp_gt_driver returns
    np.testing.assert_allclose(out["pptrain"] + out["pptsnow"] + out["pptgraul"] + out["pptice"],
                               out["rainncv"], rtol=1e-12, atol=0.0)
    d = fields(dmp, patch_dump.NAMES, (ncol, NZ))
    if d["racg_row"].max() > 37 * 37:
        raise SystemExit(f"{tag}: the Fortran read past the end of its rain-graupel tables")
    return x, out, {n: d[n] for n in patch_dump.NAMES[len(patch_dump.TEN):]}


def paths(x, out, d, dt, opt):
    """{path: bool per (step,) column and level}: where each path acted, from
    the dump ``d``.  What also needs the state before the step is counted for the
    one-step sets only."""
    p = {}
    for s, t in (("rain", "r"), ("snow", "s"), ("graupel", "g")):
        p[f"scavenging_{s}_ccn"] = d[f"pna_{t}ca"] > 0
        p[f"scavenging_{s}_dust"] = d[f"pnd_{t}cd"] > 0
    p["deposition_nucleation"] = d["pni_inu"] > 0
    p["koop_freezing"] = d["pni_iha"] > 0
    p["activation"] = d["pnc_wcd"] > 0
    p["condensation_no_new_droplets"] = (d["prw_vcd"] > 0) & (d["pnc_wcd"] == 0)
    p["droplets_evaporate_partly"] = (d["pnc_wcd"] < 0) & (d["evap_all"] == 0)
    p["droplets_evaporate_all"] = d["evap_all"] > 0
    p["rain_evaporation_returns_number"] = d["pnr_rev"] > 0
    p["droplet_fall"] = d["vtck"] > 0
    p["ice_melts_to_droplets"] = d["melt_qi"] > 0
    p["droplets_freeze_homogeneously"] = d["frz_qc"] > 0
    p["surface_emission"] = (x["nwfa2d"] + x["nifa2d"])[:, None] > 0
    if out["out_T"].ndim == 3:
        return p
    # mp_thompson's own density of the state it is given
    rho = 0.622 * x["p"] / (287.04 * x["T"] * (np.maximum(1e-10, x["qv"]) + 0.622))  # const-ok: its literals
    # the freezing tables, which the dust number indexes, serve contents above 1e-6 kg/m^3
    p["dust_freezing_cloud"] = (d["pni_wfz"] > 0) & (x["qc"] * rho > 1e-6)
    p["dust_freezing_rain"] = (d["pnr_rfz"] + d["pni_rfz"] > 0) & (x["qr"] * rho > 1e-6)
    p["nc_unset"] = (x["qc"] > 1e-12) & (x["nc"] == 0)
    done = d["rho"] > 0                                    # did not return early
    p["early_return"] = ~done
    for v, lo in (("nwfa", 11.1e6), ("nifa", 0.5e6 * 0.01)):
        lo, hi = (lo, 9999.0e6) if opt < 2 else (0.0, np.inf)
        for when, n in (("first", x[v] * rho), ("final", x[v] + out[f"ten_{v}ten"] * dt)):
            p[f"{v}_raised_to_{when}_bound"] = done & (n < lo)
            if opt < 2:
                p[f"{v}_cut_to_{when}_bound"] = done & (n > hi)
    return p


def columns_fixture(build, run, meta, debug=None):
    data, info, counts = {}, {}, {}
    for tag, (cols, dt, opt, nstep, nout) in column_sets().items():
        x, out, rates = run_columns(build, run, tag, cols, dt, opt, nstep, nout)
        names = [n for n, _ in cols]
        data |= {f"{tag}_{k}": v for k, v in (x | out).items() if k != "dTdt" or nstep > 1}
        data |= {f"{tag}_dt": np.float64(dt), f"{tag}_aer_init_opt": np.int64(opt),
                 f"{tag}_names": np.array(names)}
        if nstep > 1:
            data[f"{tag}_steps"] = np.arange(nout, nstep + 1, nout)
        info[tag] = dict(dt=dt, aer_init_opt=opt, nstep=nstep, ncol=len(cols))
        for k, v in paths(x, out, rates, dt, opt).items():
            v = v.any(axis=0) if v.ndim == 3 else v
            counts.setdefault(k, {})[tag] = [int(v.any(axis=1).sum()), int(v.sum())]
        if debug:
            np.savez_compressed(Path(debug) / f"rates_{tag}.npz", names=np.array(names), **x, **out, **rates)
    return data, dict(meta, sets=info, paths_columns_levels=counts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrf", required=True, help="WRF checkout (v4.8.0) or a copy of its phys/ and run/")
    ap.add_argument("--build", required=True, help="build dir; build.sh recompiles into it")
    ap.add_argument("--run", required=True, help="scratch dir for driver I/O and table caches")
    ap.add_argument("--out", required=True, help="directory of the two fixtures")
    ap.add_argument("--debug", help="directory for all process rates of every set (not committed)")
    ap.add_argument("--only", choices=("functions", "columns"))
    a = ap.parse_args(argv)
    run, out = Path(a.run).resolve(), Path(a.out).resolve()
    run.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(a.wrf) / "run" / CCN_FILE, run / CCN_FILE)
    ccn = _sha(run / CCN_FILE)
    if ccn != CCN_SHA256:
        raise SystemExit(f"{CCN_FILE} sha256 {ccn}, expected {CCN_SHA256}")
    for name, sha in TABLES_SHA256.items():
        if (run / name).exists() and _sha(run / name) != sha:
            print(f"{name} is not the recorded table: computing it again")
            (run / name).unlink()
    meta = dict(mf.META, **mf.provenance(a.wrf), ccn_activate_sha256=ccn,
                oracle="WRF phys/module_mp_thompson.F (mp_physics=28, wif_input_opt=1)",
                driver="scripts/validate/oracle/thompson/thompson_aero_driver.F90 "
                       "(thompson_init + mp_gt_driver)",
                dump_matches_unpatched_bitwise=True)
    build = Path(a.build).resolve()
    # always rebuild from the verified sources so no stale binary supplies the oracle
    subprocess.run(["bash", str(HERE / "build.sh"), a.wrf, str(build)], check=True)
    if a.only != "columns":
        data, m = functions_fixture(build, run, meta)
        m["tables_sha256"] = {n: _sha(run / n) for n in TABLES_SHA256}
        np.savez_compressed(out / "thompson_wrf_aerosol_functions.npz", meta=json.dumps(m), **data)
        print("FUNCTIONS_OK", (out / "thompson_wrf_aerosol_functions.npz").stat().st_size)
    if a.only != "functions":
        data, m = columns_fixture(build, run, meta, a.debug)
        m["tables_sha256"] = {n: _sha(run / n) for n in TABLES_SHA256}
        np.savez_compressed(out / "thompson_wrf_aerosol.npz", meta=json.dumps(m), **data)
        print("COLUMNS_OK", (out / "thompson_wrf_aerosol.npz").stat().st_size)
        for k, v in m["paths_columns_levels"].items():
            print(f"  {k:36s}", v)


if __name__ == "__main__":
    main()
