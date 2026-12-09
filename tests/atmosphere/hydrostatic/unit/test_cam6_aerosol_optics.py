"""CAM6 modal aerosol optics (radiation/cam6_aerosol_optics.py).

Oracle: gfortran build of the verbatim CAM routines (kohler, makoh_quartic,
makoh_cubic, binterp) plus cited statement blocks of calcsize/calcdry/
wateruptake/modal_aero_sw/lw, ``scripts/validate/cam6_aerosol_optics_oracle.F90``;
cases/expected in the same folder (48 cells: 4 modes x 12 regimes, tables read
straight from the pinned CAM6 property files).  Tolerance fp64 rtol 1e-12 (the
CAM6 oracle tolerance, user decision v8 20a).

RULE 5 (smooth relative-humidity clips and hysteresis, ``rh_sharpness``):
hard limit == oracle; default gap stored per case; check_grads at the default.
"""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.radiation import cam6_aerosol_optics as cao  # noqa: E402

_DIR = Path(__file__).resolve().parents[4] / "scripts" / "validate"
_NSW, _NLW = 14, 16


def _read():
    tok = iter((_DIR / "cam6_aerosol_optics_oracle_cases.txt").read_text().split())
    nxt = lambda n: np.array([float(next(tok)) for _ in range(n)])
    tp = [tuple(float(w.split("=")[1]) for w in l.split())
          for l in (_DIR / "cam6_aerosol_optics_oracle_cases_TP.txt").read_text().splitlines() if l]
    assert len(tp) == 48 and tp[:12] * 4 == tp      # same 12 (T, p) cells for every mode
    tp = tp[:12]
    modes = []
    for _ in range(int(next(tok))):
        _m, nlev, nspec = (int(next(tok)) for _ in range(3))
        sig, dg, dglo, dghi, rhc, rhd = nxt(6)
        dens, hyg = nxt(nspec), nxt(nspec)
        spec = [[nxt(_NSW), np.abs(nxt(_NSW)), nxt(_NLW), np.abs(nxt(_NLW))] for _ in range(nspec)]
        water = [nxt(_NSW), np.abs(nxt(_NSW)), nxt(_NLW), np.abs(nxt(_NLW))]
        rtsw, itsw = nxt(_NSW * 7).reshape(_NSW, 7), nxt(_NSW * 10).reshape(_NSW, 10)
        rtlw, itlw = nxt(_NLW * 7).reshape(_NLW, 7), nxt(_NLW * 10).reshape(_NLW, 10)
        tabs = [nxt(n * 350).reshape(n, 10, 7, 5) for n in (_NSW, _NSW, _NSW, _NLW)]
        lev = [nxt(nspec + 5) for _ in range(nlev)]
        modes.append(dict(sig=sig, dg=dg, dglo=dglo, dghi=dghi, rhc=rhc, rhd=rhd, dens=dens, hyg=hyg,
                          spec=spec, water=water, rt=(rtsw, itsw, rtlw, itlw), tabs=tabs, lev=np.array(lev)))
    exp = [np.array([float(x) for x in l.split()]) for l in
           (_DIR / "cam6_aerosol_optics_oracle_expected.txt").read_text().splitlines() if l.strip()]
    return modes, tp, exp


def _tables(modes):
    """Cam6AerosolOpticsTables from the oracle cases (one entry per mode)."""
    t = lambda f: tuple(f(md) for md in modes)
    m0 = modes[0]
    return cao.Cam6AerosolOpticsTables(
        hyam=None, hybm=None, p0=None,
        sigmag=np.array([md["sig"] for md in modes]), dgnum=np.array([md["dg"] for md in modes]),
        dgnumlo=np.array([md["dglo"] for md in modes]), dgnumhi=np.array([md["dghi"] for md in modes]),
        rhcrystal=np.array([md["rhc"] for md in modes]), rhdeliques=np.array([md["rhd"] for md in modes]),
        specdens=t(lambda md: md["dens"]), spechygro=t(lambda md: md["hyg"]),
        spec_sw_re=t(lambda md: np.stack([s[0] for s in md["spec"]])),
        spec_sw_im=t(lambda md: np.stack([s[1] for s in md["spec"]])),
        spec_lw_re=t(lambda md: np.stack([s[2] for s in md["spec"]])),
        spec_lw_im=t(lambda md: np.stack([s[3] for s in md["spec"]])),
        water_sw_re=m0["water"][0], water_sw_im=m0["water"][1],
        water_lw_re=m0["water"][2], water_lw_im=m0["water"][3],
        extpsw=t(lambda md: md["tabs"][0]), abspsw=t(lambda md: md["tabs"][1]),
        asmpsw=t(lambda md: md["tabs"][2]), absplw=t(lambda md: md["tabs"][3]),
        refrtabsw=t(lambda md: md["rt"][0]), refitabsw=t(lambda md: md["rt"][1]),
        refrtablw=t(lambda md: md["rt"][2]), refitablw=t(lambda md: md["rt"][3]),
    )


def _port_mode(tabs, md, m, tp, sharpness, lev=None):
    """Port on the 12 oracle cells of mode m as one column of 12 levels (CAM band order)."""
    lev = md["lev"] if lev is None else lev
    ns = len(md["dens"])
    mmr = jnp.asarray(lev[:, :ns].T)[:, None, :]
    num, qs, q, cld, mass = (jnp.asarray(lev[:, ns + i])[None, :] for i in range(5))
    T = jnp.asarray([x[0] for x in tp])[None, :]
    p = jnp.asarray([x[1] for x in tp])[None, :]
    rh = cao.clear_sky_relative_humidity(T, p, q, cld, sharpness)
    dg, _, hyg, naer, dryvol, dryrad = cao.calcsize_dry(
        mmr, num, md["dens"], md["hyg"], float(md["sig"]), float(md["dg"]), float(md["dglo"]), float(md["dghi"]))
    wetrad, wtrvol = cao.water_uptake(dryrad, dryvol, hyg, rh, float(md["rhc"]), float(md["rhd"]), sharpness)
    dgw = dg * (wetrad / dryrad)
    qaw = 1.0e3 * naer * wtrvol                                   # CAM rhoh2o (constants.rho_water)
    sw, lw = cao.mode_optics(tabs, m, mmr, dgw, qaw, mass)
    scal = jnp.stack([rh, dg, dryrad, hyg, wetrad, wtrvol, dgw, qaw], axis=-1)[0]
    return scal, [x[0] for x in sw], lw[0], qs


@pytest.fixture(scope="module")
def oracle():
    modes, tp, exp = _read()
    return modes, tp, exp, _tables(modes)


def _expected(exp, m, k):
    b = (m * 12 + k) * 6
    return [np.asarray(exp[b + i], float) for i in range(6)]


@pytest.mark.parametrize("m", range(4))
def test_hard_limit_matches_cam_oracle(oracle, m):
    """rh_sharpness = inf: every cell of every mode matches CAM to rtol 1e-12."""
    modes, tp, exp, tabs = oracle
    scal, sw, lw, _ = _port_mode(tabs, modes[m], m, tp, math.inf)
    for k in range(12):
        e = _expected(exp, m, k)
        # wtrvol / qaerwat are differences wetvol - dryvol and tau_w = tau (1 - pabs/pext):
        # where they cancel, compare at rtol 1e-12 of the uncancelled magnitude (dryvol, tau).
        dryvol = 4.0 / 3.0 * math.pi * e[0][2] ** 3
        for j in range(7):
            np.testing.assert_allclose(float(scal[k][j]), e[0][j], rtol=1e-12,
                                       atol=1e-12 * dryvol if j == 5 else 1e-30, err_msg=f"scal{j} m{m} k{k}")
        np.testing.assert_allclose(float(scal[k][7]), e[0][7], rtol=1e-12,
                                   atol=1e-12 * e[0][7] / max(e[0][5], 1e-300) * dryvol + 1e-30,
                                   err_msg=f"qaerwat m{m} k{k}")
        for i in range(4):
            got, want = np.asarray(sw[i][k]), e[1 + i]
            assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want) + 1e-12 * e[1] + 1e-30), (
                f"sw{i} m{m} k{k}", got, want)
        np.testing.assert_allclose(np.asarray(lw[k]), e[5], rtol=1e-12, atol=1e-30, err_msg=f"lw m{m} k{k}")


def test_oracle_qs_is_model_qsat(oracle):
    """The qs fed to the Fortran is the model's CAM Goff-Gratch qsat_water."""
    from legoesm.thermo import saturation_specific_humidity_goff_gratch as qsat
    modes, tp, _, _ = oracle
    ns = len(modes[0]["dens"])
    got = np.array([float(qsat(jnp.asarray(T), jnp.asarray(p))) for T, p in tp])
    np.testing.assert_allclose(got, modes[0]["lev"][:, ns + 1], rtol=1e-14)


# Stored RULE 5 gaps at the default rh_sharpness = 200: relative difference of the
# visible-band (CAM band 10, 16000-22650 cm-1) layer extinction default vs hard
# limit, per mode (rows) and oracle cell (columns).  Measured 2026-12-08 by
# amip_runs/aercam6_1208/scripts/measure_gaps.py.  A change of the smooth form or
# its default re-measures these.
_GAPS_VIS = (
    (1.960860532e-15, 3.966774810e-16, 0.0, -2.793673250e-07, -1.942419783e-04, -1.553360458e-07,
     -1.422108246e-02, -4.042800025e-09, 0.0, 0.0, 0.0, 0.0),
    (9.353532920e-16, 5.141705096e-16, 0.0, -4.924931065e-07, -2.058126840e-04, -1.501777395e-07,
     -2.082635640e-02, -4.556745978e-09, 0.0, 0.0, 0.0, 0.0),
    (-1.911370150e-15, 6.609353778e-16, 0.0, -2.380745765e-07, -1.344486834e-04, -1.252950531e-07,
     -1.258061386e-02, -2.933024460e-09, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, -1.866468422e-15, -2.723495553e-14, 0.0, -5.585927983e-12, 0.0, 0.0, 0.0, 0.0, 0.0),
)


def _vis(sw):
    return np.asarray(sw[0])[:, cao.CAM_SW_VIS_BAND]


def test_default_gap_per_case(oracle):
    """rh_sharpness default: each cell's visible extinction differs from CAM by the stored gap."""
    modes, tp, _, tabs = oracle
    default = cao.Cam6AerosolOpticsConfig(data_dir="").rh_sharpness
    for m in range(4):
        _, hard, _, _ = _port_mode(tabs, modes[m], m, tp, math.inf)
        _, soft, _, _ = _port_mode(tabs, modes[m], m, tp, default)
        h, s = _vis(hard), _vis(soft)
        gap = np.where(h != 0.0, (s - h) / np.where(h != 0.0, h, 1.0), s)
        np.testing.assert_allclose(gap, np.asarray(_GAPS_VIS[m]), rtol=1e-6, atol=1e-12,
                                   err_msg=f"mode {m}")


def test_gradient_through_rh_switches_at_default(oracle):
    """check_grads (order 2) of the column visible extinction in q_v at the default."""
    from jax.test_util import check_grads
    modes, tp, _, tabs = oracle
    md = modes[0]
    ns = len(md["dens"])
    sharp = cao.Cam6AerosolOpticsConfig(data_dir="").rh_sharpness
    keep = [1, 2, 3, 4, 6]                      # cells inside / around the hysteresis and clear-sky clips
    lev0 = md["lev"][keep]
    tpk = [tp[i] for i in keep]

    def f(q):
        lev = jnp.asarray(lev0).at[:, ns + 2].set(q)
        _, sw, _, _ = _port_mode(tabs, md, 0, tpk, sharp, lev=lev)
        return jnp.sum(sw[0][:, cao.CAM_SW_VIS_BAND])
    q0 = jnp.asarray(lev0[:, ns + 2])
    g = jax.grad(f)(q0)
    assert np.all(np.isfinite(np.asarray(g))) and np.all(np.asarray(g) > 0.0)
    check_grads(f, (q0,), order=2, modes=["rev"], eps=1e-7 * float(jnp.min(q0)), atol=1e-6, rtol=1e-4)


def test_band_maps_match_rrtmg_and_rrtmgp_edges():
    """CAM RRTMG -> RRTMGP band maps: every RRTMGP band gets one RRTMG band; the edges
    differ only where SW/LW_EDGE_MISMATCH_CM1 say."""
    import netCDF4
    from legoesm.atmosphere.physics.radiation.rrtmgp import rrtmgp as rr
    for fname, cam, mp, mism in (("rrtmgp-gas-sw-g112.nc", cao.CAM_SW_BAND_EDGES_CM1, cao.SW_CAM_BAND_FOR_RRTMGP,
                                  cao.SW_EDGE_MISMATCH_CM1),
                                 ("rrtmgp-gas-lw-g128.nc", cao.CAM_LW_BAND_EDGES_CM1, cao.LW_CAM_BAND_FOR_RRTMGP,
                                  cao.LW_EDGE_MISMATCH_CM1)):
        with netCDF4.Dataset(Path(rr.__file__).resolve().parent / "optics" / "rrtmgp_data" / fname) as d:
            lim = np.asarray(d["bnd_limits_wavenumber"][:], float)
        assert sorted(mp) == list(range(len(cam))) and lim.shape == (len(cam), 2)
        diffs = set()
        for j, i in enumerate(mp):
            for a, b in zip(lim[j], cam[i]):
                if abs(a - b) > 1e-6:
                    diffs.add((float(a), float(b)))
        assert diffs == set(mism), (fname, diffs)
    assert cao.CAM_SW_BAND_EDGES_CM1[cao.CAM_SW_VIS_BAND] == (16000.0, 22650.0)
    assert cao.SW_CAM_BAND_FOR_RRTMGP[cao.RRTMGP_SW_VIS_BAND] == cao.CAM_SW_VIS_BAND


def test_rescale_requires_target_and_hits_it(oracle):
    """rescale_to_macv2sp_vis: refuses without a target; with one, the visible column equals it."""
    modes, tp, _, tabs = oracle
    ncol, nlev = 2, 12
    T = jnp.asarray([[x[0] for x in tp]] * ncol)
    p = jnp.asarray([[x[1] for x in tp]] * ncol)
    ph = jnp.concatenate([p[:, :1] * 0.5, 0.5 * (p[:, 1:] + p[:, :-1]), p[:, -1:] + 500.0], axis=1)
    ph = jnp.sort(ph, axis=1)
    num = jnp.stack([jnp.full((ncol, nlev), md["lev"][0, len(md["dens"])]) for md in modes])
    mass = tuple(jnp.broadcast_to(jnp.asarray(md["lev"][0, :len(md["dens"])])[:, None, None],
                                  (len(md["dens"]), ncol, nlev)) for md in modes)
    q = 0.5 * jnp.asarray([[modes[0]["lev"][k, len(modes[0]["dens"]) + 1] for k in range(12)]] * ncol)
    cf = jnp.zeros((ncol, nlev))
    cfg = cao.Cam6AerosolOpticsConfig(data_dir="", rescale_to_macv2sp_vis=True)
    with pytest.raises(ValueError, match="rescale_to_macv2sp_vis"):
        cao.cam6_aerosol_optics(tabs, cfg, num, mass, T, p, ph, q, cf)
    tgt = jnp.asarray([0.1, 0.2])
    out = cao.cam6_aerosol_optics(tabs, cfg, num, mass, T, p, ph, q, cf, tgt)
    np.testing.assert_allclose(np.asarray(out.aod_vis), np.asarray(tgt), rtol=1e-12)
    base = cao.cam6_aerosol_optics(tabs, cfg._replace(rescale_to_macv2sp_vis=False), num, mass, T, p, ph, q, cf)
    assert out.moments_sw.shape == (ncol, nlev, 3, _NSW) and out.abs_lw.shape == (ncol, nlev, _NLW)
    ratio = np.asarray(out.abs_lw).sum((1, 2)) / np.asarray(base.abs_lw).sum((1, 2))
    np.testing.assert_allclose(ratio, np.asarray(tgt) / np.asarray(base.aod_vis), rtol=1e-12)
