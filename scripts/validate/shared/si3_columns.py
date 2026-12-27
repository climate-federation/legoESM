"""SI3 category columns and ORCA2 deck for bit comparisons."""
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.nemo_namelist import overlay, parse_namelist
from legoesm.ice import bitz_lipscomb as bl

DATA = Path(__file__).resolve().parents[3] / "tests/ice/unit/data" / "orca2_sas_ice_expref"
# phycst.f90:50,68-76 and eosbn2.f90:1944-1945 (ln_teos10); epsi10/epsi20 from par_ice.
RT0, RHOS, RHOI, RCND_I, RCPI, RLFUS, RTMLT = 273.15, 330.0, 917.0, 2.034396, 2096.7, 0.3333601e06, 0.054  # const-ok: independent oracle transcribes the record build's phycst literals, never the model's constants
RHO0, RCP = 1026.0, 3991.86795711963
EPSI10, EPSI20 = 1.0e-10, 1.0e-20
R1_RHOI, R1_RHOS, R1_RCPI = 1.0 / RHOI, 1.0 / RHOS, 1.0 / RCPI
RDT = 10800.0  # ORCA2_SAS_ICE rn_Dt x nn_fsbc
JPL, NLAY_I, NLAY_S = 5, 10, 5
NPTI = (7, 3, 11, 1, 5)
FLUXES = list(bl.SI3DHFluxes._fields)


# Per-site hooks for the survivor tests: SWAP flips one site's emitted roles (a plant);
# TIES counts ties whose operands differ in bits (signed zeros) or carry a NaN.
SWAP: set = set()
TIES: dict = {}


def _tie(dst, src, site):
    if site is not None and (dst != dst or src != src
                             or (dst == src and math.copysign(1.0, dst) != math.copysign(1.0, src))):
        TIES[site] = TIES.get(site, 0) + 1
    return (src, dst) if site in SWAP else (dst, src)


def MAXSD(dst, src, site=None):  # noqa: N802 - x86 `maxsd src, dst`
    dst, src = _tie(dst, src, site)
    return dst if dst > src else src


def MINSD(dst, src, site=None):  # noqa: N802 - x86 `minsd src, dst`
    dst, src = _tie(dst, src, site)
    return dst if dst < src else src


def SUM(xs):  # noqa: N802
    acc = 0.0
    for x in xs:
        acc = acc + x
    return acc


def _deck():
    v = overlay(parse_namelist(DATA / "namelist_ice_ref", "ice"), parse_namelist(DATA / "namelist_ice_cfg", "ice"))

    def g(group, name):
        value = v[("ice", group, name.lower())][0]
        if name.startswith(("nn_", "jpl", "nlay")):  # INTEGER in ice.f90/par_ice.f90; the parser yields floats
            assert float(value).is_integer(), (name, value)
            return int(value)
        return value

    return {
        "jpl": g("nampar", "jpl"), "nlay_i": g("nampar", "nlay_i"), "nlay_s": g("nampar", "nlay_s"),
        "ln_virtual_itd": g("nampar", "ln_virtual_itd"),
        "rn_cnd_s": g("namthd_zdf", "rn_cnd_s"), "rn_kappa_i": g("namthd_zdf", "rn_kappa_i"),
        "rn_kappa_s": g("namthd_zdf", "rn_kappa_s"), "ln_cndi_P07": g("namthd_zdf", "ln_cndi_P07"),
        "ln_zdf_chkcvg": g("namthd_zdf", "ln_zdf_chkcvg"),
        "nn_qtrice": g("namsbc", "nn_qtrice"), "nn_snwfra": g("namsbc", "nn_snwfra"),
        "ln_cndflx": g("namsbc", "ln_cndflx"), "ln_cndemulate": g("namsbc", "ln_cndemulate"),
        "rn_snwblow": g("namsbc", "rn_snwblow"), "ln_icedH": g("namthd", "ln_icedH"),
        "rn_sinew": g("namthd_sal", "rn_sinew"), "nn_icesal": g("namthd_sal", "nn_icesal"),
    }


# --------------------------------------------------------------------------- inputs
KINDS = ("cold", "melt", "nosnow", "thin", "flood", "gone", "deposit", "warmsnow", "brine")


def _cell(rng, kind):
    n, m = NLAY_I, NLAY_S
    h_i = {"cold": 1.6, "melt": 0.9, "nosnow": 2.2, "thin": 0.04, "flood": 0.3, "gone": 0.012,
           "deposit": 1.1, "warmsnow": 0.7, "brine": 0.5}[kind] * (1.0 + 0.1 * rng.random())
    h_s = {"cold": 0.3, "melt": 0.08, "nosnow": 0.0, "thin": 0.002, "flood": 0.55, "gone": 0.0,
           "deposit": 0.0, "warmsnow": 0.0, "brine": 0.05}[kind] * (1.0 + 0.1 * rng.random())
    t_bo = RT0 - 1.8 - 0.1 * rng.random()
    t_su = {"melt": RT0 - 0.01, "thin": RT0 - 2.0, "gone": RT0 - 0.5}.get(kind, RT0 - 15.0 - 10.0 * rng.random())
    sz = [MAXSD(0.1, 2.0 + 4.0 * rng.random() * (k + 1) / n) for k in range(n)]
    if kind == "brine":  # melting point below t_bo near the base: ZDF clamps there, DH melts internally
        sz = [2.0 + 38.0 * (k + 1) / n for k in range(n)]
    t_i = [t_su + (t_bo - t_su) * (k + 0.5) / n for k in range(n)]
    t_i = [min(t, RT0 - RTMLT * s - 1.0e-3) for t, s in zip(t_i, sz)]
    if kind == "brine":  # lower layers enter at their melting point under a warmer base
        t_i[n - 3:] = [-(RTMLT * s) + RT0 for s in sz[n - 3:]]
    t_s = [t_su + (t_i[0] - t_su) * (k + 0.5) / m if h_s > 0 else RT0 for k in range(m)]
    if kind == "warmsnow":
        t_s = [RT0 + 0.5] * m
    e_i = []
    for t, s in zip(t_i, sz):
        ztm = -RTMLT * s
        e_i.append(RHOI * (RCPI * (ztm - (t - RT0)) + RLFUS * MAXSD(1.0 - ztm / MINSD(t - RT0, -EPSI10), 0.0) - RCP * ztm))
    e_s = [RHOS * (RCPI * (RT0 - t) + RLFUS) for t in t_s]
    a_i = 0.1 + 0.18 * rng.random()
    c = dict(h_i=h_i, h_s=h_s, t_su=t_su, t_i=t_i, t_s=t_s, e_i=e_i, e_s=e_s, sz_i=sz, a_i=a_i,
             at_i=min(0.997, 5 * a_i), t_bo=t_bo, s_i=SUM(sz) / n, sss=34.0 + rng.random(),
             sst=-1.7 - 0.1 * rng.random())
    c["qns_ice"] = {"melt": 260.0, "thin": 150.0, "gone": 40.0}.get(kind, -60.0 - 20.0 * rng.random())
    c["qsr_ice"] = {"melt": 180.0, "thin": 90.0}.get(kind, 20.0 * rng.random())
    c["dqns_ice"] = -(8.0 + 4.0 * rng.random())
    c["qtr_ice_top"] = {"nosnow": 12.0, "thin": 30.0, "cold": 0.0}.get(kind, 25.0 * rng.random())
    c["qsb_ice_bot"] = {"gone": 600.0, "melt": 15.0}.get(kind, -5.0 * rng.random())
    c["fhld"] = {"gone": 900.0}.get(kind, 0.0)
    c["frq_m"] = 1.0
    c["sprecip"] = {"cold": 2.0e-5, "melt": 1.0e-6}.get(kind, 0.0)
    c["qprec_ice"] = {"cold": -RHOS * (RLFUS + 5.0 * RCPI)}.get(kind, 0.0)
    c["evap_ice"] = {"deposit": -3.0e-6, "cold": 1.0e-6}.get(kind, 2.0e-6 * rng.random())
    c["hfx_err_dif"] = 0.25 * rng.standard_normal()
    c["hfx_dif"] = -0.0
    for k in FLUXES:
        c["flux_" + k] = [-0.0, 0.0, 1.0e-3 * rng.standard_normal()][int(rng.integers(3))]
    return c


def _categories(seed=0):
    rng = np.random.default_rng(seed)
    return [[_cell(rng, KINDS[(jl + j) % len(KINDS)]) for j in range(npti)] for jl, npti in enumerate(NPTI)]


ARRAY_KEYS = ("h_i", "h_s", "t_su", "t_i", "t_s", "e_i", "e_s", "sz_i", "a_i", "at_i", "t_bo", "s_i", "sss",
              "sst", "qns_ice", "qsr_ice", "dqns_ice", "qtr_ice_top", "qsb_ice_bot", "fhld", "frq_m", "sprecip",
              "qprec_ice", "evap_ice", "hfx_err_dif", "hfx_dif")


def _entry(cells):
    cpu = jax.devices("cpu")[0]
    entry = {k: jax.device_put(jnp.asarray(np.array([c[k] for c in cells], dtype=np.float64)), cpu)
             for k in ARRAY_KEYS}
    fluxes = bl.SI3DHFluxes(*(jax.device_put(jnp.asarray(np.array([c["flux_" + k] for c in cells])), cpu)
                              for k in FLUXES))
    return entry, fluxes


NML = {
    "nn_icesal": 4,
    "ln_drainage": True,
    "ln_flushing": True,
    "rn_simin": 0.1,
    "rn_sinew": 0.75,
    "rn_sal_himin": 0.1,
    "nn_liquidus": 2,
    "nn_drainage": 50,
    "nn_flushing": 5,
    "rn_flushrate": 0.3,
    "rn_vbrc": 0.05,
    "nn_sal_scheme": 1,
    "rn_alpha_RJW": 0.03,
    "rn_Rc_RJW": 8.0,
    "ln_sal_chk": False,
}
