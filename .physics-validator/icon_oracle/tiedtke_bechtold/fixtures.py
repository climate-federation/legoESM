"""Input fixtures for the ICON Tiedtke-Bechtold oracle (votes D4-D6, RULES.md).

Columns: the 24 input columns of tests/atmosphere/oracle_fixtures/bechtold_ifs.npz
(sets L32 x16, L137 x5, STRESS x3).  ICON-only inputs are built here, the same
numbers going to the oracle and to the port:
  pgeo/pgeoh   geopotential above the column's lowest half level (ICON geopot_agl);
  zdph/zdgeoh  layer pressure / geopotential thickness;
  ptent/ptenq  the fixture's total tendency before convection (dT_other/dq_other),
  ptenta/ptenqa the dynamics tendency (dT_adv/dq_adv), pvervel = omega,
  plitot = lit, plen = foealfa(T)*lit (ICON native constants), pien = lit - plen;
  pahfs/pqhfl  zero except level klev+1 = the fixture's ahfs/qhfl (IFS sign, negative
               up, as mo_nwp_conv_interface.f90:300 fills z_shfl/z_qhfl);
  trop_mask    1 for even column index, 0 for odd; ldlake F; LDSHCV T;
  mtnmask      0 in the base sets; L32_MTN03 and L32_MTN10 repeat L32 with
               mountain masks of 0.3 and 1.0 on its land columns;
  fac_entrorg = fac_rmfdeps = 1; pcloudnum 1e8 m-3; cell_area 1e8 m2; iseed 0;
  k650/k950    mo_nwp_phy_init.f90:1366-1386 from the column's height above ground;
  k700         mo_nwp_phy_init.f90:1391-1400 with the column's own p_full as reference;
  pmean        ICON's US-standard reference pressure (mo_nwp_phy_init.f90:788-801) at the
               set's mean full-level height; ktdia = kstart_moist for htop_moist_proc
               22.5 km (mo_nonhydrostatic_config.f90:122-128) at the set's mean heights.
Arms: constants N (ICON native) / L (legoESM), rsltn 13 km / 40 km; ptsphy = 600 s.
"""
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
IFS_FIX = REPO / "tests" / "atmosphere" / "oracle_fixtures" / "bechtold_ifs.npz"
SETS = ("L32", "L137", "STRESS")
MOUNTAIN_SETS = {"L32_MTN03": ("L32", 0.3), "L32_MTN10": ("L32", 1.0)}
ARMS = {"N13": (1, 13.0e3), "N40": (1, 40.0e3), "L13": (2, 13.0e3), "L40": (2, 40.0e3)}
PTSPHY = 600.0                 # mo_nwp_phy_nml.f90:201 dt_conv_def
# mo_physical_constants.f90 / mo_nwp_phy_init.f90 values used only to build inputs
GRAV, RD_PC = 9.80665, 287.04
P0SL_BG, T00, DTDZ, HTROPO = 101325.0, 288.15, -6.5e-3, 11000.0
H650, H850, H950 = 3590.69, 1457.235199, 540.3130233
PR700 = 0.7
HTOP_MOIST = 22500.0
# ICON native constants needed for plen (sucst/su_yoethf)
RTT_N = 273.16


def lego_consts():
    """(rg, rd, rv, rcpd, rlvtt, rlmlt, rtt, r2es, r3les, r4les) with the formulas of
    legoesm.atmosphere.physics._ifs_thermo.lego_thermo (the port test asserts equality)."""
    from legoesm import constants as c
    from legoesm import thermo as t
    return np.array([c.g, c.R_d, c.R_v, c.c_pd, c.L_v, c.L_f, c.T_freeze,
                     t.TETENS_E0_PA * c.R_d / c.R_v, t.TETENS_A, c.T_freeze - t.TETENS_B_K],
                    dtype=np.float64)


def pref(z):
    ttropo = T00 + DTDZ * HTROPO
    ptropo = P0SL_BG * (ttropo / T00) ** (-GRAV / (RD_PC * DTDZ))
    return np.where(z < HTROPO, P0SL_BG * (np.maximum(T00 + DTDZ * z, 1.0) / T00) ** (-GRAV / (RD_PC * DTDZ)),
                    ptropo * np.exp(-GRAV * (z - HTROPO) / (RD_PC * ttropo)))


def level_indices(hag, p_full):
    """1-based k650, k950, k700 per column."""
    n, nlev = hag.shape
    k650 = np.full(n, nlev); k950 = np.full(n, nlev); k850 = np.full(n, nlev); k700 = np.full(n, nlev)
    for c in range(n):
        for jk in range(nlev, 0, -1):
            h = hag[c, jk - 1]
            if h < H650:
                k650[c] = jk
            if h < H950:
                k950[c] = jk
            if h < H850:
                k850[c] = jk
            else:
                break
        p0 = p_full[c, nlev - 1]
        for jk in range(nlev - 1, 1, -1):
            if p_full[c, jk - 1] / p0 >= PR700:
                k700[c] = jk
            else:
                break
    return (np.maximum(k650, 2).astype(np.int32), np.maximum(k950, 2).astype(np.int32),
            k700.astype(np.int32))


def build(set_name):
    set_name, mountain_mask = MOUNTAIN_SETS.get(set_name, (set_name, 0.0))
    f = np.load(IFS_FIX)
    g = lambda k: np.array(f[f"{set_name}_{k}"], dtype=np.float64)
    T, q = g("T"), g("q")
    n, nlev = T.shape
    geo_h0 = g("geo_half")
    surf = geo_h0[:, -1:]
    pgeo, pgeoh = g("geo_full") - surf, geo_h0 - surf
    p_full, p_half = g("p_full"), g("p_half")
    lit = g("lit")
    rtwat, rtice = RTT_N, RTT_N - 23.0
    alfa = np.minimum(1.0, ((np.maximum(rtice, np.minimum(rtwat, T)) - rtice) / (rtwat - rtice)) ** 2)
    plen = alfa * lit
    zbar = (pgeo / GRAV).mean(axis=0)
    ktdia = int(np.argmax(zbar < HTOP_MOIST)) + 1
    k650, k950, k700 = level_indices(pgeo / GRAV, p_full)
    z = np.zeros((n, nlev + 1)); pahfs = z.copy(); pqhfl = z.copy()
    pahfs[:, -1], pqhfl[:, -1] = g("ahfs"), g("qhfl")
    one = np.ones(n)
    land = g("land") > 0.5
    return dict(
        names=np.array(f[f"{set_name}_names"]), klev=nlev, ktdia=ktdia, pmean=pref(zbar),
        ildland=land.astype(np.int32), ildlake=np.zeros(n, np.int32),
        k950=k950, k650=k650, k700=k700, trop_mask=(np.arange(n) % 2 == 0).astype(np.float64),
        mtnmask=np.where(land, mountain_mask, 0.0), pten=T, pqen=q, puen=g("u"), pven=g("v"), plitot=lit,
        pvervel=g("omega"), plen=plen, pien=lit - plen, shfl_s=g("ahfs"), qhfl_s=g("qhfl"),
        pqhfl=pqhfl, pahfs=pahfs, pap=p_full, paph=p_half, pgeo=pgeo, pgeoh=pgeoh,
        zdph=p_half[:, 1:] - p_half[:, :-1], zdgeoh=pgeoh[:, :-1] - pgeoh[:, 1:],
        pcloudnum=1.0e8 * one, ptenta=g("dT_adv"), ptenqa=g("dq_adv"),
        ildshcv=np.ones(n, np.int32), fac_entrorg=one.copy(), fac_rmfdeps=one.copy(),
        temp_s=T[:, -1].copy(), cell_area=1.0e8 * one, iseed=np.zeros(n, np.int32),
        ptent=g("dT_other"), ptenq=g("dq_other"))


def thermo_temperatures():
    """T grid for the statement functions: 150..330 K every 0.01 K plus the switch points
    and their float64 neighbours (native and legoESM RTT)."""
    t = list(np.arange(150.0, 330.0, 0.01))
    for rtt in (RTT_N, 273.15):
        for x in (rtt, rtt - 23.0, rtt - 38.0, rtt - 5.0):
            t += [np.nextafter(x, 0.0), x, np.nextafter(x, 1e9)]
    return np.array(t, dtype=np.float64)
