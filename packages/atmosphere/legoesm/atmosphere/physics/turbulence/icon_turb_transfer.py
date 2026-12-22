"""ICON COSMO surface-layer transfer scheme ``turbtran`` (inwp_turb=icosmo): port of ICON
release-2026.10-public 7de853356c ``turb_transfer.f90`` (turbtran, diag_level,
alpha0_char) under the ForTress strategy (CLAUDE.md RULE 6).  Oracle, votes and rules:
``.physics-validator/icon_oracle/turbdiff`` (``RULES.md``).

RULE 5 (votes S1-S8, see ``icon_turb_utilities``): every MIN/MAX/IF on traced state is
smooth at the default widths of ``IconTurbConfig``, except R5's ``patm > 0`` in the dew
point, which reproduces gfortran's MIN(NaN, t_2m) = t_2m at exactly qv_2m = 0 (vote R13);
``ICON_TURB_HARD_LIMIT`` widths give the hard form, bitwise with the oracle (on the six
banked calls x 10 columns, glibc exp/log/pow hooks, XLA SSE4_2 without algsimp, gfortran
10.2 -O0 -ffp-contract=off; vote R16).  Static selections (water = fr_land <= 0.5,
NINT(fr_land), l_lake, the oracle's logical l_sice, the diag_level search on hhl,
MIN/MAX of configuration and geometry: l_scal, fc_min, len_s, z0d) stay exact (S2).
The fac == 1 selects of the removable singularity stay exact with gradient-safe
denominators (S5).

KNOWN DIFFERENCE (RULE 5): at the default widths the port differs from ICON; setting all
three width fields to 0 (``ICON_TURB_HARD_LIMIT``) recovers the reference (bitwise as
above); setting one to 0 disables only that field's smoothing (gaps of different fields
can interact, so the all-default row is measured separately in the JSON).  Largest gap,
per field with the other two at 0, over the 6 banked calls x 10 columns, relative to each output's
hard-limit max, measured at 00861af6a7; the record, asserted by the tests per column and
output, is ``icon_turb_transfer_smooth_gaps.json`` (vote R14):
limiter_rel_width 2.5e-3 (rh_2m; td_2m 2.4e-3, rcld 3.7e-6, fluxes <= 3.4e-8);
comparison_rel_width 7.5e-4 (rcld, init call only; shfl_s 6.9e-6, momentum fluxes
4.5e-6, qvfl_s 1.9e-6); positive_part_rel_width round-off only (<= 5.9e-17).  The smooth
min/max never cross the hard bound (min_rel <= min, max_rel >= max), so rh_2m <= 100 %,
td_2m <= t_2m and the floors on vel and the surface tkvm/tkvh still hold.  turb_cloud,
with limiter_rel_width = positive_part_rel_width = 0: outside the bands of sig <= 0,
dq <= 0 and q >= zq_max (each 1 % relative) the smooth form is the hard one; inside them
it blends the two branches, including dq < 0 at small sig (vote R13).  At their defaults
the limiter (the caps of sig at RSIG_MAX qs and of qs at sig zq_max, the cover's
MIN(1, .)) and the cover's positive part change turb_cloud's outputs inside their own
1 % bands too; those gaps are in the limiter and positive-part rows above.

KNOWN DIFFERENCE (Y1). A fractional ice input blends the two ICON roughness
branches over the one-sided ``comparison_rel_width`` band above 0.5. Width zero
recovers ``sea_ice_frac > 0.5``, with ties on the open-water side. With ice fraction
0.505 in the bank's sea-ice column, the peak output-normalized gap is 0.0881 on
initialization and 0.000889–0.000894 on runtime calls. The per-call gaps are stored in
``test_icon_turb_transfer_smooth.py``. The coupled host supplies its own roughness and
conservative boundary fluxes.

Ported path (votes V14, V22): ICON's operational call
(lsrflux = lnsfdia = .TRUE., lrunscm = .FALSE., no edr, ltkeinp = .FALSE., igz0inp = 0,
iini in {1, 0, -1}) under the default ``turbdiff_config``: imode_vel_min = 2,
imode_charpar = 2, imode_trancnf = 2, imode_lamdiff = 1, imode_suradap = 0,
imode_tkemini = 1, imode_tran = 0, it_end = 1, itype_2m_diag = 1, itype_sher = 0,
icldm_tran = 2, ilow_def_cond = 2, rsur_sher = rlam_mom = ditsmot = 0 (so ladsshr =
.FALSE.), lfreeslip = .FALSE., lterra_urb = .FALSE.; ltst2ml/ltst10ml are PARAMETER
.FALSE. in ICON.  The CPU branch (diag_level, not diag_level_gpu: vote V19).

Design decision D1 (user): in the model, surface fluxes come from the repo's surface
code; turbtran's flux and 2 m outputs (shfl_s, qvfl_s, umfl_s, vmfl_s, t_2m, qv_2m,
td_2m, rh_2m) are computed here for the oracle comparison and are not to be consumed
when the scheme is wired.  OPEN for the wiring stage: the lowest-half-level tke, tkvm,
tkvh and the transfer coefficients tcm/tch/tvm/tvh are built from turbtran's own t_g/qv_s
gradients and resistances, so how they are reconciled with the host's fluxes is a design
question to settle before wiring.  ``tkr`` is written only on an initialisation call
(iini = 1) and passes through unchanged otherwise, as in ICON (it_end = 1,
imode_trancnf = 2): a wiring that never issues iini = 1 must supply it.

Inputs are the lowest ``ke`` full levels the caller passes (ICON passes two: ke = 2,
ke1 = 3), ``(ncol, level)`` with level 0 at the top of the slice (vote V21); ``tke`` is
``(ncol, ke1, ntim)`` with static time-level indices (vote V18).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import and_, fmax, fmin, if_
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as tu

__physics_contract__ = {
    "summary": (
        "ICON COSMO turbulent transfer (turbtran): roughness length, surface-layer "
        "transfer resistances and coefficients, the TKE and diffusion coefficients of "
        "the lowest half level, near-surface (2 m, 10 m) diagnostics and surface "
        "fluxes.  Hard form; ICON default configuration branches."
    ),
    "inputs": {"hhl": "m", "u/v": "m/s", "t/t_g": "K", "qv/qc/qv_s": "kg/kg (specific)",
               "ps": "Pa", "epr": "1 (Exner)", "gz0": "m^2/s^2 (g z0)", "tke": "m/s (sqrt(2 TKE))",
               "fr_land/sea_ice_frac/rlamh_fac/sai": "1", "l_pat/l_hori": "m", "dt_tke": "s"},
    "outputs": {"tcm/tch": "1", "tvm/tvh": "m/s", "tfm/tfh/tfv": "1", "tkr": "1",
                "tkvm/tkvh": "m^2/s", "t_2m/td_2m": "K", "qv_2m": "kg/kg", "rh_2m": "%",
                "u_10m/v_10m": "m/s", "shfl_s": "W/m^2", "qvfl_s": "kg/m^2/s",
                "umfl_s/vmfl_s": "N/m^2"},
    "sign_convention": (
        "Surface fluxes are ICON's: rho * K * (surface-level gradient) with the gradient "
        "taken as (value at ke - value at the surface) / dz, i.e. positive DOWNWARD "
        "(into the surface)."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c turb_transfer.f90",
    "idealized_test": (
        "tests/atmosphere/physics/turbulence/test_icon_turb_transfer.py -- bitwise vs the "
        "compiled oracle (gfortran 10.2 -O0 -ffp-contract=off) on the six banked turbtran "
        "calls, glibc exp/log/pow hooks, XLA ISA capped at SSE4_2, algsimp off."
    ),
}

# Selectors and flags the port fixes at ICON's load_turbdiff_config defaults (votes V22, F2);
# compare_port.py refuses a bank whose dumped turbdiff_config disagrees (logicals as 1/0).
FIXED_SELECTORS = {
    "icldm_tran": 2, "ilow_def_cond": 2, "imode_charpar": 2, "imode_lamdiff": 1,
    "imode_suradap": 0, "imode_tkemini": 1, "imode_tran": 0, "imode_trancnf": 2,
    "imode_vel_min": 2, "it_end": 1, "itype_2m_diag": 1, "itype_sher": 0, "itype_wcld": 2,
    "imode_stadlim": 2, "imode_stbcalc": 1, "imode_nsf_wind": 1, "rsur_sher": 0.0,
    "rlam_mom": 0.0, "ditsmot": 0.0, "a_stab": 0.0, "lcpfluc": 0.0, "lexpcor": 0.0,
    "ltmpcor": 0.0, "lfreeslip": 0.0}

# --- fixed ICON values on the ported path (turb_transfer.f90 locals) ---
_H_2M = 2.0                     # [m]
_H_10M = 10.0                   # [m]
_XF = 1.0 / 2.0                 # z1/xf with xf = z2
# --- alpha0_char PARAMETERs (turb_transfer.f90) ---
_ACH_A = 6.0e-3
_ACH_B = 5.5e-4
_ACH_C = 4.0e-5
_ACH_D = 6.0e-5
_ACH_U2 = 17.5                  # [m/s]
_ACH_UMAX = 40.0                # [m/s]
_ALPHA0_NONCHAR = 0.1           # MERGE(alpha0, 0.1_wp, imode_charpar == 1) with imode_charpar = 2
# --- turbtran literals (turb_transfer.f90) ---
_VELMIN_MAX = 0.75              # [m/s] cap of the convective minimum wind (imode_vel_min = 2)
_VELMIN_LOG_SCALE = 2.0e3       # [1/m] LOG(2.e3_wp*h_atm) in the convective minimum wind
_GZ0_GLACIER = 0.01             # [m^2/s^2] gz0 below which land counts as glacier (rat_glac)


class TurbtranState(NamedTuple):
    """turbtran's INOUT/OUT fields (shapes as the inputs)."""

    gz0: jax.Array
    tcm: jax.Array
    tch: jax.Array
    tvm: jax.Array
    tvh: jax.Array
    tfm: jax.Array
    tfh: jax.Array
    tfv: jax.Array
    tkr: jax.Array
    tke: jax.Array
    tkvm: jax.Array
    tkvh: jax.Array
    rcld: jax.Array
    t_2m: jax.Array
    qv_2m: jax.Array
    td_2m: jax.Array
    rh_2m: jax.Array
    u_10m: jax.Array
    v_10m: jax.Array
    shfl_s: jax.Array
    qvfl_s: jax.Array
    umfl_s: jax.Array
    vmfl_s: jax.Array


def nint(x):
    """Fortran NINT as REAL: round half away from zero (vote V24)."""
    t = jnp.trunc(x)
    return jnp.where(jnp.abs(x - t) >= 0.5, t + jnp.sign(x), t)


def _norm(a, b):
    """SQRT(a**2 + b**2) with a finite reverse gradient (0) at exact calm (vote R3); s,
    not 0, off the sqrt branch, so 0 stays 0 and NaN stays NaN (vote R10)."""
    s = a * a + b * b
    return jnp.where(s > 0.0, jnp.sqrt(jnp.where(s > 0.0, s, 1.0)), s)


def alpha0_char(cfg, u10):
    """turb_transfer.f90 alpha0_char (imode_charpar = 2)."""
    sw = tu.switches(cfg)
    ulim = sw.min(u10, _ACH_UMAX)
    x = ulim - _ACH_U2
    ured = sw.pos(fmax(0.0, x), x, jnp.abs(ulim) + _ACH_U2)
    return sw.min(cfg.alpha0_max, sw.max(cfg.alpha0, _ACH_A + cfg.alpha0_pert
                                         + ulim * (_ACH_B + _ACH_C * ulim - _ACH_D * ured)))


def diag_level(zdia, hhl, k_2d, hk, hk1):
    """turb_transfer.f90 diag_level (CPU): the DO WHILE search for the level above
    ``zdia``, as ke1-2 masked passes (extra passes change nothing; vote V23).
    ``k_2d`` is the Fortran (1-based) level index."""
    ke1 = hhl.shape[1]
    cols = jnp.arange(hhl.shape[0])

    def body(_, c):
        k, h, h1 = c
        move = (h < zdia) & (k > 1)
        kn = jnp.where(move, k - 1, k)
        hn = (hhl[cols, kn - 1] + hhl[cols, kn]) * 0.5 - hhl[:, ke1 - 1]
        return kn, jnp.where(move, hn, h), jnp.where(move, h, h1)

    return jax.lax.fori_loop(0, ke1 - 2, body, (k_2d, hk, hk1))


def turbtran(cfg, *, iini, dt_tke, l_pat, l_hori, hhl, fr_land, l_lake, l_sice, rlamh_fac,
             gz0, z0_waves, sai, t_g, qv_s, ps, u, v, t, qv, qc, epr, tcm, tch, tvm, tvh,
             tfm, tfh, tfv, tkr, tke, tkvm, tkvh, rcld, tketens, nprv, ntur,
             ltkeinp=False, igz0inp=0, use_host_surface=False, sea_ice_frac=None):
    """turb_transfer.f90 turbtran on the ported path (module docstring).

    Static: ``iini`` (1 = initialisation, 0/-1 = time step), ``nprv``/``ntur`` (0-based
    time levels of ``tke``; only nprv = ntur = 0 with one time level, as ICON's callers
    pass, vote Y3), ``ltkeinp``/``igz0inp`` (only the operational False/0).
    ``tcm``/``tch`` and the 2 m/10 m/flux fields are recomputed (INTENT(OUT) in ICON).
    ``use_host_surface`` selects the coupled boundary (D1/W1/W5): retain
    host roughness throughout and omit all four surface flux calculations.
    Those outputs are None in this static mode. Each compiled mode has its
    own fixed return structure.
    When supplied, ``sea_ice_frac`` replaces the oracle's logical ``l_sice`` for
    ICON's ice/open-water roughness selection.
    """
    # read only on branches not ported (V22: l_pat, z0_waves, dt_tke, tketens) / INTENT(OUT)
    del l_pat, z0_waves, dt_tke, tketens, tcm, tch
    if iini not in (1, 0, -1) or ltkeinp or igz0inp != 0:
        raise ValueError(f"turbtran port covers iini in (1, 0, -1), ltkeinp=False, igz0inp=0; "
                         f"got iini={iini}, ltkeinp={ltkeinp}, igz0inp={igz0inp}")
    if nprv != 0 or ntur != 0 or tke.shape[2] != 1:
        raise ValueError(f"turbtran port covers nprv = ntur = 0 with one tke time level; "
                         f"got nprv={nprv}, ntur={ntur}, tke shape {tke.shape}")
    cl = tu.closure(cfg)
    sw = tu.switches(cfg)
    if not use_host_surface and sea_ice_frac is not None:
        l_sice = sw.cgt(sea_ice_frac > 0.5, sea_ice_frac, 0.5)
    ke1 = hhl.shape[1]
    ke = ke1 - 1
    kn, k0, k1 = ke - 2, ke - 1, ke   # 0-based slots of Fortran ke-1, ke, ke1
    sq = lambda x: x * x  # noqa: E731  (gfortran x**2)

    # --- turb_setup ---
    lini = iini > 0
    # it_start = 1 (iini = 1) or it_end (iini <= 0); iini = 2 (it_start = 0) is not ported
    nvor = nprv
    l_scal = fmin(0.5 * l_hori, cfg.tur_len)                  # geometry/configuration (S2)
    fc_min = sq(cfg.vel_min / fmax(l_hori, cfg.tur_len))
    liqs_s = jnp.zeros_like(ps)               # ilow_def_cond = 2
    if lini:
        rcld = rcld.at[:, k0].set(0.0).at[:, k1].set(0.0)

    edprfsecu = 1.0 / cfg.prfsecu
    edgrav = 1.0 / tu._GRAV
    g_z0_ice = tu._GRAV * cfg.z0_ice
    g_len_min = tu._GRAV * cfg.len_min
    g_alpha1_con_m = tu._GRAV * cfg.alpha1 * tu.CON_M

    h_top = hhl[:, k0] - hhl[:, k1]
    h_atm = h_top * _XF
    epr_s = tu.zexner(ps)
    vel = sw.max(cfg.vel_min, _norm(u[:, k0], v[:, k0]))
    velmin = sw.max(cfg.vel_min, sw.min(_VELMIN_MAX, fr_land * (t_g / epr_s - t[:, k0] / epr[:, k0])
                                        / tu._log(_VELMIN_LOG_SCALE * h_atm)))

    tkvm_k0, tkvh_k0 = tkvm[:, k0], tkvh[:, k0]
    tkvm_s, tkvh_s = tkvm[:, k1], tkvh[:, k1]
    tke_nv = tke[:, :, nvor]
    water = fr_land <= 0.5
    if lini:
        len_s = cfg.akt * fmax(cfg.len_min, h_top / (1.0 + h_top / l_scal))   # geometry (S2)
        edh = 2.0 / (hhl[:, kn] - hhl[:, k1])
        val1 = (u[:, kn] - u[:, k0]) * edh
        val2 = (v[:, kn] - v[:, k0]) * edh
        wert = (t[:, kn] - t[:, k0]) * edh + cl.tet_g
        frm_s = sw.max(sq(val1) + sq(val2), fc_min)
        frh_s = tu._GRAV * wert / t[:, k0]
        tkvm_k0, tkvh_k0, tke_k0 = tu.init_basic_atmo_turb(cfg, cl, len_s, frm_s, frh_s,
                                                            lextinit=True, k_is_km=False)
        tke_nv = tke_nv.at[:, k0].set(tke_k0)
        vel2 = sw.max(cfg.epsi, tkvm_k0 * jnp.sqrt(frm_s))
        vel1 = jnp.sqrt(vel2)
        if not use_host_surface:
            fakt = jnp.where(l_lake, _ALPHA0_NONCHAR, alpha0_char(cfg, vel))
            gz0_sea = if_(l_sice, g_z0_ice,
                          sw.max(g_len_min, fakt * vel2 + g_alpha1_con_m / vel1))
            gz0 = jnp.where(water, gz0_sea, gz0)
        tkr = len_s * vel1
        rat_m = tkr / tkvm_k0
        rat_h = (tkr * cl.sh_0) / (tkvh_k0 * cl.sm_0)

    z0m = gz0 * edgrav
    len_s = cfg.akt * z0m          # l_tur_z0 => len_scale(:,ke1): overwrites the lini value
    tcm = z0m / (h_top + z0m)
    tch = tcm
    a_atm_s = h_atm + z0m

    if lini:
        tkvm_s = tkvm_k0 * tcm * (tcm + (1.0 - tcm) * rat_m)
        tkvh_s = tkvh_k0 * tch * (tch + (1.0 - tch) * rat_h)
        tkr = tkr / tkvm_s
    rat_m = tcm * tkvm_k0 / tkvm_s            # imode_trancnf = 2 < 4
    rat_h = tch * tkvh_k0 / tkvh_s

    # DO it_durch = it_start, it_end: it_end = 1 (default, vote V17) and it_start = 1 on the
    # ported path, so one pass
    nland = nint(fr_land)
    z_surf = z0m / sai
    val1 = (cfg.rlam_heat * rlamh_fac * (1.0 + (1.0 - nland) * (cfg.rat_sea - 1.0))
            * if_(and_(sw.cgt(gz0 < _GZ0_GLACIER, _GZ0_GLACIER, gz0), fr_land > 0.5),
                  cfg.rat_glac, 1.0))
    tkvm_s = sw.max(tu.CON_M, tkvm_s)      # imode_lamdiff = 1
    tkvh_s = sw.max(tu.CON_H, tkvh_s)
    ren_m = tkvm_s / tu.CON_M
    ren_h = tkvh_s / tu.CON_H
    dz_sg_h = z_surf * val1 * (ren_h / ren_m)
    dz_g0_h = z_surf * tu._log(ren_m)
    dz_s0_h = dz_sg_h + dz_g0_h
    dz_s0_m = 0.0                           # rlam_mom = 0

    fakt = z0m / h_top
    rat_m = sw.min(edprfsecu, sw.max(cfg.prfsecu, rat_m))
    rat_h = sw.min(edprfsecu, sw.max(cfg.prfsecu, rat_h))
    fac_m = (rat_m - 1.0) * fakt
    fac_h = (rat_h - 1.0) * fakt

    # fac == 1: removable singularity, exact select, denominator made safe (S5)
    one_m, one_h = fac_m == 1.0, fac_h == 1.0
    dz_0a_m = z0m * jnp.where(one_m, (z0m * h_atm) / (a_atm_s * z0m),
                              tu._log(a_atm_s / (z0m + fac_m * h_atm))
                              / jnp.where(one_m, 1.0, 1.0 - fac_m))
    dz_0a_h = z0m * jnp.where(one_h, h_atm / a_atm_s,
                              tu._log(a_atm_s / (z0m + fac_h * h_atm))
                              / jnp.where(one_h, 1.0, 1.0 - fac_h))
    dz_sa_m = dz_0a_m + dz_s0_m
    dz_sa_h = dz_s0_h + dz_0a_h
    tfm = dz_0a_m / dz_sa_m
    tfh = dz_0a_h / dz_sa_h
    tfv = 1.0 / (1.0 + (cfg.rat_lam - 1.0) * dz_sg_h / dz_sa_h)

    tl_s, qt_s = t_g, qv_s                  # ilow_def_cond = 2
    u_a, v_a = u[:, k0], v[:, k0]
    tet_l_a = (t[:, k0] - tu._LHOCP * qc[:, k0]) / epr[:, k0]   # icldm_tran = 2
    h2o_a = qv[:, k0] + qc[:, k0]

    # adjust_satur_equil at ke1: prs = ps, t = t_g, qv = qv_s, qc = liqs (turb_setup)
    tet_l_s, h2o_s, liq_s, rcld_s, rhon, qst_t, g_tet, g_vap = tu.adjust_satur_equil(
        cfg, prs=ps, t=t_g, qv=qv_s, qc=liqs_s, exner=epr_s, rcld=rcld[:, k1],
        up=(tet_l_a, h2o_a, tfh))
    rcld = rcld.at[:, k1].set(rcld_s)

    val_m = tfm / dz_0a_m
    u_s = u_a * val_m
    v_s = v_a * val_m
    frm_s = sw.max(sq(u_s) + sq(v_s), fc_min)        # itype_sher = 0
    edh = 1.0 / dz_0a_h
    val_h = tfh * edh
    tet_l_s = (tet_l_a - tet_l_s) * edh
    h2o_s = (h2o_a - h2o_s) * edh
    frh_s = g_tet * tet_l_s + g_vap * h2o_s
    frh_scale = jnp.abs(g_tet * tet_l_s) + jnp.abs(g_vap * h2o_s)

    if lini:                                # it_durch == it_start .AND. lini
        tkvm_s, tkvh_s, tke_s = tu.init_basic_atmo_turb(cfg, cl, len_s, frm_s, frh_s,
                                                        lextinit=False, k_is_km=True)
        tke_nv = tke_nv.at[:, k1].set(tke_s)
    else:
        wert = 1.0 / tke_nv[:, k1]
        tkvm_s = tkvm_s * wert
        tkvh_s = tkvh_s * wert

    tke_tu, tkvm_s, tkvh_s, rcld_b, grd_vap, grd_tet = tu.solve_turb_budgets(
        cfg, cl, last_iter=True, fm2=frm_s, fh2=frh_s, fh2_scale=frh_scale, lsm=tkvm_s,
        lsh=tkvh_s, tls=len_s,
        velmin=velmin, tke_nvor=tke_nv[:, k1], exner=epr_s, qst_t=qst_t,
        grd_tet_l=tet_l_s, grd_h2o_g=h2o_s, grd_liq=liq_s)
    tke = tke.at[:, :, nvor].set(tke_nv)
    tke = tke.at[:, k1, ntur].set(tke_tu)
    rcld = rcld.at[:, k1].set(rcld_b)
    tet_l_s, h2o_s = grd_tet, grd_vap       # tet == tet_l, vap == h2o_g in ICON
    tkvm_s = tke_tu * tkvm_s
    tkvh_s = tke_tu * tkvh_s

    tvm = tkvm_s * val_m
    tvh = tkvh_s * val_h
    fakt = 1.0 / vel
    tcm = tvm * fakt
    tch = tvh * fakt

    if use_host_surface:
        shfl_s = qvfl_s = umfl_s = vmfl_s = None
    else:
        wert = rhon * tkvh_s
        shfl_s = tu._CPD * wert * tet_l_s * epr_s
        qvfl_s = wert * h2o_s
        wert = rhon * tkvm_s
        umfl_s = wert * u_s
        vmfl_s = wert * v_s

    # --- near-surface diagnostics (lnsfdia, itype_2m_diag = 1) ---
    z0d = jnp.where(water, z0m, fmin(_H_10M, cfg.z0m_dia))   # static mask, configuration
    z_surf = z0d
    a_atm = h_atm + z_surf
    a_2m = _H_2M + z_surf
    x = dz_s0_h / z0m + tu._log(z_surf / z0m)
    fr_sd_h = sw.pos(fmax(0.0, x), x, jnp.abs(dz_s0_h / z0m) + jnp.abs(tu._log(z_surf / z0m)))
    fac_h = (rat_h - 1.0) * z_surf / h_top
    fk = 1.0 / jnp.where(fac_h == 1.0, 1.0, 1.0 - fac_h)   # S5
    val1 = jnp.where(fac_h == 1.0, fr_sd_h + _H_2M / a_2m,
                     fr_sd_h + tu._log(a_2m / (z_surf + fac_h * _H_2M)) * fk)
    val2 = jnp.where(fac_h == 1.0, fr_sd_h + h_atm / a_atm,
                     fr_sd_h + tu._log(a_atm / (z_surf + fac_h * h_atm)) * fk)
    fakt = val1 / val2
    tmps = fakt * tet_l_a + (1.0 - fakt) * tl_s / epr_s
    vaps = qt_s + fakt * (h2o_a - qt_s)
    fakt = _H_2M / h_atm
    rcls = rcld[:, k1] + fakt * (rcld[:, k0] - rcld[:, k1])

    wert = tmps * (1.0 + tu._RVD_M_O * vaps)
    prss = ps * tu._exp(-(_H_2M - 0.0) * tu._GRAV / (tu._RD * wert))
    t_2m, qv_2m, _ = tu.adjust_satur_equil_2m(cfg, prs=prss, t=tmps, qv=vaps, rcld=rcls)

    # --- 10 m wind (lfreeslip = .FALSE.) ---
    k_2d, hk, hk1 = diag_level(jnp.full_like(ps, _H_10M), hhl, jnp.full(ps.shape, ke, jnp.int32),
                               h_atm, jnp.zeros_like(ps))
    a_10m = _H_10M + z_surf
    fac_m = (rat_m - 1.0) * z_surf / h_top
    # used only where k_2d == ke: elsewhere the log arguments and val2 are made safe so the
    # masked branch leaks no NaN gradient (vote R4; static geometry mask)
    above = k_2d < ke
    val1 = jnp.where(fac_m == 1.0, _H_10M / a_10m,
                     tu._log(jnp.where(above, 1.0, a_10m / (z_surf + fac_m * _H_10M))))
    val2 = jnp.where(fac_m == 1.0, h_atm / a_atm,
                     tu._log(jnp.where(above, 1.0, a_atm / (z_surf + fac_m * h_atm))))
    fakt = val1 / jnp.where(above, 1.0, val2)
    u10_sl, v10_sl = u_a * fakt, v_a * fakt
    fakt = 1.0 / (hk1 + z0d)
    wert = (_H_10M + z0d) * fakt
    fakt = (hk + z0d) * fakt
    fakt = tu._log(wert) / tu._log(fakt)
    u10_ip = u[:, k0] + fakt * (u[:, kn] - u[:, k0])
    v10_ip = v[:, k0] + fakt * (v[:, kn] - v[:, k0])
    u_10m = jnp.where(above, u10_ip, u10_sl)
    v_10m = jnp.where(above, v10_ip, v10_sl)

    patm = prss * qv_2m / (tu._RDV + (1.0 - tu._RDV) * qv_2m)
    fakt = patm / tu.zpsat_w(t_2m)
    rh_2m = 100.0 * sw.min(fakt, 1.0)
    # patm = 0: ICON's MIN(NaN, t_2m) is t_2m (gfortran NaN rule), kept in smooth mode (R5)
    wet = patm > 0.0
    wert = tu._log(jnp.where(wet, patm, 1.0) / tu._B1)
    td_2m = jnp.where(wet, sw.min((tu._B2W * tu._TMELT - tu._B4W * wert) / (tu._B2W - wert), t_2m),
                      t_2m)

    # --- roughness over water (igz0inp = 0, so always) ---
    if not use_host_surface:
        vel2 = sq(tke[:, k0, nvor] * 0.5)
        vel2 = tvm * sw.max(cfg.vel_min, jnp.sqrt(sq(vel) + 1.0 * vel2))  # (1 - rsur_sher) = 1
        fakt = jnp.where(l_lake, _ALPHA0_NONCHAR, alpha0_char(cfg, _norm(u_10m, v_10m)))
        wert = sw.max(g_len_min, fakt * vel2 + g_alpha1_con_m / jnp.sqrt(vel2))
        gz0 = jnp.where(water, if_(l_sice, g_z0_ice, wert), gz0)

    tkvm = tkvm.at[:, k0].set(tkvm_k0).at[:, k1].set(tkvm_s)
    tkvh = tkvh.at[:, k0].set(tkvh_k0).at[:, k1].set(tkvh_s)
    return TurbtranState(gz0=gz0, tcm=tcm, tch=tch, tvm=tvm, tvh=tvh, tfm=tfm, tfh=tfh, tfv=tfv,
                         tkr=tkr, tke=tke, tkvm=tkvm, tkvh=tkvh, rcld=rcld, t_2m=t_2m,
                         qv_2m=qv_2m, td_2m=td_2m, rh_2m=rh_2m, u_10m=u_10m, v_10m=v_10m,
                         shfl_s=shfl_s, qvfl_s=qvfl_s, umfl_s=umfl_s, vmfl_s=vmfl_s)
