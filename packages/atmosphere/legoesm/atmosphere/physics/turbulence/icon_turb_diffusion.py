"""ICON COSMO turbulence ``turbdiff`` (inwp_turb=icosmo): port of ICON
release-2026.10-public 7de853356c ``turb_diffusion.f90`` under the ForTress strategy
(CLAUDE.md RULE 6).  Oracle, votes and rules: ``.physics-validator/icon_oracle/turbdiff``
(``RULES.md``).  At ``ICON_TURB_HARD_LIMIT`` (all three width fields 0) the port is the
literal hard form, bitwise with the compiled oracle on the six banked turbdiff calls; the
default IconTurbConfig widths (0.01) smooth every traced switch (RULE 5, votes S1-S8,
U1-U5, Z1-Z6, AA1-AA6), so the default is differentiable and differs from ICON.

KNOWN DIFFERENCE (RULE 5): largest gap at the default per width field (the other two at
0), over the 6 banked calls x 10 columns, relative to each output's hard-limit max on the
call, measured at d70926129c (job 11797763); the record, asserted per call, output and column by the
tests, is ``icon_turb_diffusion_smooth_gaps.json`` (the all-default row there too).
Setting a field to 0 removes that field's gap; all three at 0 recover ICON.
- comparison_rel_width: rcld 0.56 on the init call only (tkvh 0.34, tkvm 0.33, tke 0.049,
  zvari 8.3e-3, rhon 2.4e-4, edr 5.6e-6 follow it): the init call zeroes rcld and runs
  turb_cloud over the whole column, where ICON's cover jumps from 0 to 1 as qv crosses qs;
  the voted band spans 100-102 % relative humidity, so a level inside it gets a cover
  between 0 and 1 (vote Z2).  Time-step calls <= 1.1e-16.
- limiter_rel_width: 2.5e-3 (rcld, init call; tkvh 1.5e-3, tkvm 1.4e-3), <= 2.6e-5 on the
  time-step calls.
- positive_part_rel_width: on the first time-step call len_scale 0.046, tke 6.5e-3,
  tketens 3.2e-3, rcld 5.6e-5; <= 1e-16 on the other calls.
With frcsmot = 0.2 and all three widths at 0.01, the same metric gives these peak
gaps on the forcing-smoothed bank (8663a71219, job 11910802, recorded under
all_default). Both modes peak at 0.557937 in rcld on init. The step peaks in
len_scale are 0.0520004 in mode 1 and 0.0458693 in mode 2 with either the mixed
or the all-zero mask. Zeroing the widths recovers ICON at the same frcsmot and mode.
The smooth MIN/MAX never cross the hard bound (min_rel <= min, max_rel >= max) and the
smooth positive part lies in [0, MAX(x, 0)], so tkvh >= con_h, tkvm and tkvh stay above
the tkvmini floors and the updated TKE**2/2 stays >= 0.

KNOWN ISSUE (jax/jaxlib 0.9.1, CPU, measured on the banked time-step calls): the VJP of
``jax.jit(turbdiff)`` evaluated outside jit (``jax.vjp(jax.jit(f), ...)`` then the
pullback) segfaults inside XLA-generated code when the rcld output carries cotangent, and
so does the jitted reverse-over-forward (second-order) program; both run with
``--xla_backend_optimization_level=0``, eagerly, or with the VJP itself jitted
(``jax.jit(lambda x: jax.vjp(f, x)[1](ct))``), and turbtran is not affected.  Each piece
(turb_cloud, adjust_satur_equil, the rcld smoothing) differentiates alone: an XLA CPU
optimisation miscompile of the whole program (vote Z4).  Jit the gradient, not only the
function.

Ported path (votes T1, T5b): mo_nwp_turbdiff_interface's call with iini = 1 (the
initialisation in mo_nwp_phy_init) or 0, ltkeinp = l3dturb = lrunscm = F, lrunsso =
lruncnv = T, no canopy (c_big/c_sml/r_air absent, kcm = ke1), edr and tur_len_scale
associated or not (ldiagnose_tke), under the default turbdiff_config: the circulation
term (pat_len > 0, ltkenst), separated horizontal shear (a_hshr > 0, ltkeshs,
imode_shshear = 2), SSO wake production (ltkesso, imode_tkesso = 1), TKE diffusion
(c_diff > 0, imode_tkediff = 2), imode_tkvmini = 2 with the stratospheric minima,
imode_turb = 1, icldm_turb = 2, itype_sher = 0, imode_adshear = 2,
imode_tkemini = 1, and ltkecon, ltmpcor, lcpfluc, lexpcor, lcirflx, lsrfshear off.
:func:`check_path` raises ValueError for any other value of the turbdiff selectors that
are IconTurbConfig fields (``PORTED_PATH``, vote X2).  The selectors turbtran fixes
(``icon_turb_transfer.FIXED_SELECTORS``: it_end, imode_tkemini, itype_sher, rsur_sher,
imode_trancnf, imode_suradap, ...) are not config fields: the port hard-codes them, and
compare_port.py refuses a bank whose dumped values differ.  The STIC outputs (loutbms,
loutsso, loutnst with tket_buoy/fshr/gshr/sso/nstc) are not ported. Positive frcsmot
smooths the TKE source terms, using the latitude mask at runtime in mode 2.

Arrays are ``(ncol, level)`` with level 0 = Fortran k = 1 (model top); ``tke`` is
``(ncol, ke1, 1)``: ICON's callers pass nprv = nzprv = 1, ntur = 1, ntim = 1, the only
layout ported (vote X1).  ICON's aliasing is kept: zvari(:,:,0) holds the half-level
pressure and then the circulation term, tke(:,:,nvor) and tke(:,:,ntur) are one array, and
``tur_len_scale`` ends as calc_impl_vert_diff's eff_flux at k = 2..ke1 (iini = 0).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import and_, fmax, fmin, if_
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as tu

__physics_contract__ = {
    "summary": (
        "ICON COSMO turbdiff: prognostic TKE (Mellor-Yamada level 2.5), stability "
        "functions and the turbulent diffusion coefficients at half levels, with the "
        "circulation term, separated horizontal shear and SSO wake TKE sources and "
        "implicit TKE diffusion.  RULE 5 smooth default; hard form at ICON_TURB_HARD_LIMIT."
    ),
    "inputs": {"u/v": "m/s", "t": "K", "qv/qc": "kg/kg", "prs/ps": "Pa", "hhl": "m",
               "tke": "m/s (sqrt(2 TKE))", "tkvm/tkvh": "m^2/s", "dt_var": "s",
               "hdef2/hdiv": "1/s^2, 1/s", "ut_sso/vt_sso": "m/s^2"},
    "outputs": {"tke": "m/s", "tkvm/tkvh": "m^2/s", "tketens": "m/s^2",
                "rcld": "kg/kg (saturation-deficit std dev, half levels)",
                "edr": "m^2/s^3", "tket_hshr": "m^2/s^3"},
    "sign_convention": "Levels top-down (k = 1 top); no surface fluxes computed here.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c turb_diffusion.f90",
    "idealized_test": (
        "tests/atmosphere/physics/turbulence/test_icon_turb_diffusion.py -- bitwise vs the "
        "compiled oracle (gfortran 10.2 -O0 -ffp-contract=off) on the six banked turbdiff "
        "calls, glibc exp/log/pow hooks, XLA ISA capped at SSE4_2, algsimp off."
    ),
}

# --- turbdiff literals (turb_diffusion.f90; vote T4) ---
_XRI_FM2_MIN = 1.0e-6           # [1/s^2] MAX of fm2 in xri
_XRI_FH2_MIN = 1.0e-5           # [1/s^2] MAX of fh2 in xri
_SHS_HGT_FAC = 0.5e-3           # [1/m] height ramp of the shear length scale
_SHS_XRI_MAX = 5.0              # cap of the shear length-scale factor
_SHS_XRI_MIN = 0.01             # floor of the shear length-scale factor
_SHS_TKE_FAC = 0.2              # [s/m] tke damping of the shear length scale
_TKV_LND_FAC = 4.0e-3           # [1/m] minimal-coefficient height factor, smooth land
_TKV_OFS = 0.25                 # minimal-coefficient offset, elsewhere
_TKV_HGT_FAC = 7.5e-3           # [1/m] minimal-coefficient height factor, elsewhere
_TKV_GZ0_SMOOTH = 0.01          # [m^2/s^2] gz0 below which land counts as smooth
_TKV_XRI_MAX = 2.5              # cap of the xri factor of the minima
_TKV_XRI_MIN = 0.01             # floor of the xri factor of the minima
_STR_HGT_FAC = 2.0e-4           # [1/m] stratospheric ramp
_STR_BASE = 12500.0             # [m] base of the stratospheric minima
_STR_TROP = 22500.0             # [m] tropical reduction height
_STR_INNERTROP = 27500.0        # [m] inner-tropical reduction height
_STR_X4_FAC = 1.5               # cap factor of the stratospheric xri term
_STR_SQRT_MIN = 0.25            # floor of SQRT(xri)
_Z1D3 = 1.0 / 3.0
_Z2D3 = 2.0 / 3.0

# value each turbdiff selector must have on the ported path (vote T1)
PORTED_PATH = {
    "imode_tkesso": 1, "imode_shshear": 2, "imode_tkediff": 2,
    "imode_tkvmini": 2, "imode_adshear": 2, "imode_turb": 1, "icldm_turb": 2,
    "ltkesso": True, "ltkecon": False, "ltkeshs": True, "ltkenst": True,
    "loutshs": True, "lcirflx": False}


def check_path(cfg):
    """Raise ValueError unless ``cfg`` selects the ported turbdiff path (vote T1)."""
    bad = {k: getattr(cfg, k) for k, v in PORTED_PATH.items() if getattr(cfg, k) != v}
    if bad or not cfg.pat_len > 0.0 or not cfg.a_hshr > 0.0 or not cfg.c_diff > 0.0:
        raise ValueError(f"turbdiff port covers only {PORTED_PATH} with pat_len, a_hshr, "
                         f"c_diff > 0; got {bad or cfg}")


class TurbdiffState(NamedTuple):
    """The INOUT/OUT fields turbdiff writes on the ported path (shapes as the inputs);
    edr/len_scale are None when not associated (ldiagnose_tke = F), tket_hshr on iini = 1."""

    tke: jax.Array
    tkvm: jax.Array
    tkvh: jax.Array
    rcld: jax.Array
    rhon: jax.Array
    tketens: jax.Array
    tket_hshr: jax.Array
    zvari: jax.Array
    edr: object
    len_scale: object


def _cumsum_up(dicke, bottom):
    """len_scale(k) = dicke(k) + len_scale(k+1) for k = ke..1, sequentially."""
    def step(below, d):
        v = d + below
        return v, v

    _, ys = jax.lax.scan(step, bottom, dicke.T, reverse=True)
    return ys.T


def tkv_minimum(cfg, *, lini, hhl, gz0, l_pat, tkred_sfc, tkred_sfc_h, xri, trop_mask,
                innertrop_mask, tkvm, tkvh):
    """turbdiff's lower limits of tkvm/tkvh (imode_tkvmini = 2) at Fortran k = 2..ke:
    ``xri``, ``tkvm``, ``tkvh`` on those levels; returns the limited (tkvm, tkvh).  The
    MERGE on gz0 < 0.01 .AND. l_pat > 0 is smoothed with the comparison width (vote U4)."""
    sw = tu.switches(cfg)
    val1 = fmax(tu.CON_M, cfg.tkmmin)
    val2 = fmax(tu.CON_H, cfg.tkhmin)
    if not lini:
        dz = hhl[:, 1:-1] - hhl[:, -1:]
        smooth = and_(sw.cgt(gz0 < _TKV_GZ0_SMOOTH, _TKV_GZ0_SMOOTH, gz0), l_pat > 0.0)  # U4
        fakt1 = if_(smooth[:, None], _TKV_LND_FAC * dz, _TKV_OFS + _TKV_HGT_FAC * dz)
        fakt1 = tkred_sfc[:, None] * fakt1
        fakt2 = tkred_sfc_h[:, None] * fakt1
        val1 = val1 * sw.min(_TKV_XRI_MAX, sw.max(_TKV_XRI_MIN, sw.min(1.0, fakt1) * xri))
        val2 = val2 * sw.min(_TKV_XRI_MAX, sw.max(_TKV_XRI_MIN, sw.min(1.0, fakt2) * xri))
        if cfg.tkhmin_strat > 0.0 or cfg.tkmmin_strat > 0.0:
            z = hhl[:, 1:-1]
            fakt = fmin(1.0, _STR_HGT_FAC * fmax(0.0, z - _STR_BASE))
            x4 = 1.0 - _Z1D3 * trop_mask[:, None] * fmin(
                1.0, _STR_HGT_FAC * fmax(0.0, _STR_TROP - z))
            x4i = 1.0 - _Z2D3 * innertrop_mask[:, None] * fmin(
                1.0, _STR_HGT_FAC * fmax(0.0, _STR_INNERTROP - z))
            fakt = fakt * sw.min(x4 * _STR_X4_FAC, sw.max(_STR_SQRT_MIN, jnp.sqrt(xri)))
            val1 = sw.max(val1, cfg.tkmmin_strat * fmin(x4, x4i) * fakt)   # x4, x4i: S2
            val2 = sw.max(val2, cfg.tkhmin_strat * x4 * fakt)
    return sw.max(val1, tkvm), sw.max(val2, tkvh)


def turbdiff(cfg, *, iini, dt_var, k1500m, nprv, ntur, l_hori, hhl, dp0, gz0, l_pat, t_g,
             qv_s, ps, u, v, t, qv, qc, prs, rhoh, rhon, epr, tvm, tvh, tfm, tfh, tke,
             tkvm, tkvh, rcld, tketens, zvari, trop_mask, innertrop_mask,
             tkred_sfc=None, tkred_sfc_h=None, hdef2=None, hdiv=None, ut_sso=None,
             vt_sso=None, tket_hshr=None, edr=None, len_scale=None):
    """turb_diffusion.f90 turbdiff on the ported path (module docstring).

    Static: ``iini`` (1 = initialisation: the step-only inputs tkred_sfc*, hdef2, hdiv,
    ut_sso, vt_sso, tket_hshr are absent there, as in ICON), ``dt_var`` (= dt_tke),
    ``k1500m`` (implicit weights), ``nprv``/``ntur`` (0-based time levels of ``tke``;
    only nprv = ntur = 0 with one time level is ported, vote X1).
    ``edr``/``len_scale``: pass arrays to have them computed (associated in ICON); the
    input values are only kept where ICON does not write them.  w, dwdx, dwdy,
    tket_conv, tprn, the tendencies and tfv are read or written only on branches not
    ported (tprn: ltkeadapt, l3dturb).
    """
    check_path(cfg)
    if iini not in (1, 0):
        raise ValueError(f"turbdiff port covers iini in (1, 0); got {iini}")
    if nprv != 0 or ntur != 0 or tke.shape[2] != 1:
        raise ValueError(f"turbdiff port covers nprv = ntur = 0 with one tke time level; "
                         f"got nprv={nprv}, ntur={ntur}, tke shape {tke.shape}")
    lini = iini == 1
    step_in = (tkred_sfc, tkred_sfc_h, hdef2, hdiv, ut_sso, vt_sso, tket_hshr)
    if not lini and any(x is None for x in step_in):
        raise ValueError("turbdiff time step needs tkred_sfc*, hdef2, hdiv, ut_sso, vt_sso, "
                         "tket_hshr")
    if lini and any(x is not None for x in step_in):   # vote Y2: ICON's init call omits them
        raise ValueError("turbdiff iini = 1 takes no tkred_sfc*, hdef2, hdiv, ut_sso, vt_sso, "
                         "tket_hshr")
    cl = tu.closure(cfg)
    sw = tu.switches(cfg)
    ke1 = hhl.shape[1]
    ke = ke1 - 1
    kf = slice(1, ke)          # Fortran k = 2..ke
    kh = slice(1, ke1)         # Fortran k = 2..ke1
    sq = lambda x: x * x  # noqa: E731  (gfortran x**2)
    nvor = nprv

    # --- turb_setup ---
    fr_tke = 1.0 / dt_var
    l_scal = fmin(0.5 * l_hori, cfg.tur_len)                  # geometry/configuration
    fc_min = sq(cfg.vel_min / fmax(l_hori, cfg.tur_len))
    if lini:
        rcld = jnp.zeros_like(rcld)

    # --- adjust_satur_equil: full levels 1..ke, then the surface level ke1 (fip = tfh) ---
    tet_c, h2o_c, liq_c, rcld_c, _, qst_c, gtet_c, gh2o_c = tu.adjust_satur_equil(
        cfg, prs=prs, t=t, qv=qv, qc=qc, exner=epr, rcld=rcld[:, :ke])
    exner_s = tu.zexner(ps)
    tet_s, h2o_s, liq_s, rcld_s, rhon_s, qst_s, gtet_s, gh2o_s = tu.adjust_satur_equil(
        cfg, prs=ps, t=t_g, qv=qv_s, qc=jnp.zeros_like(ps), exner=exner_s,
        rcld=rcld[:, ke], up=(tet_c[:, ke - 1], h2o_c[:, ke - 1], tfh))

    # --- half-level values k = 2..ke (bound_level_interp, depth = dp0) ---
    def col(full, sfc, row0):
        return jnp.concatenate([row0[:, None], tu.bound_level_interp(full, dp0),
                                sfc[:, None]], axis=1)

    rcld = col(rcld_c, rcld_s, rcld_c[:, 0])
    exner = col(epr, exner_s, epr[:, 0])     # zaux(:,1,1) is not read
    qst_t = col(qst_c, qst_s, qst_c[:, 0])
    g_tet = col(gtet_c, gtet_s, gtet_c[:, 0])
    g_h2o = col(gh2o_c, gh2o_s, gh2o_c[:, 0])
    prss = col(prs, ps, zvari[:, 0, 0])      # zvari(:,1,0) is not written
    rhon = col(rhoh, rhon_s, rhon[:, 0])

    dicke = hhl[:, :-1] - hhl[:, 1:]
    zu = jnp.concatenate([u, (u[:, ke - 1] * (1.0 - tfm))[:, None]], axis=1)
    zv = jnp.concatenate([v, (v[:, ke - 1] * (1.0 - tfm))[:, None]], axis=1)
    ztet = jnp.concatenate([tet_c, tet_s[:, None]], axis=1)
    zh2o = jnp.concatenate([h2o_c, h2o_s[:, None]], axis=1)
    zliq = jnp.concatenate([liq_c, liq_s[:, None]], axis=1)

    # --- turbulent length scale (no canopy: kcm = ke1) ---
    lsc_b = gz0 * (1.0 / tu._GRAV)
    lsc = jnp.concatenate([_cumsum_up(dicke, lsc_b), lsc_b[:, None]], axis=1)
    lsc = cfg.akt * sw.max(cfg.len_min, l_scal[:, None] * lsc / (l_scal[:, None] + lsc))

    # --- surface-level gradients, then the vertical gradients k = 2..ke ---
    lay_m = tvm / (tkvm[:, ke] * tfm)
    lay_s = tvh / (tkvh[:, ke] * tfh)
    wert = (hhl[:, :ke - 1] - hhl[:, 2:]) * 0.5
    hlp = 1.0 / wert
    disc = jnp.zeros_like(hhl).at[:, kf].set(rhon[:, kf] * wert * fr_tke)

    def grad(z, lay):
        z = z.at[:, ke].set((z[:, ke - 1] - z[:, ke]) * lay)
        return z.at[:, kf].set((z[:, :ke - 1] - z[:, kf]) * hlp)

    zu, zv = grad(zu, lay_m), grad(zv, lay_m)
    ztet, zh2o, zliq = grad(ztet, lay_s), grad(zh2o, lay_s), grad(zliq, lay_s)
    frh = jnp.zeros_like(hhl).at[:, kh].set(g_tet[:, kh] * ztet[:, kh] + g_h2o[:, kh] * zh2o[:, kh])
    frm = jnp.zeros_like(hhl).at[:, kf].set(sw.max(sq(zu[:, kf]) + sq(zv[:, kf]), fc_min[:, None]))
    frh_scale = jnp.abs(g_tet * ztet) + jnp.abs(g_h2o * zh2o)

    if lini:
        tkvm_i, tkvh_i, tke_i = tu.init_basic_atmo_turb(
            cfg, cl, lsc[:, kf], frm[:, kf], frh[:, kf], lextinit=True, k_is_km=True)
        tkvm = tkvm.at[:, kf].set(tkvm_i)
        tkvh = tkvh.at[:, kf].set(tkvh_i)
        tke = tke.at[:, kf, nvor].set(tke_i)
        tketens = tketens.at[:, kf].set(0.0)
        tke = tke.at[:, 0, 0].set(tke[:, 1, 0])

    xri = tu._exp(_Z2D3 * tu._log(sw.max(_XRI_FM2_MIN, frm[:, kf])
                                  / sw.max(_XRI_FH2_MIN, frh[:, kf])))

    if not lini:
        # separated horizontal shear (imode_shshear = 2)
        fakt = 1.0 / sq(2.0 * cl.sm_0)
        layr = cfg.a_hshr * cfg.akt * 0.5 * l_hori
        x4i = fmin(1.0, _SHS_HGT_FAC * (hhl[:, kf] - hhl[:, ke:]))
        x4 = (3.0 - 2.0 * x4i) * sq(x4i)
        hor_scale = (layr[:, None] * sw.min(_SHS_XRI_MAX, sw.max(_SHS_XRI_MIN, x4 * xri))
                     / sw.max(1.0, _SHS_TKE_FAC * tke[:, kf, nvor]))
        w = fakt * hdiv[:, kf]
        hs = hor_scale * (sw.sqrt(sq(w) + hdef2[:, kf]) - w)   # U1, AA6
        hs = hs * hs * hs / hor_scale
        tket_hshr = tket_hshr.at[:, kf].set(hs)
        frm = frm.at[:, kf].add(hs / tkvm[:, kf])
        # SSO wake production (imode_tkesso = 1)
        hs = ut_sso * u + vt_sso * v
        w = -tu.zbnd_val(hs[:, 1:], hs[:, :-1], dp0[:, 1:], dp0[:, :-1])
        ahs = jnp.abs(ut_sso * u) + jnp.abs(vt_sso * v)   # S3: the |terms| of hs (AA1)
        w = sw.pos(fmax(0.0, w), w, tu.zbnd_val(ahs[:, 1:], ahs[:, :-1], dp0[:, 1:], dp0[:, :-1]))
        frm = frm.at[:, kf].add(w / tkvm[:, kf])

    if cfg.frcsmot > 0.0:
        # ICON checks ANY over the geographic mask only on mode 2 time steps.
        use_mask = cfg.imode_frcsmot == 2 and not lini
        mask = trop_mask if use_mask else None

        def smooth(forcing):
            fm, fh, fh_scale = forcing
            return (
                tu.vert_smooth(fm, disc, cfg.frcsmot, k_tp=1, k_sf=ke1, smotfac=mask),
                tu.vert_smooth(fh, disc, cfg.frcsmot, k_tp=1, k_sf=ke1, smotfac=mask),
                tu.vert_smooth(fh_scale, disc, cfg.frcsmot, k_tp=1, k_sf=ke1,
                               smotfac=mask, magnitude=True),
            )

        forcing = (frm, frh, frh_scale)
        frm, frh, frh_scale = (jax.lax.cond(jnp.any(trop_mask > 0.0), smooth,
                                          lambda x: x, forcing) if use_mask else smooth(forcing))

    wert = 1.0 / tke[:, kf, nvor]
    tkvh = tkvh.at[:, kf].multiply(wert)
    tkvm = tkvm.at[:, kf].multiply(wert)

    # --- solve_turb_budgets (it_start = it_end = 1: one, last, iteration) ---
    grd0 = tu.circulation_term(cfg, rcld[:, kh], lsc[:, kh], l_pat[:, None], l_hori[:, None],
                               frh[:, kh], prss[:, kh], rhon[:, kh])
    tke_k, lsm, lsh, rcld_k, _, _ = tu.solve_turb_budgets(
        cfg, cl, last_iter=True, fm2=frm[:, kf], fh2=frh[:, kf], fh2_scale=frh_scale[:, kf],
        lsm=tkvm[:, kf], lsh=tkvh[:, kf], tls=lsc[:, kf], velmin=cfg.vel_min,
        tke_nvor=tke[:, kf, nvor], exner=exner[:, kf], qst_t=qst_t[:, kf],
        grd_tet_l=ztet[:, kf], grd_h2o_g=zh2o[:, kf], grd_liq=zliq[:, kf],
        stke=(dt_var, fr_tke, tketens[:, kf]), laddcnv=False)
    prss = prss.at[:, kh].set(grd0)
    rcld = rcld.at[:, kf].set(rcld_k)
    tke = tke.at[:, kf, ntur].set(tke_k)
    if edr is not None:
        edr = edr.at[:, kh].set(tu.dissipation(cfg, cl, tke[:, kh, ntur], lsc[:, kh]))

    tkvh = tkvh.at[:, kf].set(sw.max(lsh * tke[:, kf, ntur], tu.CON_H))
    tkvm = tkvm.at[:, kf].set(lsm * tke[:, kf, ntur])
    tke = tke.at[:, 0, ntur].set(tke[:, 1, ntur])

    # --- lower limits of the diffusion coefficients (imode_tkvmini = 2) ---
    tkvm_k, tkvh_k = tkv_minimum(cfg, lini=lini, hhl=hhl, gz0=gz0, l_pat=l_pat,
                                 tkred_sfc=tkred_sfc, tkred_sfc_h=tkred_sfc_h, xri=xri,
                                 trop_mask=trop_mask, innertrop_mask=innertrop_mask,
                                 tkvm=tkvm[:, kf], tkvh=tkvh[:, kf])
    tkvm = tkvm.at[:, kf].set(tkvm_k)
    tkvh = tkvh.at[:, kf].set(tkvh_k)

    if not lini:
        # --- implicit TKE diffusion with the circulation term (imode_tkediff = 2) ---
        c_diff_llim = fmax(cfg.epsi, cfg.c_diff)
        tk = tke[:, :, ntur]
        sav = c_diff_llim * lsc * tk
        expl = jnp.zeros_like(hhl).at[:, 2:].set(
            rhoh[:, 1:] * 0.5 * (sav[:, 1:ke] + sav[:, 2:]) / (hhl[:, 1:ke] - hhl[:, 2:]))
        sav = 0.5 * sq(tk)
        f_h = rhon * tkvh * prss * lsc
        f_m = (f_h[:, 2:] + f_h[:, 1:ke]) / (lsc[:, 2:] + lsc[:, 1:ke])
        fakt = cfg.c_diff / c_diff_llim

        def circ(cur_prev, x):
            fm, ex, s_prev, s = x
            c = (cur_prev - s_prev) * fakt + fm / ex + s
            return c, c

        cur = jax.lax.scan(circ, sav[:, 1], (f_m.T, expl[:, 2:].T, sav[:, 1:ke].T,
                                              sav[:, 2:].T))[1].T
        cur = jnp.concatenate([sav[:, :2], cur], axis=1)
        expl, impl, invs_mom, invs_fac = tu.prep_impl_vert_diff(
            disc, expl, tu.implicit_weights(cfg, ke, k1500m).astype(disc.dtype))
        upd, eff = tu.calc_impl_vert_diff(disc, expl, impl, invs_mom, invs_fac, cur)
        if len_scale is not None:
            lsc = lsc.at[:, kh].set(eff[:, kh])
        inc = upd[:, kf] - cur[:, kf]   # the diffusion increment: one term of the scale (Z1)
        scale = jnp.abs(sav[:, kf]) + jnp.abs(inc)
        upd = sav[:, kf] + upd[:, kf] - cur[:, kf]
        q = sw.sqrt_pos(jnp.sqrt(2.0 * fmax(upd, 0.0)), 2.0 * upd, 2.0 * scale)   # AA2
        tketens = tketens.at[:, kf].set((q - tk[:, kf]) * fr_tke)
        tketens = tketens.at[:, ke].set(0.0)
        rcld = rcld.at[:, 0].set(rcld[:, 1])
        rcld = rcld.at[:, 1:ke - 1].set((rcld[:, 1:ke - 1] + rcld[:, 2:ke]) * 0.5)

    zvari = jnp.stack([prss, zu, zv, ztet, zh2o, zliq], axis=2)
    return TurbdiffState(tke=tke, tkvm=tkvm, tkvh=tkvh, rcld=rcld, rhon=rhon,
                         tketens=tketens, tket_hshr=tket_hshr, zvari=zvari, edr=edr,
                         len_scale=None if len_scale is None else lsc)
