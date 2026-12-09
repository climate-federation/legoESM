"""CAM6 modal (MAM4) tropospheric aerosol optics for the RRTMGP radiation.

Port of the CAM6 prescribed-modal-aerosol radiation chain at tag
``cam_cesm2_1_rel_60`` (user choice 2026-12-08, "CAM6 optics + CAM6
climatology"):

* ``modal_aero_calcsize_diag`` + ``modal_aero_calcdry``
  (``chemistry/utils/modal_aero_calcsize.F90``): dry number-mode diameter from
  the prescribed mode mass and number, bounded by the mode's size limits;
  volume-mean hygroscopicity, particle number from the dry volume, dry radius.
* ``modal_aero_wateruptake_dr`` / ``_sub`` / ``modal_aero_kohler`` /
  ``makoh_quartic`` / ``makoh_cubic`` (``chemistry/utils/
  modal_aero_wateruptake.F90``): clear-sky relative humidity, Kohler wet radius
  (closed-form quartic, smallest real root), crystallisation/deliquescence
  hysteresis, aerosol water.
* ``modal_aero_sw`` / ``modal_aero_lw`` / ``binterp`` /
  ``modal_size_parameters`` (``physics/cam/modal_aer_opt.F90``): volume-mixed
  refractive index (species + water), bilinear interpolation of the mode's
  Chebyshev coefficient tables in refractive index, Chebyshev expansion in the
  log surface-mode radius, per-band extinction / single-scattering albedo /
  asymmetry / forward-scattered fraction (SW, 14 bands) and absorption optical
  depth (LW, 16 bands).

The prescribed mode masses/numbers come from the CAM6 PPE climatology already
used by the droplet activation (``microphysics/cam6_aerosol_climatology.py``,
held records + time/horizontal/vertical interpolation reused unchanged);
mode and species property files are CAM6's defaults
(``microphysics/cam6_modal_aerosol.py``, sha256-pinned).  The water refractive
index is read from ``bcpho_rrtmg_c100508.nc``: CAM's
``water_refindex_rrtmg_c080910.nc`` is an ``ncks`` extract of exactly these four
variables of that file (its ``history`` attribute); the values are bit-equal
(checked 2026-12-09, amip_runs/aercam6_1208/scripts/water_refindex_check.py).

Band order: CAM/RRTMG SW bands run 2600-3250 ... 38000-50000, 820-2600 cm-1;
RRTMGP SW bands ascend from 820-2680 cm-1.  :data:`SW_CAM_BAND_FOR_RRTMGP`
maps them; LW bands are in the same order in both.  Edges that do not agree
(:data:`SW_EDGE_MISMATCH_CM1`, :data:`LW_EDGE_MISMATCH_CM1`): SW 2600 (RRTMG)
vs 2680 (RRTMGP); LW 350 vs 250 and 2600 vs 2680.  The RRTMG band's optics are
used for the RRTMGP band with the same index (no re-weighting).

KNOWN DIFFERENCES from CAM6 (sizes measured offline 2026-12-08 unless noted):

1. RULE 5 smoothing, ``Cam6AerosolOpticsConfig.rh_sharpness`` (default 200 per
   unit RH; ``math.inf`` = CAM exactly): CAM clips the grid relative humidity
   to [0, 0.98] and the clear-sky part to >= 0 with hard ``max``/``min``, and
   the hysteresis water fraction ``(rh - rhcrystal)/(rhdeliques - rhcrystal)``
   to [0, 1] with hard branches.  The default uses log-sum-exp smooth
   max/min of the same thresholds.  Gap at the default (layer visible-band
   extinction, 48 oracle cells, stored per case in tests/atmosphere/
   hydrostatic/unit/test_cam6_aerosol_optics.py): largest -2.1 % (clear-sky
   part RH 0.94 of a half-cloudy cell, the 0.98 cap's smoothing lowers RH);
   -0.02 % just above deliquescence; < 1e-6 elsewhere.  Below crystallisation
   the smooth ramp leaves a little water (gap < 1e-14 there).  No invariant is
   broken (water volume stays >= 0).
2. Relative humidity uses the model's CAM Goff-Gratch ``qsat_water``
   (:func:`legoesm.thermo.saturation_specific_humidity_goff_gratch`, smooth
   ``p - e_s`` cap at its own default); the cloud fraction of the clear-sky
   part is the radiation's own cloud fraction of this call, CAM uses the
   previous step's ``CLD``.
3. Layer mass is ``dp (1 - q_v)/g``; CAM's ``pdeldry`` also removes the
   condensate (relative difference of the order of the condensate mixing
   ratio, < 1e-3).
4. ``modal_strat_sulfate`` (stratospheric sulfate water uptake) is ``.false.``
   in CAM6 prescribed runs and is not ported.
5. Only the climate-list optics are ported (no diagnostic lists, no AOD
   history diagnostics other than the visible-band column returned here).
6. The optional rescaling to the MACv2-SP visible-band column
   (``rescale_to_macv2sp_vis``, default off) is not a CAM feature.
7. CAM computes the forward-scattered fraction ``tau_w_f`` but RRTMG ignores it
   (it re-derives f = g**2); it is returned for diagnostics only.  Aerosol
   delta-scaling is the solver's job (``RRTMGPConfig.aerosol_delta_scaling``
   of the separate aerosol-switch patch acts on the per-band moment slot these
   optics are added to); without that patch the moments enter undelta-scaled.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.cam6_modal_aerosol import (
    MAM4_MODE_FILES,
    MAM4_SHA256,
    MAM4_SPECIES,
    MAM4_SPECIES_FILES,
    load_cam6_mode_props,
    read_pinned_netcdf,
)
from legoesm.core.smooth import smooth_clamp, smooth_max
from legoesm.thermo import saturation_specific_humidity_goff_gratch

__physics_contract__ = {
    "summary": (
        "CAM6 MAM4 modal aerosol radiative properties: Kohler water uptake on "
        "the clear-sky relative humidity, per-band SW extinction/SSA/asymmetry "
        "and LW absorption from the CAM6 Chebyshev refractive-index tables."
    ),
    "inputs": {
        "species mmr": "kg/kg (dry, per mode, MAM4_SPECIES order)",
        "number mmr": "1/kg (per mode)",
        "T": "K", "p_full": "Pa", "p_half": "Pa (index 0 = model top)",
        "q_v": "kg/kg (specific humidity)", "cloud_fraction": "1",
    },
    "outputs": {
        "moments_sw": "1 (tau, tau*ssa, tau*ssa*g) per layer and RRTMGP SW band",
        "abs_lw": "1 (absorption optical depth per layer and LW band)",
    },
    "sign_convention": "all optical depths >= 0; ssa in [0, 1]",
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "CAM cam_cesm2_1_rel_60 modal_aer_opt.F90, modal_aero_wateruptake.F90, "
        "modal_aero_calcsize.F90 (Ghan and Zaveri 2007; Liu et al. 2012)"
    ),
    "idealized_test": (
        "tests/atmosphere/hydrostatic/unit/test_cam6_aerosol_optics.py: "
        "gfortran build of the verbatim CAM routines (scripts/validate/"
        "cam6_aerosol_optics_oracle.f90) vs this port at the hard limit"
    ),
}

__param_spec__ = {
    "Cam6AerosolOpticsConfig": {
        "scheme_key": "atm.rad.Cam6AerosolOpticsConfig",
        "excluded": {
            "rh_sharpness": "numerics: RULE 5 smoothing sharpness [1/RH], math.inf = CAM hard form",
        },
        "params": {},
    },
}

# --- water refractive index (water_refindex_rrtmg_c080910.nc == these vars) --
WATER_REFINDEX_FILE = MAM4_SPECIES_FILES["bc"]          # bcpho_rrtmg_c100508.nc

# --- RRTMG band edges [cm-1] (radconstants.F90:25-30, :90-96) ---------------
CAM_SW_BAND_EDGES_CM1 = (
    (2600.0, 3250.0), (3250.0, 4000.0), (4000.0, 4650.0), (4650.0, 5150.0),
    (5150.0, 6150.0), (6150.0, 7700.0), (7700.0, 8050.0), (8050.0, 12850.0),
    (12850.0, 16000.0), (16000.0, 22650.0), (22650.0, 29000.0),
    (29000.0, 38000.0), (38000.0, 50000.0), (820.0, 2600.0),
)
CAM_LW_BAND_EDGES_CM1 = (
    (10.0, 350.0), (350.0, 500.0), (500.0, 630.0), (630.0, 700.0),
    (700.0, 820.0), (820.0, 980.0), (980.0, 1080.0), (1080.0, 1180.0),
    (1180.0, 1390.0), (1390.0, 1480.0), (1480.0, 1800.0), (1800.0, 2080.0),
    (2080.0, 2250.0), (2250.0, 2390.0), (2390.0, 2600.0), (2600.0, 3250.0),
)
# RRTMGP SW band j (ascending wavenumber) takes RRTMG band SW_CAM_BAND_FOR_RRTMGP[j]
SW_CAM_BAND_FOR_RRTMGP = (13, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
LW_CAM_BAND_FOR_RRTMGP = tuple(range(16))
# (RRTMGP edge, RRTMG edge) pairs that differ; every other edge is identical
SW_EDGE_MISMATCH_CM1 = ((2680.0, 2600.0),)
LW_EDGE_MISMATCH_CM1 = ((250.0, 350.0), (2680.0, 2600.0))
# visible diagnostic band: CAM idx_sw_diag = 10 (1-based, 16000-22650 cm-1)
CAM_SW_VIS_BAND = 9
RRTMGP_SW_VIS_BAND = SW_CAM_BAND_FOR_RRTMGP.index(CAM_SW_VIS_BAND)

# --- modal_aer_opt.F90 constants ---------------------------------------------
_RMMIN = 0.01e-6          # min surface-mode radius treated [m] (modal_aer_opt_init)
_RMMAX = 25.0e-6          # max surface-mode radius treated [m]
_XRMIN = math.log(_RMMIN)
_XRMAX = math.log(_RMMAX)
_WETVOL_FLOOR_SW = 1.0e-60     # max(wetvol, 1e-60) in the SW refractive-index mix
_WETVOL_MIN_LW = 1.0e-40       # LW mix normalises only above this
_PEXT_FLOOR = 1.0e-40          # palb = 1 - pabs/max(pext, 1e-40)
_GEOM_OPTICS_COEF = 1.5        # pext = 1.5/(radsurf*rhoh2o) above rmmax
_BINTERP_DX_MIN = 1.0e-20      # binterp: |dx| > 1e-20 else t = 0
_NCOEF, _PREFR, _PREFI = 5, 7, 10

# --- modal_aero_calcsize / calcdry constants -----------------------------------
_DRYVOL_HYGRO_MIN = 1.0e-30    # calcdry: hygro mean only above this dry volume
_RH_CAP = 0.98                 # wateruptake_dr: rh <= 0.98
_HYSTFAC_DEN_MIN = 1.0e-5      # wateruptake_sub: max(1e-5, rhdeliques - rhcrystal)

# --- modal_aero_kohler constants (CGS, wet radius in microns) -----------------
_KOHLER_EPS = 1.0e-4
_KOHLER_MW = 18.0                       # g/mol
_KOHLER_RHOW = 1.0                      # g/cm3
_KOHLER_SURFTEN = constants.surften_cam6_activation * 1.0e3   # 76 dyn/cm (N/m -> dyn/cm)
_KOHLER_TAIR = constants.T_ref_cam6_activation                # 273 K, same t0 as ndrop
_KOHLER_UGASCON = 8.3e7                 # erg/mol/K (CAM's rounded value)
_KOHLER_A = 2.0e4 * _KOHLER_MW * _KOHLER_SURFTEN / (_KOHLER_UGASCON * _KOHLER_TAIR * _KOHLER_RHOW)
_KOHLER_SS_MIN = 1.0e-10
_KOHLER_VOL_MIN = 1.0e-12               # microns**3: below, r = rdry
_KOHLER_RMAX_UM = 30.0                  # upper bound, 1-day lifetime
_KOHLER_ROOT_INIT = 1000.0              # r = 1000*rdry before the root search
_CUBIC_CY_MIN = 1.0e-20                 # makoh_cubic eps
_M_TO_UM = 1.0e6
_THIRD = 1.0 / 3.0
_PI43 = math.pi * 4.0 / 3.0


class Cam6AerosolOpticsConfig(NamedTuple):
    """Static switch of the CAM6 modal tropospheric aerosol optics.

    ``data_dir``: folder with the CAM6 PPE climatology and property files
    (``ExperimentConfig.cam6_aerosol_dir``).  ``rescale_to_macv2sp_vis``: scale
    every column so its visible-band (16000-22650 cm-1) optical depth equals the
    MACv2-SP tropospheric visible column of the run date (not CAM; default off
    = CAM6 present-day amounts).  ``rh_sharpness`` [1/RH]: RULE 5 smoothing of
    the relative-humidity clips and the hysteresis ramp; ``math.inf`` = CAM."""
    data_dir: str
    rescale_to_macv2sp_vis: bool = False
    rh_sharpness: float = 200.0


class Cam6AerosolOpticsTables(NamedTuple):
    """Host constants (float64 numpy) of the four MAM4 modes, CAM band order.

    ``hyam``/``hybm``/``p0``: the PPE climatology's hybrid coefficients (read by
    :func:`~legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology.aerosol_at_model_levels`).
    Per mode (tuples of length 4): ``spec_*`` (nspec, nband) species refractive
    index real/imag (imag as |im|, phys_prop.F90:943); ``extpsw``/``abspsw``/
    ``asmpsw`` (14, prefi, prefr, ncoef), ``absplw`` (16, prefi, prefr, ncoef);
    ``refrtab*`` (nband, prefr), ``refitab*`` (nband, prefi)."""
    hyam: np.ndarray
    hybm: np.ndarray
    p0: float
    sigmag: np.ndarray
    dgnum: np.ndarray
    dgnumlo: np.ndarray
    dgnumhi: np.ndarray
    rhcrystal: np.ndarray
    rhdeliques: np.ndarray
    specdens: tuple
    spechygro: tuple
    spec_sw_re: tuple
    spec_sw_im: tuple
    spec_lw_re: tuple
    spec_lw_im: tuple
    water_sw_re: np.ndarray
    water_sw_im: np.ndarray
    water_lw_re: np.ndarray
    water_lw_im: np.ndarray
    extpsw: tuple
    abspsw: tuple
    asmpsw: tuple
    absplw: tuple
    refrtabsw: tuple
    refitabsw: tuple
    refrtablw: tuple
    refitablw: tuple


class Cam6AerosolOpticsOut(NamedTuple):
    """``moments_sw`` (ncol, nlev, 3, 14) (tau, tau*ssa, tau*ssa*g) and
    ``tau_w_f_sw`` (ncol, nlev, 14), RRTMGP SW band order; ``abs_lw`` (ncol,
    nlev, 16); ``aod_vis`` (ncol,) visible-band column (after any rescale);
    ``dgnumwet``/``qaerwat`` (nmode, ncol, nlev) [m], [kg/kg]."""
    moments_sw: jnp.ndarray
    tau_w_f_sw: jnp.ndarray
    abs_lw: jnp.ndarray
    aod_vis: jnp.ndarray
    dgnumwet: jnp.ndarray
    qaerwat: jnp.ndarray


def _f64(d, name):
    return np.asarray(d[name][...], dtype=np.float64)


@functools.lru_cache(maxsize=2)
def load_cam6_aerosol_optics_tables(data_dir: str) -> Cam6AerosolOpticsTables:
    """Read the MAM4 mode/species/water optics files (sha256-checked) and the
    PPE hybrid coefficients."""
    from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import (
        read_hybrid_coefficients)
    data_dir = Path(data_dir)
    props = load_cam6_mode_props(data_dir)
    hyam, hybm, p0 = read_hybrid_coefficients(data_dir)
    mode = {k: [] for k in ("dgnum", "rhcrystal", "rhdeliques", "extpsw", "abspsw",
                            "asmpsw", "absplw", "refrtabsw", "refitabsw", "refrtablw",
                            "refitablw")}
    for name in MAM4_MODE_FILES:
        with read_pinned_netcdf(data_dir / name, MAM4_SHA256) as d:
            d.set_auto_mask(False)
            for k in ("dgnum", "rhcrystal", "rhdeliques"):
                mode[k].append(float(d[k][...]))
            for k in ("extpsw", "abspsw", "asmpsw", "absplw"):
                a = _f64(d, k)
                if a.shape[1:] != (1, _PREFI, _PREFR, _NCOEF):
                    raise ValueError(f"{name}:{k} shape {a.shape}")
                mode[k].append(a[:, 0])
            mode["refrtabsw"].append(_f64(d, "refindex_real_sw"))
            mode["refitabsw"].append(_f64(d, "refindex_im_sw"))
            mode["refrtablw"].append(_f64(d, "refindex_real_lw"))
            mode["refitablw"].append(_f64(d, "refindex_im_lw"))
    spec = {}
    for s, name in MAM4_SPECIES_FILES.items():
        with read_pinned_netcdf(data_dir / name, MAM4_SHA256) as d:
            d.set_auto_mask(False)
            spec[s] = tuple(_f64(d, v) for v in ("refindex_real_aer_sw", "refindex_im_aer_sw",
                                                 "refindex_real_aer_lw", "refindex_im_aer_lw"))
    with read_pinned_netcdf(data_dir / WATER_REFINDEX_FILE, MAM4_SHA256) as d:
        d.set_auto_mask(False)
        w = tuple(_f64(d, v) for v in ("refindex_real_water_sw", "refindex_im_water_sw",
                                       "refindex_real_water_lw", "refindex_im_water_lw"))
    per = lambda i: tuple(np.stack([spec[s][i] for s in sp]) for sp in MAM4_SPECIES)
    absim = lambda t: tuple(np.abs(x) for x in t)
    return Cam6AerosolOpticsTables(
        hyam=hyam, hybm=hybm, p0=p0, sigmag=props.sigmag,
        dgnum=np.array(mode["dgnum"]), dgnumlo=props.dgnumlo, dgnumhi=props.dgnumhi,
        rhcrystal=np.array(mode["rhcrystal"]), rhdeliques=np.array(mode["rhdeliques"]),
        specdens=props.specdens, spechygro=props.spechygro,
        spec_sw_re=per(0), spec_sw_im=absim(per(1)), spec_lw_re=per(2), spec_lw_im=absim(per(3)),
        water_sw_re=w[0], water_sw_im=np.abs(w[1]), water_lw_re=w[2], water_lw_im=np.abs(w[3]),
        **{k: tuple(mode[k]) for k in ("extpsw", "abspsw", "asmpsw", "absplw", "refrtabsw",
                                       "refitabsw", "refrtablw", "refitablw")},
    )


# ----------------------------------------------------------------------------- RH
def clear_sky_relative_humidity(T, p, q_v, cloud_fraction, sharpness):
    """``modal_aero_wateruptake_dr`` rh (:395-409): ``q/qsat_water`` clipped to
    [0, 0.98], then the clear-sky part ``(rh - cld)/(1 - cld)`` (where cld < 1)
    floored at 0.  Clips smooth at finite ``sharpness`` (KNOWN DIFFERENCE 1)."""
    qs = saturation_specific_humidity_goff_gratch(T, p)
    rh = smooth_clamp(q_v / qs, 0.0, _RH_CAP, sharpness)
    part = cloud_fraction < 1.0
    den = jnp.where(part, 1.0 - cloud_fraction, 1.0)
    rh = jnp.where(part, (rh - cloud_fraction) / den, rh)
    return smooth_max(rh, 0.0, sharpness)


# ----------------------------------------------------------------- dry size
def calcsize_dry(mmr, num, specdens, spechygro, sigmag, dgnum, dgnumlo, dgnumhi):
    """``modal_aero_calcsize_diag`` + ``modal_aero_calcdry`` for one mode.

    ``mmr`` (nspec, ...) [kg/kg], ``num`` (...) [1/kg].  Returns ``dgncur``
    [m], ``dryvolmr`` [m3/kg], ``hygro`` [-], ``naer`` [1/kg], ``dryvol``
    [m3/particle], ``dryrad`` [m]."""
    alnsg = math.log(sigmag)
    dumfac = math.exp(4.5 * alnsg ** 2) * math.pi / 6.0           # coeff-ok: lognormal 3rd moment
    v2nlo = 1.0 / ((math.pi / 6.0) * dgnumlo ** 3 * math.exp(4.5 * alnsg ** 2))  # coeff-ok: same
    v2nhi = 1.0 / ((math.pi / 6.0) * dgnumhi ** 3 * math.exp(4.5 * alnsg ** 2))  # coeff-ok: same
    drv = sum(jnp.maximum(mmr[l], 0.0) / specdens[l] for l in range(mmr.shape[0]))
    num_a = jnp.maximum(num, 0.0)
    lo_n = num_a <= drv * v2nhi
    hi_n = num_a >= drv * v2nlo
    mid = (drv > 0.0) & ~lo_n & ~hi_n
    ratio = jnp.where(mid, drv, 1.0) / (dumfac * jnp.where(mid, num_a, 1.0))
    dg = jnp.where(lo_n, dgnumhi, jnp.where(hi_n, dgnumlo, ratio ** _THIRD))
    dgncur = jnp.where(drv > 0.0, dg, dgnum)
    # calcdry: raw (not floored) species volumes
    dryvolmr = sum(mmr[l] / specdens[l] for l in range(mmr.shape[0]))
    hyg = sum(mmr[l] / specdens[l] * spechygro[l] for l in range(mmr.shape[0]))
    big = dryvolmr > _DRYVOL_HYGRO_MIN
    hygro = jnp.where(big, hyg / jnp.where(big, dryvolmr, 1.0), spechygro[0])
    v2ncur = 1.0 / ((math.pi / 6.0) * dgncur ** 3.0 * math.exp(4.5 * alnsg ** 2.0))  # coeff-ok: same
    naer = dryvolmr * v2ncur
    dryvol = 1.0 / v2ncur
    dryrad = (dryvol / _PI43) ** _THIRD
    return dgncur, dryvolmr, hygro, naer, dryvol, dryrad


# ------------------------------------------------------------------ Kohler
def _cplx(x):
    return jnp.asarray(x).astype(jnp.result_type(x, jnp.complex64))


def makoh_quartic(p3, p2, p1, p0):
    """``makoh_quartic`` (:774-832): the 4 complex roots of
    x**4 + p3 x**3 + p2 x**2 + p1 x + p0 (real coefficients), stacked last."""
    q = -p2 * p2 / 36.0 + (p3 * p1 - 4.0 * p0) / 12.0           # coeff-ok: Ferrari closed form
    r = (-(p2 / 6.0) ** 3 + p2 * (p3 * p1 - 4.0 * p0) / 48.0     # coeff-ok: Ferrari closed form
         + (4.0 * p0 * p2 - p0 * p3 * p3 - p1 * p1) / 16.0)      # coeff-ok: Ferrari closed form
    crad = jnp.sqrt(_cplx(r * r + q * q * q))
    cb = r - crad
    zero = cb == 0.0
    cbs = jnp.where(zero, 1.0, cb) ** _THIRD
    cy = -cbs + q / cbs + p2 / 6.0                                # coeff-ok: Ferrari closed form
    cb0 = jnp.sqrt(cy * cy - p0)
    cb1 = (p3 * cy - p1) / (2.0 * cb0)
    cbp = p3 / 2.0 + cb1
    cradp = jnp.sqrt(cbp * cbp - 4.0 * (cy + cb0))
    cbm = p3 / 2.0 - cb1
    cradm = jnp.sqrt(cbm * cbm - 4.0 * (cy - cb0))
    roots = jnp.stack([(-cbp + cradp) / 2.0, (-cbp - cradp) / 2.0,
                       (-cbm + cradm) / 2.0, (-cbm - cradm) / 2.0], axis=-1)
    insol = _cplx(jnp.where(zero, -p1, 1.0)) ** _THIRD           # insoluble: (-p1)**third
    return jnp.where(zero[..., None], insol[..., None], roots)


def makoh_cubic(p2, p1, p0):
    """``makoh_cubic`` (:723-770): the 3 complex roots of x**3 + p2 x**2 + p1 x + p0
    (``p2`` unused, as in CAM)."""
    del p2
    cw = 0.5 * (-1.0 + 1j * math.sqrt(3.0))                      # coeff-ok: cube roots of unity
    cwsq = 0.5 * (-1.0 - 1j * math.sqrt(3.0))                    # coeff-ok: cube roots of unity
    ins = p1 == 0.0
    q = p1 / 3.0
    r = p0 / 2.0
    crad = jnp.sqrt(_cplx(r * r + q * q * q))
    cy = r - crad
    big = jnp.abs(cy) > _CUBIC_CY_MIN
    cy = jnp.where(big, jnp.where(big, cy, 1.0) ** _THIRD, cy)
    cys = jnp.where(ins, 1.0, cy)
    cz = -_cplx(q) / cys
    roots = jnp.stack([-cys - cz, -cw * cys - cwsq * cz, -cwsq * cys - cw * cz], axis=-1)
    insol = _cplx(jnp.where(ins, -p0, 1.0)) ** _THIRD
    return jnp.where(ins[..., None], insol[..., None], roots)


def _smallest_real_root(cx, rdry):
    """CAM's root search: smallest root with |im| <= |re| eps, re >= rdry (1 - eps),
    re <= 1000 rdry, not NaN; none -> rdry."""
    xr, xi = jnp.real(cx), jnp.imag(cx)
    ok = ((jnp.abs(xi) <= jnp.abs(xr) * _KOHLER_EPS)
          & (xr >= rdry[..., None] * (1.0 - _KOHLER_EPS))
          & (xr <= _KOHLER_ROOT_INIT * rdry[..., None]) & ~jnp.isnan(xr))
    r = jnp.min(jnp.where(ok, xr, jnp.inf), axis=-1)
    return jnp.where(jnp.isinf(r), rdry, r)


def kohler_wet_radius(rdry_m, hygro, s):
    """``modal_aero_kohler`` (:564-719): equilibrium wet radius [m] of a particle
    of dry radius ``rdry_m`` [m], hygroscopicity ``hygro`` at relative humidity ``s``."""
    a = _KOHLER_A
    rdry = rdry_m * _M_TO_UM
    vol = rdry ** 3
    b = vol * hygro
    ss = jnp.maximum(jnp.minimum(s, 1.0 - _KOHLER_EPS), _KOHLER_SS_MIN)
    slog = jnp.log(ss)
    p31 = -b / a
    p = jnp.abs(p31) / (rdry * rdry)
    tiny = vol <= _KOHLER_VOL_MIN
    small = p < _KOHLER_EPS
    approx = rdry * (1.0 + p * _THIRD / (1.0 - slog * rdry / a))
    # quartic on safe inputs where its result is not selected
    use_q = ~tiny & ~small
    vq = jnp.where(use_q, vol, 1.0)
    bq = jnp.where(use_q, b, 1.0)
    rq = jnp.where(use_q, rdry, 1.0)
    r4 = _smallest_real_root(makoh_quartic(-a / slog, jnp.zeros_like(slog), bq / slog - vq,
                                           a * vq / slog), rq)
    r = jnp.where(tiny, rdry, jnp.where(small, approx, r4))
    # s > 1 - eps: cubic at rh = 1 interpolated with the quartic (unreachable
    # when s comes from clear_sky_relative_humidity, which is <= 0.98)
    near1 = s > 1.0 - _KOHLER_EPS
    use_c = near1 & ~tiny & ~small
    r3c = _smallest_real_root(makoh_cubic(jnp.zeros_like(vq), jnp.where(use_c, -b / a, -1.0),
                                          jnp.where(use_c, -vol, -1.0)),
                              jnp.where(use_c, rdry, 1.0))
    r3 = jnp.where(small, rdry * (1.0 + p * _THIRD), r3c)
    r_near1 = (r * (1.0 - s) + r3 * (s - 1.0 + _KOHLER_EPS)) / _KOHLER_EPS
    r = jnp.where(near1 & ~tiny, r_near1, r)
    return jnp.minimum(r, _KOHLER_RMAX_UM) / _M_TO_UM


def water_uptake(dryrad, dryvol, hygro, rh, rhcrystal, rhdeliques, sharpness):
    """``modal_aero_wateruptake_sub`` (:510-561, modal_strat_sulfate false):
    ``(wetrad [m], wtrvol [m3/particle])``.  The hysteresis (dry below
    ``rhcrystal``, linear water fraction up to ``rhdeliques``) is the water
    fraction ``clamp(rh, rhc, rhd)`` mapped to [0, 1], smooth at finite
    ``sharpness`` (KNOWN DIFFERENCE 1)."""
    wetrad = jnp.maximum(kohler_wet_radius(dryrad, hygro, rh), dryrad)
    wetvol = jnp.maximum(_PI43 * wetrad ** 3, dryvol)
    wtrvol = jnp.maximum(wetvol - dryvol, 0.0)
    den = max(_HYSTFAC_DEN_MIN, rhdeliques - rhcrystal)
    frac = (smooth_clamp(rh, rhcrystal, rhdeliques, sharpness) - rhcrystal) / den
    wtrvol = jnp.maximum(wtrvol * frac, 0.0)
    wetrad = ((dryvol + wtrvol) / _PI43) ** _THIRD
    return wetrad, wtrvol


# -------------------------------------------------------------------- optics
def binterp(table, refr, refi, rtab, itab):
    """``binterp`` (:1552-1619) for every band at once: ``table`` (nb, prefi,
    prefr, ncoef), ``refr``/``refi`` (..., nb), ``rtab`` (nb, prefr), ``itab``
    (nb, prefi) -> (..., nb, ncoef).  Below the first table entry the weight
    extrapolates; at or above the last it clamps (CAM's search)."""
    nb = table.shape[0]
    band = jnp.arange(nb)

    def axis(x, tab):
        tab = jnp.asarray(tab)
        n = tab.shape[-1]
        cnt = jnp.sum(tab <= x[..., None], axis=-1)             # entries <= x
        ix = jnp.maximum(cnt, 1) - 1
        ip1 = jnp.minimum(ix + 1, n - 1)
        x0 = tab[band, ix]
        dx = tab[band, ip1] - x0
        okd = jnp.abs(dx) > _BINTERP_DX_MIN
        t = jnp.where(okd, (x - x0) / jnp.where(okd, dx, 1.0), 0.0)
        return ix, ip1, t
    ix, ip1, t = axis(refr, rtab)
    jy, jp1, u = axis(refi, itab)
    tu = t * u
    tuc = t - tu
    tcuc = 1.0 - tuc - u
    tcu = u - tu
    tab = jnp.asarray(table)

    def corner(j, i):
        return tab[band, j, i]                                   # (..., nb, ncoef)
    return (tcuc[..., None] * corner(jy, ix) + tuc[..., None] * corner(jy, ip1)
            + tu[..., None] * corner(jp1, ip1) + tcu[..., None] * corner(jp1, ix))


def _cheb(xrad_log):
    """Chebyshev polynomials T_1..T_ncoef of the normalised clipped log radius."""
    x = jnp.clip(xrad_log, _XRMIN, _XRMAX)
    x = (2.0 * x - _XRMAX - _XRMIN) / (_XRMAX - _XRMIN)
    c = [jnp.ones_like(x), x]
    for _ in range(2, _NCOEF):
        c.append(2.0 * x * c[-1] - c[-2])
    return jnp.stack(c, axis=-1)                                 # (..., ncoef)


def _cheb_sum(coef, cheb):
    """0.5 c_1 + sum_{n>=2} cheb_n c_n (coef (..., nb, ncoef), cheb (..., ncoef)),
    summed in CAM's order (palb = 1 - pabs/pext cancels for strong absorbers)."""
    out = 0.5 * coef[..., 0]
    for n in range(1, _NCOEF):
        out = out + cheb[..., None, n] * coef[..., n]
    return out


def mode_optics(tables: Cam6AerosolOpticsTables, m: int, mmr, dgnumwet, qaerwat, mass):
    """``modal_aero_sw`` + ``modal_aero_lw`` contributions of mode ``m``.

    ``mmr`` (nspec, ...) [kg/kg], ``dgnumwet`` [m], ``qaerwat`` [kg/kg], ``mass``
    [kg/m2], all (...) = (ncol, nlev).  Returns CAM band order ``(tau, tau_w,
    tau_w_g, tau_w_f)`` each (..., 14) and ``abs_lw`` (..., 16)."""
    rhoh2o = constants.rho_water
    dens = tables.specdens[m]
    vol = [mmr[l] / dens[l] for l in range(mmr.shape[0])]
    dryvol = sum(vol)
    watervol = qaerwat / rhoh2o
    neg = watervol < 0.0
    watervol = jnp.where(neg, 0.0, watervol)
    wetvol = watervol + dryvol
    alnsg = math.log(tables.sigmag[m])
    logradsurf = jnp.log(0.5 * dgnumwet) + 2.0 * alnsg * alnsg  # log(0.5 dg exp(2 ln^2 sig))
    cheb = _cheb(logradsurf)

    def mix(spec_re, spec_im, w_re, w_im, floor_sw):
        cr = sum(vol[l][..., None] * spec_re[l] for l in range(len(vol))) + watervol[..., None] * w_re
        ci = sum(vol[l][..., None] * spec_im[l] for l in range(len(vol))) + watervol[..., None] * w_im
        if floor_sw:
            den = jnp.maximum(wetvol, _WETVOL_FLOOR_SW)[..., None]
            return cr / den, jnp.abs(ci / den)
        big = (wetvol > _WETVOL_MIN_LW)[..., None]
        den = jnp.where(big, wetvol[..., None], 1.0)
        return jnp.where(big, cr / den, cr), jnp.where(big, ci / den, ci)

    # ---- shortwave
    refr, refi = mix(tables.spec_sw_re[m], tables.spec_sw_im[m], tables.water_sw_re,
                     tables.water_sw_im, True)
    rt, it = tables.refrtabsw[m], tables.refitabsw[m]
    cext = binterp(tables.extpsw[m], refr, refi, rt, it)
    cabs = binterp(tables.abspsw[m], refr, refi, rt, it)
    casm = binterp(tables.asmpsw[m], refr, refi, rt, it)
    radsurf = jnp.exp(logradsurf)
    cheb_ok = (logradsurf <= _XRMAX)[..., None]
    geo = (_GEOM_OPTICS_COEF / (radsurf * rhoh2o))[..., None]
    pext = jnp.where(cheb_ok, jnp.exp(jnp.where(cheb_ok, _cheb_sum(cext, cheb), 0.0)), geo)
    wv = (wetvol * rhoh2o)[..., None]
    pext = pext * wv
    pabs = _cheb_sum(cabs, cheb) * wv
    pasm = _cheb_sum(casm, cheb)
    pabs = jnp.minimum(pext, jnp.maximum(0.0, pabs))
    palb = 1.0 - pabs / jnp.maximum(pext, _PEXT_FLOOR)
    dopaer = pext * mass[..., None]
    tau, tau_w = dopaer, dopaer * palb
    tau_w_g = tau_w * pasm
    tau_w_f = tau_w_g * pasm
    # ---- longwave
    refr_l, refi_l = mix(tables.spec_lw_re[m], tables.spec_lw_im[m], tables.water_lw_re,
                         tables.water_lw_im, False)
    cabl = binterp(tables.absplw[m], refr_l, refi_l, tables.refrtablw[m], tables.refitablw[m])
    pabl = jnp.maximum(0.0, _cheb_sum(cabl, cheb) * wv)
    return (tau, tau_w, tau_w_g, tau_w_f), pabl * mass[..., None]


def cam6_aerosol_optics(tables: Cam6AerosolOpticsTables, cfg: Cam6AerosolOpticsConfig,
                        num, mass_mmr, T, p_full, p_half, q_v, cloud_fraction,
                        aod_vis_target=None) -> Cam6AerosolOpticsOut:
    """CAM6 modal aerosol radiative properties on model columns.

    ``num`` (nmode, ncol, nlev) [1/kg] and ``mass_mmr`` (per-mode tuple of
    (nspec, ncol, nlev) [kg/kg]) are the prescribed climatology at model levels
    (``aerosol_at_model_levels``); ``T``, ``p_full``, ``q_v``, ``cloud_fraction``
    (ncol, nlev), ``p_half`` (ncol, nlev+1).  ``aod_vis_target`` (ncol,): the
    MACv2-SP visible column, required iff ``cfg.rescale_to_macv2sp_vis``."""
    if cfg.rescale_to_macv2sp_vis and aod_vis_target is None:
        raise ValueError("rescale_to_macv2sp_vis=True needs the MACv2-SP visible "
                         "aerosol column (forcing['aerosol_ccn_aod']).")
    rh = clear_sky_relative_humidity(T, p_full, q_v, cloud_fraction, cfg.rh_sharpness)
    mass = (p_half[:, 1:] - p_half[:, :-1]) * (1.0 - q_v) / constants.g
    acc = None
    dgw, qw = [], []
    for m in range(len(MAM4_SPECIES)):
        mmr = mass_mmr[m]
        dgncur, _, hygro, naer, dryvol, dryrad = calcsize_dry(
            mmr, num[m], tables.specdens[m], tables.spechygro[m], float(tables.sigmag[m]),
            float(tables.dgnum[m]), float(tables.dgnumlo[m]), float(tables.dgnumhi[m]))
        wetrad, wtrvol = water_uptake(dryrad, dryvol, hygro, rh, float(tables.rhcrystal[m]),
                                      float(tables.rhdeliques[m]), cfg.rh_sharpness)
        dgnumwet = dgncur * (wetrad / dryrad)
        qaerwat = constants.rho_water * naer * wtrvol
        sw, lw = mode_optics(tables, m, mmr, dgnumwet, qaerwat, mass)
        out = (*sw, lw)
        acc = out if acc is None else tuple(a + b for a, b in zip(acc, out))
        dgw.append(dgnumwet)
        qw.append(qaerwat)
    tau, tau_w, tau_w_g, tau_w_f, abs_lw = acc
    sw_order = np.asarray(SW_CAM_BAND_FOR_RRTMGP)
    tau, tau_w, tau_w_g, tau_w_f = (x[..., sw_order] for x in (tau, tau_w, tau_w_g, tau_w_f))
    abs_lw = abs_lw[..., np.asarray(LW_CAM_BAND_FOR_RRTMGP)]
    aod_vis = jnp.sum(tau[..., RRTMGP_SW_VIS_BAND], axis=-1)
    if cfg.rescale_to_macv2sp_vis:
        ok = aod_vis > 0.0
        scale = jnp.where(ok, jnp.asarray(aod_vis_target).reshape(aod_vis.shape)
                          / jnp.where(ok, aod_vis, 1.0), 0.0)
        tau, tau_w, tau_w_g, tau_w_f, abs_lw = (x * scale[:, None, None]
                                                for x in (tau, tau_w, tau_w_g, tau_w_f, abs_lw))
        aod_vis = aod_vis * scale
    moments = jnp.stack([tau, tau_w, tau_w_g], axis=-2)          # (ncol, nlev, 3, 14)
    return Cam6AerosolOpticsOut(moments, tau_w_f, abs_lw, aod_vis, jnp.stack(dgw), jnp.stack(qw))
