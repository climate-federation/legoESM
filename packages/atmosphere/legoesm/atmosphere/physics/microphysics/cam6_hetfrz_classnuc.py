"""CAM6 CMIP6 heterogeneous freezing of cloud droplets by classical nucleation theory (hetfrz_classnuc).

Port of CAM ``cam_cesm2_1_rel_05`` (the CESM2.1 CMIP6 tag) ``hetfrz_classnuc_cam.F90``
(``hetfrz_classnuc_cam_calc``; ``get_aer_num``, MAM4 branch, ``num_to_mass_in = .true.``) and
``hetfrz_classnuc.F90`` (``hetfrz_classnuc_calc``, ``collkernel``, ``hetfrz_classnuc_init_pdftheta``;
``tot_in = .false.``, ``pdf_imm_in = .true.``), through the cesm-jax translation (cesm-jax-6720722; both
Fortran files are byte-identical between that tag and CESM 2.2.2): immersion freezing (Hoose et al. 2010,
Wang et al. 2014 fits) of the CLOUD-BORNE black carbon and dust, contact and deposition nucleation on the
UNCOATED interstitial ones.  Rates FRZIMM, FRZCNT, FRZDEP [cm-3 s-1] for MG2 (Morrison
``cirrus_mixed_phase_standin="cam6_hetfrz"``, CAM6 ``use_hetfrz_classnuc = .true.``).

Aerosol: legoESM has no MAM4, so the 14 constituents of :data:`HETFRZ_FIELDS` are prescribed interstitial
mixing ratios [kg/kg, 1/kg] at the model levels.  The particles inside droplets come from the same file, in one of
two forms: :data:`HETFRZ_IMMERSED_FIELDS`, their numbers per kg of CLOUDY air from a CAM6 history, which the
model multiplies with its own cloud fraction; or one ``cloudborne_ratio`` x interstitial (HANDOFF vote 20 B5, vote
21 B14), which knows no height, season or cloud: on the original CAM6's clouds of July 1979 the ratio 0.12 freezes 4
(southern subtropics) to 200 times (northern subtropics) its droplet water, the numbers 0.9 to 1.5 times.

KNOWN DIFFERENCES (RULE 5; ``T_width`` [K], ``rel_width`` [-], 0 = CAM's hard form, the oracle test):
each switch on model state is a C1 ramp, exact on the side the condition holds:
``235.15 < T < 269.15`` and immersion's ``T <= 263.15`` (:func:`ge_ramp`/:func:`le_ramp`, over ``T_width``);
the contact-angle snap ``sum_imm > 0.99 -> 1``, the radius validity ``mass > 1e-30, number > 1e-3 cm-3`` (both
on volume-basis aerosol, i.e. through the traced density) and every ``min``/``max`` on state (relative band
``rel_width``, :func:`min_rel`/:func:`max_rel`), except the dust limiter mins, which cannot bind (exact; vote 23
B24).  The solute gate ``aw Si > 1`` ramps on its ON side
(:func:`step_rel`): below it CAM's rates are negative.  The collision kernel's ``max(k, 0)`` is
:func:`positive_part_rel` against the Brownian term.  Measured gaps: tests/atmosphere/microphysics/unit/
test_cam6_hetfrz_classnuc.py.
Exact: sign tests on the prescribed mixing ratios (density is positive), the coating clamps ``[0.001, 1]`` (a
ratio of mixing ratios), ``top_lev``, and ``rgdep > 0`` (continuous by construction: the rate and all its
derivatives vanish as ``0.98 Si -> 1+``).  Where a coating pair is exactly 0 (NaN in the Fortran) the coated
fraction is 1; it multiplies a zero number (vote 22 B17).
Constants: legoESM's R_d, c_pd, R_v, rho_water, M_water, T_freeze (CAM rair 287.042, rh2o 461.504, mwh2o
18.016; vote 22 B22); the scheme's own (kboltz 1.38e-23, ...) as CAM.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics._warm_rain import KK2000_CAM6_QC_MAX, MG2_MINCLD
from legoesm.atmosphere.physics.microphysics.cam6_cirrus_aerosol import CirrusAerosolSetup, load_setup
from legoesm.atmosphere.physics.microphysics.cam6_modal_aerosol import MAM4_SPECIES
from legoesm.atmosphere.physics.microphysics.cam6_nucleate_ice import PER_CM3, ge_ramp, le_ramp
from legoesm.core.smooth import max_rel, min_rel, positive_part_rel, step_rel
from legoesm.thermo import (
    saturation_vapor_pressure_goff_gratch as _svp_water,
    saturation_vapor_pressure_ice_goff_gratch as _svp_ice,
)

__physics_contract__ = {
    "summary": "CAM6 CMIP6 classical-nucleation heterogeneous freezing rates of cloud droplets on BC and dust.",
    "inputs": {"T": "K", "pmid": "Pa", "q_c": "kg/kg", "n_c": "1/kg", "ast": "1", "aer": "kg/kg or 1/kg",
               "dt": "s"},
    "outputs": {"frzimm": "1/cm3/s", "frzcnt": "1/cm3/s", "frzdep": "1/cm3/s"},
    "sign_convention": "rates >= 0 (droplets frozen / crystals nucleated per in-cloud volume)",
    "conserves": ["none"],   # rates only; MG2 moves the mass liquid -> ice with its heat of fusion
    "differentiable": True,
    "reference": "CAM cam_cesm2_1_rel_05 hetfrz_classnuc_cam.F90, hetfrz_classnuc.F90; Hoose et al. 2010; "
                 "Wang et al. 2014",
    "idealized_test": "tests/atmosphere/microphysics/unit/test_cam6_hetfrz_classnuc.py",
}

# hetfrz_classnuc_cam.F90 constituent order (aer / aer_cb), MAM4: accumulation (a1), coarse (a3), primary carbon (a4)
HETFRZ_FIELDS = ("so4_a1", "bc_a1", "pom_a1", "soa_a1", "dst_a1", "ncl_a1", "num_a1",
                 "dst_a3", "ncl_a3", "so4_a3", "num_a3", "bc_a4", "pom_a4", "num_a4")
# particles inside droplets per kg of cloudy air [1/kg], classes (bc, dust a1, dust a3) of get_aer_num
HETFRZ_IMMERSED_FIELDS = ("n_imm_bc", "n_imm_dst1", "n_imm_dst3")

# --- hetfrz_classnuc_cam.F90: window and in-cloud inputs (:779-786) ---
_T_MIN_K = 235.15
_T_MAX_K = 269.15
_T_SAFE_K = 0.5 * (_T_MIN_K + _T_MAX_K)      # stands in outside the window (rates kept 0 there)
_CON1 = (1.333, 0.333)                       # con1 = 1/(1.333 pi)**0.333, r3lx = (...)**0.333
_NCIC_FLOOR_PER_M3 = 1.0e6
_R3LX_MIN_M = 4.0e-6
_MG2_MI0L_RADIUS_M = 4.0e-6                  # MG2 mi0l_min radius (micro_mg_utils.F90:177)

# --- get_aer_num (MAM4, num_to_mass_in = .true.) ---
_DR_SO4_MONOLAYERS_DUST = 4.76e-10           # [m] one so4 (+ nh4) monolayer on dust
_SOA_EQUIVSO4_FACTOR = 0.14 / 0.507
_POM_EQUIVSO4_FACTOR = 0.1 / 0.507
_BC_NUM_TO_MASS = 4.669152e17                # [#/kg]
_DST1_NUM_TO_MASS = 3.484e15                 # [#/kg]
_RADIUS_MASS_MIN = 1.0e-30                   # mass*1e-3 > 1e-30 (aer in kg/m3, so g/cm3 x ... as CAM)
_RADIUS_MASS_SCALE = 1.0e-3
_RADIUS_NUM_MIN_CM3 = 1.0e-3
_R_DEFAULT_M = (0.067e-6, 0.258e-6, 1.576e-6)  # bc (emission size), dust a1, dust a3
_FAC_VOLSFC_EXP = 2.5
_COAT_MIN = 0.001
_UG_PER_KG = 1.0e9

# --- hetfrz_classnuc.F90 constants ---
_MSO4 = 96.06                                # [g/mol]
_N1 = 1.0e19                                 # [m-2] water molecules in contact with unit substrate area
_KBOLTZ = 1.38e-23                           # [J/K]
_HPLANCK = 6.63e-34                          # [J s]
_RHPLANCK = 1.0 / _HPLANCK
_AMU = 1.66053886e-27                        # [kg]
_NUS = 1.0e13                                # [s-1] vibration frequency
_RHWINCLOUD = 0.98                           # Korolev and Isaac (2006)
_LIMFACBC = 0.01                             # largest ice-nucleating fraction of soot
_THETA_IMM_BC_DEG, _DGA_IMM_BC = 48.0, 14.15e-20     # Wang et al. (2014) [deg, J]
_DGA_IMM_DUST = 14.75e-20
_THETA_DEP_DUST_DEG, _DGA_DEP_DUST = 20.0, -8.1e-21
_THETA_DEP_BC_DEG, _DGA_DEP_BC = 28.0, -2.0e-19
_KBOLTZ_COLL = 1.38065e-23                   # collkernel's own Boltzmann constant
_AW_POLY = (2.9244948e-2, 2.3141243e-3, 7.8184854e-7)   # molality -> 1/aw - 1
_RHOICE_FIT = (916.7, 0.175, 5.0e-4)         # [kg/m3] ice density in tc
_SIGMA_IW_FIT = (28.5, 0.25)                 # [1e-3 N/m] ice-water
_SIGMA_WV_FIT = (76.1, 0.155)                # [1e-3 N/m] water-vapour
_MN_PER_N = 1.0e-3
_T_IMM_OFF_K = 263.15                        # immersion off above
_SUM_IMM_SNAP = 0.99
# contact-angle distribution of dust immersion (init_pdftheta): angles 1..179 deg in 301 points, non-zero i1..i2
_PDF_N_THETA = 301
_PDF_I1, _PDF_I2 = 53, 113
_THETA_MIN_DEG, _THETA_MAX_DEG = 1.0, 179.0
_IMM_DUST_MEAN_THETA_DEG = 46.0
_IMM_DUST_VAR_THETA = 0.01
_DEG = 180.0

# --- collkernel ---
_VISC_AIR_FIT = (1.718, 0.0049, 1.2e-5, 1.0e-5)            # [kg/m/s] (1.718 + 0.0049 tc - 1.2e-5 tc^2) 1e-5
_MFP_SPEED = 8.0
_LATVAP_FIT = (-0.0000614342, 0.00158927, 2.36418, 2500.79, 1000.0)  # [J/kg]
_VTERM_ABC = (8.8462e2, 9.7593e7, -3.4249e-11)            # Chen and Liu (2004)
_VTERM_F = (3.1250e-1, 1.0552e-3, -2.4023)
_VTERM_RHO_EXP = 1.5
_VENT = (0.3, 0.5, 0.33)
_KTHERM_AIR_FIT = (4.39, 0.071, 1.0e-3)
_DVAP0 = 0.211e-4                                          # [m2/s]
_KTHERM_AER = (4.2, 0.72, 0.72)                            # carbon, clay, clay
_FT = (0.4, 1.45, 0.4, 2.5, 3.0, 5.0)
_PER_CM3_KERNEL = 1.0e6


def _pdf_theta():
    """init_pdftheta: angles i1..i2 [rad], their PDF and the dust immersion form factor (the Fortran arrays are 0
    elsewhere and never read there)."""
    pi = math.pi
    th_min, th_max = _THETA_MIN_DEG / _DEG * pi, _THETA_MAX_DEG / _DEG * pi
    mean, var = _IMM_DUST_MEAN_THETA_DEG / _DEG * pi, _IMM_DUST_VAR_THETA
    d_theta = (_THETA_MAX_DEG - _THETA_MIN_DEG) / _DEG * pi / (_PDF_N_THETA - 1)
    x1 = (math.log(th_min) - math.log(mean)) / (math.sqrt(2.0) * var)
    x2 = (math.log(th_max) - math.log(mean)) / (math.sqrt(2.0) * var)
    norm = (math.erf(x2) - math.erf(x1)) * 0.5
    theta = np.array([th_min + (i - 1) * d_theta for i in range(_PDF_I1, _PDF_I2 + 1)])
    pdf = np.array([math.exp(-(math.pow(math.log(t) - math.log(mean), 2.0)) / (2.0 * math.pow(var, 2.0)))
                    / (t * var * math.sqrt(2 * pi)) / norm for t in theta])
    m = np.cos(theta)
    return d_theta, pdf, (2 + m) * ((1 - m) * (1 - m)) / 4.0


_PDF_D_THETA, _PDF_IMM_THETA, _F_IMM_DUST = _pdf_theta()


def _form(theta_deg):
    m = math.cos(theta_deg * math.pi / _DEG)
    return (2 + m) * ((1 - m) * (1 - m)) / 4.0


class HetfrzProps(NamedTuple):
    """hetfrz_classnuc_cam_init module state: ln(sigma_g) of the accumulation, coarse and primary-carbon modes and
    the accumulation-mode species densities [kg/m3]."""
    alnsg_accum: float
    alnsg_coarse: float
    alnsg_pcarbon: float
    specdens_dust: float
    specdens_so4: float
    specdens_bc: float
    specdens_soa: float
    specdens_pom: float


def hetfrz_props(mode_props) -> HetfrzProps:
    """From :func:`cam6_modal_aerosol.load_cam6_mode_props` (MAM4 modes 1 accumulation, 3 coarse, 4 primary carbon)."""
    dens = dict(zip(MAM4_SPECIES[0], (float(x) for x in mode_props.specdens[0])))
    sg = [float(x) for x in mode_props.sigmag]
    return HetfrzProps(math.log(sg[0]), math.log(sg[2]), math.log(sg[3]), dens["dst"], dens["so4"], dens["bc"],
                       dens["soa"], dens["pom"])


class HetfrzSetup(NamedTuple):
    """Start-up constants: the aerosol file's interpolation setup, the MAM4 properties, the cloud-borne ratio
    the file was built with (cloud-borne = ratio x interstitial; vote 22 B23; None: the file carries the
    :data:`HETFRZ_IMMERSED_FIELDS`) and the fields to read from it."""
    aerosol: CirrusAerosolSetup
    props: HetfrzProps
    cloudborne_ratio: float | None
    fields: tuple = HETFRZ_FIELDS


HETFRZ_NPZ_KEYS = HETFRZ_FIELDS + ("PS", "hyam", "hybm", "P0", "date", "cloudborne_ratio") + HetfrzProps._fields


def load_hetfrz_setup(npz_path, top_lev) -> HetfrzSetup:
    """From the CNT aerosol npz (scripts/data/build_cam6_hetfrz_aerosol.py: the HETFRZ_FIELDS mixing ratios
    ``(12, lev, ncell)``, PS, hybrid coefficients, record dates, the HetfrzProps of the sha256-pinned MAM4
    property files, and either cloudborne_ratio or all of HETFRZ_IMMERSED_FIELDS)."""
    z = np.load(npz_path)
    immersed = [k for k in HETFRZ_IMMERSED_FIELDS if k in z.files]
    need = HETFRZ_NPZ_KEYS if not immersed else tuple(
        k for k in HETFRZ_NPZ_KEYS if k != "cloudborne_ratio") + HETFRZ_IMMERSED_FIELDS
    missing = [k for k in need if k not in z.files]
    if missing:
        raise ValueError(f"{npz_path}: CNT aerosol file lacks {missing}")
    if immersed and "cloudborne_ratio" in z.files:
        raise ValueError(f"{npz_path}: both cloudborne_ratio and {immersed}: which particles are inside droplets?")
    aerosol, props = load_setup(npz_path, top_lev), HetfrzProps(*(float(z[k]) for k in HetfrzProps._fields))
    if immersed:
        shape = (z["date"].size, z["hyam"].size, z["PS"].shape[-1])
        for k in HETFRZ_IMMERSED_FIELDS:
            x = z[k]
            if x.shape != shape or not (np.isfinite(x).all() and (x >= 0.0).all()):
                raise ValueError(f"{npz_path}: {k} [1/kg of cloudy air] must be finite, >= 0 and of shape {shape}; "
                                 f"found {x.shape}, {np.nanmin(x):.3g} to {np.nanmax(x):.3g}")
        return HetfrzSetup(aerosol, props, None, HETFRZ_FIELDS + HETFRZ_IMMERSED_FIELDS)
    r = float(z["cloudborne_ratio"])
    if not (math.isfinite(r) and r >= 0.0):
        raise ValueError(f"{npz_path}: cloudborne_ratio={r!r} must be finite and >= 0")
    return HetfrzSetup(aerosol, props, r)


def _safe(ok, x):
    return jnp.where(ok, x, 1.0)


def get_aer_num(aer, aer_cb, rhoair, props: HetfrzProps, rel_width=0.0):
    """Black-carbon and dust numbers [#/cm3], sizes [m] and coatings, classes (bc, dust a1, dust a3) on the last
    axis.  ``aer``, ``aer_cb``: ``{field: interstitial / cloud-borne aerosol on a volume basis}`` (mixing ratio
    times air density)."""
    a, c = aer, aer_cb
    stack = lambda *x: jnp.stack(x, axis=-1)  # noqa: E731
    to_cm3 = 1.0 / PER_CM3
    dst1_num = a["dst_a1"] * _DST1_NUM_TO_MASS * to_cm3
    bc_num = a["bc_a1"] * _BC_NUM_TO_MASS * to_cm3
    dmc, ssmc = a["dst_a3"], a["ncl_a3"]
    dst3_num = jnp.where(dmc > 0.0, dmc / _safe(dmc > 0.0, ssmc + dmc) * a["num_a3"] * to_cm3, 0.0)
    bc_num = bc_num + a["bc_a4"] * _BC_NUM_TO_MASS * to_cm3
    # cloud-borne numbers: each species' share of the cloud-borne accumulation / coarse number
    tot = c["so4_a1"] + c["bc_a1"] + c["pom_a1"] + c["soa_a1"] + c["ncl_a1"] + c["dst_a1"]
    frac = lambda x: jnp.where(x > 0.0, x / _safe(x > 0.0, tot) * c["num_a1"] * to_cm3, 0.0)  # noqa: E731
    dst1_num_imm, bc_num_imm = frac(c["dst_a1"]), frac(c["bc_a1"])
    dmc_imm, ssmc_imm = c["dst_a3"], c["ncl_a3"]
    dst3_num_imm = jnp.where(dmc_imm > 0.0, dmc_imm / _safe(dmc_imm > 0.0, ssmc_imm + dmc_imm) * c["num_a3"] * to_cm3,
                             0.0)

    def radius(mass, num, specdens, default):
        # CAM: mass*1e-3 > 1e-30 and num > 1e-3, else the default; both on the traced density -> ramps (B8)
        on = (ge_ramp(mass * _RADIUS_MASS_SCALE, _RADIUS_MASS_MIN, rel_width, _RADIUS_MASS_MIN, strict=True)
              * ge_ramp(num, _RADIUS_NUM_MIN_CM3, rel_width, _RADIUS_NUM_MIN_CM3, strict=True))
        pos = (mass > 0.0) & (num > 0.0)
        r = jnp.where(pos, (3.0 / (4 * jnp.pi * specdens) * _safe(pos, mass) / _safe(pos, num * PER_CM3))
                      ** (1.0 / 3.0), default)
        return r * on + default * (1.0 - on)
    r_bc = radius(a["bc_a1"] + a["bc_a4"], bc_num, props.specdens_bc, _R_DEFAULT_M[0])
    r_dust_a1 = radius(a["dst_a1"], dst1_num, props.specdens_dust, _R_DEFAULT_M[1])
    r_dust_a3 = radius(a["dst_a3"], dst3_num, props.specdens_dust, _R_DEFAULT_M[2])

    # coated fraction: hygroscopic shell volume against one monolayer on the core
    fac = [math.exp(_FAC_VOLSFC_EXP * s ** 2) for s in (props.alnsg_pcarbon, props.alnsg_accum, props.alnsg_coarse)]
    vol_shell2 = (a["so4_a1"] / props.specdens_so4 + a["pom_a1"] * _POM_EQUIVSO4_FACTOR / props.specdens_pom
                  + a["soa_a1"] * _SOA_EQUIVSO4_FACTOR / props.specdens_soa) / rhoair
    vol_core2 = a["dst_a1"] / (props.specdens_dust * rhoair)
    vol_shell1 = (a["pom_a4"] * _POM_EQUIVSO4_FACTOR / props.specdens_pom) / rhoair
    vol_core1 = a["bc_a4"] / (props.specdens_bc * rhoair)
    vol_shell3 = a["so4_a3"] / (props.specdens_so4 * rhoair)
    vol_core3 = a["dst_a3"] / (props.specdens_dust * rhoair)

    def coat(vol_shell, vol_core, r, f):
        has = vol_core > 0.0
        d = jnp.where(has, vol_shell * (r * 2.0) * f / _safe(has, 6.0 * _DR_SO4_MONOLAYERS_DUST * vol_core), 1.0)
        d = jnp.where(d > 1.0, 1.0, d)
        return jnp.where(d < _COAT_MIN, _COAT_MIN, d)
    dstcoat = stack(coat(vol_shell1, vol_core1, r_bc, fac[0]), coat(vol_shell2, vol_core2, r_dust_a1, fac[1]),
                    coat(vol_shell3, vol_core3, r_dust_a3, fac[2]))
    total_interstitial = stack(bc_num, dst1_num, dst3_num)
    uncoated = total_interstitial * (1.0 - dstcoat)
    uncoated = uncoated.at[..., 0].set((a["bc_a4"] * _BC_NUM_TO_MASS * to_cm3) * (1.0 - dstcoat[..., 0]))

    # water activity inputs: modal added mass [ug/m3] and (OC + BC) / (OC + BC + SO4)
    has = a["num_a1"] > 0.0
    acc = a["so4_a1"] + a["soa_a1"] + a["pom_a1"] + a["bc_a1"]
    awcam2 = jnp.where(has, (dst1_num * PER_CM3) / _safe(has, a["num_a1"]) * acc * _UG_PER_KG, 0.0)
    den = a["soa_a1"] + a["pom_a1"] + a["so4_a1"] + a["bc_a1"]
    awfacm2 = jnp.where(awcam2 > 0.0, (a["bc_a1"] + a["soa_a1"] + a["pom_a1"]) / _safe(awcam2 > 0.0, den), 0.0)
    awcam1 = jnp.where(has, (bc_num * PER_CM3) / _safe(has, a["num_a1"]) * acc * _UG_PER_KG, 0.0)
    hasc = a["num_a3"] > 0.0
    awcam3 = jnp.where(hasc, (dst3_num * PER_CM3) / _safe(hasc, a["num_a3"]) * a["so4_a3"] * _UG_PER_KG, 0.0)
    return dict(total_interstitial_aer_num=total_interstitial,
                total_cloudborne_aer_num=stack(bc_num_imm, dst1_num_imm, dst3_num_imm), uncoated_aer_num=uncoated,
                hetraer=stack(r_bc, r_dust_a1, r_dust_a3), awcam=stack(awcam1, awcam2, awcam3),
                awfacm=stack(awfacm2, awfacm2, jnp.zeros_like(awfacm2)), dstcoat=dstcoat)


def collkernel(t, pres, eswtr, r3lx, r_a, rel_width=0.0):
    """Collision kernels [cm3/s] of droplets (radius r3lx [m]) with the three aerosol classes (radii ``r_a`` [m],
    last axis): Brownian, thermophoretic and diffusiophoretic (Cotton).  t, pres, eswtr, r3lx: shape S."""
    t, pres, eswtr, r3lx = (jnp.asarray(x)[..., None] for x in (t, pres, eswtr, r3lx))
    pi, rair = jnp.pi, constants.R_d
    tc = t - constants.T_freeze
    v0, v1, v2, vs = _VISC_AIR_FIT
    viscos_air = (v0 + v1 * tc - v2 * tc * tc) * vs
    rho_air = pres / (rair * t)
    lam = 2 * viscos_air / (pres * jnp.sqrt(_MFP_SPEED / (pi * rair * t)))
    l3, l2, l1, l0, lu = _LATVAP_FIT
    latvap = lu * (l3 * (tc * tc * tc) + l2 * (tc * tc) - l1 * tc + l0)
    a, b, c = _VTERM_ABC
    a_f, b_f, c_f = _VTERM_F
    lr = jnp.log(r3lx)
    f = jnp.exp(jnp.exp(a_f + b_f * (lr * lr * lr) + c_f * rho_air ** _VTERM_RHO_EXP))
    vterm = (a + (b + c * r3lx) * r3lx) * r3lx * f
    re = 2 * vterm * r3lx * rho_air / viscos_air
    k0, k1, ku = _KTHERM_AIR_FIT
    ktherm_air = ku * (k0 + k1 * t)
    pr = viscos_air * constants.c_pd / ktherm_air
    dvap = _DVAP0 * (t / constants.T_freeze) * (constants.p_atm_std / pres)
    rh2o, rhoh2o = constants.R_v, constants.rho_water
    g = rhoh2o / ((latvap / (rh2o * t) - 1) * latvap * rhoh2o / (ktherm_air * t) + rhoh2o * rh2o * t / (dvap * eswtr))
    kn = lam / r_a
    daer = _KBOLTZ_COLL * t * (1 + kn) / (6 * pi * r_a * viscos_air)
    sc = viscos_air / (daer * rho_air)
    va, vh, vt = _VENT
    k_brownian = 4 * pi * r3lx * daer * (1 + va * re ** vh * sc ** vt)
    ktherm = np.array(_KTHERM_AER)
    f0, f1, f2, f3, f4, f5 = _FT
    f_t = (f0 * (1.0 + f1 * kn + f2 * kn * jnp.exp(-1.0 / kn)) * (ktherm_air + f3 * kn * ktherm)
           / ((1.0 + f4 * kn) * (2.0 * ktherm_air + f5 * kn * ktherm + ktherm)))
    tdiff_cotton = -g * (_RHWINCLOUD - 1.0) * latvap / ktherm_air
    q_heat = ktherm_air / r3lx * (1.0 + va * re ** vh * pr ** vt) * tdiff_cotton
    k_thermo_cotton = 4.0 * pi * r3lx * r3lx * f_t * q_heat / pres
    k_diffusio_cotton = -(1.0 / f_t) * (rh2o * t / latvap) * k_thermo_cotton
    k_total = _PER_CM3_KERNEL * (k_brownian + k_thermo_cotton + k_diffusio_cotton)
    return positive_part_rel(k_total, _PER_CM3_KERNEL * k_brownian, rel_width)


def hetfrz_classnuc_calc(deltat, t, p, supersatice, r3lx, icnlx, hetraer, awcam, awfacm, uncoated_aer_num,
                         total_interstitial_aer_num, total_cloudborne_aer_num, T_width=0.0, rel_width=0.0):
    """Freezing rates [cm-3 s-1] ``(frzbcimm, frzduimm, frzbccnt, frzducnt, frzbcdep, frzdudep)``, shape S.
    t [K], p [Pa], supersatice (saturation ratio over ice at water saturation), r3lx [m], icnlx [cm-3]: shape S;
    hetraer [m], awcam [ug/m3], awfacm and the numbers [cm-3]: S + (3,).  Inputs must have Si > 1 (the caller's
    window)."""
    t, p, supersatice, r3lx, icnlx = (jnp.asarray(x)[..., None] for x in (t, p, supersatice, r3lx, icnlx))
    pi, kt = jnp.pi, _KBOLTZ * t
    mwh2o = constants.M_water * 1.0e3            # [g/mol] = molecular mass in amu
    rhoh2o = constants.rho_water
    eswtr = _svp_water(t)
    tc = t - constants.T_freeze
    rhoice = _RHOICE_FIT[0] - _RHOICE_FIT[1] * tc - _RHOICE_FIT[2] * (tc * tc)
    vwice = mwh2o * _AMU / rhoice
    sigma_iw = (_SIGMA_IW_FIT[0] + _SIGMA_IW_FIT[1] * tc) * _MN_PER_N
    sigma_iv = (_SIGMA_WV_FIT[0] - _SIGMA_WV_FIT[1] * tc + _SIGMA_IW_FIT[0] + _SIGMA_IW_FIT[1] * tc) * _MN_PER_N
    kcoll = collkernel(t[..., 0], p[..., 0], eswtr[..., 0], r3lx[..., 0], hetraer, rel_width)

    # solute effect on the water activity, from the interstitial aerosol
    some = total_interstitial_aer_num > 0.0
    # CAM's MAX(r3lx, 4e-6) here repeats the caller's floor (a no-op at the hard limit); the caller's smooth
    # floor is used as is, so no second kink
    r3 = r3lx
    molal = jnp.where(some, (1.0e-6 * awcam * (1.0 - awfacm)
                             / (_MSO4 * _safe(some, total_interstitial_aer_num) * PER_CM3))
                      / (4 * pi / 3 * rhoh2o * (r3 * r3 * r3)), 0.0)
    c1, c2, c3 = _AW_POLY
    aw = jnp.where(some, 1.0 / (1.0 + c1 * molal + c2 * (molal * molal) + c3 * (molal * molal * molal)), 1.0)

    # immersion: critical germ with the solute effect where aw Si > 1; else no freezing at all (ON-side ramp)
    rgimm = 2 * vwice * sigma_iw / (kt * jnp.log(supersatice))
    do = aw * supersatice > 1.0
    on_aw = step_rel(aw * supersatice - 1.0, 1.0, rel_width)
    rg = jnp.where(do, 2 * vwice * sigma_iw / (kt * jnp.log(jnp.where(do, aw * supersatice, 2.0))), rgimm)
    dg0imm = 4 * pi / 3.0 * sigma_iw * (rg * rg)
    aimm = _N1 * ((vwice * _RHPLANCK) / (rg * rg * rg) * jnp.sqrt(3.0 / pi * kt * dg0imm))
    f_imm_bc = _form(_THETA_IMM_BC_DEG)
    r2 = hetraer * hetraer
    jimm_bc = (aimm * r2)[..., 0] / math.sqrt(f_imm_bc) * jnp.exp((-_DGA_IMM_BC - f_imm_bc * dg0imm[..., 0]) / kt[..., 0])
    # dust: integral over the contact-angle distribution (trapezoid, the Fortran's order); axes S + (2, angle)
    ad, dgd, ktd = (aimm * r2)[..., 1:, None], dg0imm[..., 1:, None], kt[..., None]
    # CAM max(J, 0) (hetfrz_classnuc.F90:367): J >= 0 by construction, inactive, kept exact (vote 23 B25)
    jdim = jnp.maximum(ad / np.sqrt(_F_IMM_DUST) * jnp.exp((-_DGA_IMM_DUST - _F_IMM_DUST * dgd) / ktd), 0.0)
    e = _PDF_IMM_THETA * jnp.exp(-jdim * deltat)
    sum_imm = jnp.zeros(e.shape[:-1], e.dtype)
    for i in range(_PDF_I2 - _PDF_I1):
        sum_imm = sum_imm + 0.5 * (e[..., i] + e[..., i + 1]) * _PDF_D_THETA
    snap = ge_ramp(sum_imm, _SUM_IMM_SNAP, rel_width, _SUM_IMM_SNAP, strict=True)
    sum_imm = sum_imm * (1.0 - snap) + snap
    cb = total_cloudborne_aer_num
    frzbcimm = on_aw[..., 0] * min_rel(_LIMFACBC * cb[..., 0] / deltat,
                                       cb[..., 0] / deltat * (1.0 - jnp.exp(-jimm_bc * deltat)), rel_width)
    # dust's min(cb/dt, cb/dt (1 - sum_imm)) cannot bind (0 <= sum_imm <= 1): exact (vote 23 B24)
    frzduimm = jnp.zeros(frzbcimm.shape, frzbcimm.dtype)
    for n in (1, 2):
        frzduimm = frzduimm + on_aw[..., n] * jnp.minimum(cb[..., n] / deltat, cb[..., n] / deltat
                                                          * (1.0 - sum_imm[..., n - 1]))
    cold = le_ramp(t[..., 0], _T_IMM_OFF_K, T_width)
    frzbcimm, frzduimm = cold * frzbcimm, cold * frzduimm

    # deposition nucleation at 98 % relative humidity
    dep_on = _RHWINCLOUD * supersatice > 1.0
    rgdep = jnp.where(dep_on, 2 * vwice * sigma_iv / (kt * jnp.log(jnp.where(dep_on, _RHWINCLOUD * supersatice, 2.0))),
                      0.0)
    f_dep = np.array([_form(_THETA_DEP_BC_DEG), _form(_THETA_DEP_DUST_DEG), _form(_THETA_DEP_DUST_DEG)])
    dga_dep = np.array([_DGA_DEP_BC, _DGA_DEP_DUST, _DGA_DEP_DUST])
    dg0dep = 4 * pi / 3.0 * sigma_iv * (rgdep * rgdep)
    adep = (_RHWINCLOUD * eswtr) ** 2 * (vwice / (mwh2o * _AMU)) / (kt * _NUS) * jnp.sqrt(sigma_iv / kt)
    jdep = jnp.where(dep_on, adep * r2 / np.sqrt(f_dep) * jnp.exp((-dga_dep - f_dep * dg0dep) / kt), 0.0)
    lim = np.array([_LIMFACBC, 1.0, 1.0])
    un = uncoated_aer_num

    def lim_min(a, b):
        # BC's limfac min binds (smooth); dust's (lim 1) cannot, 1 - exp(-x) <= 1: exact (vote 23 B24)
        return jnp.concatenate([min_rel(a[..., :1], b[..., :1], rel_width), jnp.minimum(a[..., 1:], b[..., 1:])], -1)
    dep = on_aw * lim_min(lim * un / deltat, un / deltat * (1.0 - jnp.exp(-jdep * deltat)))

    # contact nucleation (the deposition form factors and activation energies; the germ of pure water)
    dg0cnt = 4 * pi / 3.0 * sigma_iv * (rgimm * rgimm)
    acnt = _RHWINCLOUD * eswtr * 4 * pi / (_NUS * jnp.sqrt(2 * pi * mwh2o * _AMU * _KBOLTZ * t))
    jcnt = acnt * r2 * jnp.exp((-dga_dep - f_dep * dg0cnt) / kt) * kcoll * icnlx
    cnt = on_aw * lim_min(lim * un / deltat, un / deltat * (1.0 - jnp.exp(-jcnt * deltat)))
    return frzbcimm, frzduimm, cnt[..., 0], cnt[..., 1] + cnt[..., 2], dep[..., 0], dep[..., 1] + dep[..., 2]


def cam6_hetfrz_rates(T, pmid, q_c, n_c, ast, aer, cloudborne_ratio, props: HetfrzProps, dt, top_lev,
                      T_width=0.0, rel_width=0.0):
    """hetfrz_classnuc_cam_calc: ``(frzimm, frzcnt, frzdep)`` [cm-3 s-1], shape ``(ncol, nlev)`` (level 0 = model
    top), 0 above ``top_lev`` and outside ``235.15 K < T < 269.15 K``.  ``q_c`` [kg/kg] and ``n_c`` [1/kg] the
    grid-mean droplet mass and number before the microphysics, ``ast`` the stratiform cloud fraction, ``aer``
    ``{field: (ncol, nlev)}`` interstitial mixing ratios of :data:`HETFRZ_FIELDS`, ``dt`` [s] the microphysics
    step.  ``cloudborne_ratio`` None: ``aer`` also holds :data:`HETFRZ_IMMERSED_FIELDS`, and the grid-mean number
    inside droplets [#/cm3] is that number per kg of cloudy air x ``ast`` x air density / ``PER_CM3``.
    Double precision only: the germ-formation energies times k T are near 1e-40 and underflow in float32."""
    if T.dtype != jnp.float64:
        raise ValueError('cirrus_mixed_phase_standin="cam6_hetfrz" needs double-precision microphysics (its rates '
                         f"underflow in {T.dtype}): set precision='fp64' or microphysics_compute_precision='fp64'.")
    nlev = T.shape[-1]
    window = ge_ramp(T, _T_MIN_K, T_width, strict=True) * le_ramp(T, _T_MAX_K, T_width, strict=True)
    window = jnp.where(jnp.arange(nlev) >= top_lev, window, 0.0)
    live = window > 0.0
    t = jnp.where(live, T, _T_SAFE_K)            # CNT needs Si > 1: evaluated only where it is kept
    rho = pmid / (constants.R_d * t)
    lcldm = max_rel(ast, MG2_MINCLD, rel_width)
    vol = {k: aer[k] * rho for k in HETFRZ_FIELDS}
    in_file = cloudborne_ratio is None
    num = get_aer_num(vol, {k: (0.0 if in_file else cloudborne_ratio) * v for k, v in vol.items()}, rho, props,
                      rel_width)
    if in_file:
        num["total_cloudborne_aer_num"] = (jnp.stack([aer[k] for k in HETFRZ_IMMERSED_FIELDS], axis=-1)
                                           * (ast * rho / PER_CM3)[..., None])
    qcic = min_rel(q_c / lcldm, KK2000_CAM6_QC_MAX, rel_width)
    ncic = positive_part_rel(n_c / lcldm, _NCIC_FLOOR_PER_M3 / rho, rel_width)
    x = rho * qcic / (constants.rho_water * max_rel(ncic * rho, _NCIC_FLOOR_PER_M3, rel_width))
    pos = x > 0.0
    con1 = 1.0 / math.pow(_CON1[0] * math.pi, _CON1[1])
    r3lx = jnp.where(pos, con1 * _safe(pos, x) ** _CON1[1], 0.0)
    r3lx = max_rel(_R3LX_MIN_M, r3lx, rel_width)
    supersatice = _svp_water(t) / _svp_ice(t)
    bcimm, duimm, bccnt, ducnt, bcdep, dudep = hetfrz_classnuc_calc(
        dt, t, pmid, supersatice, r3lx, ncic * rho / PER_CM3, num["hetraer"], num["awcam"], num["awfacm"],
        num["uncoated_aer_num"], num["total_interstitial_aer_num"], num["total_cloudborne_aer_num"],
        T_width, rel_width)
    return tuple(window * (a + b) for a, b in ((bcimm, duimm), (bccnt, ducnt), (bcdep, dudep)))


def mg2_frozen_droplet_mass(q_c_ic, n_c_ic, rho, rel_width=0.0):
    """MG2 ``mi0l = max(mi0l_min, qcic/max(ncic, 1e6/rho))`` [kg] (micro_mg2_0.F90:1447-1449, mi0l_min =
    4/3 pi rhow (4 um)^3, micro_mg_utils.F90:177): the mass of a droplet frozen by the CNT rates; ``q_c_ic``
    [kg/kg], ``n_c_ic`` [1/kg] in cloud, ``rho`` [kg/m3].  Both maxes ``max_rel`` at ``rel_width``."""
    mi0l_min = 4.0 / 3.0 * jnp.pi * constants.rho_water * _MG2_MI0L_RADIUS_M ** 3
    return max_rel(mi0l_min, q_c_ic / max_rel(n_c_ic, PER_CM3 / rho, rel_width), rel_width)


__all__ = ["HETFRZ_FIELDS", "HETFRZ_IMMERSED_FIELDS", "mg2_frozen_droplet_mass", "HETFRZ_NPZ_KEYS", "HetfrzProps", "HetfrzSetup", "hetfrz_props", "load_hetfrz_setup", "get_aer_num", "collkernel", "hetfrz_classnuc_calc",
           "cam6_hetfrz_rates"]
