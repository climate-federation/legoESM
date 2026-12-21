"""Marine stratocumulus on the spectral TRUE-LES core + swappable microphysics
(Morrison/M2005 default; non-drizzling RF01).

Three decks, selected with ``--case``: DYCOMS-II RF01 (default, described
below), DYCOMS-II RF02 (``rf02``, the DRIZZLING flight of the same campaign)
and ASTEX flight 209. All three set ``dolongwave = .true., doradsimple =
.true.``, so all three are driven by the SAME Stevens (2005) simple longwave
with the same constants -- gSAM's rad_simple hardcodes them and applies them to
every deck that selects it. They differ in Coriolis (ASTEX has none),
subsidence, domain depth, droplet concentration and initial perturbations.
ASTEX uses the SAM deck's subsidence, perturbation and damping operators.

DYCOMS-II RF02 (Ackerman et al. 2009, MWR 137; gSAM ``CASES/DYCOMS_RF02``) is
the same nocturnal marine stratocumulus regime as RF01 but DRIZZLING: its deck
sets ``doprecip = .true.`` and a droplet concentration of 55 cm^-3 against
RF01's non-precipitating 140 cm^-3. Its inversion sits at 795 m (theta_l =
288.3 K, q_t = 9.45 g/kg below it), its geostrophic wind is SHEARED
(u_g = 3.0 + 4.3 z_km, v_g = -9.0 + 5.6 z_km, read off the deck's lsf rather
than assumed uniform) and its surface fluxes are SHF = 16, LHF = 93 W/m^2.

DYCOMS-II RF01 (Stevens et al. 2005, MWR 133; gSAM ``CASES/DYCOMS_RF01``):

* IC: the gSAM ``snd`` — NOTE its temperature column is LIQUID-WATER potential
  temperature θ_l (289 K mixed layer, 9 g/kg q_t, sharp inversion at 840 m;
  the 600–840 m cloud layer is SATURATED). The driver saturation-adjusts
  (θ_l, q_t) → (θ, q_v, q_c) with the SHARED Tetens saturation (no re-derived
  Clausius–Clapeyron) and seeds N_c = 140 cm⁻³ in cloud (the RF01 droplet
  concentration).
* Radiation: the Stevens et al. (2005) PARAMETERIZED nocturnal LW —
  F(z) = F0·e^(−Q(z,top)) + F1·e^(−Q(0,z)) + a·ρ_i·c_p·D·[(z−z_i)^{4/3}/4 +
  z_i·(z−z_i)^{1/3}] for z > z_i, with Q = κ∫ρ q_l dz, κ=85 m²/kg, F0=70,
  F1=22 W/m², a=1, D=3.75e-6 s⁻¹; heating dT/dt = −(1/ρc_p)·∂F/∂z. This IS
  the case's cooling engine (cloud-top radiative driving); SAM runs it as
  ``doradsimple``.
* Subsidence: w_ls = −D·z on θ and q_t (slots 0+1).
* Surface: fixed fluxes SHF=15, LHF=115 W/m²; Coriolis f=0.376e-4 toward
  (u_g, v_g) = (7, −5.5) m/s.

Reference targets (Stevens 2005, hours 2–4): LWP ~50–80 g/m², cloud cover
~100 %, z_i ≈ 840–870 m (entrainment ~0.4 cm/s), well-mixed θ_l/q_t, ⟨w²⟩
single peak ~0.4 m²/s² mid-BL.

Example (GPU):
    JAX_PLATFORMS=cuda .venv/bin/python scripts/run/run_dycoms_les.py \\
        --nx 96 --ny 96 --nz 192 --hours 4 --f32
"""
from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

_F32 = "--f32" in sys.argv
import jax  # noqa: E402

if not _F32:
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from legoesm.atmosphere.dynamics.les import spectral_les_plane as sl  # noqa: E402
from legoesm.atmosphere.dynamics.les.spectral_les_moist import (  # noqa: E402
    conserving_positive,
    make_anelastic_reference,
    make_les_microphysics_fn,
)
from legoesm.atmosphere.forcing.sam_case_forcing import (  # noqa: E402
    read_sam_lsf,
    read_sam_sfc,
    read_sam_snd,
    read_sam_snd_series,
    surface_at_day,
)
from legoesm.atmosphere.physics.microphysics.config import (  # noqa: E402
    KesslerConfig,
    MicrophysicsConfig,
    MorrisonConfig,
)
from legoesm.atmosphere.physics.radiation.simple_lw import (  # noqa: E402
    SimpleLWConfig,
    simple_lw_temperature_tendency,
)

from legoesm import constants  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import les_record  # noqa: E402
import sam_les_setup  # noqa: E402
from legoesm.atmosphere.forcing.sam_case_forcing import resolve_sam_case_dir  # noqa: E402
from legoesm.atmosphere.les_suite.bridge import save_artifact  # noqa: E402
from legoesm.atmosphere.les_suite.checkpoint import (  # noqa: E402
    EXIT_CHECKPOINTED,
    add_checkpoint_args,
    checkpoint_fingerprint,
    load_checkpoint,
    restore_state,
    save_checkpoint,
)
from legoesm.atmosphere.les_suite.frame_stats import (  # noqa: E402
    MoistRunEmitter,
    column_contents,
    moist_step_budget,
)
from legoesm.atmosphere.les_suite.scm_coupling import (  # noqa: E402
    liquid_water_theta,
    saturation_adjust,
)
from legoesm.atmosphere.les_suite.scm_runner import microphysics_record  # noqa: E402
from legoesm.io.git_provenance import git_provenance  # noqa: E402
from legoesm.thermo import saturation_specific_humidity  # noqa: E402


def _record_theta_l(st, ref):
    """3D liquid-water potential temperature θ_l to RECORD as moist truth. The spectral moist
    LES prognoses ACTUAL θ (``state.theta``; the IC saturation-adjusts θ_l→θ), so θ_l is
    DERIVED from θ + the LES cloud liquid q_c (slot 1) — else the score compares LES θ to SCM
    θ_l. q_c only (not rain), matching ``scm_final_moist_on``. Shared canonical reduction."""
    exner = np.asarray(ref.exner_c)[None, None, :]
    return np.asarray(liquid_water_theta(
        np.asarray(st.theta), np.asarray(st.tracers[..., 1]), exner))

# Default case dir: external LEGOESM_GSAM_ROOT if set, else the repo-local
# cache (scripts/data/fetch_les_forcing.py); --case-dir overrides. See
# resolve_sam_case_dir.
_DEFAULT_CASE = resolve_sam_case_dir("DYCOMS_RF01")
# The two marine-stratocumulus decks this driver can run. Both set
# `dolongwave = .true., doradsimple = .true.` in their prm, i.e. both are
# driven by the SAME Stevens (2005) simple longwave with the SAME constants --
# gSAM's rad_simple hardcodes them and applies them to every deck that selects
# it, so ASTEX legitimately runs the RF01 numbers.
#
# What DOES differ is per case, and each entry is read off that deck rather
# than inherited from DYCOMS:
#   f_cor        ASTEX209 sets `docoriolis = .false.`, so its LES has none.
#   subsidence_divergence_s   DYCOMS subsides as w = -D z with D = 3.75e-6.
#                ASTEX uses w directly from its lsf, independently of the
#                3.75e-6 in the longwave scheme's clear-sky term.
#   lz_m         ASTEX's inversion sits near 637 m but its sounding runs to
#                1637 m, so the domain has to clear it.
# The DYCOMS entry reproduces the historical hardcoded values exactly.
#   perturb_z_m  the initial theta noise is seeded BELOW this height, which is
#                the case's inversion: seeding above it puts noise in the free
#                troposphere the case does not perturb. RF01's 840 m was a
#                literal in build(); RF02's inversion is at 795 m.
_STRATOCUMULUS_CASES = {
    "dycoms": {
        "gsam_dir": "DYCOMS_RF01",
        "f_cor": 0.376e-4,   # the RF01 driver's own value
        "subsidence_divergence_s": 3.75e-6,
        "lz_m": 1500.0,
        # published grid (Stevens et al. 2005; deck grd_5m): dx 35 m on a
        # 3.36 km box, uniform dz 5 m -> 300 levels, 4 h
        "nx": 96, "lx_m": 3360.0, "nz": 300, "hours": 4.0, "dt_s": 0.5,
        "n_c_m3": 140.0e6,
        "perturb_z_m": 840.0,
        # Printed next to the run's own diagnostics. Per case, because these
        # ARE RF01's numbers: they were printed for every deck, so an ASTEX or
        # RF02 run was scored in the log against a case it is not.
        "ref_targets": "LWP 50-80 g/m^2, cloud cover ~1.0, z_i 840-870 m "
                       "(Stevens et al. 2005, hours 2-4)",
        "note": "Stevens et al. 2005 RF01 nocturnal stratocumulus.",
    },
    "rf02": {
        "gsam_dir": "DYCOMS_RF02",
        # READ OFF THIS DECK, not inherited from RF01. RF01's prm sets
        # `fcor = 0.376e-4` explicitly -- a value that is NOT 2*Omega*sin(31.5)
        # -- while RF02's prm carries no fcor at all and sets
        # `latitude0 = 31.5`, leaving gSAM to derive f from the latitude. So
        # the two flights of the same campaign really do run different
        # rotation rates, and copying RF01's would halve RF02's.
        #
        # A reviewer argued the RF02 intercomparison inherits RF01's 0.376e-4
        # and that the community decks hardcode it. Checked against two other
        # RF02 implementations rather than settled by argument: PyCLES sets
        # `coriolis_param = 2.0*omega*sin(31.5*pi/180)` in the forcing class it
        # shares between RF01 and RF02, and DALES' cases/dycoms_rf02 namelist
        # sets `xlat = 31.5, lcoriol = .true.` with no explicit f. Three
        # independent codes, the same latitude-derived value.
        "f_cor": 2.0 * constants.Omega * float(np.sin(np.deg2rad(31.5))),
        # lsf: w_ls = -0.00598 m/s at 1595 m, i.e. D = 3.75e-6 -- the same
        # divergence as RF01. Still declared per case: the equality is a fact
        # about these two decks.
        "subsidence_divergence_s": 3.75e-6,
        # The deck's own stretched grid tops at 1459 m and its sounding runs to
        # 1595 m, so a 1500 m lid is spanned by the sounding.
        "lz_m": 1500.0,
        # published grid (Ackerman et al. 2009; deck 128x128 at 50 m = 6.4 km),
        # 6 h; the stretched 96-level grid (5 m minimum) is replaced by uniform
        # dz 5 m -> 300 levels (this core has uniform dz only)
        "nx": 128, "lx_m": 6400.0, "nz": 300, "hours": 6.0, "dt_s": 0.5,
        # prm &MICRO_DRIZZLE Nc0 = 55 cm^-3, and the RF02 SCM/LES
        # intercomparison specifies the same. RF01 runs 140 cm^-3.
        #
        # This driver has no equivalent of gSAM's `doprecip` switch -- Morrison's
        # warm-rain process is always active -- so the droplet concentration is
        # the only lever the case has on its defining drizzle, and it is a real
        # one: on the SAME RF02 column, 55 cm^-3 produces 5.3x the rain
        # tendency that 140 cm^-3 does (the KK2000-type N_c^-1.79), measured in
        # tests/unit/test_stratocumulus_les_case_selector.py.
        "n_c_m3": 55.0e6,
        # snd: theta_l steps 288.300 -> 296.710 K between 795 and 800 m.
        "perturb_z_m": 795.0,
        # No targets registered: the RF02 intercomparison's ensemble LWP /
        # cloud-cover / entrainment numbers are not in this repo, and RF01's
        # do not transfer -- RF02 is deeper, moister and drizzling.
        "ref_targets": None,
        "note": "Ackerman et al. 2009 RF02 nocturnal DRIZZLING stratocumulus; "
                "prescribed surface fluxes (SHF 16, LHF 93 W/m^2), sheared "
                "geostrophic wind from the deck lsf.",
    },
    "astex": {
        "gsam_dir": "ASTEX209",
        "f_cor": 0.0,                 # prm: docoriolis = .false.
        "lz_m": 2500.0,
        # published grid (deck caseid 144x144x100_50m_25m_3s): dx 50 m on a
        # 7.2 km box, dz 25 m -> 100 levels, dt 3 s, 6 h
        "nx": 144, "lx_m": 7200.0, "nz": 100, "hours": 6.0, "dt_s": 3.0,
        "n_c_m3": 100.0e6,            # ASTEX intercomparison N_c
        "ref_targets": None,
        "note": "ASTEX flight 209 stratocumulus (Sc-to-Cu transition deck).",
    },
}
# The longwave fit lives in legoesm.atmosphere.physics.radiation.simple_lw,
# which the single-column model calls too. Its constants -- including its own
# divergence -- are hardcoded in gSAM's rad_simple for EVERY deck that selects
# it, so this one instance serves both cases. The SUBSIDENCE divergence is per
# case and comes from _STRATOCUMULUS_CASES; do not substitute one for the other.
_SIMPLE_LW = SimpleLWConfig()
_QT_INV = _SIMPLE_LW.qt_inversion_kg_kg   # z_i: q_t isoline [kg/kg]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=sorted(_STRATOCUMULUS_CASES),
                   default="dycoms",
                   help="which marine-stratocumulus deck to run. All are "
                        "driven by the same Stevens (2005) simple longwave; "
                        "they differ in Coriolis, subsidence divergence, "
                        "domain depth, droplet concentration and the height "
                        "the initial perturbation is seeded below.")
    p.add_argument("--case-dir", default=None,
                   help="override the deck directory --case resolves to.")
    p.add_argument("--nx", type=int, default=None,
                   help="defaults to the case's published grid")
    p.add_argument("--ny", type=int, default=None)
    p.add_argument("--nz", type=int, default=None,
                   help="defaults to the case's published grid (RF01/RF02: "
                        "dz 5 m = 300 levels).")
    p.add_argument("--Lx", type=float, default=None)
    p.add_argument("--Ly", type=float, default=None)
    p.add_argument("--Lz", type=float, default=None,
                   help="domain depth [m]; defaults to the case's own.")
    p.add_argument("--z0", type=float, default=1.0e-4)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("--f32", action="store_true")
    p.add_argument("--microphysics", default="morrison",
                   help="ASTEX requires --microphysics kessler.")
    p.add_argument("--kessler-saturation-sharpness", type=float, default=None,
                   help="override saturation sharpness for --microphysics kessler.")
    p.add_argument("--n-tracers", type=int, default=9)
    p.add_argument("--scalar-advection", choices=["van_leer","weno5","weno5_hv"], default="van_leer",
                   help="monotone scalar reconstruction (weno5=less diffusive).")
    p.add_argument("--w-hyperdiff", type=float, default=0.0,
                   help="OPT-IN horizontal w-hyperdiffusion nu4 [m^4/s].")
    p.add_argument("--theta-hyperdiff", type=float, default=0.0,
                   help="OPT-IN scale-selective k4 hyperdiff on theta [m^4/s].")
    p.add_argument("--div-damping", type=float, default=0.0,
                   help="OPT-IN momentum divergence damping alpha [m^2/s].")
    p.add_argument("--dynamic", action="store_true", default=True)
    p.add_argument("--static", dest="dynamic", action="store_false")
    p.add_argument("--sgs-model", choices=["smagorinsky", "vreman"],
                   default="vreman")
    p.add_argument("--cs", type=float, default=0.18)
    p.add_argument("--sgs-buoyancy", dest="sgs_buoyancy", action="store_true",
                   default=True, help="Lilly stable-stratification SGS suppression "
                   "(REQUIRED for stratocumulus; on by default).")
    p.add_argument("--no-sgs-buoyancy", dest="sgs_buoyancy", action="store_false",
                   help="disable Lilly SGS suppression (strain-only ν_t; "
                        "over-entrains the inversion — for the controlled A/B).")
    p.add_argument("--nu-floor", type=float, default=0.0)
    p.add_argument("--time-scheme", choices=["rk3", "ab2"], default="rk3")
    p.add_argument("--micro-every", type=int, default=1)
    p.add_argument("--rad-every", type=int, default=1,
                   help="Stevens-LW recompute cadence [steps].")
    p.add_argument("--print-every", type=int, default=1000)
    p.add_argument("--record-frames", type=int, default=8)
    p.add_argument("--case-label", type=str, default=None,
                   help="Label stamped into every recorded frame, which "
                        "`legoesm.training.les_reference` checks against the "
                        "case it is asked to build. DEFAULTS TO --case; pass "
                        "it only to override. It used to default to the "
                        "literal 'dycoms' for BOTH decks, so `--case astex` "
                        "without this flag stamped a genuine 6 h ASTEX run "
                        "(domain top 1995 m against DYCOMS's 1496 m) as "
                        "'dycoms', and the reference loader refused it.")
    p.add_argument("--output", type=Path, default=Path("results/les_dycoms"))
    p.add_argument("--emit-suite-artifact", type=Path, default=None,
                   help="write the moist LESReferenceArtifact (the SCM tuner's input) "
                        "to this path: per-frame statistics on the --record-frames "
                        "cadence, the realised surface series, the running integral "
                        "of the applied LW forcing, and the column budgets (printed).")
    add_checkpoint_args(p)
    args = p.parse_args()
    if args.kessler_saturation_sharpness is not None and args.microphysics != "kessler":
        p.error("--kessler-saturation-sharpness requires --microphysics kessler")
    if args.case == "astex" and args.microphysics != "kessler":
        p.error("ASTEX requires --microphysics kessler")
    # The frame label follows the case unless it was given explicitly. The old
    # literal default meant the ONE field that identifies a reference was wrong
    # precisely when it mattered: `--case astex` produced 6 h of genuine ASTEX
    # stamped "dycoms", which the reference loader then refused (and should --
    # accepting the alias would let a real DYCOMS directory become the ASTEX
    # reference). Both deck names ARE the reference registry's names here, so
    # unlike run_spectral_cbl.py no mapping is needed.
    args.case_label = args.case_label or args.case
    # Resolve the case's own defaults, letting an explicit flag win. argparse
    # cannot tell "given" from "equal to the default", so the overridable
    # fields default to None and are filled in here.
    spec = _STRATOCUMULUS_CASES[args.case]
    args.case_spec = spec
    if args.case_dir is None:
        args.case_dir = resolve_sam_case_dir(spec["gsam_dir"])
    for arg, key in (("Lz", "lz_m"), ("nx", "nx"), ("ny", "nx"), ("Lx", "lx_m"),
                     ("Ly", "lx_m"), ("nz", "nz"), ("hours", "hours"), ("dt", "dt_s")):
        if getattr(args, arg) is None:
            setattr(args, arg, spec[key])
    args.f_cor = spec["f_cor"]
    if args.case != "astex":
        args.subsidence_divergence_s = spec["subsidence_divergence_s"]
        args.perturb_z_m = spec["perturb_z_m"]
    args.n_c_m3 = spec["n_c_m3"]
    return args


def _initial_theta_noise(args, z_c, exner, dtype):
    shape = (args.ny, args.nx, args.nz)
    if args.case == "astex":
        k = jnp.arange(1, args.nz + 1)
        amplitude_K = jnp.where(k <= 5, 0.02 * (6 - k).astype(dtype), 0.0)
        return amplitude_K * sam_les_setup.sam_uniform_noise(shape, dtype) / exner
    seed = (jnp.asarray(z_c) < args.perturb_z_m).astype(dtype)
    return 0.1 * jax.random.normal(jax.random.PRNGKey(0), shape, dtype) * seed


def _sponge_profile(args, g, dtype):
    if args.case == "astex":
        return (*sam_les_setup.sam_sponge_rates(g.z_c), 1.0)
    zc = g.z_c; z_sp = 0.85 * args.Lz; tau_sp = 30.0
    spc = jnp.where(zc > z_sp, 0.5 * (1.0 - jnp.cos(
        jnp.pi * (zc - z_sp) / (args.Lz - z_sp))), 0.0).astype(dtype)
    zf = g.z_f
    spf = jnp.where(zf > z_sp, 0.5 * (1.0 - jnp.cos(
        jnp.pi * (zf - z_sp) / (args.Lz - z_sp))), 0.0).astype(dtype)
    # Preserve (dt / tau_sp) * sp in the RF01 and RF02 time step.
    return spc, spf, tau_sp


def build(args, dtype):
    cfg = sl.SpectralLESConfig(
        nx=args.nx, ny=args.ny, nz=args.nz, Lx=args.Lx, Ly=args.Ly, Lz=args.Lz,
        z0=args.z0, dealias=True, c_s=args.cs,
        smagorinsky_dynamic=args.dynamic, sgs_model=args.sgs_model,
        time_scheme=args.time_scheme, nu_floor=args.nu_floor,
        buoyancy=True, theta_ref0=290.0, pr_sgs=1.0,
        sgs_buoyancy=args.sgs_buoyancy,
        moist=True, n_tracers=args.n_tracers, monotone_scalars=True,
        scalar_advection=args.scalar_advection,
        w_hyperdiff_coeff=args.w_hyperdiff, div_damping_coeff=args.div_damping,
        theta_hyperdiff_coeff=args.theta_hyperdiff)
    g = sl.make_grid(cfg, dtype=dtype)
    case = Path(args.case_dir)
    if not case.is_dir():
        sys.exit(
            f"[run_dycoms_les] case directory not found: {case}\n"
            f"  --case {args.case} reads the gSAM "
            f"CASES/{args.case_spec['gsam_dir']} deck. Populate the "
            f"repo-local cache:\n"
            f"    python scripts/data/fetch_les_forcing.py --only "
            f"{'ASTEX' if args.case == 'astex' else 'DYCOMSII'}\n"
            f"  or point at a checkout: LEGOESM_GSAM_ROOT=<root containing "
            f"CASES/>, or --case-dir <path/to/CASES/DYCOMS_RF01>.")
    if args.case == "astex":
        snd_days, soundings = read_sam_snd_series(case / "snd")
        snd = soundings[0]
    else:
        snd = read_sam_snd(case / "snd")
    lsf = read_sam_lsf(case / "lsf")
    sfc0 = surface_at_day(read_sam_sfc(case / "sfc"), day=0.0)

    z_c = np.asarray(g.z_c)
    z_snd = np.asarray(snd.z)
    thl_prof = np.interp(z_c, z_snd, np.asarray(snd.theta))   # θ_l!
    qt_prof = np.interp(z_c, z_snd, np.asarray(snd.q_v))      # q_t [kg/kg]
    u_prof = np.interp(z_c, z_snd, np.asarray(snd.u))
    v_prof = np.interp(z_c, z_snd, np.asarray(snd.v))
    zl = np.asarray(lsf.z[0]); order = np.argsort(zl)
    ug = np.interp(z_c, zl[order], np.asarray(lsf.u_ls[0])[order])
    vg = np.interp(z_c, zl[order], np.asarray(lsf.v_ls[0])[order])
    if args.case == "astex":
        w_table = zl[order], np.asarray(lsf.w_ls[0])[order]
        w_ls = jnp.asarray(sam_les_setup.interp_lsf_tendency(z_c, *w_table), dtype)
    else:
        w_ls = (-args.subsidence_divergence_s * g.z_c).astype(dtype)

    p_sfc = float(snd.pres0) * 100.0
    z_f = np.asarray(g.z_f)
    # Use a provisional pressure to partition the sounding before including condensate loading.
    ref0 = make_anelastic_reference(z_c, z_f, p_sfc, thl_prof, qt_prof, dtype=dtype)
    thl = jnp.asarray(thl_prof, dtype)
    qt = jnp.asarray(qt_prof, dtype)
    # The Kessler kernel saturates on this curve.
    th_col, qv_col, qc_col = saturation_adjust(
        thl, qt, ref0.exner_c, ref0.p_c, q_sat_fn=saturation_specific_humidity)
    ref = make_anelastic_reference(
        z_c, z_f, p_sfc, th_col, qv_col, dtype=dtype, qc_prof=qc_col)
    th_col, qv_col, qc_col = saturation_adjust(
        thl, qt, ref.exner_c, ref.p_c, q_sat_fn=saturation_specific_humidity)
    hydro = make_anelastic_reference(
        z_c, z_f, p_sfc, th_col, qv_col, dtype=dtype, qc_prof=qc_col)
    hydrostatic_residual = float(jnp.max(jnp.abs(ref.p_c - hydro.p_c)))
    if hydrostatic_residual > 1.0:
        raise ValueError(
            f"{args.case}: hydrostatic pressure residual {hydrostatic_residual:.6g} Pa "
            "exceeds 1.0 Pa")

    ny, nx, nz = args.ny, args.nx, args.nz
    th3 = (jnp.broadcast_to(th_col, (ny, nx, nz))
           + _initial_theta_noise(args, z_c, ref.exner_c, dtype))
    u3 = jnp.broadcast_to(jnp.asarray(u_prof, dtype), (ny, nx, nz))
    v3 = jnp.broadcast_to(jnp.asarray(v_prof, dtype), (ny, nx, nz))
    w3 = jnp.zeros((ny, nx, nz + 1), dtype)
    u3, v3, w3 = sl.project(u3, v3, w3, dt=args.dt, g=g)
    tr = jnp.zeros((ny, nx, nz, args.n_tracers), dtype)
    tr = tr.at[..., 0].set(qv_col[None, None, :])
    tr = tr.at[..., 1].set(qc_col[None, None, :])
    # Droplet number is STORED per MASS [1/kg]; the case value is a
    # concentration [1/m^3], so divide by the reference density of the layer it
    # is seeded into.  ``Nc_0`` below stays per volume — that is a scheme
    # parameter, not a transported tracer.
    #
    # MERGE NOTE: main fixed the unit against a hardcoded RF01 constant; this
    # branch had added ASTEX, whose N_c is 100e6 against DYCOMS' 140e6. Keeping
    # main's conversion with the PER-CASE value -- the constant would silently
    # seed ASTEX with RF01's droplet number.
    _nc_per_mass = jnp.where(
        qc_col > 0.0, args.n_c_m3 / jnp.asarray(ref.rho_c, dtype), 0.0)
    tr = tr.at[..., 6].set(_nc_per_mass[None, None, :])
    st = sl.SpectralLESState(
        u=u3, v=v3, w=w3, rhs_u_prev=jnp.zeros_like(u3),
        rhs_v_prev=jnp.zeros_like(v3), rhs_w_prev=jnp.zeros_like(w3),
        theta=th3, rhs_theta_prev=jnp.zeros_like(th3),
        tracers=tr, rhs_tracers_prev=jnp.zeros_like(tr))

    rho_sfc = float(ref.rho_c[0]); exn_sfc = float(ref.exner_c[0])
    th_flux = sfc0["shf"] / (rho_sfc * constants.c_pd * exn_sfc)
    qv_flux = sfc0["lhf"] / (rho_sfc * constants.L_v)
    forc = dict(ug=jnp.asarray(ug, dtype), vg=jnp.asarray(vg, dtype),
                w_ls=w_ls,
                th_flux=th_flux, qv_flux=qv_flux, sfc=sfc0, p_sfc=p_sfc,
                hydrostatic_residual_Pa=hydrostatic_residual)
    if args.case == "astex":
        forc["lsf_w_table"] = w_table
        forc["upper_boundary_sounding"] = sam_les_setup.upper_boundary_sounding(
            snd_days, soundings, g.z_c, ref.exner_c, dtype)
    return g, st, ref, forc


def make_stevens_lw(g, ref, dtype):
    """Stevens et al. (2005) RF01 parameterized LW as a θ tendency.

    The flux fit itself is shared with the SCM
    (:mod:`legoesm.atmosphere.physics.radiation.simple_lw`) so the two sides
    of an SCM-vs-LES comparison cannot drift apart. What stays here is the
    LES-specific part: the tracer-slot layout, and the conversion of the
    kernel's TEMPERATURE tendency to the θ tendency this dycore prognoses,
    which is a division by the reference Exner function.

    ``g.z_c`` is passed explicitly rather than re-derived from ``g.z_f``: the
    two agree mathematically on this uniform grid but need not agree in the
    last bit, and the difference would reach the clear-sky term.
    """
    rho = jnp.asarray(ref.rho_c, dtype)            # (nz,)
    exner = jnp.asarray(ref.exner_c, dtype)
    z_c = g.z_c; z_f = g.z_f; dz = g.dz
    cp = _SIMPLE_LW.cp_j_kg_k

    def lw_theta_tendency(tracers):
        # CLOUD liquid only — Stevens/gSAM rad_simple excludes rain from the
        # LW optical depth (codex (c); RF01 is non-drizzling anyway). Slot 0
        # is q_v, so q_t is the sum.
        q_l = tracers[..., 1]
        q_t = tracers[..., 0] + q_l
        dT_dt = simple_lw_temperature_tendency(
            q_l, q_t, rho, dz, z_f, _SIMPLE_LW, z_full=z_c)
        # θ = T/Exner, and the reference Exner is time-invariant here.
        return dT_dt / exner[None, None, :]

    return lw_theta_tendency


def main():
    args = parse_args()
    if args.wall_limit_s is not None and args.checkpoint is None:
        raise SystemExit("--wall-limit-s needs --checkpoint (somewhere to stop to)")
    dtype = jnp.float32 if args.f32 else jnp.float64
    args.output.mkdir(parents=True, exist_ok=True)
    g, st, ref, forc = build(args, dtype)
    # RF01 droplet concentration via the SPECIFIED-Nc path: Morrison's SAM
    # default (predict_Nc=False) uses the constant Nc_0 — the tracer-slot seed
    # alone would be ignored (codex (h)). Nc_0 = 140 cm⁻³ per the RF01 spec.
    if args.case == "astex" and args.microphysics == "kessler":
        kessler = KesslerConfig(autoconversion_rate=0.0)
        if args.kessler_saturation_sharpness is not None:
            kessler = kessler._replace(saturation_sharpness=args.kessler_saturation_sharpness)
        micro_cfg = MicrophysicsConfig(scheme="kessler", kessler=kessler)
    elif args.kessler_saturation_sharpness is not None:
        micro_cfg = MicrophysicsConfig(
            scheme="kessler",
            kessler=KesslerConfig(saturation_sharpness=args.kessler_saturation_sharpness))
    elif args.microphysics == "morrison":
        micro_cfg = MicrophysicsConfig(
            scheme="morrison",
            morrison=MorrisonConfig(morrison_flavor="sam", Nc_0=args.n_c_m3))
    else:
        micro_cfg = MicrophysicsConfig(scheme=args.microphysics)
    dt0 = float(args.dt)
    micro = make_les_microphysics_fn(micro_cfg, ref, g.dz,
                                     dt0 * args.micro_every)
    lw_tend = make_stevens_lw(g, ref, dtype)

    w_ls = forc["w_ls"]
    dz = g.dz

    def ddz_up(f):
        d = (f[..., 1:] - f[..., :-1]) / dz
        return jnp.concatenate([d, jnp.zeros_like(d[..., :1])], axis=-1)

    spc, spf, tau_sp = _sponge_profile(args, g, dtype)

    emit = args.emit_suite_artifact is not None
    zcol = jnp.zeros(6, dtype)
    rho_pos = jnp.asarray(ref.rho_c, dtype)
    exner_pos = jnp.asarray(ref.exner_c, dtype)

    def _cols(state):
        return column_contents(state, g, ref) if emit else zcol

    @partial(jax.jit, static_argnames=("first", "do_micro", "do_rad"))
    def step(state, dt, time_s, first=False, do_micro=True, do_rad=True):
        out = sl.step(state, g=g, dt=dt,
                      u_geo=(forc["ug"], forc["vg"]), f_cor=args.f_cor,
                      first=first, force=(0.0, 0.0),
                      sfc_theta_flux=forc["th_flux"],
                      sfc_qv_flux=forc["qv_flux"], return_budget=emit)
        state, us = out[0], out[1]
        c0 = _cols(state)
        if args.case == "astex":
            state = sam_les_setup.sam_subsidence_step(state, dt, w_ls, dz, exner_pos)
        else:
            th = state.theta
            tr = state.tracers
            th = th - dt * w_ls * ddz_up(th)
            tr = tr.at[..., 0].set(tr[..., 0] - dt * w_ls * ddz_up(tr[..., 0]))
            tr = tr.at[..., 1].set(tr[..., 1] - dt * w_ls * ddz_up(tr[..., 1]))
            state = state._replace(theta=th, tracers=tr)
        th, tr = state.theta, state.tracers
        c1 = _cols(state)
        rad_prof = jnp.zeros(th.shape[-1], th.dtype) if emit else None
        if do_rad:
            rad_inc = dt * args.rad_every * lw_tend(tr)
            state = state._replace(theta=th + rad_inc)
            if emit:                       # applied Δθ profile [K] (artifact theta_adv)
                rad_prof = rad_inc.mean((0, 1))
        c2 = _cols(state)
        if args.case == "astex":
            # SAM main.f90:239–249: after advection/SGS and before microphysics.
            state = sam_les_setup.sam_upper_boundary_step(
                state, dt, time_s, exner_pos, forc["upper_boundary_sounding"],
                day0=0.0)  # ASTEX209 prm
            before_micro = _cols(state)
        else:
            before_micro = c2
        d_micro = d_pos = zcol
        precip = jnp.asarray(0.0, state.theta.dtype)
        if do_micro:
            dth, dtr, pr = micro(state.theta, state.tracers)
            trn = state.tracers + dt * args.micro_every * dtr
            state = state._replace(
                theta=state.theta + dt * args.micro_every * dth, tracers=trn)
            c3 = _cols(state)
            # MASS-CONSERVING positivity (BOMEX's): a plain clip turns the
            # transport's negative undershoots into new water
            trn, th, created = conserving_positive(trn, state.theta, rho_pos, exner_pos,
                                                   g.dz)
            state = state._replace(tracers=trn, theta=th)
            d_micro = c3 - before_micro
            d_pos = _cols(state) - c3
            precip = dt * args.micro_every * jnp.mean(pr)
        else:
            created = jnp.asarray(0.0, state.theta.dtype)
        c4 = _cols(state)
        rc = (dt / tau_sp) * spc
        rf = (dt / tau_sp) * spf
        state = sam_les_setup.sponge_step(state, dt, g, rc, rf)
        budget = None
        if emit:
            d_ls = c1 - c0
            dycore_budget = out[2]
            if args.case == "astex":
                d_ls = d_ls + (before_micro - c2)
                dycore_budget = sam_les_setup.record_subsidence_momentum(dycore_budget, d_ls)
            budget = moist_step_budget(dycore_budget, ls=d_ls, rad=c2 - c1, micro=d_micro,
                                       positivity=d_pos, sponge=_cols(state) - c4,
                                       precip_mass=precip)
        return state, us, created, budget, precip, rad_prof

    T = args.hours * 3600.0
    n_steps = int(round(T / dt0))
    print(f"[{args.case.upper()} LES] {args.nx}x{args.ny}x{args.nz} dx={g.dx:.1f} "
          f"dz={g.dz:.1f} dt={dt0:.2f}s {args.time_scheme} "
          f"sgs={'LASD' if args.dynamic else args.sgs_model} "
          f"micro={micro.scheme_name} dtype={dtype.__name__}")
    d0 = _diag(st, g, ref)
    print(f"  IC: LWP={d0['lwp']:.1f} g/m² cloud cover={d0['cloud_cover']:.2f}"
          f" (sat-adjusted θ_l sounding); {n_steps} steps")

    rec = args.record_frames > 0
    if emit and not rec:
        raise SystemExit("--emit-suite-artifact needs --record-frames > 0")
    emitter = (MoistRunEmitter(g, ref, (forc["ug"], forc["vg"]), args.f_cor)
               if emit else None)
    precip_rate = [0.0]                  # last step's domain-mean surface precip [kg/m²/s]
    zc_np = np.asarray(g.z_c)
    if rec:
        h_idx, h_z = les_record.select_heights(zc_np, args.Lz)
        frame = 0
        _last_rec_h = [None]

        def _save(t_hours):
            nonlocal frame
            les_record.record_frame(
                args.output, frame, t_hours, args.case_label, zc_np,
                np.asarray(st.u), np.asarray(st.v), np.asarray(sl.f2c(st.w)),
                _record_theta_l(st, ref), args.Lx, args.Ly, h_idx, h_z, args.z0,
                qv3=np.asarray(st.tracers[..., 0]),
                qc3=np.asarray(st.tracers[..., 1]),
                qr3=np.asarray(st.tracers[..., 2]),
                rho_z=np.asarray(ref.rho_c))
            if emitter is not None:
                emitter.record(t_hours * 3600.0, st, forc["th_flux"], forc["qv_flux"],
                               precip_rate[0], series={"theta_adv_cum": rad_cum[0]})
            frame += 1
            _last_rec_h[0] = t_hours

    dt = jnp.asarray(dt0, dtype)
    fp = (checkpoint_fingerprint(args, (st, forc, ref), __file__,
                                 les_record.__file__, sam_les_setup.__file__)
          if args.checkpoint is not None else None)
    resumed = (load_checkpoint(args.checkpoint, fp)
               if fp is not None and args.checkpoint.exists() else None)
    if emitter is not None and resumed is None:
        emitter.start(st)
    # running time integral of the Δθ profile the radiation APPLIED (summed on
    # device every step it fires), recorded at each frame as ``theta_adv_cum`` so
    # the SCM receives the LES's own time-varying cooling
    rad_cum = [jnp.zeros(zc_np.shape[0], dtype)]
    if rec and resumed is None:
        _save(0.0)
    t = 0.0; i = 0
    created_tot = 0.0
    # Trailing time-mean of the cloud metrics over the quasi-steady 2nd half
    # (t > 0.5·T): instantaneous cloud cover / LWP fluctuate, so GCSS reports
    # time-means. Sampled at the print cadence (use a smaller --print-every for
    # a denser mean).
    cc_sum = lwp_sum = 0.0; n_cavg = 0
    # 2nd-half time-mean of the parameterized RF01 LW θ-tendency [K/s] — the cloud-driven
    # radiative COOLING that is DYCOMS's turbulence engine. The moist SCM has radiation off,
    # so this profile is prescribed to it as the artifact's ``theta_adv`` (the same SCMForcing
    # channel BOMEX uses for large-scale advection): SCM and LES then see the same non-turbulent
    # θ forcing. lw_tend returns dθ/dt already (÷exner), NEGATIVE at cloud top (∂F/∂z>0 there ⇒
    # −∂F/∂z<0 = cooling), so it enters ``theta_adv`` with the correct cooling sign.
    rad_tend_sum = np.zeros(zc_np.shape[0]); n_rad = 0
    t_cavg0 = 0.5 * T
    next_rec = T / args.record_frames if rec else np.inf

    def _checkpoint():
        save_checkpoint(args.checkpoint, dict(
            st=st, t=t, i=i, created_tot=created_tot, cc_sum=cc_sum, lwp_sum=lwp_sum,
            n_cavg=n_cavg, rad_tend_sum=rad_tend_sum, n_rad=n_rad, rad_cum=rad_cum[0],
            next_rec=next_rec, frame=frame if rec else 0,
            last_rec_h=_last_rec_h[0] if rec else None, precip_rate=precip_rate[0],
            emitter=emitter.state_dict() if emitter is not None else None), fp)

    if resumed is not None:
        st = restore_state(resumed["st"])
        t, i = float(resumed["t"]), int(resumed["i"])
        created_tot = float(resumed["created_tot"])
        cc_sum, lwp_sum = float(resumed["cc_sum"]), float(resumed["lwp_sum"])
        n_cavg, n_rad = int(resumed["n_cavg"]), int(resumed["n_rad"])
        rad_tend_sum = np.asarray(resumed["rad_tend_sum"])
        rad_cum[0] = jnp.asarray(resumed["rad_cum"])
        next_rec = float(resumed["next_rec"])
        precip_rate[0] = resumed["precip_rate"]
        if rec:
            frame = int(resumed["frame"])
            _last_rec_h[0] = (None if resumed["last_rec_h"] is None
                              else float(resumed["last_rec_h"]))
        if emitter is not None:
            emitter.load_state_dict(resumed["emitter"])
        print(f"[RESUME] {args.checkpoint} at step {i}/{n_steps}")
    t0 = time.time()
    while t < T:
        do_micro = (i + 1) % args.micro_every == 0
        st, us, created, budget, precip, rad_prof = step(
            st, dt, t + dt0, first=(i == 0), do_micro=do_micro,
            do_rad=((i + 1) % args.rad_every == 0))
        created_tot += float(created)
        if emitter is not None:
            emitter.add(budget)
            rad_cum[0] = rad_cum[0] + rad_prof
            if do_micro:            # device scalar; read on the host only at frames
                precip_rate[0] = precip / (dt0 * args.micro_every)
        t += dt0; i += 1
        if i % args.print_every == 0:
            mw = float(jnp.max(jnp.abs(st.w)))
            if not np.isfinite(mw) or mw > 1e3:
                print(f"[BLOWUP] step {i} max|w|={mw}"); return 1
            d = _diag(st, g, ref)
            print(f"{i:7d} {t/3600.0:5.2f}h max|w|={mw:5.2f} "
                  f"cc={d['cloud_cover']:.2f} LWP={d['lwp']:6.1f} g/m² "
                  f"zi={d['zi']:5.0f} m u*={float(us):.3f} "
                  f"clip_q={created_tot:.2e}", flush=True)
            if t >= t_cavg0:
                cc_sum += float(d["cloud_cover"]); lwp_sum += float(d["lwp"])
                n_cavg += 1
                rad_tend_sum += np.asarray(lw_tend(st.tracers)).mean((0, 1))
                n_rad += 1
        if rec and t >= next_rec and frame < args.record_frames:
            _save(t / 3600.0); next_rec += T / args.record_frames
            if args.checkpoint is not None:
                _checkpoint()
        if (args.wall_limit_s is not None and t < T
                and time.time() - t0 >= args.wall_limit_s):
            _checkpoint()
            print(f"[CHECKPOINT] wall limit {args.wall_limit_s:.0f}s reached at step "
                  f"{i}/{n_steps} -> {args.checkpoint}; exit {EXIT_CHECKPOINTED}")
            return EXIT_CHECKPOINTED
    wall = time.time() - t0
    print(f"[DONE] wall={wall:.0f}s  {i/wall:.1f} steps/s")
    # ALWAYS record the terminal state. The initial-state frame consumes one
    # slot of --record-frames, so the in-loop cadence stops one step short of
    # t = T and the old `frame < record_frames` guard was already exhausted
    # here -- every reference silently ended one cadence step early (measured:
    # --record-frames 3 over 0.25 h gave t = 0, 0.083, 0.167 h, never 0.25).
    # Guarded on the time, not the count, so it cannot emit a duplicate frame.
    if rec and (_last_rec_h[0] is None or t / 3600.0 > _last_rec_h[0] + 1.0e-9):
        _save(t / 3600.0)
    d = _diag(st, g, ref)
    cc_avg = cc_sum / n_cavg if n_cavg else float(d["cloud_cover"])
    lwp_avg = lwp_sum / n_cavg if n_cavg else float(d["lwp"])
    np.savez(args.output / "dycoms_les_final.npz", z=zc_np,
             theta=np.asarray(st.theta).mean((0, 1)),
             qv=np.asarray(st.tracers[..., 0]).mean((0, 1)),
             qc=np.asarray(st.tracers[..., 1]).mean((0, 1)),
             cloud_cover=d["cloud_cover"], lwp=d["lwp"], zi=d["zi"],
             cloud_cover_timemean=cc_avg, lwp_timemean=lwp_avg)
    print(f"  FINAL: LWP={d['lwp']:.1f} (2nd-half mean {lwp_avg:.1f}) g/m², "
          f"cloud cover={d['cloud_cover']:.2f} "
          f"(2nd-half mean {cc_avg:.2f}), z_i={d['zi']:.0f} m")
    # Per-case reference values, not one deck's hardcoded into the line: the
    # RF01 targets do not describe ASTEX, and printing them beside an ASTEX
    # result invites the comparison.
    ref_targets = args.case_spec.get("ref_targets")
    print(f"  reference ({args.case}): "
          + (ref_targets if ref_targets else
             "none registered for this deck -- RF01's targets do NOT apply"))
    # Persist the 2nd-half-mean radiative θ-tendency [K/s] the SCM needs as theta_adv.
    rad_tend = (rad_tend_sum / n_rad if n_rad else rad_tend_sum)
    np.savez(args.output / "dycoms_rad_forcing.npz",
             z=zc_np, theta_rad_tend=rad_tend, subsidence_w=np.asarray(w_ls))
    if emitter is not None:
        emitter.close_budgets(st)
        code_commit = git_provenance(constants.__file__).commit
        if not code_commit:
            raise SystemExit("cannot determine the git commit of the imported legoesm package")
        art = emitter.artifact(
            case_name=args.case_label,
            sgs="lasd" if args.dynamic else args.sgs_model,
            f_c=float(args.f_cor),
            u_geo=np.asarray(forc["ug"], np.float64),
            v_geo=np.asarray(forc["vg"], np.float64),
            subsidence_w=np.asarray(w_ls, np.float64),
            # the simple-LW θ forcing the LES applied rides in theta_adv_cum (its
            # running integral per frame; the SCM runs with radiation off and
            # receives its step means)
            qv_adv=np.zeros_like(zc_np),
            les_setup={
                "code_commit": code_commit,
                "microphysics": microphysics_record(micro_cfg),
                "reference_pressure": {
                    "p_c_Pa": np.asarray(ref.p_c).tolist(),
                    "p_f_Pa": np.asarray(ref.p_f).tolist(),
                    "rho_c_kg_m3": np.asarray(ref.rho_c).tolist(),
                    "p_sfc_Pa": float(forc["p_sfc"]),
                    "hydrostatic_residual_Pa": forc["hydrostatic_residual_Pa"],
                    "method": (
                        "The fixed-in-time hydrostatic reference integrates dPi/dz = "
                        "-g/(c_pd*theta_v) from the surface by the layer midpoint rule, "
                        "with theta_v = theta*(1 + (1/epsilon - 1)*q_v - q_c) "
                        "from the saturation-adjusted initial column, including "
                        "condensate loading. It uses p = p_ref*Pi**(1/kappa) and "
                        "rho = p/(R_d*T_v) with T_v = theta_v*Pi."
                    ),
                },
                "grid": f"{g.cfg.nx}x{g.cfg.ny}x{g.cfg.nz}",
                "domain_m": [g.cfg.Lx, g.cfg.Ly, g.cfg.Lz],
                "dt_s": float(dt0), "hours": float(args.hours),
                "sgs": "lasd" if args.dynamic else args.sgs_model,
                "sgs_buoyancy": bool(g.cfg.sgs_buoyancy),
                "nu_floor_m2_s": float(g.cfg.nu_floor),
                "pr_sgs": float(g.cfg.pr_sgs),
                "scalar_advection": g.cfg.scalar_advection,
                "sfc_flux_drag": g.cfg.sfc_flux_drag,
                "z0_m": float(g.cfg.z0), "positive_mode": "conserving",
                "micro_every": int(args.micro_every), "rad_every": int(args.rad_every),
                "case": args.case,
                "theta_adv_cum": "running integral of the applied LES simple-LW "
                                 "θ increments",
                "subsidence_species": (list(sam_les_setup.WATER_SPECIES[:g.cfg.n_tracers])
                                       if args.case == "astex" else ["q_v", "q_c"]),
                "micro_scheme_dt_s": float(dt0 * args.micro_every),
                "upper_boundary_nudging": (
                    sam_les_setup.UPPER_BOUNDARY_NUDGING_SETUP if args.case == "astex" else None),
                **({
                    "deck_record_version": sam_les_setup.DECK_RECORD_VERSION,
                    "initial_noise": {
                        "rule": "SAM setperturb.f90 case(0)",
                        "seed": 0, "draw": "1-2*uniform(0,1)",
                        "theta_increment": "0.02 K * draw * (6-k) / Exner, k=1..5",
                    },
                    "sponge": sam_les_setup.SPONGE_SETUP,
                    "subsidence": sam_les_setup.subsidence_record(
                        forc["lsf_w_table"], g.cfg.n_tracers),
                    "surface_stress": {"law": "wall_model_neutral", "z0_m": float(g.cfg.z0)},
                    "precipitation_on": False,
                } if args.case == "astex" else {}),
            })
        save_artifact(art, args.emit_suite_artifact)
        print(f"[emit-suite-artifact] {art.case_name}: {art.nt} frames, "
              f"{art.nz} levels, sgs={art.sgs} -> {args.emit_suite_artifact}")
    if args.checkpoint is not None and args.checkpoint.exists():
        args.checkpoint.unlink()
    return 0


def _diag(st, g, ref):
    qc = np.asarray(st.tracers[..., 1])
    qt = np.asarray(st.tracers[..., 0]) + qc
    rho = np.asarray(ref.rho_c)
    lwp = float((qc * rho[None, None, :]).sum(-1).mean() * g.dz) * 1e3
    cc = float(np.any(qc > 1.0e-5, axis=-1).mean())
    z_c = np.asarray(g.z_c)
    below = qt.mean((0, 1)) >= _QT_INV
    zi = float(z_c[below][-1]) if below.any() else 0.0
    return dict(lwp=lwp, cloud_cover=cc, zi=zi)


if __name__ == "__main__":
    sys.exit(main())
