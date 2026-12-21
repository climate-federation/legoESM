"""BOMEX shallow-cumulus on the pseudo-spectral incompressible TRUE-LES core,
coupled to legoESM Kessler microphysics.

BOMEX (Siebesma et al. 2003, JAS 60; gSAM ``CASES/BOMEX``) — the canonical GCSS
trade-wind shallow-cumulus case:

* IC: the gSAM ``snd`` sounding (θ, q_v, u, v; well-mixed to 520 m, cloud layer
  to ~1500 m, inversion above; trade wind u ≈ −8.75 m/s).
* Large-scale forcing (``lsf``): subsidence w_ls (0 → −0.65 cm/s at 1500 m → 0
  at 2100 m) with SAM local upwind; the combined radiative+advective cooling
  tls = −2 K/day below 1500 m; drying qls = −1.2e-8 kg/kg/s below 300 m.
* Surface: FIXED kinematic fluxes (SHF 9.46 W/m², LHF 153.4 W/m²) and SAM
  fixed kinematic stress (TAU from the surface deck).
* Coriolis f = 0.376e-4 s⁻¹ toward the HEIGHT-DEPENDENT geostrophic wind
  u_g = −10 + 1.8e-3·z m/s, v_g = 0 (the lsf u_ls profile).
* Microphysics: pass --microphysics kessler. Autoconversion is disabled for
  the non-precipitating deck.

Reference targets (hours 3–6): cloud cover 10–15 %, LWP ~5–10 g/m², cloud base
~500 m, cloud top ~1500–2000 m, well-mixed subcloud layer, no drizzle.

Outputs (every run): frame snapshots (x-y cross-sections of w, θ', |U|, q_c +
LWP map) + planar-mean profiles (θ, q_v, q_c, cloud fraction, fluxes) as npz +
publication PNGs (plot_les_diagnostics.py, moist-aware).

Example (GPU):
    JAX_PLATFORMS=cuda .venv/bin/python scripts/run/run_bomex_les.py \\
        --nx 64 --ny 64 --nz 75 --hours 6 --f32
"""
from __future__ import annotations

import argparse
import subprocess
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

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.les import spectral_les_plane as sl  # noqa: E402
from legoesm.atmosphere.dynamics.les.spectral_les_moist import (  # noqa: E402
    LagrangianSDMSegmentDiagnostics,
    conserving_positive,
    make_lagrangian_sdm_step_segment,
    make_lagrangian_sdm_les_step,
    make_anelastic_reference,
    make_les_microphysics_fn,
    update_lagrangian_sdm_segment_diagnostics,
)
from legoesm.atmosphere.physics.microphysics.config import (  # noqa: E402
    KesslerConfig,
    MicrophysicsConfig,
    MorrisonConfig,
)
from legoesm.atmosphere.physics.microphysics.sdm import (  # noqa: E402
    SDMConfig,
    diagnose_liquid_mixing_ratios,
    initialize_lagrangian_sdm,
    sample_lognormal_radius,
    set_diagnostic_liquid_tracers,
    total_water_mass,
)
from legoesm.atmosphere.forcing.sam_case_forcing import (  # noqa: E402
    read_sam_lsf,
    read_sam_snd,
    read_sam_snd_series,
    read_sam_sfc,
    surface_at_day,
)
from legoesm.timestepping.split_explicit import select_dt  # noqa: E402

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
from legoesm.atmosphere.les_suite.scm_coupling import liquid_water_theta  # noqa: E402
from legoesm.atmosphere.les_suite.scm_runner import microphysics_record  # noqa: E402
from legoesm.io.git_provenance import git_provenance  # noqa: E402


def _record_theta_l(st, ref):
    """The 3D liquid-water potential temperature θ_l field to RECORD as the moist LES's
    thermodynamic truth. The spectral moist LES prognoses ACTUAL θ (``state.theta``; the IC
    saturation-adjusts θ_l→θ), so θ_l must be DERIVED from θ and the LES's own cloud liquid
    q_c (tracer slot 1) for the artifact — otherwise the score would compare LES θ to SCM θ_l.
    q_c only (not q_r), matching the SCM reduction in ``scm_final_moist_on``."""
    exner = np.asarray(ref.exner_c)[None, None, :]
    return np.asarray(liquid_water_theta(
        np.asarray(st.theta), np.asarray(st.tracers[..., 1]), exner))

# Default case dir: external LEGOESM_GSAM_ROOT if set, else the repo-local
# cache (scripts/data/fetch_les_forcing.py); --case-dir overrides. See
# resolve_sam_case_dir.
_DEFAULT_CASE = resolve_sam_case_dir("BOMEX")
_FCOR = 0.376e-4                       # CASES/BOMEX/prm fcor [1/s]
_DEFAULT_LAGRANGIAN_SD_PER_CELL = 64
_DEFAULT_LAGRANGIAN_INIT_SAMPLING = "cell_stratified"
_DEFAULT_LAGRANGIAN_DIAGNOSTIC_ASSIGNMENT = "cic"
_DEFAULT_LAGRANGIAN_AEROSOL_SPECTRUM = "lognormal"
_DEFAULT_LAGRANGIAN_AEROSOL_GEOM_STD = 2.0
_DEFAULT_LAGRANGIAN_DRY_RADIUS_MIN = 1.0e-8
_DEFAULT_LAGRANGIAN_DRY_RADIUS_MAX = 5.0e-7
_DEFAULT_LAGRANGIAN_SEGMENT_STEPS = 64


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir", default=_DEFAULT_CASE)
    p.add_argument("--nx", type=int, default=64)
    p.add_argument("--ny", type=int, default=64)
    p.add_argument("--nz", type=int, default=75,
                   help="BOMEX protocol: 75 × dz=40 m (Lz=3000 m).")
    p.add_argument("--Lx", type=float, default=6400.0)
    p.add_argument("--Ly", type=float, default=6400.0)
    p.add_argument("--Lz", type=float, default=3000.0)
    p.add_argument("--z0", type=float, default=1.0e-4,
                   help="roughness length in m. The BOMEX deck sets wall stress via TAU.")
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--adaptive-dt", action="store_true",
                   help="static-CFL dt from --max-wind (trace-time constant).")
    p.add_argument("--cfl", type=float, default=0.8)
    p.add_argument("--dt-max", type=float, default=2.0)
    p.add_argument("--max-wind", type=float, default=12.0)
    p.add_argument("--f32", action="store_true")
    p.add_argument("--microphysics", default="morrison",
                   help="BOMEX requires --microphysics kessler.")
    p.add_argument("--kessler-saturation-sharpness", type=float, default=None,
                   help="override saturation sharpness for --microphysics kessler.")
    p.add_argument("--lagrangian-sdm", action="store_true",
                   help="unavailable for the BOMEX reference deck.")
    p.add_argument("--n-sd", type=int, default=None,
                   help="total super-droplet slots for --lagrangian-sdm. If "
                        "omitted, uses --sdm-sd-per-cell times nx*ny*nz.")
    p.add_argument("--sdm-sd-per-cell", type=int,
                   default=_DEFAULT_LAGRANGIAN_SD_PER_CELL,
                   help="default Lagrangian SDM slots per Eulerian cell when "
                        "--n-sd is omitted. Faithful LES diagnostics generally "
                        "need O(32-128) SD/cell.")
    p.add_argument("--sdm-init-sampling",
                   choices=["uniform", "cell_stratified"],
                   default=_DEFAULT_LAGRANGIAN_INIT_SAMPLING,
                   help="initial Lagrangian SDM particle placement. "
                        "cell_stratified gives an exact per-cell SD-count floor; "
                        "uniform preserves the legacy whole-volume Monte Carlo.")
    p.add_argument("--sdm-diagnostic-assignment",
                   choices=["nearest", "cic"],
                   default=_DEFAULT_LAGRANGIAN_DIAGNOSTIC_ASSIGNMENT,
                   help="particle-to-mesh assignment for diagnostic q_c/q_r.")
    p.add_argument("--sdm-aerosol-spectrum",
                   choices=["lognormal", "monodisperse"],
                   default=_DEFAULT_LAGRANGIAN_AEROSOL_SPECTRUM,
                   help="initial Lagrangian SDM aerosol mode. 'lognormal' "
                        "samples dry CCN radii and starts near-dry; "
                        "'monodisperse' preserves the legacy single wet radius.")
    p.add_argument("--sdm-aerosol-geom-std", type=float,
                   default=_DEFAULT_LAGRANGIAN_AEROSOL_GEOM_STD,
                   help="geometric standard deviation of the lognormal dry "
                        "aerosol mode for --sdm-aerosol-spectrum=lognormal.")
    p.add_argument("--sdm-dry-radius-min", type=float,
                   default=_DEFAULT_LAGRANGIAN_DRY_RADIUS_MIN,
                   help="lower truncation radius [m] for the lognormal dry "
                        "aerosol sampler.")
    p.add_argument("--sdm-dry-radius-max", type=float,
                   default=_DEFAULT_LAGRANGIAN_DRY_RADIUS_MAX,
                   help="upper truncation radius [m] for the lognormal dry "
                        "aerosol sampler.")
    p.add_argument("--sdm-wet-radius-factor", type=float, default=1.0,
                   help="initial wet water-equivalent radius divided by dry "
                        "radius for lognormal aerosol seeding.")
    p.add_argument("--collision-mode", choices=["stochastic", "deterministic"],
                   default="stochastic",
                   help="Lagrangian SDM collision mode; default preserves the "
                        "stochastic Shima path.")
    p.add_argument("--condensation-integrator",
                   choices=["be", "dirk2", "rk4_adaptive", "cn", "rk4", "euler"],
                   default="be",
                   help="SDM droplet-growth ODE integrator; default 'be' "
                        "(backward-Euler, unconditionally stable for the stiff "
                        "Köhler terms). Explicit 'rk4'/'euler' can blow up at LES "
                        "dt — use only with many --micro-substeps.")
    p.add_argument("--sdm-cdnc", type=float, default=1.0e8,
                   help="initial Lagrangian SDM number concentration [m^-3].")
    p.add_argument("--sdm-radius", type=float, default=1.0e-6,
                   help="legacy monodisperse initial wet super-droplet radius "
                        "[m], used when --sdm-aerosol-spectrum=monodisperse.")
    p.add_argument("--sdm-dry-radius", type=float, default=5.0e-8,
                   help="dry aerosol median radius [m] for lognormal seeding, "
                        "or dry radius used to seed monodisperse solute mass.")
    p.add_argument("--sdm-solute-density", type=float, default=1770.0,
                   help="dry aerosol material density [kg/m^3].")
    p.add_argument("--sdm-seed", type=int, default=0,
                   help="PRNG seed for initial particles and stochastic collisions.")
    p.add_argument("--sdm-segment-steps", type=int,
                   default=_DEFAULT_LAGRANGIAN_SEGMENT_STEPS,
                   help="number of Lagrangian-SDM steps per compiled loop chunk; "
                        "larger values reduce host synchronization frequency, "
                        "while print/record events still occur at exact step "
                        "boundaries.")
    p.add_argument("--n-tracers", type=int, default=9,
                   help="standard slot layout; 9 covers the double-moment "
                        "schemes (morrison/thompson/sb).")
    p.add_argument("--scalar-advection",
                   choices=["van_leer", "weno5", "weno5_hv"], default="van_leer",
                   help="monotone scalar reconstruction: van_leer (diffusive, "
                        "stable), weno5 (sharp, can destabilize moist conv.), "
                        "weno5_hv (WENO5 horizontal + van-Leer vertical — sharp "
                        "cloud field, stable inversion; default).")
    p.add_argument("--w-hyperdiff", type=float, default=0.0,
                   help="OPT-IN horizontal w-hyperdiffusion ν₄ [m⁴/s] (momentum "
                        "dissipation; ≈1e5 at dx=100/dt=2).")
    p.add_argument("--theta-hyperdiff", type=float, default=0.0,
                   help="OPT-IN scale-selective k4 hyperdiff on theta [m^4/s] "
                        "(the operative WENO5 stabilizer; damps 2dx theta noise).")
    p.add_argument("--div-damping", type=float, default=0.0,
                   help="OPT-IN momentum divergence damping α [m²/s] (mostly "
                        "redundant on this incompressible projection core).")
    p.add_argument("--dynamic", action="store_true", default=True,
                   help="LASD dynamic SGS (default on; near-iso dx/dz).")
    p.add_argument("--static", dest="dynamic", action="store_false")
    p.add_argument("--sgs-model", choices=["smagorinsky", "vreman"],
                   default="vreman")
    p.add_argument("--cs", type=float, default=0.18)
    p.add_argument("--sgs-buoyancy", dest="sgs_buoyancy", action="store_true",
                   default=True, help="Lilly stable-stratification SGS suppression "
                   "(damps entrainment above cloud; on by default).")
    p.add_argument("--no-sgs-buoyancy", dest="sgs_buoyancy", action="store_false",
                   help="disable Lilly SGS suppression (strain-only ν_t).")
    p.add_argument("--nu-floor", type=float, default=0.0)
    p.add_argument("--time-scheme", choices=["rk3", "ab2"], default="rk3")
    p.add_argument("--micro-every", type=int, default=1,
                   help="apply microphysics every N dycore steps (1 = each).")
    p.add_argument("--micro-order", choices=["pre", "post"], default="pre",
                   help="'pre' = forcing/microphysics before dycore so buoyancy "
                        "sees the fresh latent heating in the same step "
                        "(default); 'post' reproduces the old split order.")
    p.add_argument("--micro-substeps", type=int, default=1,
                   help="subcycle microphysics within each micro-every interval.")
    p.add_argument("--micro-relax-factor", type=float, default=1.0,
                   help="experimental: multiply the dt passed into the column "
                        "microphysics, reducing saturation-adjustment stiffness "
                        "while retaining the actual dycore update interval.")
    p.add_argument("--positive-mode", choices=["conserving", "clip"],
                   default="conserving",
                   help="water-tracer non-negativity after microphysics.")
    p.add_argument("--filter-monotone-scalars", action="store_true",
                   help="reproduce the old behavior: apply the sharp spectral "
                   "cutoff to monotone theta/tracers after each dycore step.")
    p.add_argument("--filter-monotone-qv", action="store_true",
                   help="apply the sharp spectral cutoff only to monotone q_v; "
                        "hydrometeor tracers remain unfiltered.")
    p.add_argument("--print-every", type=int, default=500)
    p.add_argument("--record-frames", type=int, default=12)
    p.add_argument("--emit-suite-artifact", type=Path, default=None,
                   help="write the moist LESReferenceArtifact (bridge format) for the "
                        "SCM-tuning suite to this path: per-frame statistics on the "
                        "--record-frames cadence, the realised surface series, and the "
                        "column budgets (printed). Requires --record-frames > 0.")
    p.add_argument("--case-label", type=str, default="bomex_cu")
    p.add_argument("--output", type=Path, default=Path("results/les_bomex"))
    add_checkpoint_args(p)
    # RICO imports build and make_forcing_fn with its own argument parser.
    p.set_defaults(sam_bomex_deck=True)
    args = p.parse_args()
    if args.kessler_saturation_sharpness is not None and (
            args.microphysics != "kessler" or args.lagrangian_sdm):
        p.error("--kessler-saturation-sharpness requires --microphysics kessler without --lagrangian-sdm")
    if args.sam_bomex_deck:
        if args.lagrangian_sdm:
            p.error("BOMEX does not support --lagrangian-sdm")
        if args.microphysics != "kessler":
            p.error("BOMEX requires --microphysics kessler")
    return args


def build(args, dtype):
    """Grid + reference column + IC + forcing profiles from the gSAM deck."""
    case = Path(args.case_dir)
    if not case.is_dir():
        # The BOMEX forcing (snd/lsf/sfc) is read from a gSAM CASES checkout that
        # is NOT bundled in this repo; the default path is a non-portable absolute
        # path. Fail early with actionable guidance instead of a deep
        # FileNotFoundError on the first read_sam_* call.
        sys.exit(
            f"[run_bomex_les] BOMEX case directory not found: {case}\n"
            f"  This case reads the gSAM CASES/BOMEX deck. Populate the "
            f"repo-local cache from a gSAM checkout:\n"
            f"    python scripts/data/fetch_les_forcing.py --only BOMEX\n"
            f"  or point at a checkout directly: LEGOESM_GSAM_ROOT=<root "
            f"containing CASES/>, or --case-dir <path/to/CASES/BOMEX>.\n"
            f"  (Same applies to the sibling rico/dycoms/gate/lba LES drivers.)"
        )
    sam_bomex_deck = getattr(args, "sam_bomex_deck", False)
    if sam_bomex_deck:
        snd_days, soundings = read_sam_snd_series(case / "snd")
        snd = soundings[0]
    else:
        snd = read_sam_snd(case / "snd")
    lsf = read_sam_lsf(case / "lsf")
    sfc0 = surface_at_day(read_sam_sfc(case / "sfc"), day=0.0)

    cfg = sl.SpectralLESConfig(
        nx=args.nx, ny=args.ny, nz=args.nz, Lx=args.Lx, Ly=args.Ly, Lz=args.Lz,
        z0=args.z0, dealias=True, c_s=args.cs,
        smagorinsky_dynamic=args.dynamic, sgs_model=args.sgs_model,
        time_scheme=args.time_scheme, nu_floor=args.nu_floor,
        buoyancy=True, theta_ref0=300.0, pr_sgs=1.0,
        sgs_buoyancy=args.sgs_buoyancy,
        w_hyperdiff_coeff=args.w_hyperdiff,
        div_damping_coeff=args.div_damping,
        theta_hyperdiff_coeff=args.theta_hyperdiff,
        moist=True, n_tracers=args.n_tracers, monotone_scalars=True,
        scalar_advection=args.scalar_advection,
        filter_monotone_qv=args.filter_monotone_qv,
        filter_monotone_scalars=args.filter_monotone_scalars,
        fixed_surface_stress=(sl.FixedSurfaceStress(tau0=sfc0["tau"], wind_floor_sharpness=100.0)
                              if sam_bomex_deck else None))
    g = sl.make_grid(cfg, dtype=dtype)

    z_c = np.asarray(g.z_c)
    z_snd = np.asarray(snd.z)
    th_prof = np.interp(z_c, z_snd, np.asarray(snd.theta))
    qv_prof = np.interp(z_c, z_snd, np.asarray(snd.q_v))   # already kg/kg
    u_prof = np.interp(z_c, z_snd, np.asarray(snd.u))
    v_prof = np.interp(z_c, z_snd, np.asarray(snd.v))
    # lsf (day-0 block): geostrophic wind + subsidence + tendencies on z_c.
    zl = np.asarray(lsf.z[0]); order = np.argsort(zl)
    z_lsf = zl[order]
    w_table = z_lsf, np.asarray(lsf.w_ls[0])[order]

    def interp(f):
        values = np.asarray(f[0])[order]
        if sam_bomex_deck:
            return sam_les_setup.interp_lsf_tendency(z_c, z_lsf, values, left=0.0)
        return np.interp(z_c, z_lsf, values, left=np.nan, right=0.0)
    # Keep the reference driver's endpoint clamp for the geostrophic winds.
    ug = np.interp(z_c, zl[order], np.asarray(lsf.u_ls[0])[order])
    vg = np.interp(z_c, zl[order], np.asarray(lsf.v_ls[0])[order])
    w_ls = np.nan_to_num(interp(lsf.w_ls))
    tls = np.nan_to_num(interp(lsf.T_ls))                   # dT/dt [K/s]
    qls = np.nan_to_num(interp(lsf.qv_ls))                  # dq_v/dt [1/s]

    p_sfc = float(snd.pres0) * 100.0
    ref = make_anelastic_reference(z_c, np.asarray(g.z_f), p_sfc,
                                   th_prof, qv_prof, dtype=dtype)

    ny, nx, nz = args.ny, args.nx, args.nz
    shape = (ny, nx, nz)
    th3 = jnp.broadcast_to(jnp.asarray(th_prof, dtype), shape)
    u3 = jnp.broadcast_to(jnp.asarray(u_prof, dtype), shape)
    v3 = jnp.broadcast_to(jnp.asarray(v_prof, dtype), shape)
    q_v = jnp.asarray(qv_prof, dtype)
    if sam_bomex_deck:
        # SAM setperturb.f90 case(5): temperature and vapour share the draw.
        draw = jnp.where(g.z_c <= 1600.0, sam_les_setup.sam_uniform_noise(shape, dtype), 0.0)
        th3 = th3 + 0.1 * draw / ref.exner_c
        q_v = q_v + 0.025e-3 * draw
    else:
        # Historical setup for callers such as RICO.
        seed = (jnp.asarray(z_c) < 600.0).astype(dtype)
        th3 = th3 + 0.1 * jax.random.normal(jax.random.PRNGKey(0), shape, dtype) * seed
        u3 = u3 + 0.1 * jax.random.normal(jax.random.PRNGKey(1), shape, dtype) * seed
        v3 = v3 + 0.1 * jax.random.normal(jax.random.PRNGKey(2), shape, dtype) * seed
    w3 = jnp.zeros((ny, nx, nz + 1), dtype)
    u3, v3, w3 = sl.project(u3, v3, w3, dt=args.dt, g=g)
    tr = jnp.zeros((*shape, args.n_tracers), dtype)
    tr = tr.at[..., 0].set(q_v)
    st = sl.SpectralLESState(
        u=u3, v=v3, w=w3, rhs_u_prev=jnp.zeros_like(u3),
        rhs_v_prev=jnp.zeros_like(v3), rhs_w_prev=jnp.zeros_like(w3),
        theta=th3, rhs_theta_prev=jnp.zeros_like(th3),
        tracers=tr, rhs_tracers_prev=jnp.zeros_like(tr))

    # Kinematic surface fluxes from the sfc deck (constant; SFC_FLX_FXD):
    #   θ-flux = SHF/(ρ_sfc·c_pd·Π_sfc),  q_v-flux = LHF/(ρ_sfc·L_v).
    rho_sfc = float(ref.rho_c[0]); exn_sfc = float(ref.exner_c[0])
    th_flux = sfc0["shf"] / (rho_sfc * constants.c_pd * exn_sfc)
    qv_flux = sfc0["lhf"] / (rho_sfc * constants.L_v)
    forc = dict(ug=jnp.asarray(ug, dtype), vg=jnp.asarray(vg, dtype),
                w_ls=jnp.asarray(w_ls, dtype),
                tls=jnp.asarray(tls, dtype), qls=jnp.asarray(qls, dtype),
                th_flux=th_flux, qv_flux=qv_flux, sfc=sfc0, p_sfc=p_sfc)
    if sam_bomex_deck:
        forc["sam_bomex_deck"] = True
        forc["upper_boundary_sounding"] = sam_les_setup.upper_boundary_sounding(
            snd_days, soundings, g.z_c, ref.exner_c, dtype)
        forc["lsf_w_table"] = w_table
    return g, st, ref, forc, th_prof


def _sgs_label(args):
    """The LES SGS closure that actually ran: LASD dynamic (``--dynamic``, default on)
    overrides the static ``--sgs-model``."""
    return "lasd" if getattr(args, "dynamic", False) else args.sgs_model


def _les_setup(args, g, dt0, micro_cfg, ref, p_sfc, *, lsf_w_table=None,
               upper_sounding=None):
    """Provenance record of a moist reference run, incl. the microphysics scheme
    and its coefficients (the SCM arm rebuilds the same scheme from it)."""
    code_commit = git_provenance(constants.__file__).commit
    if not code_commit:
        raise SystemExit("cannot determine the git commit of the imported legoesm package")
    setup = {
        "code_commit": code_commit,
        "microphysics": microphysics_record(micro_cfg),
        "reference_pressure": {
            "p_c_Pa": np.asarray(ref.p_c).tolist(),
            "p_f_Pa": np.asarray(ref.p_f).tolist(),
            "rho_c_kg_m3": np.asarray(ref.rho_c).tolist(),
            "p_sfc_Pa": float(p_sfc),
            "method": (
                "The fixed-in-time hydrostatic reference integrates dPi/dz = "
                "-g/(c_pd*theta_v) from the surface by the layer midpoint rule, "
                "with theta_v = theta_in*(1 + (1/epsilon - 1)*q_in) using the "
                "BOMEX sounding theta for theta_in and q_v for q_in, without "
                "condensate loading, and uses p = p_ref*Pi**(1/kappa) and "
                "rho = p/(R_d*T_v) with T_v = theta_v*Pi."
            ),
        },
        "grid": f"{g.cfg.nx}x{g.cfg.ny}x{g.cfg.nz}",
        "domain_m": [g.cfg.Lx, g.cfg.Ly, g.cfg.Lz],
        "dt_s": float(dt0),
        "hours": float(args.hours),
        "sgs": _sgs_label(args),
        "sgs_buoyancy": bool(g.cfg.sgs_buoyancy),
        "nu_floor_m2_s": float(g.cfg.nu_floor),
        "pr_sgs": float(g.cfg.pr_sgs),
        "scalar_advection": g.cfg.scalar_advection,
        "sfc_flux_drag": g.cfg.sfc_flux_drag,
        "z0_m": float(g.cfg.z0),
        "positive_mode": args.positive_mode,
        "micro_every": int(args.micro_every),
        "subsidence_species": ["q_v"],
        # controls that change the applied microphysics tendencies: the increment
        # is dt·micro_every/micro_substeps per substep, but the scheme's own
        # timestep (limiters, relaxation) is that times micro_relax_factor
        "micro_substeps": int(args.micro_substeps),
        "micro_order": args.micro_order,
        "micro_relax_factor": float(args.micro_relax_factor),
        "micro_scheme_dt_s": float(dt0 * args.micro_every / args.micro_substeps
                                   * args.micro_relax_factor),
        "deck_record_version": sam_les_setup.DECK_RECORD_VERSION,
        "longwave": None,
    }
    fixed = g.cfg.fixed_surface_stress
    setup["upper_boundary_nudging"] = sam_les_setup.upper_boundary_record(g, upper_sounding)
    if fixed is not None:
        setup.update({
            "subsidence_species": list(sam_les_setup.WATER_SPECIES[:g.cfg.n_tracers]),
            "subsidence": sam_les_setup.subsidence_record(lsf_w_table, g.cfg.n_tracers),
            "sponge": sam_les_setup.SPONGE_SETUP,
            "initial_noise": {
                "rule": "SAM setperturb.f90 case(5)",
                "seed": 0, "draw": "1-2*uniform(0,1) for z <= 1600 m",
                "theta_increment": "0.1 K * draw / Exner",
                "q_v_increment": "0.025e-3 kg/kg * same draw",
            },
            "surface_stress": {
                "law": "sam_sfc_tau_fxd",
                "tau0_m2_s2": fixed.tau0,
                "wind_floor_m_s": 1.0,
                "wind_floor_sharpness": fixed.wind_floor_sharpness,
            },
            "precipitation_on": False,
        })
    return setup


def make_forcing_fn(g, ref, forc, dtype, *, project_momentum=False):
    """Apply the SAM subsidence and the prescribed lsf heat and vapour tendencies."""
    exner = jnp.asarray(ref.exner_c, dtype)
    w_ls, tls, qls = forc["w_ls"], forc["tls"], forc["qls"]
    dth_dt_T = tls / exner

    if not forc.get("sam_bomex_deck", False):
        def ddz_up(f):
            d = (f[..., 1:] - f[..., :-1]) / g.dz
            return jnp.concatenate([d, jnp.zeros_like(d[..., :1])], axis=-1)

        def forcing(state, dt):
            th, tr = state.theta, state.tracers
            th = th + dt * (-w_ls * ddz_up(th) + dth_dt_T)
            qv = tr[..., 0] + dt * (-w_ls * ddz_up(tr[..., 0]) + qls)
            return state._replace(theta=th, tracers=tr.at[..., 0].set(qv))

        return forcing

    def forcing(state, dt):
        state = sam_les_setup.sam_subsidence_step(state, dt, w_ls, g.dz, exner)
        if project_momentum:
            # A local momentum update can leave a divergent field. The pre
            # split must restore continuity before the first dycore RHS.
            u, v, w = sl.project(state.u, state.v, state.w, dt=dt, g=g)
            state = state._replace(u=u, v=v, w=w)
        return state._replace(theta=state.theta + dt * dth_dt_T,
                              tracers=state.tracers.at[..., 0].add(dt * qls))

    return forcing


def moist_profiles(st, g, ref):
    """Planar-mean moist profiles + cloud diagnostics."""
    th = np.asarray(st.theta); tr = np.asarray(st.tracers)
    qv, qc, qr = tr[..., 0], tr[..., 1], tr[..., 2]
    rho = np.asarray(ref.rho_c)
    cf_z = (qc > 1.0e-5).mean(axis=(0, 1))                  # cloud frac (z)
    cc_proj = float(np.any(qc > 1.0e-5, axis=-1).mean())    # projected cover
    lwp = float((qc * rho[None, None, :]).sum(-1).mean() * g.dz) * 1e3  # g/m²
    return dict(theta=th.mean((0, 1)), qv=qv.mean((0, 1)), qc=qc.mean((0, 1)),
                qr=qr.mean((0, 1)), cloud_frac=cf_z, cloud_cover=cc_proj,
                lwp=lwp)


def run_lagrangian_sdm(args, dtype, g, st, ref, forc):
    """Run BOMEX with the opt-in persistent Lagrangian SDM coupling."""
    if args.n_tracers < 3:
        raise ValueError("--lagrangian-sdm needs --n-tracers >= 3")
    n_cells = g.cfg.nx * g.cfg.ny * g.cfg.nz
    if args.n_sd is None:
        if args.sdm_sd_per_cell < 1:
            raise ValueError("--sdm-sd-per-cell must be >= 1")
        n_sd = int(args.sdm_sd_per_cell) * n_cells
    else:
        if args.n_sd < 1:
            raise ValueError("--n-sd must be >= 1")
        n_sd = int(args.n_sd)

    dt0 = (select_dt(g.dx, max_wind_safe=args.max_wind, cfl_safe=args.cfl,
                     dt_cap=args.dt_max) if args.adaptive_dt
           else float(args.dt))
    dry_r = max(float(args.sdm_dry_radius), 0.0)
    if args.sdm_aerosol_spectrum == "lognormal":
        if args.sdm_wet_radius_factor < 1.0:
            raise ValueError("--sdm-wet-radius-factor must be >= 1")
        if args.sdm_dry_radius_min <= 0.0:
            raise ValueError("--sdm-dry-radius-min must be > 0")
        if args.sdm_dry_radius_max <= args.sdm_dry_radius_min:
            raise ValueError("--sdm-dry-radius-max must be > --sdm-dry-radius-min")
        k_init, k_aero = jax.random.split(jax.random.PRNGKey(args.sdm_seed))
        dry_radii = sample_lognormal_radius(
            k_aero, n_sd, dry_r, float(args.sdm_aerosol_geom_std),
            r_min=float(args.sdm_dry_radius_min),
            r_max=float(args.sdm_dry_radius_max),
            dtype=dtype)
        solute_mass = (
            4.0 / 3.0 * jnp.pi * float(args.sdm_solute_density) * dry_radii ** 3)
        initial_radius = float(args.sdm_wet_radius_factor) * dry_radii
    elif args.sdm_aerosol_spectrum == "monodisperse":
        k_init = jax.random.PRNGKey(args.sdm_seed)
        solute_mass = (
            4.0 / 3.0 * np.pi * float(args.sdm_solute_density) * dry_r ** 3)
        initial_radius = args.sdm_radius
    else:  # pragma: no cover - argparse choices guard this path.
        raise ValueError(
            f"unknown --sdm-aerosol-spectrum {args.sdm_aerosol_spectrum!r}")
    sdm_cfg = SDMConfig(
        n_substeps_condensation=max(1, int(args.micro_substeps)),
        # The Köhler diffusional-growth ODE is STIFF at LES dt; explicit rk4 with
        # few substeps overshoots catastrophically (codex 2026-06-13: a 1 µm
        # droplet grew to 670 µm in 1 s at S=0.8 → LWP 853 g/m² runaway). Use the
        # unconditionally-stable implicit backward-Euler integrator for the
        # Lagrangian driver (overridable via --condensation-integrator).
        condensation_integrator=args.condensation_integrator,
        collision_mode=args.collision_mode,
        cdnc=float(args.sdm_cdnc),
        lagrangian_diagnostic_assignment=args.sdm_diagnostic_assignment,
    )
    sdm = initialize_lagrangian_sdm(
        k_init, g, n_sd=n_sd,
        number_concentration=args.sdm_cdnc, radius=initial_radius,
        solute_mass=solute_mass, dtype=dtype,
        spatial_sampling=args.sdm_init_sampling)
    q_c0, q_r0 = diagnose_liquid_mixing_ratios(
        sdm, g, ref.rho_c, sdm_cfg.r_rain, r_cloud=sdm_cfg.r_cloud,
        assignment=sdm_cfg.lagrangian_diagnostic_assignment)
    st = st._replace(tracers=set_diagnostic_liquid_tracers(st.tracers, q_c0, q_r0))
    del solute_mass, initial_radius, q_c0, q_r0
    if args.sdm_aerosol_spectrum == "lognormal":
        del dry_radii

    forcing = make_forcing_fn(g, ref, forc, dtype, project_momentum=args.micro_order == "pre")
    lag_step = make_lagrangian_sdm_les_step(
        g, ref, sdm_cfg, u_geo=(forc["ug"], forc["vg"]), f_cor=_FCOR,
        sfc_theta_flux=forc["th_flux"], sfc_qv_flux=forc["qv_flux"],
        do_condensation=True, do_coalescence=True)

    rate_c, rate_f = sam_les_setup.sam_sponge_rates(g.z_c)

    def step_raw(state, sdm_state, dt, first=False):
        if args.micro_order == "pre":
            state = forcing(state, dt)
        state, sdm_state, us, diag = lag_step(
            state, sdm_state, dt, first=first)
        if args.micro_order == "post":
            state = forcing(state, dt)
        state = sam_les_setup.sponge_step(state, dt, g, dt * rate_c, dt * rate_f)
        return state, sdm_state, us, diag

    step = partial(jax.jit, static_argnames=("first",))(step_raw)

    T = args.hours * 3600.0
    n_steps = int(np.ceil(T / dt0 - 1.0e-12))
    print(f"[BOMEX LES Lagrangian-SDM] {args.nx}x{args.ny}x{args.nz} "
          f"dx={g.dx:.0f} dz={g.dz:.0f} dt={dt0:.2f}s {args.time_scheme} "
          f"sgs={'LASD' if args.dynamic else args.sgs_model} "
          f"n_sd={n_sd} ({n_sd / n_cells:.1f}/cell) "
          f"init={args.sdm_init_sampling} deposit={args.sdm_diagnostic_assignment} "
          f"collision={args.collision_mode} "
          f"dtype={dtype.__name__}")
    print(f"  sfc: SHF={forc['sfc']['shf']:.1f} LHF={forc['sfc']['lhf']:.1f} "
          f"W/m²; CDNC={args.sdm_cdnc:.2e} m^-3, "
          f"aerosol={args.sdm_aerosol_spectrum}, "
          f"r_dry={dry_r:.2e} m, "
          f"gstd={args.sdm_aerosol_geom_std:.2f}, "
          f"wet_factor={args.sdm_wet_radius_factor:.2f}; "
          f"{n_steps} steps")

    rec = args.record_frames > 0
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
                rho_z=np.asarray(ref.rho_c),
                qr3=np.asarray(st.tracers[..., 2]),
                surface_precip=np.asarray(sdm.surface_precip))
            frame += 1
            _last_rec_h[0] = t_hours

    x0 = np.asarray(sdm.x)
    y0 = np.asarray(sdm.y)
    z0p = np.asarray(sdm.z)
    water0 = float(total_water_mass(sdm, st.tracers, g, ref.rho_c))
    dt = jnp.asarray(dt0, dtype)
    run_segment = make_lagrangian_sdm_step_segment(
        step_raw, segment_steps=args.sdm_segment_steps, donate_args=True)
    if rec:
        _save(0.0)
    t = 0.0
    i = 0
    rec_interval = T / args.record_frames if rec else np.inf
    next_rec = rec_interval

    def _ceil_step(t_seconds):
        return int(np.ceil(t_seconds / dt0 - 1.0e-12))

    next_rec_step = _ceil_step(next_rec) if rec else n_steps + 1
    next_print_step = args.print_every
    zero = jnp.asarray(0.0, dtype)
    diag_acc = LagrangianSDMSegmentDiagnostics(
        max_abs_total_water_error=zero,
        total_water_error=zero,
        n_active=zero,
        u_star=zero,
    )

    def _print_progress():
        mw = float(jnp.max(jnp.abs(st.w)))
        if not np.isfinite(mw) or mw > 1e3:
            print(f"[BLOWUP] step {i} max|w|={mw}")
            return 1
        d = moist_profiles(st, g, ref)
        precip = float(jnp.mean(sdm.surface_precip))
        print(f"{i:7d} {t/3600.0:5.2f}h max|w|={mw:5.2f} "
              f"cc={d['cloud_cover']:.3f} LWP={d['lwp']:6.2f} g/m² "
              f"qc_max={float(jnp.max(st.tracers[..., 1])):.2e} "
              f"qr_max={float(jnp.max(st.tracers[..., 2])):.2e} "
              f"Psurf={precip:.3e} kg/m² "
              f"n_act={float(diag_acc.n_active):.0f} "
              f"sdm_dwater={float(diag_acc.total_water_error):.2e} "
              f"u*={float(diag_acc.u_star):.3f}", flush=True)
        return 0

    def _handle_events():
        nonlocal next_rec, next_rec_step, next_print_step
        if i == next_print_step:
            rc = _print_progress()
            if rc != 0:
                return rc
            next_print_step += args.print_every
        while rec and i >= next_rec_step and frame < args.record_frames:
            _save(t / 3600.0)
            next_rec += rec_interval
            next_rec_step = _ceil_step(next_rec)
        if rec and frame >= args.record_frames:
            next_rec_step = n_steps + 1
        return 0

    t0_wall = time.time()
    if n_steps > 0:
        st, sdm, us, diag = step(st, sdm, dt, first=True)
        diag_acc = update_lagrangian_sdm_segment_diagnostics(diag_acc, us, diag)
        del us, diag
        i = 1
        t = i * dt0
        rc = _handle_events()
        if rc != 0:
            return rc
    while i < n_steps:
        target_step = min(n_steps, next_print_step, next_rec_step)
        steps_to_event = target_step - i
        while steps_to_event > 0:
            chunk_steps = min(args.sdm_segment_steps, steps_to_event)
            st, sdm, diag_acc = run_segment(
                st, sdm, dt, jnp.asarray(chunk_steps, jnp.int32), diag_acc)
            jax.block_until_ready(diag_acc.total_water_error)
            i += chunk_steps
            t = i * dt0
            steps_to_event = target_step - i
        rc = _handle_events()
        if rc != 0:
            return rc
    wall = time.time() - t0_wall
    rate = i / wall if wall > 0.0 else np.inf
    print(f"[DONE-LAGRANGIAN-SDM] wall={wall:.0f}s  {rate:.1f} steps/s")
    max_sdm_water_error = float(diag_acc.max_abs_total_water_error)
    # ALWAYS record the terminal state. The initial-state frame consumes one
    # slot of --record-frames, so the in-loop cadence stops one step short of
    # t = T and the old `frame < record_frames` guard was already exhausted
    # here -- every reference silently ended one cadence step early (measured:
    # --record-frames 3 over 0.25 h gave t = 0, 0.083, 0.167 h, never 0.25).
    # Guarded on the time, not the count, so it cannot emit a duplicate frame.
    if rec and (_last_rec_h[0] is None or t / 3600.0 > _last_rec_h[0] + 1.0e-9):
        _save(t / 3600.0)
    d = moist_profiles(st, g, ref)
    water1 = float(total_water_mass(sdm, st.tracers, g, ref.rho_c))
    dxp = (np.asarray(sdm.x) - x0 + 0.5 * args.Lx) % args.Lx - 0.5 * args.Lx
    dyp = (np.asarray(sdm.y) - y0 + 0.5 * args.Ly) % args.Ly - 0.5 * args.Ly
    dzp = np.asarray(sdm.z) - z0p
    mean_disp = float(np.sqrt(np.mean(dxp * dxp + dyp * dyp + dzp * dzp)))
    np.savez(args.output / "bomex_lagrangian_sdm_final.npz", z=zc_np, **{
        k: v for k, v in d.items() if isinstance(v, np.ndarray)},
        cloud_cover=d["cloud_cover"], lwp=d["lwp"],
        surface_precip=np.asarray(sdm.surface_precip),
        water_initial=water0, water_final=water1,
        max_sdm_water_error=max_sdm_water_error,
        mean_particle_displacement=mean_disp,
        n_sd=n_sd,
        sd_per_cell=n_sd / n_cells,
        aerosol_spectrum=args.sdm_aerosol_spectrum,
        dry_radius_median=dry_r,
        aerosol_geom_std=float(args.sdm_aerosol_geom_std),
        wet_radius_factor=float(args.sdm_wet_radius_factor),
        n_active=float(jnp.sum(sdm.droplets.active)))
    print(f"  FINAL: cloud cover={d['cloud_cover']:.3f}, "
          f"LWP={d['lwp']:.2f} g/m², "
          f"surface precip={float(jnp.mean(sdm.surface_precip)):.3e} kg/m², "
          f"max SDM water error={max_sdm_water_error:.3e} kg, "
          f"mean particle displacement={mean_disp:.3e} m")
    print(f"  profiles -> {args.output}/bomex_lagrangian_sdm_final.npz")
    if rec:
        plot_cmd = [
            sys.executable, "scripts/plot/plot_les_diagnostics.py",
            str(args.output),
        ]
        plot = subprocess.run(plot_cmd, check=False)
        if plot.returncode != 0:
            print(f"[WARN] plot command failed with rc={plot.returncode}: "
                  f"{' '.join(plot_cmd)}")
        else:
            print(f"  plots -> {args.output}")
    return 0


def main():
    args = parse_args()
    if args.micro_substeps < 1:
        raise ValueError("--micro-substeps must be >= 1")
    if args.micro_relax_factor <= 0.0:
        raise ValueError("--micro-relax-factor must be > 0")
    if args.print_every < 1:
        raise ValueError("--print-every must be >= 1")
    if args.sdm_segment_steps < 1:
        raise ValueError("--sdm-segment-steps must be >= 1")
    if args.wall_limit_s is not None and args.checkpoint is None:
        raise SystemExit("--wall-limit-s needs --checkpoint (somewhere to stop to)")
    if args.checkpoint is not None and args.lagrangian_sdm:
        raise SystemExit("--checkpoint is wired for the Eulerian path only")
    dtype = jnp.float32 if args.f32 else jnp.float64
    args.output.mkdir(parents=True, exist_ok=True)
    g, st, ref, forc, th_prof = build(args, dtype)
    if args.lagrangian_sdm:
        if args.emit_suite_artifact is not None:
            raise SystemExit("--emit-suite-artifact is wired for the Eulerian "
                             "microphysics path only, not --lagrangian-sdm")
        return run_lagrangian_sdm(args, dtype, g, st, ref, forc)
    if args.microphysics == "kessler":
        kessler = KesslerConfig(autoconversion_rate=0.0)
        if args.kessler_saturation_sharpness is not None:
            kessler = kessler._replace(saturation_sharpness=args.kessler_saturation_sharpness)
        micro_cfg = MicrophysicsConfig(scheme="kessler", kessler=kessler)
    elif args.microphysics == "morrison":
        micro_cfg = MicrophysicsConfig(
            scheme="morrison", morrison=MorrisonConfig(morrison_flavor="sam"))
    elif args.microphysics == "sdm":
        # Enable the reconstructed box-SDM collision-coalescence (cloud→rain) —
        # not just condensation. Per-step reconstruction box-SDM (NOT advected
        # Lagrangian; no sedimentation, so surface precip stays 0). Needs ≥8
        # tracer slots for q_r/N_r (the driver default n_tracers=9 covers it).
        micro_cfg = MicrophysicsConfig(scheme="sdm", sdm=SDMConfig(
            column_do_coalescence=True, column_n_sd=64, column_seed=0))
    else:
        micro_cfg = MicrophysicsConfig(scheme=args.microphysics)
    dt0 = (select_dt(g.dx, max_wind_safe=args.max_wind, cfl_safe=args.cfl,
                     dt_cap=args.dt_max) if args.adaptive_dt
           else float(args.dt))
    micro_dt = (
        dt0 * args.micro_every / args.micro_substeps
        * args.micro_relax_factor)
    micro = make_les_microphysics_fn(micro_cfg, ref, g.dz, micro_dt)
    forcing = make_forcing_fn(g, ref, forc, dtype, project_momentum=args.micro_order == "pre")
    rho_c = jnp.asarray(ref.rho_c, dtype)            # for conserving positivity

    rate_c, rate_f = sam_les_setup.sam_sponge_rates(g.z_c)

    exner_c = jnp.asarray(ref.exner_c, dtype)
    upper_sounding = forc.get("upper_boundary_sounding")

    def _positive(tr, th):
        if args.positive_mode == "clip":
            q = jnp.clip(tr[..., :6], 0.0, None)
            numbers = jnp.clip(tr[..., 6:], 0.0, None)
            created = jnp.sum(jnp.clip(-tr[..., :6], 0.0, None)
                              * rho_c[None, None, :, None] * g.dz)
            return jnp.concatenate([q, numbers], axis=-1), th, created
        return conserving_positive(tr, th, rho_c, exner_c, g.dz)

    emit = args.emit_suite_artifact is not None
    zcol = jnp.zeros(6, dtype)

    def _cols(state):
        return column_contents(state, g, ref) if emit else zcol

    def _apply_micro(state, dt):
        """Microphysics (+ positivity) over one micro interval. Also returns the
        exact column changes it made (micro, positivity; zero unless emitting)
        and the domain-mean surface precipitation it removed [kg/m²]."""
        created_tot = jnp.asarray(0.0, state.theta.dtype)
        d_micro = d_pos = zcol
        precip = jnp.asarray(0.0, state.theta.dtype)
        dt_sub = dt * args.micro_every / args.micro_substeps
        for _ in range(args.micro_substeps):
            c0 = _cols(state)
            dth, dtr, pr = micro(state.theta, state.tracers)
            tr = state.tracers + dt_sub * dtr
            state = state._replace(theta=state.theta + dt_sub * dth, tracers=tr)
            c1 = _cols(state)
            # MASS-CONSERVING positivity (NOT a plain clip): the non-monotone
            # spectral scalar transport undershoots at the moisture inversion;
            # a plain clip would convert those undershoots into spurious water
            # and drive runaway whole-column condensation. Borrow instead.
            tr, th, created = _positive(state.tracers, state.theta)
            state = state._replace(tracers=tr, theta=th)
            d_micro = d_micro + (c1 - c0)
            d_pos = d_pos + (_cols(state) - c1)
            precip = precip + dt_sub * jnp.mean(pr)
            created_tot = created_tot + created
        return state, created_tot, d_micro, d_pos, precip

    def _forcing(state, dt):
        c0 = _cols(state)
        state = forcing(state, dt)
        return state, _cols(state) - c0

    @partial(jax.jit, static_argnames=("first", "do_micro"))
    def step(state, dt, time_s, first=False, do_micro=True):
        created = jnp.asarray(0.0, state.theta.dtype)
        d_ls = d_micro = d_pos = zcol
        precip = jnp.asarray(0.0, state.theta.dtype)
        if args.micro_order == "pre":
            state, d_ls = _forcing(state, dt)
            if do_micro:
                state, created, d_micro, d_pos, precip = _apply_micro(state, dt)
        out = sl.step(state, g=g, dt=dt,
                      u_geo=(forc["ug"], forc["vg"]), f_cor=_FCOR,
                      first=first, force=(0.0, 0.0),
                      sfc_theta_flux=forc["th_flux"],
                      sfc_qv_flux=forc["qv_flux"], return_budget=emit)
        state, us = out[0], out[1]
        if args.micro_order == "post":
            state, d_ls = _forcing(state, dt)
        if upper_sounding is not None:
            # SAM main.f90:239–249: after advection/SGS, before the next
            # microphysics call. With pre splitting, that call is next step.
            before_nudging = _cols(state)
            state = sam_les_setup.sam_upper_boundary_step(
                state, dt, time_s, exner_c, upper_sounding, day0=180.0)  # BOMEX prm
            d_ls = d_ls + (_cols(state) - before_nudging)
        if args.micro_order == "post" and do_micro:
            state, created, d_micro, d_pos, precip = _apply_micro(state, dt)
        c0 = _cols(state)
        state = sam_les_setup.sponge_step(state, dt, g, dt * rate_c, dt * rate_f)
        budget = None
        if emit:
            dycore_budget = sam_les_setup.record_subsidence_momentum(out[2], d_ls)
            budget = moist_step_budget(dycore_budget, ls=d_ls, micro=d_micro, positivity=d_pos,
                                       sponge=_cols(state) - c0, precip_mass=precip)
        return state, us, created, budget, precip

    T = args.hours * 3600.0
    n_steps = int(round(T / dt0))
    print(f"[BOMEX LES] {args.nx}x{args.ny}x{args.nz} dx={g.dx:.0f} dz={g.dz:.0f}"
          f" dt={dt0:.2f}s {args.time_scheme} "
          f"sgs={'LASD' if args.dynamic else args.sgs_model} "
          f"micro={micro.scheme_name} f={_FCOR:.2e} dtype={dtype.__name__}")
    print(f"  sfc: SHF={forc['sfc']['shf']:.1f} LHF={forc['sfc']['lhf']:.1f} "
          f"W/m² (θ-flux={forc['th_flux']:.5f} K·m/s, "
          f"q-flux={forc['qv_flux']:.2e} m/s), {n_steps} steps")

    rec = args.record_frames > 0
    if emit and not rec:
        raise SystemExit("--emit-suite-artifact needs --record-frames > 0")
    emitter = (MoistRunEmitter(g, ref, (forc["ug"], forc["vg"]), _FCOR)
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
                rho_z=np.asarray(ref.rho_c),
                qr3=np.asarray(st.tracers[..., 2]))
            if emitter is not None:
                emitter.record(t_hours * 3600.0, st, forc["th_flux"], forc["qv_flux"],
                               precip_rate[0])
            frame += 1
            _last_rec_h[0] = t_hours

    dt = jnp.asarray(dt0, dtype)
    fp = (checkpoint_fingerprint(args, (st, forc, ref), __file__,
                                 les_record.__file__, sam_les_setup.__file__)
          if args.checkpoint is not None else None)
    resumed = (load_checkpoint(args.checkpoint, fp)
               if fp is not None and args.checkpoint.exists() else None)
    if resumed is None:
        if emitter is not None:
            emitter.start(st)
        if rec:
            _save(0.0)                   # the INITIAL state (codex (f))
    t = 0.0; i = 0
    created_tot = 0.0
    # Trailing time-mean of the cloud metrics over the quasi-steady 2nd half.
    # Instantaneous cloud cover / LWP of intermittent (cumulus) cloud fields
    # fluctuate strongly — a single end-of-run snapshot can land in a transient
    # trough and read ~0 even when the mean cloudiness is healthy (RICO spin-up
    # pulse; verified). GCSS intercomparisons report TIME-MEANS. Sampled at the
    # print cadence for t > 0.5·T; use a smaller --print-every for a denser mean.
    cc_sum = lwp_sum = 0.0; n_cavg = 0
    t_cavg0 = 0.5 * T
    next_rec = T / args.record_frames if rec else np.inf

    def _checkpoint():
        save_checkpoint(args.checkpoint, dict(
            st=st, t=t, i=i, created_tot=created_tot, cc_sum=cc_sum, lwp_sum=lwp_sum,
            n_cavg=n_cavg, next_rec=next_rec, frame=frame if rec else 0,
            last_rec_h=_last_rec_h[0] if rec else None, precip_rate=precip_rate[0],
            emitter=emitter.state_dict() if emitter is not None else None), fp)

    if resumed is not None:
        st = restore_state(resumed["st"])
        t, i = float(resumed["t"]), int(resumed["i"])
        created_tot = float(resumed["created_tot"])
        cc_sum, lwp_sum = float(resumed["cc_sum"]), float(resumed["lwp_sum"])
        n_cavg, next_rec = int(resumed["n_cavg"]), float(resumed["next_rec"])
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
        # micro fires on every micro_every-th step, never on a partial first
        # increment (codex (f): uniform cadence from step 1).
        do_micro = (i + 1) % args.micro_every == 0
        st, us, created, budget, precip = step(st, dt, t + dt0, first=(i == 0),
                                               do_micro=do_micro)
        created_tot += float(created)
        if emitter is not None:
            emitter.add(budget)
            if do_micro:            # device scalar; read on the host only at frames
                precip_rate[0] = precip / (dt0 * args.micro_every)
        t += dt0; i += 1
        if i % args.print_every == 0:
            mw = float(jnp.max(jnp.abs(st.w)))
            if not np.isfinite(mw) or mw > 1e3:
                print(f"[BLOWUP] step {i} max|w|={mw}"); return 1
            d = moist_profiles(st, g, ref)
            print(f"{i:7d} {t/3600.0:5.2f}h max|w|={mw:5.2f} "
                  f"cc={d['cloud_cover']:.3f} LWP={d['lwp']:6.2f} g/m² "
                  f"qc_max={float(jnp.max(st.tracers[..., 1])):.2e} "
                  f"u*={float(us):.3f} clip_q={created_tot:.2e}", flush=True)
            if t >= t_cavg0:
                cc_sum += float(d["cloud_cover"]); lwp_sum += float(d["lwp"]); n_cavg += 1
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
    d = moist_profiles(st, g, ref)
    cc_avg = cc_sum / n_cavg if n_cavg else float(d["cloud_cover"])
    lwp_avg = lwp_sum / n_cavg if n_cavg else float(d["lwp"])
    np.savez(args.output / "bomex_les_final.npz", z=zc_np, **{
        k: v for k, v in d.items() if isinstance(v, np.ndarray)},
        cloud_cover=d["cloud_cover"], lwp=d["lwp"],
        cloud_cover_timemean=cc_avg, lwp_timemean=lwp_avg)
    print(f"  FINAL: cloud cover={d['cloud_cover']:.3f} inst / {cc_avg:.3f} "
          f"2nd-half-mean (ref 0.10-0.15), "
          f"LWP={d['lwp']:.2f} inst / {lwp_avg:.2f} mean g/m² (ref ~5-10), "
          f"qc_max={d['qc'].max():.2e}")
    print(f"  profiles -> {args.output}/bomex_les_final.npz")
    if emitter is not None:
        emitter.close_budgets(st)
        exner = np.asarray(ref.exner_c)
        art = emitter.artifact(
            case_name=args.case_label, sgs=_sgs_label(args), f_c=float(_FCOR),
            u_geo=np.asarray(forc["ug"], np.float64),
            v_geo=np.asarray(forc["vg"], np.float64),
            subsidence_w=np.asarray(forc["w_ls"], np.float64),
            # the θ tendency the LES applied (tls is SAM's absolute-T tendency, put
            # on θ through the reference Exner); the SCM reads theta_adv as dθ/dt
            theta_adv=np.asarray(forc["tls"], np.float64) / exner,
            qv_adv=np.asarray(forc["qls"], np.float64),
            les_setup=_les_setup(args, g, dt0, micro_cfg, ref, forc["p_sfc"],
                                 lsf_w_table=forc["lsf_w_table"], upper_sounding=upper_sounding))
        save_artifact(art, args.emit_suite_artifact)
        print(f"[emit-suite-artifact] {art.case_name}: {art.nt} frames, "
              f"{art.nz} levels, sgs={art.sgs} -> {args.emit_suite_artifact}")
    if args.checkpoint is not None and args.checkpoint.exists():
        args.checkpoint.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
