"""Strong/weak scaling bench for the lat-band SPMD lat-lon C-grid OCEAN step.

The ocean FULL-STEP twin of ``bench_atm_latlon_spmd_scaling.py`` (which this
mirrors flag-for-flag), closing the "no automated ocean full-step strong/weak
harness" gap: ``bench_ocean_mpi_scaling.py`` is the route-A (mpi4jax) phase-
split bench and ``bench_ocean_latlon_spmd_pcg.py`` times the barotropic PCG
KERNEL only — neither times the composed production step
(``make_sharded_ocean_step``: baroclinic + barotropic [implicit-CN
free-surface by default, split-explicit via ``--baro-solver``] + implicit
vmix + tracers) under the lat-band SPMD backend.

  strong: fixed (n_lat, n_lon, nlev), vary n_devices -> speedup = t(1)/t(n).
  weak:   n_lat = nlat_per_dev * n_devices (fixed per-device rows) -> ideal flat.

Device count is fixed at process start, so each n_devices runs as a SEPARATE
process (one sbatch step per count); this script benches ONE n_devices and
appends a JSON line. JAX_PLATFORMS=cpu with --xla_force_host_platform_device_count
gives virtual CPU devices (communication-overhead characterization, NOT a real
speedup); a real number needs one GPU per band. Run with JAX_ENABLE_X64=1 (the
ocean step's validated precision lane).

Multi-controller (route-B, ``--multicontroller``): identical contract to the
atm bench — every process calls ``jax.distributed.initialize`` BEFORE any
other JAX use, the ("lat",) mesh is built over the GLOBAL ``jax.devices()``,
and the existing ``make_sharded_ocean_step`` band-ppermute halo + psum
reductions (incl. the barotropic ``_global_sum_pair``) run unchanged across
processes (NCCL on GPU / gloo on CPU). NO mpi4jax is armed in this mode (the
documented mixed-stack deadlock hazard).

Launch (cluster, one process per GPU):
  srun -n 8 python bench_ocean_latlon_spmd_scaling.py --multicontroller \
      --n-devices 8 ...            # SLURM: coordinator auto-detected
  mpiexec -n 8 python ... --multicontroller --coordinator host0:9876
CPU smoke (single process, virtual devices):
  JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  JAX_ENABLE_X64=1 python scripts/bench/bench_ocean_latlon_spmd_scaling.py \
      --n-lat 48 --n-lon 96 --nlev 10 --n-devices 4 --steps 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# #1361 / PR #1376 codex High: JAX must NOT be imported at module load — the
# preflight has to be able to reject a config before anything touches the
# driver or queries devices. `jax` is bound by `_import_jax()`, which every
# function that uses it calls first (idempotent).
jax = None  # type: ignore[assignment]


def _import_jax():
    """Bind the module-level ``jax`` name. Idempotent."""
    global jax
    if jax is None:
        import jax as _jax
        jax = _jax

# Sibling-script import (ocean_invariants / conservation helpers reuse —
# same pattern as bench_ocean_mpi_scaling's own cross-script imports).
sys.path.insert(0, str(Path(__file__).parent))

# Shared self-describing scaling metadata (anti-fake-scaling audit): merged
# under rec["metadata"] so a virtual-CPU-device proxy, a gloo/TCP fabric run,
# or an f32 ablation is falsifiable from the JSONL row alone.  metadata.py
# imports JAX lazily, so this is safe before jax.distributed.initialize.
from metadata import (  # noqa: E402
    annotate_incomplete,
    calibrated_bound,
    comm_accounting,
    scaling_metadata,
    tidy_throughput_fields,
    wet_cell_metrics,
)

# SPMD full-step parity tolerances — the FLOATING-POINT RE-ASSOCIATION floor
# of the sharded split-explicit barotropic (ppermute/psum reduction-order
# change over the ~30-substep loop, pole-amplified), NOT a bug margin; a real
# missing-halo regression shows up at O(1e-3+) at the band cuts.  Values
# mirror the equivalence gate (tests/parallel/test_latlon_ocean_spmd_step.py,
# 3 steps: atol 2e-4); the floor grows with steps, hence the smoke cap.
SPMD_PARITY_TOLS = {  # precision -> (rtol, atol)
    "float64": (1.0e-3, 2.0e-4),
    "float32": (1.0e-2, 2.0e-3),
}
SPMD_PARITY_MAX_STEPS = 8


def build_model_and_state(n_lat, n_lon, nlev, seed=0, *,
                          wide_halo=False, wide_halo_chunk=0,
                          tripole=False, baro_solver="implicit_cn",
                          force_pcg=False, pcg_variant="standard",
                          pcg_fixed_iters=0, pcg_precond="jacobi",
                          cheb_degree=0, record_true_residual=False,
                          A_h_from_mesh=False):
    """Ocean model + gently perturbed rest state (flat 4000 m bottom).

    The perturbation (small u/v/eta/T noise on the rest stratification)
    exercises every term of the composed step — advection, Coriolis, PGF,
    the barotropic solve (implicit-CN by default; split-explicit when
    ``baro_solver="explicit_substep"``) and implicit vmix — instead of the
    trivial rest fixed point, mirroring the SPMD equivalence gate's IC
    recipe.
    """
    _import_jax()
    import jax.numpy as jnp
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    if tripole:
        # Synthetic tripole (ORCA fold): the sharded step's fold support
        # is gated by tests/parallel/test_latlon_ocean_spmd_tripole.py;
        # the wide-halo lever refuses folds at model construction.
        from legoesm.grids.tripole import create_synthetic_tripole

        grid = create_synthetic_tripole(n_lat=n_lat, n_lon=n_lon)
    else:
        grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
    z_coord = create_ocean_z_star(n_levels=nlev, H_max=4000.0)
    # Wide-halo lever (A/B): one fused wide lat-halo exchange per chunk of
    # barotropic substeps instead of ~4 ppermute pads per substep.  The wide
    # path's per-substep clamp is local by contract, so pin local clamping
    # in BOTH arms for a controlled comparison.
    # Production-matching solver (scaling audit, bottleneck 4): OMIP runs
    # implicit_cn (run_omip.py full preset); the config-dataclass default
    # is explicit_substep, so it MUST be set explicitly here or the bench
    # measures a non-production step.
    flat = {"barotropic_solver": baro_solver}
    if force_pcg:
        # Solver-matched strong ladders (codex 2026-07-24 finding 2): the
        # implicit-CN dispatch runs adaptive stock CG on a SINGLE device but
        # the fixed-iteration distributed PCG under SPMD/MPI — an nd=1
        # reference leg without this flag times a DIFFERENT solver than the
        # nd>1 legs. Forces the fixed-M PCG everywhere.
        if baro_solver != "implicit_cn":
            raise SystemExit(
                "--force-pcg only affects the implicit_cn barotropic solve; "
                "drop it for explicit_substep arms.")
        flat["barotropic_implicit_force_pcg"] = True
    if pcg_fixed_iters:
        # Each PCG iteration contributes DEPENDENT reduction batches, and
        # the campaign's mechanism finding (job 26458930) is that exposed
        # dependent sync — not bytes, not schedulable overlap — is what the
        # step pays above its roofline. Iteration count is therefore the
        # most direct sync-point lever available in config.
        if baro_solver != "implicit_cn":
            raise SystemExit(
                "--pcg-fixed-iters only affects the implicit_cn fixed-M PCG.")
        flat["barotropic_implicit_pcg_fixed_iters"] = int(pcg_fixed_iters)
    if pcg_variant != "standard":
        if baro_solver != "implicit_cn":
            raise SystemExit(
                "--pcg-variant only affects the implicit_cn fixed-M PCG; "
                "drop it for explicit_substep arms.")
        flat["barotropic_implicit_pcg_variant"] = pcg_variant
    if pcg_precond != "jacobi":
        if baro_solver != "implicit_cn":
            raise SystemExit(
                "--pcg-precond only affects the implicit_cn fixed-M PCG; "
                "drop it for explicit_substep arms.")
        flat["barotropic_implicit_preconditioner"] = pcg_precond
    if cheb_degree:
        if pcg_precond != "chebyshev":
            raise SystemExit("--cheb-degree needs --pcg-precond chebyshev.")
        if int(cheb_degree) < 1:
            raise SystemExit("--cheb-degree must be >= 1 (0 = scheme default).")
        flat["barotropic_chebyshev_degree"] = int(cheb_degree)
    if record_true_residual:
        if baro_solver != "implicit_cn":
            raise SystemExit(
                "--record-true-residual needs the implicit_cn solve.")
        flat["barotropic_implicit_record_true_residual"] = True
    if wide_halo:
        if baro_solver != "explicit_substep":
            raise SystemExit(
                "--wide-halo is a split-explicit barotropic lever; it "
                "requires --baro-solver explicit_substep (implicit_cn has "
                "no substep halo to widen).")
        flat.update(barotropic_wide_halo=True,
                    barotropic_wide_halo_chunk=int(wide_halo_chunk),
                    barotropic_local_subcycle_clamp=True)
    state = rest_state_latlon_cgrid_ocean(
        grid, z_coord, T_water_init_C=20.0, T_deep=2.0, S_uniform=35.0,
        H_max=4000.0)
    cfg = LatLonCGridOceanConfig.from_flat(**flat)
    if A_h_from_mesh:
        # Same derivation as run_omip / run_tripole_20yr: anchor viscosity
        # scaled by (narrowest wet cell / anchor spacing)^2.
        from legoesm.grids.tripole import DEFAULT_MIN_DX_M
        from legoesm.ocean.state import (
            resolution_scaled_lateral_viscosity, wet_min_spacing)
        lv = cfg.lateral_viscosity._replace(A_h=None)
        dx_min = wet_min_spacing(grid, np.asarray(state.land_mask.data),
                                 clamp_floor_m=DEFAULT_MIN_DX_M)
        cfg = cfg._replace(lateral_viscosity=lv._replace(
            A_h=resolution_scaled_lateral_viscosity(dx_min, lv),
            A_h_dx_m=dx_min))
    print(f"[config] lateral viscosity A_h={cfg.lateral_viscosity.A_h:.6g} "
          f"m2/s (mesh spacing {cfg.lateral_viscosity.A_h_dx_m:.1f} m; "
          f"0 = pinned)", flush=True)
    model = LatLonCGridOceanModel(grid, z_coord, cfg)
    rng = np.random.default_rng(seed)
    # Project the velocity noise through the face masks: v_mask zeroes the pole
    # WALL rows, so the nd=1 and nd>1 runs time the SAME initial state (the
    # nd>1 shard drops v[n_lat] and reconstructs it as the pole-wall zero — a
    # random value there would make strong-scaling ICs differ across device
    # counts; codex).
    u_mask = np.asarray(state.u_mask.data)[..., None]
    v_mask = np.asarray(state.v_mask.data)[..., None]
    u = 0.02 * rng.standard_normal((n_lat, n_lon + 1, nlev)) * u_mask
    v = 0.02 * rng.standard_normal((n_lat + 1, n_lon, nlev)) * v_mask
    eta = 0.005 * rng.standard_normal((n_lat, n_lon))
    temp = (5.0 + 15.0 * np.exp(np.linspace(0, -4, nlev))[None, None, :]
            + 0.05 * rng.standard_normal((n_lat, n_lon, nlev)))
    state = state._replace(
        u=state.u.replace(data=jnp.asarray(u)),
        v=state.v.replace(data=jnp.asarray(v)),
        eta=state.eta.replace(data=jnp.asarray(eta)),
        T=state.T.replace(data=jnp.asarray(temp)))
    return model, state


def _block(state):
    _import_jax()
    jax.block_until_ready([leaf for leaf in jax.tree.leaves(state)
                           if leaf is not None])


# Measured step-time ratio (zonal_line M80 + single_reduce) / (jacobi M200, standard),
# mean of forward+reverse passes in one allocation. Grid: tripole 3072x4352, 75 levels,
# mesh-scaled A_h, dt 600 s, strong scaling. Jobs 28880268 (8-32 GPUs) and 28844608
# (64-128 GPUs), Levante A100, 2026-11-09/11. Accuracy of both arms matched (job 28844607).
TRIPOLE_SOLVER_RATIO = {
    "float32": {8: 1.097, 16: 1.022, 32: 0.888, 64: 0.757, 128: 0.626},
    "float64": {8: 1.385, 16: 1.313, 32: 1.205, 64: 1.015, 128: 0.788},
}
TRIPOLE_SOLVERS = {
    "jacobi200": ("standard", "jacobi", 200),
    "zline80sr": ("single_reduce", "zonal_line", 80),
}
ADVISORY_RATIO = 0.95


def tripole_solver_advisory(*, tripole, mode, n_lat, n_lon, nlev, A_h_from_mesh,
                            n_devices, precision, variant, precond, iters,
                            backend="gpu", dt=600.0):
    """One-line hint when the other measured tripole solver is faster here, else None.

    Advisory only. Outside the measured grid/counts/precisions: "unmeasured"
    (no interpolation between counts: the winner flips between rows).
    """
    current = next((k for k, v in TRIPOLE_SOLVERS.items()
                    if v == (variant, precond, iters)), None)
    if not tripole or current is None:
        return None
    row = TRIPOLE_SOLVER_RATIO.get(precision, {})
    if ((mode, n_lat, n_lon, nlev, A_h_from_mesh, dt)
            != ("strong", 3072, 4352, 75, True, 600.0)
            or backend != "gpu" or n_devices not in row):
        return (f"[solver advisory] {current}: unmeasured for this grid / "
                f"{n_devices} devices / {precision} / {backend}.")
    r = row[n_devices] if current == "jacobi200" else 1.0 / row[n_devices]
    if r >= ADVISORY_RATIO:
        return None
    other = "zline80sr" if current == "jacobi200" else "jacobi200"
    return (f"[solver advisory] {other} measured {100 * (1 - r):.0f}% less step time "
            f"than {current} at {n_devices} devices {precision} (jobs 28880268/28844608); "
            f"TRIPOLE_SOLVER={other} to switch.")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n-lat", type=int, default=96)
    p.add_argument("--n-lon", type=int, default=192)
    p.add_argument("--nlev", type=int, default=20)
    p.add_argument("--n-devices", type=int, required=True)
    p.add_argument("--mode", choices=["strong", "weak"], default="strong")
    p.add_argument("--nlat-per-dev", type=int, default=24,
                   help="weak mode: lat rows per device")
    p.add_argument("--steps", type=int, default=12,
                   help="Steps per fused lax.scan timing block.")
    p.add_argument("--device-hbm", type=str,
                   default=os.environ.get("LEGOESM_DEVICE_HBM"),

                   help="#1361 memory preflight: target device whose HBM the "
                        "estimated per-device footprint must fit "
                        "(a100-80, a100-40, h100, v100, rtx8000). Omitted = "
                        "estimate printed, no gate.")
    p.add_argument("--warmup", type=int, default=2,
                   help="(retained for CLI compat; fused-block timing "
                        "separates compile/probe/blocks explicitly).")
    p.add_argument("--blocks", type=int, default=2,
                   help="Timed fused blocks (per-block times expose drift).")
    p.add_argument("--profile-dir", type=str, default=None,
                   help="Trace the timed fused blocks from ranks 0-3 into "
                        "<dir>/rank<k>/ (timed_scan_blocks' trace_dir); "
                        "analyze_jax_trace_gaps.py --top-ops / "
                        "--time-by-family read it. Keep --steps small.")
    p.add_argument("--probe-steps", type=int, default=3,
                   help="Individually-synced steps for the SEPARATE "
                        "dispatch-latency probe (step_latency_ms).")
    p.add_argument("--baro-solver",
                   choices=["implicit_cn", "explicit_substep"],
                   default="implicit_cn",
                   help="Barotropic solver. Default implicit_cn MATCHES "
                        "production OMIP (run_omip.py full preset); the "
                        "previous silent explicit_substep default made the "
                        "bench measure a non-production configuration "
                        "(scaling audit, bottleneck 4).")
    p.add_argument("--force-pcg", action="store_true",
                   help="Force the fixed-iteration distributed PCG for the "
                        "implicit_cn barotropic solve even on a single "
                        "device (barotropic_implicit_force_pcg=True), so an "
                        "nd=1 strong-scaling reference leg times the SAME "
                        "solver the nd>1 SPMD legs run (the dispatch "
                        "otherwise routes nd=1 to adaptive stock CG).")
    p.add_argument("--seed", type=int, default=0,
                   help="IC perturbation seed. Repeats across seeds give a "
                        "variance estimate, without which a single-run "
                        "difference between two arms cannot be called an "
                        "ordering (codex round-8).")
    p.add_argument("--pcg-fixed-iters", type=int, default=0,
                   help="Iterations of the fixed-M implicit_cn PCG "
                        "(0 = scheme default, 60). Each iteration carries "
                        "DEPENDENT reduction batches, so this is the most "
                        "direct lever on the exposed-sync cost that "
                        "dominates this step above its roofline. Lowering "
                        "it trades solver convergence for sync points — "
                        "check zero_forcing_probe_residual in the output "
                        "before believing any speedup.")
    p.add_argument("--pcg-precond",
                   choices=["jacobi", "zonal_line", "chebyshev", "multigrid"],
                   default="jacobi",
                   help="Preconditioner of the implicit_cn fixed-M PCG "
                        "(barotropic_implicit_preconditioner; jacobi = "
                        "scheme default). chebyshev is reduction-free per "
                        "iteration and composes with --pcg-variant "
                        "single_reduce.")
    p.add_argument("--cheb-degree", type=int, default=0,
                   help="Chebyshev polynomial degree for --pcg-precond "
                        "chebyshev (0 = scheme default, "
                        "barotropic_chebyshev_degree).")
    p.add_argument("--pcg-variant", choices=["standard", "single_reduce"],
                   default="standard",
                   help="Fixed-M PCG recurrence for the implicit_cn "
                        "barotropic solve: standard = 2 dependent reduction "
                        "batches/iter; single_reduce = Chronopoulos-Gear, "
                        "ONE batched reduction/iter (halves the per-step "
                        "reduction count the census reports).")
    p.add_argument("--record-true-residual", action="store_true",
                   help="ACCURACY runs only: before timing, run --steps "
                        "untimed steps from the initial state and log the true global relative "
                        "residual ||rhs - A eta||/||rhs|| of each implicit-CN "
                        "solve (same unweighted norm for every PCG variant) "
                        "into the receipt.  Adds work to the step, so the "
                        "receipt is flagged timing-perturbed.")
    p.add_argument("--dt", type=float, default=600.0)
    p.add_argument("--single-dev-fused-ms", type=float, default=None,
                   help="fused_step_ms of the nd=1 row at the SAME per-device "
                        "size (the compute ingredient of the calibrated "
                        "T_bound, audit item 8). Omitted at nd>1 -> the bound "
                        "is emitted null + flagged incomplete (never "
                        "fabricated); nd=1 rows use their own measurement.")
    p.add_argument("--comm-latency-us", type=float, default=None,
                   help="MEASURED per-message latency [us] of THIS machine's "
                        "fabric (ping-pong microbenchmark). Default: the "
                        "MACHINE-CALIBRATED-REQUIRED placeholder in "
                        "metadata.py -> the record carries "
                        "bound_calibrated=false.")
    p.add_argument("--comm-bandwidth-gbs", type=float, default=None,
                   help="MEASURED link bandwidth [GB/s] of THIS machine's "
                        "fabric. Default: the MACHINE-CALIBRATED-REQUIRED "
                        "placeholder in metadata.py -> "
                        "bound_calibrated=false.")
    p.add_argument("--out", type=str,
                   default="results/a1/ocean_spmd_scaling.jsonl")
    p.add_argument(
        "--parity-gate", action="store_true",
        help="Correctness gate: compare the gathered sharded trajectory "
             "against the single-device trajectory at the sharded "
             "split-explicit re-association-floor tolerances (smoke windows "
             "only; the floor grows with steps).")
    p.add_argument(
        "--check-conservation", action="store_true",
        help="Gate global area/eta/heat/salt drift over the run "
             "(pre-shard global state vs gathered final state; exits "
             "nonzero on breach).")
    p.add_argument(
        "--cons-rtol", type=float, default=None,
        help="Conservation tolerance (default: 1e-9 f64 / 1e-4 f32; the "
             "raw scheme drifts ~1e-8/step — calibrate to the window).")
    p.add_argument("--tripole", action="store_true",
                   help="Synthetic tripole (ORCA-fold) lane: the sharded "
                        "step folds the north band data-dependently "
                        "(SPMD equivalence gated at 4 devices). Rows are "
                        "tagged grid=tripole. Incompatible with "
                        "--wide-halo (fold refused at construction).")
    p.add_argument("--A-h-from-mesh", dest="A_h_from_mesh",
                   action="store_true",
                   help="Lateral viscosity derived from the narrowest wet "
                        "cell (anchor 1e5 m2/s at eORCA1 spacing, squared "
                        "law) instead of the pinned 1e4 m2/s, which is "
                        "explicitly unstable at dt=600 s on the 3072x4352 "
                        "tripole (1.6 km polar cells).")
    p.add_argument("--fused-halo", action="store_true",
                   help="Force SPMD halo message aggregation ON "
                        "(LEGOESM_LATLON_SPMD_FUSED_HALO=1): one ppermute "
                        "pair per direction per dtype group at every "
                        "pad_multi site instead of one per field — "
                        "measured 25%% fewer static collective-permutes on "
                        "this step, bit-identical results. REDUNDANT since "
                        "the runtime default became ON (job 26692291, "
                        "-4.9%%); kept so a row can pin the value "
                        "explicitly.")
    p.add_argument("--no-fused-halo", action="store_true",
                   help="Force SPMD halo message aggregation OFF "
                        "(LEGOESM_LATLON_SPMD_FUSED_HALO=0) — the per-field "
                        "ppermutes. This is the A/B CONTROL arm: the "
                        "runtime default is ON, so without this flag an "
                        "'off' arm would silently be a fused run.")
    p.add_argument("--wide-halo", action="store_true",
                   help="Opt-in wide-halo split-explicit barotropic: one "
                        "fused wide lat-halo exchange per chunk of substeps "
                        "instead of ~4 ppermute pads per substep (implies "
                        "local per-substep clamping in this arm; A/B against "
                        "the default run).")
    p.add_argument("--wide-halo-chunk", type=int, default=0,
                   help="Substeps per wide exchange (0 = auto from the band "
                        "height).")
    p.add_argument("--multicontroller", action="store_true",
                   help="Route-B multi-controller: jax.distributed.initialize "
                        "per process, ('lat',) mesh over the GLOBAL device set "
                        "(one process per GPU / per CPU-device group). NO "
                        "mpi4jax. --n-devices must equal the global device "
                        "count.")
    p.add_argument("--coordinator", type=str, default=None,
                   help="host:port for jax.distributed when auto-detection "
                        "(SLURM) is unavailable; process count/id then come "
                        "from OMPI_COMM_WORLD_SIZE/RANK.")
    args = p.parse_args()

    # Validate the block length BEFORE any model/device work.  (--warmup is
    # retained for CLI compat only and IGNORED by the fused-block timing —
    # the old `warmup < steps` check would spuriously reject valid runs,
    # e.g. a one-step parity smoke with the default --warmup=2; codex.)
    if args.steps < 1:
        raise SystemExit(f"--steps must be >= 1, got {args.steps}")

    # #1361 preflight -- identical contract to the atm twin, via the SHARED
    # validators (no re-implemented divisibility/memory arithmetic here).
    from legoesm.scaling_preflight import (
        preflight_or_exit, validate_divisibility, validate_memory,
    )
    if args.mode == "strong":
        preflight_or_exit(validate_divisibility, args.n_lat, args.n_devices,
                          axis="n_lat")
    _n_lat_est = (args.n_lat if args.mode == "strong"
                  else args.nlat_per_dev * args.n_devices)
    # Whether the estimate may be divided by n_devices depends on WHERE the
    # global rest-state init lands, which is decided by the cpu-backend
    # availability this bench keys its own fallback on (see the
    # `jax.local_devices(backend="cpu")` block below). With a cpu backend the
    # globals are built in HOST RAM and only per-band shards are device_put ->
    # sharded. Without one (JAX_PLATFORMS=cuda), the fallback materialises the
    # global state ON the accelerator -> NOT sharded, and dividing by n_devices
    # would under-estimate by exactly n_devices and wave through the OOM this
    # preflight exists to reject. Both directions matter: codex flagged the
    # missing case first, then the unconditional sharded=False as a FALSE
    # "does not fit" for the documented JAX_PLATFORMS=cuda,cpu lane
    # (LL2304/L60 on 64 devices: 170.9 GiB unsharded vs 2.67 GiB/device).
    # Read from the env, never from jax — the preflight runs before any import.
    _platforms = [p.strip() for p in
                  os.environ.get("JAX_PLATFORMS", "").split(",") if p.strip()]
    _host_side_global_init = (args.n_devices > 1
                              and (not _platforms or "cpu" in _platforms))
    _est = preflight_or_exit(
        validate_memory, n_columns=_n_lat_est * args.n_lon, nlev=args.nlev,
        n_devices=args.n_devices, device=args.device_hbm,
        sharded=_host_side_global_init)
    print(f"[preflight] ok: n_lat={_n_lat_est} n_lon={args.n_lon} "
          f"nlev={args.nlev} n_devices={args.n_devices} "
          f"est={_est / 1024**3:.1f} GB/device", flush=True)

    # Align the legoESM precision POLICY with the jax x64 flag: the ocean
    # state dtype comes from get_policy().storage (default fp32), so an
    # x64-flag-only run would build f32 states and gate them against
    # f64-labeled tolerances (the tripole lane caught this; the same fix
    # as bench_ocean_mpi_scaling._ensure_precision).
    # Preflight has passed -> JAX may now be imported (deferred for #1361).
    _import_jax()

    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

    # Single source of truth = the LIVE jax x64 flag (an in-process caller
    # may have enabled it without the env var; keying on the env would
    # build fp32 states while every gate/metadata site keys on
    # jax.config — the exact mislabel this block exists to kill; codex).
    _ocean_mixed = os.environ.get("LEGOESM_OCEAN_MIXED", "") == "1"
    if _ocean_mixed and not jax.config.jax_enable_x64:
        raise SystemExit(
            "LEGOESM_OCEAN_MIXED=1 requires JAX x64 enabled (the mixed policy "
            "accumulates in float64), but jax_enable_x64 is off. Re-run with "
            "x64 on (JAX_ENABLE_X64=1) or unset LEGOESM_OCEAN_MIXED.")
    if _ocean_mixed and (args.parity_gate or args.check_conservation):
        raise SystemExit(
            "mixed precision has no validated parity/conservation-gate "
            "tolerances here (SPMD_PARITY_TOLS/CONS_RTOL_DEFAULTS key on "
            "float32/float64); run f32/f64 for gated correctness checks and "
            "drop --parity-gate/--check-conservation for a mixed timing arm.")
    if _ocean_mixed:
        set_policy(PrecisionPolicy.mixed())
    elif jax.config.jax_enable_x64:
        set_policy(PrecisionPolicy.fp64())
    else:
        set_policy(PrecisionPolicy.fp32())
    # Single source of truth for precision-derived reporting, from the arm +
    # the active policy -- NOT jax_enable_x64, which would mislabel mixed as
    # float64/8B (mixed stores + ships float32 halos).
    _prec_label = "mixed" if _ocean_mixed else (
        "float64" if jax.config.jax_enable_x64 else "float32")
    _storage_bytes = np.dtype(get_policy().storage).itemsize

    if args.multicontroller:
        # MUST run before any other JAX use (backend init). Shared helper:
        # explicit --coordinator -> OMPI/PALS launcher-env init; else
        # SLURM/OMPI auto-detect or PALS mpi4py bootstrap.
        from legoesm.parallel.early_init import init_multicontroller_distributed
        init_multicontroller_distributed(args.coordinator)
    _advice = tripole_solver_advisory(
        tripole=args.tripole, mode=args.mode, n_lat=args.n_lat, n_lon=args.n_lon,
        nlev=args.nlev, A_h_from_mesh=args.A_h_from_mesh, n_devices=args.n_devices,
        precision=_prec_label, variant=args.pcg_variant, precond=args.pcg_precond,
        iters=args.pcg_fixed_iters,
        backend=jax.default_backend(), dt=args.dt)
    if _advice and jax.process_index() == 0:
        print(_advice, flush=True)

    from legoesm.ocean.dynamics.sharded_ocean_step import (
        make_sharded_ocean_step,
        shard_state_latlon,
    )

    nd = args.n_devices
    avail = len(jax.devices())
    if avail < nd:
        raise SystemExit(f"need {nd} devices, have {avail} "
                         f"(set --xla_force_host_platform_device_count)")
    if args.multicontroller and nd != avail:
        # A mesh over a strict subset would leave some processes' devices out
        # of the program (non-addressable participation hazard). Route-B uses
        # ALL global devices: one band per device across every process.
        raise SystemExit(
            f"--multicontroller: --n-devices ({nd}) must equal the GLOBAL "
            f"device count ({avail} across {jax.process_count()} processes).")
    n_lat = args.n_lat if args.mode == "strong" else args.nlat_per_dev * nd
    if n_lat % nd != 0:
        raise SystemExit(f"n_lat {n_lat} not divisible by n_devices {nd}")

    if args.parity_gate and args.steps > SPMD_PARITY_MAX_STEPS:
        raise SystemExit(
            f"--parity-gate is a smoke gate (re-association floor grows "
            f"with steps); --steps {args.steps} > {SPMD_PARITY_MAX_STEPS} "
            f"cap.")

    # Trace-time switch — set BEFORE the sharded step is built/jitted.
    # BOTH directions are explicit: the runtime default is now ON (receipt
    # job 26692291, ocean LL2304@128 fused -4.9 %), so an A/B needs a way to
    # force OFF.  Without --no-fused-halo the "off" arm would silently be a
    # fused run, and every unset row would be mislabelled (codex review).
    if args.no_fused_halo:
        os.environ["LEGOESM_LATLON_SPMD_FUSED_HALO"] = "0"
    elif args.fused_halo:
        os.environ["LEGOESM_LATLON_SPMD_FUSED_HALO"] = "1"

    # #1370 fix stage (i), codex round-18: build the GLOBAL model/state on
    # the HOST cpu backend, not the accelerator. rest-state init runs jnp
    # ops at GLOBAL shape; on the default (GPU) device that materialises
    # ~7.4 global-field-equivalents of setup residency per device AND
    # compiles a global-sized init program — the 102 GB wall that killed
    # LL2304@64 (probe 26523157: the compiled STEP is clean; the residency
    # is setup-time). Host-side globals are RAM, and only the per-band
    # shards reach the accelerator via shard_state_latlon's device_put.
    # Identical values on every process (deterministic init + the step
    # factory's existing process-0 broadcast + content-hash guard).
    # nd==1 keeps the old on-device build: that lane TIMES the
    # single-device step, so its state belongs on the accelerator.
    import contextlib
    from legoesm.core.numerics_mode import current_numerics, numerics_scope
    _outer_num_stack = contextlib.ExitStack()
    if current_numerics() is None and os.environ.get("LEGOESM_NEMO_EXACT", "0") != "1":
        _outer_num_stack.enter_context(numerics_scope("nemo_fast"))
    try:
        return _main_body(args, nd, n_lat, prec, _prec_label, _dtype_bytes)
    finally:
        _outer_num_stack.close()


def _main_body(args, nd, n_lat, prec, _prec_label, _dtype_bytes):
    import contextlib
    from legoesm.core.numerics_mode import current_numerics
    from legoesm.ocean.dynamics.sharded_ocean_step import (
        gather_state_latlon,
        make_sharded_ocean_step,
        shard_state_latlon,
    )
    _build_ctx = contextlib.nullcontext()
    if nd > 1:
        try:
            # local_devices, NOT devices: under multicontroller jax.devices()
            # returns the GLOBAL list, so [0] is process 0's cpu device
            # — non-addressable elsewhere (probe job 26524163).
            _build_ctx = jax.default_device(
                jax.local_devices(backend="cpu")[0])
        except RuntimeError:
            # cpu backend not registered (JAX_PLATFORMS=cuda). The fix
            # needs JAX_PLATFORMS=cuda,cpu; fall back to the old on-device
            # build LOUDLY rather than crash.
            print("[#1370] WARNING: no cpu backend — global init will "
                  "materialise on the accelerator (set "
                  "JAX_PLATFORMS=cuda,cpu to enable the host-side build)",
                  flush=True)
    with _build_ctx:
        model, s0 = build_model_and_state(
            n_lat, args.n_lon, args.nlev, seed=args.seed,
            wide_halo=args.wide_halo, wide_halo_chunk=args.wide_halo_chunk,
            tripole=args.tripole, baro_solver=args.baro_solver,
            force_pcg=args.force_pcg, pcg_variant=args.pcg_variant,
            pcg_fixed_iters=args.pcg_fixed_iters,
            pcg_precond=args.pcg_precond, cheb_degree=args.cheb_degree,
            record_true_residual=args.record_true_residual,
            A_h_from_mesh=args.A_h_from_mesh)
        # Prime the build-once vertex-mask cache from the CONCRETE state so
        # the wrapper can build the per-band vertex masks host-side (global
        # 2-D — stays on the host under the nd>1 context).
        model._ensure_vertex_mask(s0)

    # Wet-cell weak metric (audit item 9): ACTIVE cell-levels from the state
    # land mask (2-D column mask, z-star: a wet column is wet at all nlev
    # levels — the bench_ocean_mpi_scaling wet-count convention).  Computed
    # host-side from the pre-shard global state; bands are contiguous
    # equal-row blocks, so the per-device split is an exact reshape.
    _mask_np = np.asarray(s0.land_mask.data)
    _wet_cols_per_dev = _mask_np.reshape(
        nd, n_lat // nd, args.n_lon).sum(axis=(1, 2))
    wet_rec = wet_cell_metrics(
        wet_columns=float(_mask_np.sum()),
        nlev=args.nlev,
        total_cells=n_lat * args.n_lon * args.nlev,
        n_devices=nd,
        wet_columns_per_device=[float(w) for w in _wet_cols_per_dev],
    )

    # Parity reference: the plain single-device trajectory, computed BEFORE
    # any sharding (deterministic identical build on every process).
    serial_final = None
    if args.parity_gate:
        _s = s0
        for _ in range(args.steps):
            _s = model.step(_s, args.dt)
        _block(_s)
        serial_final = _s

    inv_before = None
    if args.check_conservation:
        from bench_ocean_mpi_scaling import ocean_invariants
        inv_before = ocean_invariants(model, s0, n_ranks=1)

    if nd == 1:
        mesh = None
        step = make_sharded_ocean_step(model, None)
        s = s0
    else:
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:nd]),
                                 axis_names=("lat",))
        step = make_sharded_ocean_step(model, mesh)
        s = shard_state_latlon(s0, mesh)

    # Measurement contract (scaling audit gaps #1/#2): fused ``lax.scan``
    # blocks with sync only AROUND the block — the previous per-step
    # host-synced loop measured dispatch+sync latency, not fused device
    # throughput.  Per-step dispatch latency is still measured, SEPARATELY,
    # by an individually-synced probe (``step_latency_ms``); multi-controller
    # runs record the SLOWEST-process block time + imbalance ratio (a
    # straggler band is invisible to a single process's clock).
    from metadata import timed_scan_blocks
    # Under --parity-gate the serial reference above ran EXACTLY args.steps
    # steps, so the SPMD arm must execute the same count: 1 compile step +
    # one (args.steps - 1)-long block, no probe.  Timing from a parity smoke
    # run is not reported as a scaling number anyway (steps are capped).
    if args.parity_gate:
        _blk, _nblk, _probe = max(0, args.steps - 1), 1, 0
    else:
        _blk, _nblk, _probe = args.steps, args.blocks, args.probe_steps
    # aux threads the sharded geometry stacks through the jit boundary as
    # an ARGUMENT (outer-trace constants of non-addressable arrays are
    # unfetchable — see make_sharded_ocean_step's aux note).
    _aux = getattr(step, "aux", None)
    # Ranks 0-3 only (one node, shared clock), same layout as the MPAS
    # ocean bench so analyze_jax_trace_gaps.py reads both.
    _trace_dir = None
    if args.profile_dir is not None and jax.process_index() < 4:
        _trace_dir = f"{args.profile_dir}/rank{jax.process_index()}"
    def _count_nonfinite(tree):
        n = 0
        for leaf in jax.tree_util.tree_leaves(tree):
            if hasattr(leaf, "addressable_shards") and np.issubdtype(leaf.dtype, np.inexact):
                for sh in leaf.addressable_shards:
                    n += int(np.size(sh.data) - np.isfinite(np.asarray(sh.data)).sum())
        from jax.experimental import multihost_utils
        return int(np.sum(np.asarray(multihost_utils.process_allgather(np.array([n], np.float64)))))

    state_nonfinite_initial = _count_nonfinite(s)
    print(f"[state] non-finite values in initial state: {state_nonfinite_initial}", flush=True)
    if state_nonfinite_initial:
        raise SystemExit("non-finite initial state; refusing.")
    true_residual = None
    if args.record_true_residual:
        # Untimed run of exactly args.steps solves from the INITIAL state
        # (same start for every arm), before timing; the log length is known.
        from jax.experimental import multihost_utils
        from legoesm.ocean.dynamics.barotropic_common import TRUE_RESIDUAL_LOG
        if jax.local_device_count() != 1 or args.steps < 1:
            # Several local devices interleave their callbacks with no solve
            # id, so their agreement cannot be checked.
            raise SystemExit("--record-true-residual needs one device per "
                             "process and --steps >= 1.")
        jax.block_until_ready(s)
        jax.effects_barrier()
        TRUE_RESIDUAL_LOG.clear()
        _sr = s
        def _max_speed_where(st):
            # Global max |u|,|v| (non-finite counts as inf) and its global
            # (row, col, level) — locates where an instability starts.
            out = []
            for name in ("u", "v"):
                best = (-1.0, -1, -1, -1)
                for sh in getattr(st, name).data.addressable_shards:
                    a = np.abs(np.asarray(sh.data, dtype=np.float64))
                    a = np.where(np.isfinite(a), a, np.inf)
                    k = np.unravel_index(int(np.argmax(a)), a.shape)
                    off = [sl.start or 0 for sl in sh.index]
                    if a[k] > best[0]:
                        best = (float(a[k]), k[0] + off[0], k[1] + off[1], k[2] + off[2])
                out.append(best)
            g = np.asarray(multihost_utils.process_allgather(np.array(out, np.float64)))
            g = g.reshape(-1, 2, 4)
            return [g[np.argmax(g[:, i, 0]), i].tolist() for i in range(2)]

        for _k in range(args.steps):
            _sr = step(_sr, args.dt, aux=_aux) if _aux is not None else step(_sr, args.dt)
            _w = _max_speed_where(_sr)
            if jax.process_index() == 0:
                print(f"[where] step {_k + 1}: max|u| {_w[0][0]:.3e} at row,col,lev "
                      f"{[int(x) for x in _w[0][1:]]}; max|v| {_w[1][0]:.3e} at "
                      f"{[int(x) for x in _w[1][1:]]}", flush=True)
        jax.block_until_ready(_sr)
        del _sr
        jax.effects_barrier()
        # Fixed-size gather BEFORE any refusal, so no process exits while
        # another waits in the collective.  Slot 0 carries the sample count.
        _vals = np.asarray(TRUE_RESIDUAL_LOG, dtype=np.float64)
        _buf = np.full(args.steps + 1, np.nan)
        _buf[0] = _vals.size
        _buf[1:1 + min(_vals.size, args.steps)] = _vals[:args.steps]
        _all = np.asarray(multihost_utils.process_allgather(_buf))
        if _all.shape != (jax.process_count(), args.steps + 1):
            raise SystemExit(f"--record-true-residual: gather shape {_all.shape}; refusing.")
        if not np.all(_all[:, 0] == args.steps):
            raise SystemExit(
                f"--record-true-residual: per-process sample counts "
                f"{_all[:, 0].tolist()}, expected {args.steps} each; refusing.")
        print(f"[residual] per-solve: {_all[0, 1:].tolist()}", flush=True)
        # Callback order is the scan order within one process (one device),
        # and the residual is an allreduced global scalar: every process
        # must log the identical sequence.
        if not np.array_equal(_all, np.broadcast_to(_all[0], _all.shape), equal_nan=True):
            raise SystemExit(
                "--record-true-residual: processes disagree on the global "
                f"residual (max diff {float(np.max(np.abs(_all - _all[0]))):.3e}).")
        _r = _all[0, 1:]
        if not np.all(np.isfinite(_r)):
            raise SystemExit("--record-true-residual: non-finite residual; refusing.")
        true_residual = {
            "norm": "unweighted ||rhs - A eta||/||rhs||, post mass "
                    "projection and floor clamp, working precision",
            "n_solves": int(_r.size), "median": float(np.median(_r)),
            "max": float(np.max(_r)), "min": float(np.min(_r)),
            "per_solve": [float(x) for x in _r],
        }

    s, timing = timed_scan_blocks(
        (lambda st, aux: step(st, args.dt, aux=aux)) if _aux is not None
        else (lambda st: step(st, args.dt)),
        s,
        block_steps=_blk, n_blocks=_nblk, probe_steps=_probe,
        sync_label="ocean_latlon_spmd_bench", trace_dir=_trace_dir, aux=_aux)

    # Non-finite values in the timed final state, summed over processes:
    # a timing of a NaN state is not a timing.
    state_nonfinite = _count_nonfinite(s)
    print(f"[state] non-finite values in timed final state: {state_nonfinite}", flush=True)
    # Same allgathered count on every process, so all of them exit together.
    if state_nonfinite:
        raise SystemExit(
            f"non-finite timed final state ({state_nonfinite} values); refusing to write a timing of it.")

    # Post-run ZERO-FORCING residual probe eligibility (audit item 6):
    # needs the gathered global final state on ONE process; multicontroller
    # runs skip it (zero_forcing_probe_measured=False, never faked).
    _probe_residual = (args.baro_solver == "implicit_cn"
                       and jax.process_count() == 1)

    final_global = None
    if args.parity_gate or args.check_conservation or _probe_residual:
        from legoesm.ocean.dynamics.sharded_ocean_step import (
            gather_state_latlon,
        )
        final_global = (gather_state_latlon(s, mesh) if mesh is not None
                        else s)

    # --- Correctness gates (before any timing is reported) -----------------
    if args.parity_gate or args.check_conservation:
        prec = _prec_label
        rank0 = jax.process_index() == 0
        if args.check_conservation:
            from bench_ocean_mpi_scaling import (
                CONS_RTOL_DEFAULTS,
                conservation_breaches,
                ocean_invariants,
                print_conservation,
            )
            inv_after = ocean_invariants(model, final_global, n_ranks=1)
            tol = (args.cons_rtol if args.cons_rtol is not None
                   else CONS_RTOL_DEFAULTS[prec])
            if rank0:
                print_conservation(f"{args.steps} steps", inv_before,
                                   inv_after, tol)
            if conservation_breaches(inv_before, inv_after, tol):
                if rank0:
                    print("ERROR: conservation gate BREACHED.", flush=True)
                return 4
        if args.parity_gate:
            rtol, atol = SPMD_PARITY_TOLS[prec]
            ok = True
            for name in ("T", "S", "eta", "u", "v"):
                want = np.asarray(getattr(serial_final, name).data)
                got = np.asarray(getattr(final_global, name).data)
                field_ok = bool(np.allclose(got, want, rtol=rtol, atol=atol))
                ok &= field_ok
                if rank0:
                    mx = (float(np.max(np.abs(got - want)))
                          if want.size else 0.0)
                    print(f"    parity {name:>4s}: max|diff|={mx:.3e} "
                          f"{'OK' if field_ok else 'MISMATCH'}", flush=True)
            if not ok:
                if rank0:
                    print("ERROR: SPMD parity gate MISMATCH vs the "
                          "single-device reference.", flush=True)
                return 5

    # --- Solver iterations + post-run residual (audit item 6) --------------
    # implicit_cn dispatch (barotropic_implicit_latlon_cgrid): the SPMD /
    # distributed / force_pcg path runs a FIXED-iteration PCG
    # (barotropic_implicit_pcg_fixed_iters, static fori_loop); the plain
    # single-device path runs the stock adaptive jax.scipy CG whose
    # iteration count is not exposed (tol/maxiter recorded instead).
    _baro_cfg = model.config.barotropic
    _pcg_fixed_path = (args.baro_solver == "implicit_cn"
                       and (nd > 1
                            or bool(_baro_cfg.barotropic_implicit_force_pcg)))
    if _pcg_fixed_path:
        solver_iters = int(_baro_cfg.barotropic_implicit_pcg_fixed_iters)
        _pc = str(_baro_cfg.barotropic_implicit_preconditioner)
        solver_iters_mode = (
            f"fixed_pcg[{_baro_cfg.barotropic_implicit_pcg_variant},{_pc}]")
    elif args.baro_solver == "implicit_cn":
        solver_iters = None
        solver_iters_mode = (
            "adaptive_stock_cg(maxiter="
            f"{int(_baro_cfg.barotropic_implicit_pcg_maxiter)},"
            f"tol={_baro_cfg.barotropic_implicit_pcg_tol:g}) — iteration "
            "count not exposed by jax.scipy CG")
    else:
        solver_iters = None
        solver_iters_mode = "explicit_substep (no iterative solve)"

    # The probe below solves the free surface at the final state with ZERO
    # slow-forcing (F_slow defaults), which is a DIFFERENT right-hand side
    # from any solve inside the timed step — so it is solver-HEALTH
    # evidence (does the configured PCG converge on this operator/state?),
    # NOT the benchmarked solve's residual.  Canonical ``solver_residual``
    # therefore stays null; the probe value is reported honestly as
    # ``zero_forcing_probe_residual`` (codex batch4).
    zero_forcing_probe_residual = None
    zero_forcing_probe_measured = False
    residual_reason = None
    if args.baro_solver != "implicit_cn":
        residual_reason = ("explicit_substep barotropic has no iterative "
                           "solve — no solver residual exists to measure")
    elif not _probe_residual:
        residual_reason = ("multicontroller run: the residual probe needs "
                           "the gathered global state on one process; "
                           "skipped (not faked)")
    else:
        residual_reason = (
            "the timed step's in-loop residual is not captured (fixed-"
            "iteration PCG exposes no residual in the hot path); a "
            "standalone zero-slow-forcing solve at the final state is "
            "reported as zero_forcing_probe_residual — solver-health "
            "evidence, not the benchmarked solve's residual")
        # ONE extra implicit free-surface solve on the gathered FINAL state,
        # OUTSIDE the timing loop, using the solver's return_residual
        # diagnostic mode — the GLOBAL relative Helmholtz residual of the
        # returned eta.  At nd>1 the timed run took the fixed-iteration PCG
        # path (SPMD), so the probe forces the SAME fixed-M PCG body
        # (force_pcg; its global dots reduce locally single-process).
        # Probe state is discarded; F_slow terms are zero (standalone solve
        # at the final state, not a step replay — hence the field name).
        from legoesm.ocean.dynamics.barotropic_implicit_latlon_cgrid import (
            barotropic_implicit_latlon_cgrid,
        )
        _probe_cfg = model.config
        if nd > 1:
            _probe_cfg = _probe_cfg._replace(
                barotropic=_probe_cfg.barotropic._replace(
                    barotropic_implicit_force_pcg=True))
        _probe_out = barotropic_implicit_latlon_cgrid(
            final_global, args.dt, model.grid, model.z_coord, _probe_cfg,
            return_residual=True)
        zero_forcing_probe_residual = float(
            jax.block_until_ready(_probe_out[2]))
        zero_forcing_probe_measured = True

    # --- Communication accounting (audit item 4) + calibrated bound (8) ----
    # Analytic INTER-DEVICE census, barotropic-solver scope ONLY (the
    # baroclinic 3-D pads are not counted -> bytes/comm are a LOWER census,
    # flagged machine-readably via halo_bytes_is_lower_bound; T_bound is a
    # heuristic model, see calibrated_bound's docstring).
    # implicit_cn PCG: each Helmholtz apply pads eta N+S (gradient stencil)
    # + the v-face flux row (divergence) ~= 2 exchanges/apply, applied
    # iters + 1 times (incl. the initial residual); reductions = the dot
    # batches (2/iter standard, 1/iter single_reduce) + the initial batch
    # + the mass-projection psum + the eta-floor clamp psum.
    # The split-explicit substep-pad ESTIMATOR is only meaningful for
    # explicit_substep — implicit_cn has no substep loop, so publishing its
    # numbers on implicit rows would mislabel their traffic (codex batch4).
    if args.baro_solver == "explicit_substep":
        from legoesm.ocean.dynamics.barotropic_latlon_cgrid import (
            estimate_barotropic_halo_messages,
        )
        _halo_est = estimate_barotropic_halo_messages(
            model.config, model.config.barotropic.n_barotropic_substeps)
    else:
        _halo_est = None
    _dtype_bytes = _storage_bytes
    _n_reductions = None
    if nd <= 1:
        _msgs, _n_reductions = 0, 0
        _bytes_lower = False   # zero traffic is exact, not an undercount
        _comm_note = ("single device: no inter-device halo/reduction "
                      "traffic")
    elif _pcg_fixed_path:
        _msgs = 2 * (solver_iters + 1)
        _per_iter = (1 if _baro_cfg.barotropic_implicit_pcg_variant
                     == "single_reduce" else 2)
        _n_reductions = _per_iter * solver_iters + 3
        _bytes_lower = True
        _comm_note = ("analytic, barotropic implicit-CN PCG scope only; "
                      "2-D eta row slabs (nlev=1), one row per direction "
                      "(rows_per_message=2); baroclinic 3-D pads NOT "
                      "counted — bytes are a lower census")
    elif args.wide_halo:
        _msgs = None
        _bytes_lower = None
        _comm_note = ("wide-halo arm: per-chunk exchange count depends on "
                      "the auto chunk size; census in "
                      "extra.barotropic_halo_messages — bytes not derived "
                      "(not fabricated)")
    else:
        # explicit_substep standard path: the analytic per-substep pad
        # census (also recorded verbatim in extra.barotropic_halo_messages).
        _msgs = int(_halo_est["standard_messages"])
        _bytes_lower = True
        _comm_note = ("analytic, explicit-substep barotropic scope only "
                      "(2-D slabs, one row per direction); reduction census "
                      "not derived for this path; baroclinic 3-D pads NOT "
                      "counted")
    comm_rec = comm_accounting(
        halo_messages_per_step=_msgs,
        n_lon=args.n_lon, nlev=1, dtype_bytes=_dtype_bytes,
        rows_per_message=2,   # a pad exchange moves one row N + one row S
        full_state_gathers_per_step=0,   # fused scan: no per-step gather
        scope_note=_comm_note,
        bytes_are_lower_bound=_bytes_lower,
    )

    # Headline number = the fused-scan per-step time of the PARALLEL step
    # (median over blocks of the per-block max across processes —
    # measurement contract).  ``steady_median_ms`` keeps its aggregator-
    # facing name but now carries the fused number; the individually-synced
    # dispatch latency is reported separately as ``step_latency_ms``.
    # None on the zero-length parity path (--parity-gate --steps 1): a
    # zero-step block has no per-step time — nulls propagate honestly.
    med = timing["fused_step_ms"]

    # Calibrated T_bound (audit item 8): nd=1 rows ARE their own compute
    # ingredient; nd>1 rows need the nd=1 fused number passed in (else the
    # bound is emitted null + flagged).  launch_host_ms=0: per-step launch
    # cost inside a fused lax.scan block is amortized to ~0.
    bound_rec = calibrated_bound(
        measured_fused_step_ms=med,
        single_device_fused_step_ms=(med if nd == 1
                                     else args.single_dev_fused_ms),
        halo_messages_per_step=comm_rec["halo_messages_per_step"],
        halo_bytes_per_step=comm_rec["halo_bytes_per_step"],
        n_reductions_per_step=_n_reductions,
        rank_imbalance=float(timing["rank_imbalance"]),
        latency_us=args.comm_latency_us,
        bandwidth_GBs=args.comm_bandwidth_gbs,
    )

    rec = dict(
        component="ocean",
        mode=args.mode, n_devices=nd, n_lat=n_lat, n_lon=args.n_lon,
        nlev=args.nlev, steps=args.steps,
        platform=jax.default_backend(),
        n_processes=jax.process_count(),
        multicontroller=bool(args.multicontroller),
        steady_median_ms=(round(med, 4) if med is not None else None),
        cells=n_lat * args.n_lon * args.nlev,
        **timing,
    )
    # Flat aggregator-compatible identity + metric fields (see the atm
    # latlon twin): rows become visible to aggregate_bcw_scaling.py /
    # the CPU-vs-GPU plots, keyed as component="ocean" (already in rec).
    rec.update(
        grid_type="tripole" if args.tripole else "latlon",
        resolution=n_lat,
        n_levels=args.nlev,
        precision=_prec_label,
        physics_level="none",
        backend=jax.default_backend(),
        **tidy_throughput_fields(
            dt_seconds=args.dt, time_per_step_ms=med,
            total_cells=n_lat * args.n_lon * args.nlev),
    )
    # Increment-2 accounting (audit items 4/6/8/9): flat fields so
    # aggregators read them without descending into metadata/extra.
    rec.update(
        solver_iters=solver_iters,
        solver_iters_mode=solver_iters_mode,
        # Resolved from the CONFIG (default 4 when --cheb-degree is 0/unset),
        # so the receipt names the degree the solver actually ran.
        chebyshev_degree=(int(model.config.barotropic.barotropic_chebyshev_degree)
                          if str(model.config.barotropic.barotropic_implicit_preconditioner) == "chebyshev"
                          else None),
        # Canonical residual of the TIMED solve: never captured (the fixed-
        # iteration PCG hot path exposes none) — honest null, never the
        # zero-forcing probe in disguise (codex batch4).
        lateral_viscosity_A_h=float(model.config.lateral_viscosity.A_h),
        lateral_viscosity_dx_m=float(model.config.lateral_viscosity.A_h_dx_m),
        solver_residual=None,
        residual_reason=residual_reason,
        zero_forcing_probe_residual=zero_forcing_probe_residual,
        zero_forcing_probe_measured=zero_forcing_probe_measured,
        **wet_rec,
        **comm_rec,
        **bound_rec,
    )
    from legoesm.parallel.early_init import nccl_transport_report
    _nccl_report = nccl_transport_report()
    rec["metadata"] = annotate_incomplete(scaling_metadata(
        grid="tripole" if args.tripole else "latlon",
        component="ocean",
        resolution=f"{n_lat}x{args.n_lon}",
        n_levels=args.nlev,
        precision=_prec_label,
        n_gpus=(nd if jax.default_backend() in ("gpu", "cuda", "rocm")
                else 0),
        decomposition="band" if nd > 1 else "none",
        # +wide_halo marks the A/B arm so aggregation never conflates it
        # with the per-substep-pad baseline.
        solver_variant=(model.config.barotropic.barotropic_solver
                        + ("+wide_halo" if args.wide_halo else "")),
        # Canonical residual of the TIMED solve: not captured — null (see
        # rec.residual_reason); the zero-forcing probe lives in
        # rec.zero_forcing_probe_residual + extra below (codex batch4).
        solver_residual=None,
        # cells_per_rank is per PROCESS (n_ranks semantics); the per-device
        # share lives in extra.cells_per_device — a single-process 4-device
        # SPMD run has 1 rank owning ALL cells (codex finding 3).
        cells_per_rank=(n_lat * args.n_lon * args.nlev)
        // max(jax.process_count(), 1),
        scaling_kind=args.mode,
        extra={
            "steps": args.steps,
            "warmup": args.warmup,
            "multicontroller": bool(args.multicontroller),
            # Default MUST match the runtime resolver (halo_latlon.py,
            # sharded_ocean_step.py), which defaults ON.  It read "0" here
            # while the runtime read "1", so an unset run was fused but
            # recorded fused_halo=false — a falsely-labelled baseline row
            # (codex review).
            "fused_halo": os.environ.get(
                "LEGOESM_LATLON_SPMD_FUSED_HALO", "1") != "0",
            # Route-B transport facts (socket-fallback flag): a
            # multi-node row without an NCCL net plugin is
            # falsifiable from the record alone.
            "nccl": (_nccl_report if args.multicontroller
                     else None),
            "parity_gate": bool(args.parity_gate),
            "check_conservation": bool(args.check_conservation),
            "cells_per_device": (n_lat // nd) * args.n_lon * args.nlev,
            # Analytic split-explicit substep-pad census (the wide-halo
            # audit item's halo-count metric): standard per-substep pads
            # vs the wide path's fused per-chunk exchanges.  None on
            # implicit_cn rows — the estimator describes a substep loop
            # implicit-CN does not run (codex batch4); PCG traffic is the
            # flat halo_messages_per_step census.
            "barotropic_halo_messages": _halo_est,
            # Solver-iteration facts next to the probe (audit item 6).
            "solver_iters": solver_iters,
            "solver_iters_mode": solver_iters_mode,
            "zero_forcing_probe_measured": zero_forcing_probe_measured,
            "numerics_mode": current_numerics() or "nemo_exact",
        },
    ))
    rec["state_nonfinite_values"] = state_nonfinite
    rec["state_nonfinite_values_initial"] = state_nonfinite_initial
    if args.record_true_residual:
        rec["true_residual"] = true_residual
        rec["timing_perturbed_by_residual_probe"] = True
        rec["true_residual_probed_from"] = "initial_state"
    # Multi-controller: every process times the same program; process 0 owns
    # the JSONL + stdout (others would duplicate/corrupt the append).
    if jax.process_index() == 0:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))
        _fused_txt = (f"{med:.3f}ms/step" if med is not None
                      else "n/a (zero-length parity block)")
        print(f"[ocean nd={nd} {args.mode} {n_lat}x{args.n_lon}x{args.nlev}] "
              f"compile={rec['compile_ms']}ms fused={_fused_txt} "
              f"latency={rec['step_latency_ms']}ms/step "
              f"imbalance={rec['rank_imbalance']} blocks={rec['block_ms']}")
        _res_txt = (f"{zero_forcing_probe_residual:.3e}"
                    if zero_forcing_probe_residual is not None
                    else f"n/a ({residual_reason})")
        print(f"[solver] {args.baro_solver} iters={solver_iters} "
              f"({solver_iters_mode}) zero-forcing probe "
              f"rel_residual={_res_txt}")
        print(f"[bound] t_bound_ms={rec['t_bound_ms']} "
              f"measured_over_bound={rec['measured_over_bound']} "
              f"calibrated={rec['bound_calibrated']}"
              + (f" incomplete={rec['bound_incomplete_reason']}"
                 if rec["bound_incomplete_reason"] else ""))
        if rec["wet_equals_total"]:
            print("[wet-metric] NOTE: wet_cell_levels == total cells — this "
                  "run's state is ALL-WET, so the wet-cell weak metric is "
                  "NON-INFORMATIVE here; it becomes meaningful with a real "
                  "land mask / bathymetry. (The default latlon rest state "
                  "carries polar land-cap rows, so wet < total there.)")
        if rec["metadata"]["virtual_cpu_devices"]:
            print("[virtual-cpu] forced host-platform CPU devices: this row "
                  "is a communication-overhead / correctness proxy, NOT "
                  "hardware scaling — do not report it as a speedup.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
