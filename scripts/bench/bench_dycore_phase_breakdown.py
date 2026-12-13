#!/usr/bin/env python3
"""Phase 0/1 unified dycore phase-breakdown benchmark harness (ocean & atmosphere).

Single entry point for measuring GPU / TPU / CPU dycore performance before any
kernel or sharding optimization:
  - Reuses ``scripts/bench/metadata.py`` (``timed_scan_blocks``,
    ``tidy_throughput_fields``, ``scaling_metadata``, ``count_collectives``,
    ``state_all_finite``) so fused ``lax.scan`` throughput and per-step
    dispatch latency are reported separately without duplicated timing logic.
  - Perturbs ocean initial SSH (masked) so ``implicit_cn`` CG has a non-zero
    residual and actually iterates.
  - Measures isolated phases (ocean: baroclinic tendencies, barotropic solve,
    vertical mixing; atmosphere: full step + optional matched forward+gradient).
  - Counts post-optimization XLA HLO ops (never silently falls back to
    StableHLO) and writes JSON + Markdown tagged with git SHA, device, JAX,
    resolved config, and ``XLA_FLAGS``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable

import numpy as np

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from metadata import (  # noqa: E402
    count_collectives,
    detect_backend,
    git_sha,
    scaling_metadata,
    state_all_finite,
    tidy_throughput_fields,
    timed_scan_blocks,
)

VALID_COMPONENTS = (
    "ocean-latlon",
    "ocean-mpas",
    "atm-fv3-duo",
    "atm-latlon",
    "atm-mpas",
)
VALID_MODES = ("fwd", "fwd-grad")
VALID_PRECISIONS = ("float32", "float64")
VALID_BAROTROPIC_SOLVERS = ("implicit_cn", "explicit_substep")

_HLO_MATERIALIZATION_OPS = (
    "pad",
    "concatenate",
    "dynamic-update-slice",
    "dynamic-slice",
    "while",
    "fusion",
    "gather",
    "scatter",
)


def _hlo_op_regex(op_name: str) -> re.Pattern[str]:
    """Match an XLA HLO opcode ``[ROOT] lhs = <shape> op_name(`` (ignores comments/metadata/compound opcodes)."""
    return re.compile(
        rf"^\s*(?:ROOT\s+)?(?!//)[^\s=]+\s*=\s*(?:(?!metadata=)[^\n])*?(?<![A-Za-z0-9_-]){re.escape(op_name)}\(",
        re.MULTILINE,
    )


def count_hlo_materializations(hlo_text: str) -> dict[str, int]:
    """Count key XLA HLO opcodes in post-optimization compiled HLO text."""
    return {
        op: len(_hlo_op_regex(op).findall(hlo_text))
        for op in _HLO_MATERIALIZATION_OPS
    }


def _block_tree(tree: Any) -> None:
    import jax

    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _process_peak_memory_mb() -> float | None:
    """Cumulative process-wide peak device memory in MiB (None if unsupported)."""
    import jax

    peaks: list[int] = []
    for dev in jax.local_devices():
        stats_fn = getattr(dev, "memory_stats", None)
        if stats_fn is None:
            continue
        try:
            stats = stats_fn()
        except Exception:
            continue
        if isinstance(stats, dict) and "peak_bytes_in_use" in stats:
            peaks.append(int(stats["peak_bytes_in_use"]))
    if not peaks:
        return None
    return max(peaks) / (1024.0 * 1024.0)


def _device_label() -> str:
    import jax

    devs = jax.local_devices()
    if not devs:
        return "unknown"
    kind = getattr(devs[0], "device_kind", None) or str(devs[0].platform)
    return f"{len(devs)}x {kind}"


@contextmanager
def _precision_context(precision: str):
    """Apply explicit precision policy and restore prior global state on exit."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Unknown precision {precision!r}; expected one of {VALID_PRECISIONS}"
        )
    import jax
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

    prev_x64 = bool(jax.config.jax_enable_x64)
    prev_policy = get_policy()
    try:
        if precision == "float64":
            jax.config.update("jax_enable_x64", True)
            set_policy(PrecisionPolicy.fp64())
        else:
            jax.config.update("jax_enable_x64", False)
            set_policy(PrecisionPolicy.fp32())
        yield
    finally:
        set_policy(prev_policy)
        jax.config.update("jax_enable_x64", prev_x64)


def _assert_state_precision(state: Any, precision: str, where: str) -> None:
    """Verify floating leaves of *state* match the declared *precision*."""
    import jax
    import jax.numpy as jnp

    want = np.dtype(precision)
    for leaf in jax.tree_util.tree_leaves(state):
        dt = getattr(leaf, "dtype", None)
        if dt is not None and jnp.issubdtype(dt, jnp.floating):
            if np.dtype(dt) != want:
                raise AssertionError(
                    f"{where}: state floating leaf has dtype {np.dtype(dt)}, "
                    f"expected {want}"
                )


def _compile_and_census(
    fn: Callable,
    args: tuple,
    *,
    dump_hlo_path: Path | None = None,
) -> tuple[Any, float, dict[str, int] | None, dict[str, int] | None]:
    """Trace + lower + compile *fn* once and inspect post-opt XLA HLO."""
    import jax

    t0 = time.perf_counter()
    compiled = jax.jit(fn).lower(*args).compile()
    compile_s = time.perf_counter() - t0

    hlo_text = compiled.as_text()
    if hlo_text:
        if dump_hlo_path is not None:
            dump_hlo_path.parent.mkdir(parents=True, exist_ok=True)
            dump_hlo_path.write_text(hlo_text)
        return (
            compiled,
            float(compile_s),
            count_hlo_materializations(hlo_text),
            count_collectives(hlo_text),
        )
    return compiled, float(compile_s), None, None


def _time_isolated_phase(
    fn: Callable,
    args: tuple,
    *,
    n_warmup: int,
    n_timing: int,
) -> float:
    """Measure warm median ms of a pure stateless phase function."""
    compiled, _compile_s, _ops, _colls = _compile_and_census(fn, args)
    for _ in range(n_warmup):
        out = compiled(*args)
        _block_tree(out)

    times_ms: list[float] = []
    for _ in range(n_timing):
        t0 = time.perf_counter()
        out = compiled(*args)
        _block_tree(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(np.asarray(times_ms, dtype=np.float64)))


def _time_step_with_scan(
    advance: Callable[[Any], Any],
    state: Any,
    *,
    block_steps: int,
    n_blocks: int,
    probe_steps: int,
    dump_hlo_path: Path | None = None,
    sync_label: str = "dycore_bench",
) -> dict[str, Any]:
    """Measure single-step HLO census + fused scan throughput & probe latency."""
    import jax

    jitted_advance = jax.jit(advance)
    _compiled, compile_s, hlo_ops, hlo_colls = _compile_and_census(
        jitted_advance, (state,), dump_hlo_path=dump_hlo_path
    )
    final_state, metrics = timed_scan_blocks(
        jitted_advance,
        state,
        block_steps=block_steps,
        n_blocks=n_blocks,
        probe_steps=probe_steps,
        sync_label=sync_label,
    )
    return {
        "compile_s": compile_s,
        "scan_compile_s": float(metrics["scan_compile_ms"]) / 1000.0,
        "fused_step_ms": float(metrics["fused_step_ms"]),
        "step_latency_ms": float(metrics["step_latency_ms"]),
        "hlo_ops": hlo_ops,
        "hlo_collectives": hlo_colls,
        "output": final_state,
    }


def _time_fwd_grad_matched(
    loss_fn: Callable[[Any], Any],
    prog_init: Any,
    *,
    n_warmup: int,
    n_timing: int,
) -> dict[str, Any]:
    """Time matched forward-only loss vs value_and_grad on prognostic leaves."""
    import jax

    fwd_ms = _time_isolated_phase(
        loss_fn, (prog_init,), n_warmup=n_warmup, n_timing=n_timing
    )
    vg_fn = jax.value_and_grad(loss_fn)
    compiled, compile_s, hlo_ops, _colls = _compile_and_census(vg_fn, (prog_init,))

    out = None
    for _ in range(max(1, n_warmup)):
        out = compiled(prog_init)
        _block_tree(out)

    times_ms: list[float] = []
    for _ in range(n_timing):
        t0 = time.perf_counter()
        out = compiled(prog_init)
        _block_tree(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    val, grads = out
    grad_leaves = jax.tree_util.tree_leaves(grads)
    grad_finite = bool(np.isfinite(float(val)) and state_all_finite(grads))
    grad_nonzero = bool(
        any(float(np.max(np.abs(np.asarray(g)))) > 0.0 for g in grad_leaves)
    )
    vg_ms = float(np.median(np.asarray(times_ms, dtype=np.float64)))
    return {
        "compile_s": round(compile_s, 4),
        "matched_fwd_loss_ms": round(fwd_ms, 4),
        "fwd_grad_ms": round(vg_ms, 4),
        "ratio_vs_matched_fwd": round(vg_ms / max(fwd_ms, 1e-9), 3),
        "grad_finite": grad_finite,
        "grad_nonzero": grad_nonzero,
        "hlo_ops": hlo_ops,
    }


# ---------------------------------------------------------------------------
# Component builders & phase isolators
# ---------------------------------------------------------------------------

def _bench_ocean_latlon(args: argparse.Namespace) -> dict[str, Any]:
    import jax.numpy as jnp
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.barotropic_implicit_latlon_cgrid import (
        barotropic_implicit_latlon_cgrid,
    )
    from legoesm.ocean.dynamics.barotropic_latlon_cgrid import (
        barotropic_substeps_latlon_cgrid,
    )
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import (
        latlon_cgrid_ocean_baroclinic_tendencies,
    )
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.physics.vertical_mixing.implicit_solver import (
        build_dz_half,
        implicit_vertical_diffusion_ocean_pair,
    )
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import (
        compute_layer_thickness,
        create_ocean_z_star,
    )

    n_lat = int(args.n_lat)
    n_lon = 2 * n_lat
    nlev = int(args.nlev)
    dt = float(args.dt)
    grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
    z_coord = create_ocean_z_star(n_levels=nlev)
    cfg = LatLonCGridOceanConfig.from_flat(
        barotropic_solver=args.barotropic_solver
    )
    model = LatLonCGridOceanModel(grid, z_coord, cfg)
    state = rest_state_latlon_cgrid_ocean(grid, z_coord)
    # Non-zero masked SSH perturbation so implicit_cn CG has a non-zero residual.
    eta_pert = (
        jnp.asarray(0.05, dtype=state.eta.data.dtype)
        * jnp.cos(grid.lat2d).astype(state.eta.data.dtype)
        * jnp.sin(grid.lon2d).astype(state.eta.data.dtype)
        * state.land_mask.data
    )
    state = state._replace(eta=state.eta.replace(data=state.eta.data + eta_pert))
    model._ensure_vertex_mask(state)
    _assert_state_precision(state, args.precision, "ocean-latlon")

    def _advance(st):
        return model._step_impl(st, dt)

    dump_path = (
        Path(args.dump_hlo_dir) / "ocean_latlon_step.hlo.txt"
        if args.dump_hlo_dir
        else None
    )
    full = _time_step_with_scan(
        _advance,
        state,
        block_steps=args.block_steps,
        n_blocks=args.n_blocks,
        probe_steps=args.n_timing,
        dump_hlo_path=dump_path,
        sync_label="ocean_latlon",
    )
    finite = state_all_finite(full["output"])

    # Isolated phases (no forcing/sponge — same dynamics-only setup as _advance)
    p_bc = _time_isolated_phase(
        lambda st: latlon_cgrid_ocean_baroclinic_tendencies(
            st, grid, z_coord, cfg, vertex_mask=model._vertex_mask, dt=dt
        ),
        (state,),
        n_warmup=args.n_warmup,
        n_timing=args.n_timing,
    )
    if args.barotropic_solver == "implicit_cn":
        bt_fn = lambda st: barotropic_implicit_latlon_cgrid(st, dt, grid, z_coord, cfg)
    else:
        n_sub = int(cfg.barotropic.n_barotropic_substeps)
        bt_fn = lambda st: barotropic_substeps_latlon_cgrid(
            st, dt / n_sub, n_sub, grid, z_coord, cfg
        )
    p_bt = _time_isolated_phase(
        bt_fn, (state,), n_warmup=args.n_warmup, n_timing=args.n_timing
    )

    h_k = compute_layer_thickness(state.eta.data, state.H_bathy.data, z_coord)
    dz_half = build_dz_half(h_k)
    K_v = jnp.full(dz_half.shape, cfg.K_v, dtype=state.T.data.dtype)
    p_vm = _time_isolated_phase(
        lambda T_i, S_i: implicit_vertical_diffusion_ocean_pair(
            T_i, S_i, K_v, h_k, dz_half, dt
        ),
        (state.T.data, state.S.data),
        n_warmup=args.n_warmup,
        n_timing=args.n_timing,
    )

    fwd_grad = None
    if args.mode == "fwd-grad":
        prog0 = (state.T.data, state.S.data, state.eta.data, state.u.data, state.v.data)

        def _loss(prog):
            T_d, S_d, eta_d, u_d, v_d = prog
            st_in = state._replace(
                T=state.T.replace(data=T_d),
                S=state.S.replace(data=S_d),
                eta=state.eta.replace(data=eta_d),
                u=state.u.replace(data=u_d),
                v=state.v.replace(data=v_d),
            )
            nxt = _advance(st_in)
            return jnp.sum(nxt.T.data ** 2) + jnp.sum(nxt.eta.data ** 2)

        fwd_grad = _time_fwd_grad_matched(
            _loss, prog0, n_warmup=args.n_warmup, n_timing=args.n_timing
        )

    return _assemble_record(
        component="ocean-latlon",
        grid_desc=f"LL{n_lat}x{n_lon}xL{nlev}",
        n_cells=n_lat * n_lon,
        nlev=nlev,
        dt=dt,
        args=args,
        full=full,
        phases={
            "baroclinic_tendencies_ms": p_bc,
            "barotropic_solve_ms": p_bt,
            "vertical_mixing_ts_pair_ms": p_vm,
        },
        finite=finite,
        fwd_grad=fwd_grad,
        resolved_config={
            "barotropic_solver": args.barotropic_solver,
            "ssh_perturbation_m": 0.05,
            "implicit_vertical_mixing": bool(cfg.implicit_vertical_mixing),
        },
    )


def _bench_ocean_mpas(args: argparse.Namespace) -> dict[str, Any]:
    import jax.numpy as jnp
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.barotropic_implicit_mpas import (
        barotropic_implicit_mpas,
    )
    from legoesm.ocean.dynamics.barotropic_mpas import barotropic_substeps_mpas
    from legoesm.ocean.dynamics.ocean_model_mpas import (
        MPASOceanConfig,
        MPASOceanModel,
    )
    from legoesm.ocean.dynamics.ocean_pe_mpas import (
        mpas_ocean_baroclinic_tendencies,
    )
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.physics.vertical_mixing.implicit_solver import (
        build_dz_half,
        implicit_vertical_diffusion_ocean,
    )
    from legoesm.ocean.vertical import (
        compute_layer_thickness,
        create_ocean_z_star,
    )

    level = int(args.subdivision)
    nlev = int(args.nlev)
    dt = float(args.dt)
    lloyd = 3
    mesh = create_voronoi_mesh(subdivision_level=level, lloyd_iterations=lloyd)
    z_coord = create_ocean_z_star(n_levels=nlev)
    cfg = MPASOceanConfig(barotropic_solver=args.barotropic_solver)
    model = MPASOceanModel(mesh, z_coord, cfg)
    state = rest_state_mpas_ocean(mesh, z_coord)
    eta_pert = (
        jnp.asarray(0.05, dtype=state.eta.data.dtype)
        * jnp.cos(mesh.latCell).astype(state.eta.data.dtype)
        * jnp.sin(mesh.lonCell).astype(state.eta.data.dtype)
        * state.land_mask.data
    )
    state = state._replace(eta=state.eta.replace(data=state.eta.data + eta_pert))
    _assert_state_precision(state, args.precision, "ocean-mpas")

    def _advance(st):
        return model._step_impl(st, dt)

    dump_path = (
        Path(args.dump_hlo_dir) / "ocean_mpas_step.hlo.txt"
        if args.dump_hlo_dir
        else None
    )
    full = _time_step_with_scan(
        _advance,
        state,
        block_steps=args.block_steps,
        n_blocks=args.n_blocks,
        probe_steps=args.n_timing,
        dump_hlo_path=dump_path,
        sync_label="ocean_mpas",
    )
    finite = state_all_finite(full["output"])

    p_bc = _time_isolated_phase(
        lambda st: mpas_ocean_baroclinic_tendencies(st, mesh, z_coord, cfg),
        (state,),
        n_warmup=args.n_warmup,
        n_timing=args.n_timing,
    )
    if args.barotropic_solver == "implicit_cn":
        bt_fn = lambda st: barotropic_implicit_mpas(st, mesh, z_coord, cfg, dt)
    else:
        n_sub = int(cfg.n_barotropic_substeps)
        bt_fn = lambda st: barotropic_substeps_mpas(
            st, mesh, z_coord, cfg, dt / n_sub, n_sub
        )
    p_bt = _time_isolated_phase(
        bt_fn, (state,), n_warmup=args.n_warmup, n_timing=args.n_timing
    )

    h_k = compute_layer_thickness(state.eta.data, state.H_bathy.data, z_coord)
    dz_half = build_dz_half(h_k)
    K_v = jnp.full(dz_half.shape, cfg.K_v, dtype=state.T.data.dtype)
    # Mirrors ocean_model_mpas.py's current separate T/S vertical mixing calls.
    p_vm = _time_isolated_phase(
        lambda T_i, S_i: (
            implicit_vertical_diffusion_ocean(T_i, K_v, h_k, dz_half, dt),
            implicit_vertical_diffusion_ocean(S_i, K_v, h_k, dz_half, dt),
        ),
        (state.T.data, state.S.data),
        n_warmup=args.n_warmup,
        n_timing=args.n_timing,
    )

    fwd_grad = None
    if args.mode == "fwd-grad":
        prog0 = (state.T.data, state.S.data, state.eta.data, state.u.data)

        def _loss(prog):
            T_d, S_d, eta_d, u_d = prog
            st_in = state._replace(
                T=state.T.replace(data=T_d),
                S=state.S.replace(data=S_d),
                eta=state.eta.replace(data=eta_d),
                u=state.u.replace(data=u_d),
            )
            nxt = _advance(st_in)
            return jnp.sum(nxt.T.data ** 2) + jnp.sum(nxt.eta.data ** 2)

        fwd_grad = _time_fwd_grad_matched(
            _loss, prog0, n_warmup=args.n_warmup, n_timing=args.n_timing
        )

    return _assemble_record(
        component="ocean-mpas",
        grid_desc=f"MPAS-I{level}({mesh.nCells})xL{nlev}",
        n_cells=int(mesh.nCells),
        nlev=nlev,
        dt=dt,
        args=args,
        full=full,
        phases={
            "baroclinic_tendencies_ms": p_bc,
            "barotropic_solve_ms": p_bt,
            "vertical_mixing_ts_separate_ms": p_vm,
        },
        finite=finite,
        fwd_grad=fwd_grad,
        resolved_config={
            "barotropic_solver": args.barotropic_solver,
            "lloyd_iterations": lloyd,
            "ssh_perturbation_m": 0.05,
            "implicit_vertical_mixing": bool(cfg.implicit_vertical_mixing),
        },
    )


def _bench_atm_latlon(args: argparse.Namespace) -> dict[str, Any]:
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig,
        CGridLatLonPrimitiveEquationModel,
        hydrostatic_to_cgrid,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_init_latlon,
    )
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    n_lat = int(args.n_lat)
    n_lon = 2 * n_lat
    nlev = int(args.nlev)
    dt = float(args.dt)
    grid = create_latlon_grid(
        n_lat=n_lat, n_lon=n_lon, radius=constants.R_earth, omega=constants.Omega
    )
    sigma = create_sigma_coordinate(n_levels=nlev)
    cfg = CGridLatLonPrimitiveEquationConfig(
        fix_mass=True,
        use_polar_filter=True,
        use_ppm_transport=True,
        time_integrator="ssp_rk3",
    )
    model = CGridLatLonPrimitiveEquationModel(grid, sigma, cfg, dt=dt)
    state = hydrostatic_to_cgrid(held_suarez_init_latlon(grid, sigma), grid)
    _assert_state_precision(state, args.precision, "atm-latlon")

    def _advance(st):
        out = model._step_cgrid_impl(st, dt)
        return out[0] if isinstance(out, tuple) else out

    dump_path = (
        Path(args.dump_hlo_dir) / "atm_latlon_step.hlo.txt"
        if args.dump_hlo_dir
        else None
    )
    full = _time_step_with_scan(
        _advance,
        state,
        block_steps=args.block_steps,
        n_blocks=args.n_blocks,
        probe_steps=args.n_timing,
        dump_hlo_path=dump_path,
        sync_label="atm_latlon",
    )
    finite = state_all_finite(full["output"])

    fwd_grad = None
    if args.mode == "fwd-grad":
        prog0 = (state.u, state.v, state.T, state.p_s)

        def _loss(prog):
            u_d, v_d, T_d, ps_d = prog
            nxt = _advance(state._replace(u=u_d, v=v_d, T=T_d, p_s=ps_d))
            return jnp.sum(nxt.T ** 2) + jnp.sum(nxt.p_s ** 2)

        fwd_grad = _time_fwd_grad_matched(
            _loss, prog0, n_warmup=args.n_warmup, n_timing=args.n_timing
        )

    return _assemble_record(
        component="atm-latlon",
        grid_desc=f"LL{n_lat}x{n_lon}xL{nlev}",
        n_cells=n_lat * n_lon,
        nlev=nlev,
        dt=dt,
        args=args,
        full=full,
        phases={"dycore_step_fused_ms": full["fused_step_ms"]},
        finite=finite,
        fwd_grad=fwd_grad,
        resolved_config={
            "fix_mass": True,
            "use_polar_filter": True,
            "use_ppm_transport": True,
            "time_integrator": "ssp_rk3",
        },
    )


def _bench_atm_mpas(args: argparse.Namespace) -> dict[str, Any]:
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig,
        MPASPrimitiveEquationModel,
    )
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.mesh import create_voronoi_device_mesh

    _repo_root = str(_BENCH_DIR.parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from tests.test_cases.baroclinic_wave import (
        build_sharded_baroclinic_wave_state_mpas,
    )

    level = int(args.subdivision)
    nlev = int(args.nlev)
    dt = float(args.dt)
    lloyd = 3
    mesh = create_voronoi_mesh(subdivision_level=level, lloyd_iterations=lloyd)
    sigma = create_sigma_coordinate(n_levels=nlev)
    cfg = MPASPrimitiveEquationConfig()
    model = MPASPrimitiveEquationModel(mesh, sigma, cfg)
    dev_cfg = create_voronoi_device_mesh(
        nCells=mesh.nCells, nEdges=mesh.nEdges, nVertices=mesh.nVertices, n_devices=1
    )
    state = build_sharded_baroclinic_wave_state_mpas(mesh, sigma, dev_cfg)
    _assert_state_precision(state, args.precision, "atm-mpas")

    def _advance(st):
        out = model._step_jit(st, dt)
        return out[0] if isinstance(out, tuple) else out

    dump_path = (
        Path(args.dump_hlo_dir) / "atm_mpas_step.hlo.txt"
        if args.dump_hlo_dir
        else None
    )
    full = _time_step_with_scan(
        _advance,
        state,
        block_steps=args.block_steps,
        n_blocks=args.n_blocks,
        probe_steps=args.n_timing,
        dump_hlo_path=dump_path,
        sync_label="atm_mpas",
    )
    finite = state_all_finite(full["output"])

    fwd_grad = None
    if args.mode == "fwd-grad":
        prog0 = (state.u.data, state.T.data, state.p_s.data)

        def _loss(prog):
            u_d, T_d, ps_d = prog
            st_in = state._replace(
                u=state.u.replace(data=u_d),
                T=state.T.replace(data=T_d),
                p_s=state.p_s.replace(data=ps_d),
            )
            nxt = _advance(st_in)
            return jnp.sum(nxt.T.data ** 2) + jnp.sum(nxt.p_s.data ** 2)

        fwd_grad = _time_fwd_grad_matched(
            _loss, prog0, n_warmup=args.n_warmup, n_timing=args.n_timing
        )

    return _assemble_record(
        component="atm-mpas",
        grid_desc=f"MPAS-I{level}({mesh.nCells})xL{nlev}",
        n_cells=int(mesh.nCells),
        nlev=nlev,
        dt=dt,
        args=args,
        full=full,
        phases={"dycore_step_fused_ms": full["fused_step_ms"]},
        finite=finite,
        fwd_grad=fwd_grad,
        resolved_config={
            "lloyd_iterations": lloyd,
            "time_integrator": cfg.time_integrator,
            "fix_mass": bool(cfg.fix_mass),
        },
    )


def _bench_atm_fv3_duo(args: argparse.Namespace) -> dict[str, Any]:
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3_DUO_STATE_KEYS,
        FV3DuoConfig,
        FV3DuoDynamicsModel,
        ORACLE_DAMPING,
    )
    from legoesm.grids.factory import create_fv3_duo_grid

    res = int(args.resolution)
    nlev = int(args.nlev)
    dt = float(args.dt)
    grid = create_fv3_duo_grid(res)
    cfg = FV3DuoConfig(
        **ORACLE_DAMPING, km=nlev, storage_dtype=args.precision
    )
    model = FV3DuoDynamicsModel(grid, cfg)
    state = model.dcmip16_initial_state()
    _assert_state_precision(state, args.precision, "atm-fv3-duo")

    # Validate tracer-subcycle schedule & pt_units once concretely via public step().
    model.step(state, dt)

    def _advance(st):
        out = model._step_fn(
            st["state"], st["press"], st["q"], dt, st["omga"], st["nh"]
        )
        return {k: out[k] for k in FV3_DUO_STATE_KEYS}

    dump_path = (
        Path(args.dump_hlo_dir) / "atm_fv3_duo_step.hlo.txt"
        if args.dump_hlo_dir
        else None
    )
    full = _time_step_with_scan(
        _advance,
        state,
        block_steps=args.block_steps,
        n_blocks=args.n_blocks,
        probe_steps=args.n_timing,
        dump_hlo_path=dump_path,
        sync_label="atm_fv3_duo",
    )
    finite = state_all_finite(full["output"])

    fwd_grad = None
    if args.mode == "fwd-grad":
        prog0 = (state["state"]["pt"], state["state"]["u"], state["state"]["v"])

        def _loss(prog):
            pt_d, u_d, v_d = prog
            st_in = dict(state)
            st_in["state"] = {**state["state"], "pt": pt_d, "u": u_d, "v": v_d}
            nxt = _advance(st_in)
            return jnp.sum(nxt["state"]["pt"] ** 2)

        fwd_grad = _time_fwd_grad_matched(
            _loss, prog0, n_warmup=args.n_warmup, n_timing=args.n_timing
        )

    return _assemble_record(
        component="atm-fv3-duo",
        grid_desc=f"C{res}xL{nlev}",
        n_cells=6 * res * res,
        nlev=nlev,
        dt=dt,
        args=args,
        full=full,
        phases={"dycore_step_fused_ms": full["fused_step_ms"]},
        finite=finite,
        fwd_grad=fwd_grad,
        resolved_config={
            "storage_dtype": args.precision,
            "oracle_damping": dict(ORACLE_DAMPING),
            "k_split": int(cfg.k_split),
            "n_split": int(cfg.n_split),
        },
    )


_DISPATCH: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "ocean-latlon": _bench_ocean_latlon,
    "ocean-mpas": _bench_ocean_mpas,
    "atm-fv3-duo": _bench_atm_fv3_duo,
    "atm-latlon": _bench_atm_latlon,
    "atm-mpas": _bench_atm_mpas,
}


def _assemble_record(
    *,
    component: str,
    grid_desc: str,
    n_cells: int,
    nlev: int,
    dt: float,
    args: argparse.Namespace,
    full: dict[str, Any],
    phases: dict[str, float],
    finite: bool,
    fwd_grad: dict[str, Any] | None,
    resolved_config: dict[str, Any],
) -> dict[str, Any]:
    import jax
    import jaxlib

    tp = tidy_throughput_fields(
        dt_seconds=dt,
        time_per_step_ms=full["fused_step_ms"],
        total_cells=n_cells * nlev,
    )
    comp_family = "ocean" if component.startswith("ocean-") else "atmosphere"
    meta = scaling_metadata(
        grid=component,
        component=comp_family,
        resolution=grid_desc,
        n_levels=nlev,
        precision=args.precision,
    )
    pm = _process_peak_memory_mb()
    return {
        "component": component,
        "grid": grid_desc,
        "precision": args.precision,
        "mode": args.mode,
        "dt_s": dt,
        "schedule": {
            "block_steps": int(args.block_steps),
            "n_blocks": int(args.n_blocks),
            "n_warmup": int(args.n_warmup),
            "n_timing": int(args.n_timing),
        },
        "resolved_config": resolved_config,
        "compile_s": round(full["compile_s"], 4),
        "scan_compile_s": round(full["scan_compile_s"], 4),
        "fused_step_ms": round(full["fused_step_ms"], 4),
        "step_latency_ms": round(full["step_latency_ms"], 4),
        "process_peak_memory_mb": round(pm, 2) if pm is not None else None,
        "sypd_fused": round(float(tp["sypd"]), 4),
        "mcells_per_s": round(float(tp["mcells_per_s"]), 4),
        "state_finite": bool(finite),
        "phases_ms": {k: round(float(v), 4) for k, v in phases.items()},
        "hlo_ops": full["hlo_ops"],
        "hlo_collectives": full["hlo_collectives"],
        "fwd_grad": fwd_grad,
        "provenance": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": git_sha(short=True),
            "backend": detect_backend(),
            "device": _device_label(),
            "jax_version": jax.__version__,
            "jaxlib_version": jaxlib.__version__,
            "xla_flags": os.environ.get("XLA_FLAGS", ""),
        },
        "metadata": meta,
    }


def format_markdown_table(records: list[dict[str, Any]]) -> str:
    """Render benchmark records as a Markdown table with provenance header."""
    if not records:
        return "_No benchmark records._\n"
    prov = records[0]["provenance"]
    lines = [
        "# Dycore Phase-Breakdown Baseline",
        "",
        f"- **Commit:** `{prov['git_sha']}` | **Backend:** `{prov['backend']}` "
        f"({prov['device']}) | **JAX:** `{prov['jax_version']}` / "
        f"`jaxlib {prov['jaxlib_version']}`",
        f"- **XLA_FLAGS:** `{prov['xla_flags'] or '(unset)'}`",
        "",
        "| Component | Grid | Prec | Compile (s) | Fused (ms) | Step Lat (ms) | SYPD (fused) | Proc Peak MB | Phases (ms) | HLO pad/cat/dus/while |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in records:
        pm = (
            f"{r['process_peak_memory_mb']:.1f}"
            if r["process_peak_memory_mb"] is not None
            else "n/a"
        )
        ph = ", ".join(
            f"{k.removesuffix('_ms')}={v:.2f}" for k, v in r["phases_ms"].items()
        )
        ho = r["hlo_ops"]
        hlo_s = (
            f"{ho['pad']}/{ho['concatenate']}/{ho['dynamic-update-slice']}/{ho['while']}"
            if ho is not None
            else "unavailable"
        )
        lines.append(
            f"| {r['component']} | {r['grid']} | {r['precision']} | "
            f"{r['compile_s']:.2f} | {r['fused_step_ms']:.2f} | "
            f"{r['step_latency_ms']:.2f} | {r['sypd_fused']:.2f} | "
            f"{pm} | {ph} | {hlo_s} |"
        )
    if any(r.get("fwd_grad") is not None for r in records):
        lines.extend([
            "",
            "## Forward + Gradient (Matched Loss Baseline)",
            "",
            "| Component | Grid | Fwd+Grad Compile (s) | Matched Fwd (ms) | Fwd+Grad (ms) | Ratio | Finite / Nonzero |",
            "|---|---|---:|---:|---:|---:|---|",
        ])
        for r in records:
            fg = r.get("fwd_grad")
            if fg is None:
                continue
            lines.append(
                f"| {r['component']} | {r['grid']} | {fg['compile_s']:.2f} | "
                f"{fg['matched_fwd_loss_ms']:.2f} | {fg['fwd_grad_ms']:.2f} | "
                f"{fg['ratio_vs_matched_fwd']:.2f}x | "
                f"{fg['grad_finite']} / {fg['grad_nonzero']} |"
            )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 0/1 dycore phase-breakdown benchmark harness."
    )
    p.add_argument(
        "--component",
        default="ocean-latlon",
        choices=(*VALID_COMPONENTS, "all"),
        help="Dycore component to benchmark (or 'all').",
    )
    p.add_argument(
        "--precision",
        default="float32",
        choices=VALID_PRECISIONS,
        help="Working/storage precision policy.",
    )
    p.add_argument(
        "--mode",
        default="fwd",
        choices=VALID_MODES,
        help="Benchmark forward-only ('fwd') or forward + value_and_grad ('fwd-grad').",
    )
    p.add_argument("--n-lat", type=int, default=32, help="Lat-lon latitude count (n_lon=2*n_lat).")
    p.add_argument("--resolution", type=int, default=16, help="FV3 cubed-sphere C-resolution.")
    p.add_argument("--subdivision", type=int, default=3, help="MPAS Voronoi subdivision level.")
    p.add_argument("--nlev", type=int, default=10, help="Vertical level count (FV3 analytic supports 5 or 10).")
    p.add_argument("--dt", type=float, default=300.0, help="Timestep [s].")
    p.add_argument(
        "--barotropic-solver",
        default="implicit_cn",
        choices=VALID_BAROTROPIC_SOLVERS,
        help="Ocean barotropic solver.",
    )
    p.add_argument("--block-steps", type=int, default=10, help="Steps per fused lax.scan block.")
    p.add_argument("--n-blocks", type=int, default=2, help="Number of timed fused scan blocks.")
    p.add_argument("--n-warmup", type=int, default=2, help="Warm-up calls for isolated phases.")
    p.add_argument("--n-timing", type=int, default=5, help="Timed calls for isolated phases & latency probe.")
    p.add_argument("--dump-hlo-dir", type=str, default=None, help="Optional directory to dump compiled XLA HLO.")
    p.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON results.")
    p.add_argument("--md-out", type=str, default=None, help="Optional path to write Markdown table.")
    return p


def _validate_args(args: argparse.Namespace) -> tuple[str, ...]:
    if args.mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {args.mode!r}; expected one of {VALID_MODES}")
    if args.precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Unknown precision {args.precision!r}; expected one of {VALID_PRECISIONS}"
        )
    if args.barotropic_solver not in VALID_BAROTROPIC_SOLVERS:
        raise ValueError(
            f"Unknown barotropic_solver {args.barotropic_solver!r}; "
            f"expected one of {VALID_BAROTROPIC_SOLVERS}"
        )
    if int(args.block_steps) < 1:
        raise ValueError(f"block_steps must be >= 1, got {args.block_steps}")
    if int(args.n_blocks) < 1:
        raise ValueError(f"n_blocks must be >= 1, got {args.n_blocks}")
    if int(args.n_warmup) < 0:
        raise ValueError(f"n_warmup must be >= 0, got {args.n_warmup}")
    if int(args.n_timing) < 1:
        raise ValueError(f"n_timing must be >= 1, got {args.n_timing}")
    targets = VALID_COMPONENTS if args.component == "all" else (args.component,)
    for comp in targets:
        if comp not in _DISPATCH:
            raise ValueError(
                f"Unknown component {comp!r}; expected one of {VALID_COMPONENTS}"
            )
    return targets


def run_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    targets = _validate_args(args)
    records: list[dict[str, Any]] = []
    with _precision_context(args.precision):
        for comp in targets:
            records.append(_DISPATCH[comp](args))
    return records


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    records = run_benchmark(args)
    md = format_markdown_table(records)
    print(md)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(records, indent=2) + "\n")
    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
