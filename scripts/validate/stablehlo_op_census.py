#!/usr/bin/env python
"""Operation census of a model building block lowered to StableHLO, checked
against what a neural-processor / Apple-GPU StableHLO target can run (#2713).

A block is lowered for the CPU (``jax.jit(f).trace(...).lower(...)``, no compile,
no run).  The census counts operations by kind, the element types they touch
(and those of function signatures), loops, dynamic dimensions, custom calls and
the largest constant.  A loop counts as counted when it is JAX's scan /
fori_loop form: ``i`` from the constant 0, the condition returning ``i < N``
itself with N a constant, and the body returning ``i + 1`` for ``i``; N is
then its trip count.  (MetalHLO's own
unroller is looser: it requires an add that mentions the counter.)  Each ``--target`` lists
its blockers; the exit status is 1 when any listed target cannot run the block.

Targets, read from MetalHLO (github.com/pedronahum/MetalHLO, commit 4461f6a,
2026-12-23), a StableHLO compiler and PJRT plugin for Apple silicon:
  metalhlo  its GPU path: the operation kinds of HLOOpKind.swift, the six LAPACK
            custom calls it routes and the result-less debug callbacks it drops.
            No complex element type; float64 is computed as float32 (Metal has
            no double), a blocker unless --allow-demotion.  CHLO operations are
            listed under notes, not as blockers: its parser refuses erf, square
            and acos unless JAX or the plugin decomposes them first (not tried).
  ane       its Neural Engine (CoreML MIL) path: the 27 operation kinds of
            MILOpTranslator.isSupported (so no boolean and/or, also as a reduce
            body), every value float16, no loops, no custom calls, no CHLO.
LAPACK custom calls in a CPU lowering are CPU-specific; another platform gets
JAX's generic lowering where one exists.

USE  (anything that imports the model runs through SLURM)
  python scripts/validate/stablehlo_op_census.py --block mpas_pe --precision fp64
  python scripts/validate/stablehlo_op_census.py --mlir saved.mlir --target ane
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import math
import re
import sys

_STRUCT = {"func.func", "func.return", "func.call", "stablehlo.return"}
_BITWISE = {"and", "or", "xor", "not", "popcnt", "count_leading_zeros", "shift_left",
            "shift_right_arithmetic", "shift_right_logical"}
_METAL = {"stablehlo." + k for k in (
    "add subtract multiply divide remainder maximum minimum power negate abs exponential log "
    "sqrt rsqrt sine cosine tanh floor ceil sign not and or xor count_leading_zeros tan atan2 "
    "logistic is_finite exponential_minus_one log_plus_one cbrt round_nearest_afz "
    "round_nearest_even popcnt shift_left shift_right_arithmetic shift_right_logical complex "
    "real imag convert bitcast_convert reduce_precision dot dot_general transpose reshape "
    "broadcast_in_dim dynamic_broadcast_in_dim dynamic_reshape reverse convolution reduce "
    "all_reduce reduce_window select_and_scatter triangular_solve cholesky "
    "batch_norm_inference batch_norm_training batch_norm_grad fft sort compare select clamp "
    "slice dynamic_slice dynamic_update_slice pad dynamic_pad gather dynamic_gather scatter "
    "concatenate rng rng_bit_generator constant while if case iota dynamic_iota map "
    "uniform_quantize uniform_dequantize tuple get_tuple_element optimization_barrier "
    "custom_call composite fma").split()}
_ANE = {"stablehlo." + k for k in (
    "constant add subtract multiply divide maximum minimum reshape transpose broadcast_in_dim "
    "dot dot_general convolution negate abs exponential tanh logistic reduce concatenate "
    "slice compare select power log sqrt rsqrt").split()}
_METAL_CALLS = re.compile(r"lapack_[sd](potrf|trsm|gesdd|syevd|geqrf|orgqr)_ffi|"
                          r"xla_ffi_python_cpu_callback")  # result-less only (see census)
TARGETS = {"metalhlo": dict(ops=_METAL, ok={"f32", "f16", "bf16", "i1", "i8", "i16", "i32",
                                             "i64", "ui8", "ui16", "ui32", "ui64"},
                            demote={"f64": "f32"}),
           "ane": dict(ops=_ANE, ok={"f16", "i1"},
                       demote={"f64": "f16", "f32": "f16", "bf16": "f16"})}
_OP = re.compile(r'^\s*(?:%[^=]*=\s*)?"?((?:stablehlo|chlo|mhlo|func|sdy)\.\w+|call(?= @))')
_TT = re.compile(r"tensor<((?:[0-9?]+x)*)(complex<f\d+>|[a-z]+\d*[A-Za-z0-9]*)>")
_INT = re.compile(r"\s*(%[\w#.]+) = stablehlo\.constant dense<(-?\d+)> : tensor<[iu]\d+>")
_LT = re.compile(r"\s*(%[\w#.]+) = stablehlo\.compare\s+LT,\s*(%[\w#.]+),\s*(%[\w#.]+)")
_ITER = re.compile(r"(%[\w#.]+) = (%[\w#.]+)")   # stablehlo.while(%iterArg = %init, ...)
_ADD = re.compile(r"\s*(%[\w#.]+) = stablehlo\.add\s+(%[\w#.]+),\s*(%[\w#.]+)")
_RET = re.compile(r"(\s*)stablehlo\.return\s+(.*?)\s*:")
_BYTES = {"f64": 8, "i64": 8, "ui64": 8, "complex<f64>": 16, "complex<f32>": 8,
          "f32": 4, "i32": 4, "ui32": 4, "f16": 2, "bf16": 2, "i16": 2, "ui16": 2}


def census(text: str) -> dict:
    """Counts from StableHLO text: ops by kind, ops touching each element type,
    loops, dynamic dims, custom-call targets, largest constant."""
    ops, by_type, calls = collections.Counter(), collections.Counter(), collections.Counter()
    bodies = collections.Counter()  # compact `reduce ... applies <op>` bodies
    n_dyn, big, bounds, cond, ints, init, sig = 0, (0, ""), [], None, {}, {}, set()
    body = []  # [indent, iv, N, position of iv, name of iv + 1] of open loop bodies
    for line in text.splitlines():
        k = _INT.match(line)
        if k:
            ints[k.group(1)] = int(k.group(2))
        a, rt = _ADD.match(line), _RET.match(line)
        for e in body[:]:
            if a and e[1] in a.group(2, 3) and ints.get(
                    a.group(3) if a.group(2) == e[1] else a.group(2)) == 1:
                e[4] = a.group(1)
            if rt and len(rt.group(1)) == e[0] + 2:  # the body's own return
                v = [x.strip() for x in rt.group(2).split(",")]
                if e[4] and e[3] < len(v) and v[e[3]] == e[4]:
                    bounds.append(e[2])  # carries iv + 1 forward: N trips
                body.remove(e)
        if cond is not None:  # cond region of a pretty-printed while
            lt = _LT.match(line)
            if lt and ints.get(init.get(lt.group(2))) == 0 and lt.group(3) in ints:
                cond = (lt.group(2), ints[lt.group(3)], lt.group(1))
            if rt:  # the last return before `} do {` is the condition's own
                ret = rt.group(2)
            do = re.match(r"(\s*)\} do \{", line)
            if do:
                if isinstance(cond, tuple) and ret == cond[2]:  # it returns `iv < N` itself
                    body.append([len(do.group(1)), cond[0], cond[1], list(init).index(cond[0]),
                                 None])
                cond = None
        m = _OP.match(line)
        if not m:
            continue
        op = "func.call" if m.group(1) == "call" else m.group(1)
        ops[op] += 1
        if op == "stablehlo.while" and "stablehlo.while(" in line:
            cond, ret, init = "", None, dict(_ITER.findall(line.split("stablehlo.while(", 1)[1]))
        types = [(d, t) for d, t in _TT.findall(line) if t != "index"]  # index: layout attrs
        if op == "func.func":
            sig.update(t for _, t in types)
            n_dyn += any("?" in d for d, _ in types)
        if op in _STRUCT:
            continue
        r = re.search(r"\) applies ((?:stablehlo|chlo)\.\w+)", line)  # compact reduce body
        if r:
            bodies[r.group(1)] += 1
        by_type.update({t for _, t in types})
        if ({op[10:], r.group(1)[10:] if r else ""} & _BITWISE
                and {"i64", "ui64"} & {t for _, t in types}):
            by_type["64-bit integer bitwise"] += 1
        n_dyn += any("?" in d for d, _ in types)
        if op == "stablehlo.custom_call":
            c = re.search(r"custom_call\s*@([\w.]+)|call_target_name\s*=\s*\"([\w.]+)\"", line)
            name = (c.group(1) or c.group(2)) if c else "?"
            if "callback" in name and line.lstrip().startswith("%"):
                name += ":returns"  # a host round trip (pure_callback, eqx.error_if)
            calls[name] += 1
        if op == "stablehlo.constant" and types:
            dims, t = types[-1]
            nb = math.prod(int(d) for d in dims.split("x") if d) * _BYTES.get(t, 1)
            big = max(big, (nb, f"tensor<{dims}{t}>"))
    return dict(n_ops=sum(v for k, v in ops.items() if k not in _STRUCT),
                ops=dict(ops.most_common()), reduce_bodies=dict(bodies), ops_by_type=dict(by_type),
                signature_types=sorted(sig), custom_calls=dict(calls), dynamic_shape_ops=n_dyn,
                loops={k: ops.get("stablehlo." + k, 0) for k in ("while", "case", "if")},
                while_trip_counts=sorted(bounds),
                while_not_counted=ops["stablehlo.while"] - len(bounds),
                largest_constant_bytes=big[0], largest_constant=big[1])


def blockers(c: dict, target: str, allow_demotion: bool = False) -> list[str]:
    """What stops ``target`` running a block with census ``c`` (empty = none)."""
    t = TARGETS[target]
    kinds = collections.Counter(c["ops"]) + collections.Counter(c.get("reduce_bodies", {}))
    out = [f"op {k} x{v}" for k, v in kinds.items() if k not in t["ops"] and k not in _STRUCT
           and (k.startswith("stablehlo.") or target == "ane" and k.startswith("chlo."))]
    types = dict(c["ops_by_type"])
    types.update({k: "signature" for k in c.get("signature_types", ()) if k not in types})
    for ty, v in types.items():
        if ty in t["ok"]:
            continue
        if ty in t["demote"]:
            if not allow_demotion:
                out.append(f"{ty} computed as {t['demote'][ty]} ({v} ops)")
        else:
            out.append(f"element type {ty} ({v} ops)")
    bad = {k: v for k, v in c["custom_calls"].items()
           if target == "ane" or not _METAL_CALLS.fullmatch(k)}
    out += [f"custom_call @{k} x{v}" for k, v in bad.items()]
    if c["dynamic_shape_ops"]:
        out.append(f"dynamic shapes ({c['dynamic_shape_ops']} ops)")
    if target == "ane":
        out += [f"{k} x{v}" for k, v in c["loops"].items() if v]
    return out


def notes(c: dict, target: str) -> list[str]:
    """Costs, not blockers.  Through the PJRT plugin MetalHLO unrolls counted loops
    of at most 1000 trips (PJRTExecutable.swift unrollStaticWhileLoops; its Swift
    API alone stops at 256) and sends a program with any other loop whole to
    Apple's MPSGraph."""
    if target != "metalhlo":
        return []
    long = [n for n in c["while_trip_counts"] if n > 1000]
    n = c["while_not_counted"] + len(long)
    chlo = sorted(k for k in c["ops"] if k.startswith("chlo."))
    return ([f"{n} loop(s) not unrollable: whole program on MPSGraph"] if n else []) + (
        [f"unrolls {sum(c['while_trip_counts']) - sum(long)} loop trips"]
        if c["while_trip_counts"] else []) + ([f"decomposed: {', '.join(chlo)}"] if chlo else [])


# --- building blocks: name -> () -> (f, args), smallest sizes the code takes ---

def _cols(ncol=4, nlev=30):
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.core.precision import get_policy
    from legoesm.thermo import saturation_mixing_ratio
    dt = get_policy().storage
    ph = jnp.broadcast_to(jnp.linspace(1.0e3, 1.0e5, nlev + 1, dtype=dt), (ncol, nlev + 1))
    pf = 0.5 * (ph[:, :-1] + ph[:, 1:])
    T = jnp.broadcast_to(jnp.linspace(210.0, 300.0, nlev, dtype=dt), (ncol, nlev))
    q = 0.8 * saturation_mixing_ratio(T, pf)
    rho = pf / (constants.R_d * T)
    dz = constants.R_d * T * (ph[:, 1:] - ph[:, :-1]) / (constants.g * pf)
    return T, q, pf, ph, rho, dz


def _latlon_sw():
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        CGridLatLonShallowWaterConfig, CGridLatLonShallowWaterModel, williamson_test5_cgrid)
    g = create_latlon_grid(24, 48)
    m = CGridLatLonShallowWaterModel(g, CGridLatLonShallowWaterConfig(), dt=300.0)
    return (lambda s: m.step(s, 300.0)), (williamson_test5_cgrid(g),)


def _cube_fv3():
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3_DUO_STATE_KEYS, FV3DuoConfig, FV3DuoDynamicsModel)
    from legoesm.core.precision import get_policy
    from legoesm.grids.factory import create_fv3_duo_grid
    m = FV3DuoDynamicsModel(create_fv3_duo_grid(12), FV3DuoConfig(
        km=5, hydrostatic=True, storage_dtype=jnp.dtype(get_policy().storage).name))

    def f(st):  # the jitted step the public step() wraps (as the phase bench)
        out = m._step_fn(st["state"], st["press"], st["q"], 300.0, st["omga"], st["nh"])
        return {k: out[k] for k in FV3_DUO_STATE_KEYS}
    return f, (m.dcmip16_initial_state(),)


def _mpas_pe():
    import jax, jax.numpy as jnp
    from legoesm import constants
    from legoesm.core.field import Field
    from legoesm.core.precision import get_policy
    from legoesm.core.state import MPASHydrostaticState
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    mesh, nl, dt = create_voronoi_mesh(2, lloyd_iterations=3), 8, get_policy().storage
    c, e = ("nCells", "nlev"), ("nEdges", "nlev")
    s0 = MPASHydrostaticState(  # resting isothermal atmosphere plus random winds
        u=Field(data=jax.random.normal(jax.random.PRNGKey(1), (mesh.nEdges, nl), dt),
                name="u", dims=e, units="m/s"),
        T=Field(data=jnp.full((mesh.nCells, nl), 250.0, dt), name="T", dims=c, units="K"),
        p_s=Field(data=jnp.full(mesh.nCells, constants.p_ref, dt), name="p_s", dims=c[:1],
                  units="Pa"),
        phis=Field(data=jnp.zeros(mesh.nCells, dt), name="phis", dims=c[:1], units="m2/s2"))
    m = MPASPrimitiveEquationModel(mesh, create_sigma_coordinate(nl), MPASPrimitiveEquationConfig())
    return (lambda s: m.step(s, 600.0)), (s0,)


def _spectral_pe():
    from legoesm.core.precision import get_policy
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig, SpectralPrimitiveEquationModel, isothermal_rest_state_spectral)
    dt = get_policy().storage
    g = create_gaussian_grid(10, allow_unsupported_backend=True, run_dtype=dt)
    sig = create_sigma_coordinate(8, dtype=dt)
    m = SpectralPrimitiveEquationModel(g, sig, SpectralPEConfig(), allow_unsupported_backend=True)
    return (lambda s: m.step(s, 600.0)), (isothermal_rest_state_spectral(g, sig),)


def _rrtmgp():
    import jax.numpy as jnp
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp_radiation import rrtmgp_radiation
    T, q, pf, ph, _, _ = _cols()
    cfg, lwp, mu = RRTMGPConfig(include_clouds=True), jnp.full_like(T, 1.0e-2), 0.5 + 0 * T[:, 0]
    f = lambda T, q: rrtmgp_radiation(T, pf, ph, T[:, -1], q, mu, cfg,  # noqa: E731
                                      cloud_path_liq=lwp, cloud_path_ice=0.1 * lwp).heating_rate
    return f, (T, q)


def _zm():
    import jax.numpy as jnp
    from legoesm.atmosphere.physics.convection.zhang_mcfarlane import (
        ZhangMcFarlaneConfig, zhang_mcfarlane_convection)
    T, q, pf, ph, _, _ = _cols()
    z, pblh = jnp.zeros_like(T), jnp.full(T.shape[:1], 1000.0, T.dtype)  # PBL height [m]
    return (lambda T, q: zhang_mcfarlane_convection(
        T, q, pf, ph, z, z, z, 600.0, ZhangMcFarlaneConfig(land_fraction="none"),
        pblh=pblh)[0]), (T, q)


def _clubb():
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.physics.turbulence import clubb as C
    T, q, pf, ph, rho, _ = _cols()
    lat = jnp.zeros(T.shape[:1], T.dtype)
    H = constants.R_d * T[:, -1:] / constants.g      # hypsometric heights above ground
    zf, zh = H * jnp.log(ph[:, -1:] / pf), H * jnp.log(ph[:, -1:] / ph)
    cfg = C.CLUBBConfig(prognostic=True, clubb_dt=600.0)
    mom = C.pack_clubb_moments(C.init_clubb_moments(*T.shape, cfg, dtype=T.dtype))
    u = jnp.full_like(T, 5.0)
    return (lambda T, q, mom: C.clubb_turbulence_prognostic(
        u, 0 * u, T, q, mom, pf, ph, zf, zh, T[:, -1] + 1.0, q[:, -1], rho, 600.0, cfg,
        lat=lat)), (T, q, mom)


def _micro(name):
    import jax.numpy as jnp
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_microphysics
    from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics
    T, q, pf, ph, rho, dz = _cols()
    z = jnp.zeros_like(T)
    h = HydrometeorState(q_c=z + 1e-4, q_r=z, q_i=z, q_s=z, q_g=z, N_c=z + 1e8, N_r=z, N_i=z)
    fn = morrison_microphysics if name == "morrison" else kessler_microphysics
    return (lambda T, q, h: fn(T, q, h, pf, ph, rho, dz, 600.0)), (T, q, h)


def _ocean():
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    g, z = create_latlon_grid(n_lat=16, n_lon=32), create_ocean_z_star(5, H_max=4000.0)
    m = LatLonCGridOceanModel(g, z, LatLonCGridOceanConfig.from_flat(  # barotropic loop as a
        enable_runtime_checks=False, differentiable_barotropic=True))  # scan, so grad lowers
    s0 = rest_state_latlon_cgrid_ocean(g, z, land_lat_threshold=90.0)
    m.prime_step_caches(s0)
    return (lambda s: m._step_impl(s, 1800.0)), (s0,)


def _sfno():
    import jax, equinox as eqx
    from legoesm.core.precision import get_policy
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.ml.sfno import SFNO, SFNOConfig
    g = create_gaussian_grid(21, allow_unsupported_backend=True, run_dtype=get_policy().storage)
    net = SFNO(SFNOConfig(in_channels=4, out_channels=4, embed_dim=32, n_blocks=2),
               g, key=jax.random.PRNGKey(0))
    p, static = eqx.partition(net, eqx.is_array)
    x = jax.numpy.zeros(g.lat2d.shape + (4,), get_policy().storage)
    return (lambda p, x: eqx.combine(p, static)(x, g)), (p, x)


def _mpas_step(cam6):
    """One production-path MPAS step (dycore + physics + post-step), exported from
    the run loop: res 2, L8, analytical aquaplanet; CAM6 suite or simple physics."""
    import tempfile
    import jax.numpy as jnp
    from legoesm.core.precision import get_policy
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.driver.mpas_diff_step import mpas_segment
    phys = (dict(radiation="rrtmg", convection="zhang_mcfarlane", turbulence="clubb",
                 microphysics="morrison", zm_land_fraction="none", cld_macmic_num_steps=3,
                 clubb_prognostic=True, clubb_liquid_partition=True, cloud_q_c_diagnostic=0.0)
            if cam6 else dict(radiation="gray", convection="sbm", turbulence="tke",
                              microphysics="kessler"))
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8, vertical_coord="hybrid"),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=1.5 * 600.0 / 86400.0, dataset="analytical", physics_update_steps=1,
        rad_update_steps=1, distributed=False,
        precision="fp64" if get_policy().storage == jnp.float64 else "fp32", **phys)
    d = ModelDriver(cfg, output_dir=tempfile.mkdtemp())
    d.setup()
    exp = d.export_mpas_step()
    return (lambda s, p: mpas_segment(exp, s, p, 1)), (exp["state"], exp["phys_state"])


BLOCKS = {"latlon_sw": _latlon_sw, "cube_fv3": _cube_fv3, "mpas_pe": _mpas_pe,
          "spectral_pe": _spectral_pe, "rrtmgp": _rrtmgp, "zm": _zm, "clubb": _clubb,
          "morrison": lambda: _micro("morrison"), "kessler": lambda: _micro("kessler"),
          "ocean": _ocean, "sfno": _sfno, "mpas_step_simple": lambda: _mpas_step(False),
          "mpas_step_cam6": lambda: _mpas_step(True)}
_NEEDS_X64 = {"spectral_pe", "sfno"}  # Gaussian grids refuse x64 off, even at float32


def lower_block(name: str, precision: str = "fp32", grad: bool = False,
                x64: bool | None = None) -> str:
    """StableHLO text of block ``name`` (of its gradient when ``grad``), lowered
    for the CPU.  x64 is on for fp64 and for the blocks that need it, else off
    (``x64`` overrides); the caller's x64 flag and precision policy are restored."""
    import jax, jax.numpy as jnp
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev, prev_x64 = get_policy(), jax.config.jax_enable_x64
    set_policy(PrecisionPolicy.fp64() if precision == "fp64" else PrecisionPolicy.fp32())
    jax.config.update("jax_enable_x64", (precision == "fp64" or name in _NEEDS_X64)
                      if x64 is None else x64)   # after set_policy, which turns x64 on
    try:
        f, args = BLOCKS[name]()
        if grad:  # d(sum of squares of the outputs)/d(first argument)
            f0 = f
            sq = lambda o: sum(jnp.sum(jnp.abs(x) ** 2) for x in jax.tree.leaves(o)  # noqa: E731
                               if jnp.issubdtype(x.dtype, jnp.inexact))
            f = jax.grad(lambda *a: sq(f0(*a)), allow_int=True)
        return jax.jit(f).trace(*args).lower(lowering_platforms=("cpu",)).as_text()
    finally:
        set_policy(prev)
        jax.config.update("jax_enable_x64", prev_x64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--block", choices=sorted(BLOCKS))
    src.add_argument("--mlir", help="saved StableHLO text")
    ap.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--target", action="append", choices=sorted(TARGETS))
    ap.add_argument("--allow-demotion", action="store_true")
    a = ap.parse_args(argv)
    with contextlib.redirect_stdout(sys.stderr):  # builders print; stdout is the JSON
        text = open(a.mlir).read() if a.mlir else lower_block(a.block, a.precision, a.grad)
    c = census(text)
    tg = a.target or ("metalhlo",)
    c["blockers"] = {t: blockers(c, t, a.allow_demotion) for t in tg}
    c["notes"] = {t: notes(c, t) for t in tg}
    print(json.dumps(c, indent=1))
    return 1 if any(c["blockers"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
