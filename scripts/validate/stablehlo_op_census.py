#!/usr/bin/env python
"""Operation census of a model building block lowered to StableHLO, checked
against what a neural-processor / Apple-GPU StableHLO target can run (#2713).

A block is lowered on the CPU with ``jax.jit(f).lower(*args).as_text()`` (no
compile, no run).  The census counts operations by kind, the element types the
operations touch, loops (with the trip count of JAX's counted ``iv < N`` loops),
dynamic dimensions, custom calls and the largest constant.  Each ``--target`` then lists its blockers; the exit status is 1 when
any listed target cannot run the block.

Targets, read from MetalHLO (github.com/pedronahum/MetalHLO, commit 4461f6a,
2026-12-23), a StableHLO compiler and PJRT plugin for Apple silicon:
  metalhlo  its GPU path: the operation kinds of HLOOpKind.swift.  It has no
            complex element type, and it computes float64 as float32 (Metal has
            no double), which counts as a blocker unless --allow-demotion.
  ane       its Neural Engine (CoreML MIL) path: the 27 operation kinds of
            MILOpTranslator.isSupported, every value in float16.
CHLO operations are listed apart: the serialisation a PJRT plugin receives
decomposes most of them into basic StableHLO.  LAPACK custom calls are CPU
lowerings; another platform gets JAX's generic lowering where one exists.

USE  (anything that imports the model runs through SLURM)
  python scripts/validate/stablehlo_op_census.py --block mpas_pe --precision fp64
  python scripts/validate/stablehlo_op_census.py --mlir saved.mlir --target ane
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys

_STRUCT = {"func.func", "func.return", "func.call", "stablehlo.return"}
_BITWISE = {"and", "or", "xor", "not", "popcnt", "count_leading_zeros", "shift_left",
            "shift_right_arithmetic", "shift_right_logical"}
_METAL = {"stablehlo." + k for k in (
    "add subtract multiply divide remainder maximum minimum power negate abs "
    "exponential log sqrt rsqrt sine cosine tanh floor ceil sign not and or xor "
    "count_leading_zeros tan atan2 logistic is_finite exponential_minus_one "
    "log_plus_one cbrt round_nearest_afz round_nearest_even popcnt shift_left "
    "shift_right_arithmetic shift_right_logical complex real imag convert "
    "bitcast_convert reduce_precision dot dot_general transpose reshape "
    "broadcast_in_dim dynamic_broadcast_in_dim dynamic_reshape reverse "
    "convolution reduce all_reduce reduce_window select_and_scatter "
    "triangular_solve cholesky batch_norm_inference batch_norm_training "
    "batch_norm_grad fft sort compare select clamp slice dynamic_slice "
    "dynamic_update_slice pad dynamic_pad gather dynamic_gather scatter "
    "concatenate rng rng_bit_generator constant while if case iota dynamic_iota "
    "map uniform_quantize uniform_dequantize tuple get_tuple_element "
    "optimization_barrier custom_call composite fma top_k").split()}
_ANE = {"stablehlo." + k for k in (
    "constant add subtract multiply divide maximum minimum reshape transpose "
    "broadcast_in_dim dot dot_general convolution negate abs exponential tanh "
    "logistic reduce concatenate slice compare select power log sqrt "
    "rsqrt").split()}
# custom-call targets MetalHLO routes (LAPACK FFI) or drops (debug callbacks)
_METAL_CALLS = re.compile(r"lapack_[sd](potrf|trsm|gesdd|syevd|geqrf|orgqr)_ffi|"
                          r"fused_\w+|xla_ffi_python_cpu_callback")
TARGETS = {"metalhlo": dict(ops=_METAL, ok={"f32", "f16", "bf16", "i1", "i8", "i16",
                                             "i32", "i64", "ui8", "ui16", "ui32", "ui64"},
                            demote={"f64": "f32"}),
           "ane": dict(ops=_ANE, ok={"f16", "i1"},
                       demote={"f64": "f16", "f32": "f16", "bf16": "f16"})}
_OP = re.compile(r'^\s*(?:%[^=]*=\s*)?"?((?:stablehlo|chlo|mhlo|func|sdy)\.\w+|call(?= @))')
_TT = re.compile(r"tensor<((?:[0-9?]+x)*)(complex<f\d+>|[a-z]+\d*[A-Za-z0-9]*)>")
_INT = re.compile(r"\s*(%[\w#.]+) = stablehlo\.constant dense<(-?\d+)> : tensor<[iu]\d+>")
_LT = re.compile(r"stablehlo\.compare\s+LT,\s*%[\w#.]+,\s*(%[\w#.]+)")
_BYTES = {"f64": 8, "i64": 8, "ui64": 8, "complex<f64>": 16, "complex<f32>": 8,
          "f32": 4, "i32": 4, "ui32": 4, "f16": 2, "bf16": 2, "i16": 2, "ui16": 2}


def census(text: str) -> dict:
    """Counts from StableHLO text: ops by kind, ops touching each element type,
    loops, dynamic dims, custom-call targets, largest constant."""
    ops, by_type, calls = collections.Counter(), collections.Counter(), collections.Counter()
    n_dyn, big, bounds, cond, ints = 0, (0, ""), [], None, {}
    for line in text.splitlines():
        k = _INT.match(line)
        if k:
            ints[k.group(1)] = int(k.group(2))
        if cond is not None:  # in a while's cond region: JAX's counted loop is
            lt = _LT.search(line)            # `iv < N` with N an integer constant
            cond = lt.group(1) if lt else cond
            if re.match(r"\s*\} do \{", line):
                bounds.append(ints.get(cond) if isinstance(cond, str) else None)
                cond = None
        m = _OP.match(line)
        if not m:
            continue
        op = "func.call" if m.group(1) == "call" else m.group(1)
        ops[op] += 1
        if op == "stablehlo.while":
            cond = 0
        if op in _STRUCT:
            continue
        types = [(d, t) for d, t in _TT.findall(line) if t != "index"]  # index: layout attrs
        by_type.update({t for _, t in types})
        if op[10:] in _BITWISE and {"i64", "ui64"} & {t for _, t in types}:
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
    n = sum(v for k, v in ops.items() if k not in _STRUCT)
    return dict(n_ops=n, ops=dict(ops.most_common()), ops_by_type=dict(by_type),
                custom_calls=dict(calls), dynamic_shape_ops=n_dyn,
                loops={k: ops.get("stablehlo." + k, 0) for k in ("while", "case", "if")},
                while_trip_counts=sorted(b for b in bounds if b is not None),
                while_not_counted=bounds.count(None),
                largest_constant_bytes=big[0], largest_constant=big[1])


def blockers(c: dict, target: str, allow_demotion: bool = False) -> list[str]:
    """What stops ``target`` running a block with census ``c`` (empty = none)."""
    t = TARGETS[target]
    out = [f"op {k} x{v}" for k, v in c["ops"].items()
           if k.startswith("stablehlo.") and k not in t["ops"] and k not in _STRUCT]
    for ty, v in c["ops_by_type"].items():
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
    """Not blockers, costs: MetalHLO unrolls counted loops of at most 1000 trips
    and sends a program with any other loop whole to Apple's MPSGraph."""
    if target != "metalhlo":
        return []
    long = [n for n in c["while_trip_counts"] if n > 1000]
    n = c["while_not_counted"] + len(long)
    return ([f"{n} loop(s) not unrollable: whole program on MPSGraph"] if n else []) + (
        [f"unrolls {sum(c['while_trip_counts']) - sum(long)} loop trips"] if c["while_trip_counts"] else [])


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
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3_DUO_STATE_KEYS, FV3DuoConfig, FV3DuoDynamicsModel)
    from legoesm.grids.factory import create_fv3_duo_grid
    m = FV3DuoDynamicsModel(create_fv3_duo_grid(12), FV3DuoConfig(km=5, hydrostatic=True))

    def f(st):  # the jitted step the public step() wraps (as the phase bench)
        out = m._step_fn(st["state"], st["press"], st["q"], 300.0, st["omga"], st["nh"])
        return {k: out[k] for k in FV3_DUO_STATE_KEYS}
    return f, (m.dcmip16_initial_state(),)


def _mpas_pe():
    import jax, jax.numpy as jnp
    from legoesm import constants
    from legoesm.core.field import Field
    from legoesm.core.state import MPASHydrostaticState
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    from legoesm.core.precision import get_policy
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
    import jax
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig, SpectralPrimitiveEquationModel, isothermal_rest_state_spectral)
    from legoesm.core.precision import get_policy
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


def _ocean():
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    g, z = create_latlon_grid(n_lat=16, n_lon=32), create_ocean_z_star(5, H_max=4000.0)
    m = LatLonCGridOceanModel(g, z, LatLonCGridOceanConfig.from_flat(
        enable_runtime_checks=False, differentiable_barotropic=True))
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


BLOCKS = {"latlon_sw": _latlon_sw, "cube_fv3": _cube_fv3, "mpas_pe": _mpas_pe,
          "spectral_pe": _spectral_pe, "rrtmgp": _rrtmgp, "zm": _zm, "clubb": _clubb,
          "morrison": lambda: _micro("morrison"), "kessler": lambda: _micro("kessler"),
          "ocean": _ocean, "sfno": _sfno}


def lower_block(name: str, precision: str = "fp32", grad: bool = False) -> str:
    """StableHLO text of block ``name`` (of its gradient when ``grad``)."""
    import jax, jax.numpy as jnp
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64() if precision == "fp64" else PrecisionPolicy.fp32())
    try:
        f, args = BLOCKS[name]()
        if grad:  # d(sum of squares of the outputs)/d(first argument)
            f0 = f
            sq = lambda o: sum(jnp.sum(jnp.abs(x) ** 2) for x in jax.tree.leaves(o)  # noqa: E731
                               if jnp.issubdtype(x.dtype, jnp.inexact))
            f = jax.grad(lambda *a: sq(f0(*a)), allow_int=True)
        return jax.jit(f).lower(*args).as_text()
    finally:
        set_policy(prev)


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
    text = open(a.mlir).read() if a.mlir else lower_block(a.block, a.precision, a.grad)
    c = census(text)
    tg = a.target or ("metalhlo",)
    c["blockers"] = {t: blockers(c, t, a.allow_demotion) for t in tg}
    c["notes"] = {t: notes(c, t) for t in tg}
    print(json.dumps(c, indent=1))
    return 1 if any(c["blockers"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
