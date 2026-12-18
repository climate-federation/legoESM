"""Derivative treatment of the physics (``PhysicsConfig.gradient``).

Nothing here changes a forward value: every wrapper returns the exact output of
the code it wraps, bit for bit.  Only what reverse-mode AD sees is changed, at
build time and only where :class:`PhysicsGradientConfig` lists it:

* **frozen modules** -- a physics module's output is a constant for the
  derivative (``freeze_modules``), including a combined-level correction that
  belongs to the module (the post-ZM positivity borrow goes with
  ``convection``).  All five frozen = the dynamics-only derivative ONLY when no
  other contribution is built: the bulk surface exchange of a lane without
  turbulence (``surface_bulk_coeffs``), IFS methane oxidation
  (``methox``) and Cariolle ozone chemistry (``cariolle``) are not freezable
  and keep their derivative.  Also outside the freeze: on a held-radiation
  step the cached heating carry is added as it is, so a derivative with
  respect to an INITIAL ``rad_heating`` carry passes (within a trajectory the
  frozen radiation writes that carry as a constant); and the budget-ledger
  diagnostics keep a surface-pressure derivative through their layer weights;
* **gradient stops** -- no adjoint on the condensate and number tracers
  (``q_*`` except ``q_v``, ``N_*``) at entry and exit of each physics call,
  on listed ``PhysicsState`` carries, and at named internal sites
  (:data:`GRADIENT_STOP_SITES`);
* **kernel backward overrides** -- a kernel's STATE derivative replaced
  (:data:`BACKWARD_TREATMENTS`), while the exact partials of its kept outputs
  with respect to its own scalar configuration leaves are still added
  (``param_partials``), so ``dL/dtheta = sum_n (df/dtheta)(x_n)^T lambda_{n+1}``
  per call.

The overrides are reverse-mode only (``jax.custom_vjp``).  The default config
is the exact derivative: every entry point then returns its input unchanged.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.physics_state import PhysicsState

# --- registries (extended by later PRs) -------------------------------------
# The modules ``freeze_modules`` may name (the combined-physics factories).
PHYSICS_MODULES = frozenset({
    "radiation", "convection", "turbulence", "microphysics", "gravity_wave_drag"})
# Named internal sites with no adjoint on their output / named input:
#   cloud_properties : output of clouds.cloud_fraction.compute_cloud_properties
#                      as radiation uses it (cloud fraction, paths, radii; the
#                      McICA / subcolumn sampling reads it), RRTMGP lane;
#   zm_detrain_phase : the T argument of zhang_mcfarlane.cam6_detrain_condensate
#                      (the liquid/ice ramp of ZM's detrainment booking in the
#                      MPAS CLUBB bridge: the partition comes from the trajectory).
GRADIENT_STOP_SITES = frozenset({"cloud_properties", "zm_detrain_phase"})
# exact : no override; frozen : zero state derivative (parameter partials kept
# when ``param_partials``).
BACKWARD_TREATMENTS = frozenset({"exact", "frozen"})


class PhysicsGradientConfig(NamedTuple):
    """Derivative treatment of the physics.  Never changes forward values.

    Read at build time (``make_physics``), like each module's ``scheme``;
    nothing in it is traced.  The default is the exact derivative.
    """
    # Modules whose output is a constant for the derivative (subset of
    # PHYSICS_MODULES; all five = the dynamics-only derivative).
    freeze_modules: tuple[str, ...] = ()
    # No adjoint on condensate (q_* except q_v) and number (N_*) tracers at entry
    # and exit of each physics call.  Gas tracers keep their derivative.
    stop_condensate: bool = False
    # PhysicsState carries with no adjoint at entry and exit of each physics call.
    stop_carries: tuple[str, ...] = ()
    # Named internal sites with no adjoint (subset of GRADIENT_STOP_SITES).
    stop_sites: tuple[str, ...] = ()
    # Per-kernel replacement of the STATE derivative: ((kernel, treatment), ...),
    # kernel in BACKWARD_KERNELS, treatment in BACKWARD_TREATMENTS.
    kernel_backward: tuple[tuple[str, str], ...] = ()
    # For overridden kernels: add the full kernel's exact partials of its kept
    # outputs with respect to its scalar config leaves.
    param_partials: bool = True


class _KernelSpec(NamedTuple):
    # (position, keyword) of the kernel's configuration argument
    config_slot: tuple[int, str]
    # the output fields whose exact parameter partials are kept
    keep_outputs: tuple[str, ...]
    # the kernel returns (output, carry): index of the output; None = bare output
    output_index: int | None
    # the part of the configuration whose SCALAR leaves count as parameters
    # (None = the whole configuration)
    param_subtree: Callable | None


def _clubb_params(config):
    # CLUBB's configuration also carries per-step forcing arrays (the coupler's
    # prescribed surface water flux): only its tunable parameters are parameters.
    return config.params


# kernel name -> its call signature (config positions pinned against the real
# kernels by the unit test).
_KERNELS = {
    # microphysics.morrison.morrison_microphysics (CAM6 MG2)
    "morrison": _KernelSpec((8, "config"), ("dT_dt", "dq_v_dt"), None, None),
    # turbulence.clubb.clubb_turbulence_prognostic
    "clubb": _KernelSpec((13, "config"), ("du_dt", "dv_dt", "dT_dt", "dq_v_dt"), 0,
                         _clubb_params),
}
BACKWARD_KERNELS = frozenset(_KERNELS)

# tracers that keep their derivative under stop_condensate besides the gases
_KEEP_TRACERS = ("q_v",)


# --- validation ---------------------------------------------------------------
def _str_tuple(cfg, field):
    v = getattr(cfg, field)
    if not isinstance(v, tuple) or not all(isinstance(x, str) for x in v):
        raise ValueError(f"PhysicsGradientConfig.{field} must be a tuple of names, got {v!r}")
    if len(set(v)) != len(v):
        raise ValueError(f"PhysicsGradientConfig.{field} lists a name twice: {v!r}")
    return v


def validate_physics_gradient(cfg: PhysicsGradientConfig) -> None:
    """Raise ``ValueError`` on an unknown module, site, kernel, treatment or
    carry, or a malformed field (static, at build time)."""
    if not isinstance(cfg, PhysicsGradientConfig):
        raise ValueError(f"PhysicsConfig.gradient must be a PhysicsGradientConfig, got {cfg!r}")
    for field, known in (("freeze_modules", PHYSICS_MODULES),
                         ("stop_sites", GRADIENT_STOP_SITES),
                         ("stop_carries", frozenset(PhysicsState._fields))):
        bad = sorted(set(_str_tuple(cfg, field)) - known)
        if bad:
            raise ValueError(f"PhysicsGradientConfig.{field}: unknown {bad}; "
                             f"choose from {sorted(known)}")
    kb = cfg.kernel_backward
    if not isinstance(kb, tuple) or not all(
            isinstance(e, tuple) and len(e) == 2 and all(isinstance(x, str) for x in e)
            for e in kb):
        raise ValueError("PhysicsGradientConfig.kernel_backward must be a tuple of "
                         f"(kernel, treatment) pairs, got {kb!r}")
    names = [k for k, _ in kb]
    if len(set(names)) != len(names):
        raise ValueError(f"PhysicsGradientConfig.kernel_backward lists a kernel twice: {kb!r}")
    for kernel, treatment in kb:
        if kernel not in BACKWARD_KERNELS:
            raise ValueError(f"PhysicsGradientConfig.kernel_backward: unknown kernel "
                             f"{kernel!r}; choose from {sorted(BACKWARD_KERNELS)}")
        if treatment not in BACKWARD_TREATMENTS:
            raise ValueError(f"PhysicsGradientConfig.kernel_backward: unknown treatment "
                             f"{treatment!r} for {kernel!r}; choose from "
                             f"{sorted(BACKWARD_TREATMENTS)}")
    for field in ("stop_condensate", "param_partials"):
        if not isinstance(getattr(cfg, field), bool):
            raise ValueError(f"PhysicsGradientConfig.{field} must be a bool, "
                             f"got {getattr(cfg, field)!r}")


def require_gradient_targets(cfg: PhysicsGradientConfig, *, modules: dict,
                             kernels: dict, sites: dict, complete: bool = False) -> None:
    """Refuse a listed module / kernel / site this build does not run (it
    would be silently inert).  Each dict maps a registry name to whether the
    build runs it; a name absent from the dict is not this caller's to judge
    (a single-module factory passes only its own kernel and sites).
    ``complete=True`` (the combined builder) requires every registry name in
    the dicts, so a name added to a registry is never silently skipped."""
    if complete:
        for given, known, what in ((modules, PHYSICS_MODULES, "modules"),
                                   (kernels, BACKWARD_KERNELS, "kernels"),
                                   (sites, GRADIENT_STOP_SITES, "sites")):
            if set(given) != set(known):
                raise ValueError(f"require_gradient_targets(complete=True): {what} "
                                 f"{sorted(given)} != registry {sorted(known)}")
    listed = (("freeze_modules", cfg.freeze_modules, modules),
              ("stop_sites", cfg.stop_sites, sites),
              ("kernel_backward",
               tuple(k for k, t in cfg.kernel_backward if t != "exact"), kernels))
    for field, names, built in listed:
        idle = [n for n in names if n in built and not built[n]]
        if idle:
            raise ValueError(f"PhysicsGradientConfig.{field} lists {idle}, which this "
                             "physics build does not run (it would be silently inert)")


# What each single-module factory acts on (its kernel overrides and sites).
FACTORY_SCOPE = {
    "microphysics": dict(kernels=("morrison",), sites=()),
    "turbulence": dict(kernels=("clubb",), sites=("zm_detrain_phase",)),
    "radiation": dict(kernels=(), sites=("cloud_properties",)),
}


def gradient_slice(cfg, factory: str):
    """The part of ``cfg`` the ``factory`` acts on (its kernel overrides and
    stop sites, ``param_partials``): what the combined builder hands each
    factory.  None stays None."""
    if cfg is None:
        return None
    sc = FACTORY_SCOPE[factory]
    return PhysicsGradientConfig(
        kernel_backward=tuple((k, t) for k, t in cfg.kernel_backward if k in sc["kernels"]),
        stop_sites=tuple(s for s in cfg.stop_sites if s in sc["sites"]),
        param_partials=cfg.param_partials)


def require_factory_scope(cfg, factory: str) -> None:
    """Refuse what a single-module factory cannot act on: another module's
    kernel override or stop site, and the combined-level options (frozen
    modules, condensate and carry stops) -- each would be silently inert
    there.  An ``exact`` listing is the no-op and is accepted."""
    if cfg is None:
        return
    validate_physics_gradient(cfg)          # a misspelled name is reported as such
    sc = FACTORY_SCOPE[factory]
    foreign = ([f"kernel_backward {k}={t}" for k, t in cfg.kernel_backward
                if k not in sc["kernels"] and t != "exact"]
               + [f"stop_sites {s}" for s in cfg.stop_sites if s not in sc["sites"]]
               + (["freeze_modules"] if cfg.freeze_modules else [])
               + (["stop_condensate"] if cfg.stop_condensate else [])
               + (["stop_carries"] if cfg.stop_carries else []))
    if foreign:
        raise ValueError(f"the {factory} factory acts only on kernels {list(sc['kernels'])} "
                         f"and sites {list(sc['sites'])}; {foreign} would be "
                         "silently inert here (set them on PhysicsConfig.gradient and "
                         "build through make_physics)")


def require_default_gradient(cfg, where: str) -> None:
    """Refuse a non-default config on a lane that does not implement it."""
    if cfg is not None and cfg != PhysicsGradientConfig():
        raise ValueError(f"PhysicsConfig.gradient is wired on the hydrostatic/MPAS "
                         f"combined physics only; {where} would ignore {cfg!r}")


# --- gradient stops -----------------------------------------------------------
def stop_tree(tree):
    """``lax.stop_gradient`` on every floating leaf of ``tree`` (others kept)."""
    return jax.tree_util.tree_map(
        lambda x: (jax.lax.stop_gradient(x)
                   if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact) else x),
        tree)


def is_condensate_tracer(name: str) -> bool:
    """Condensate (``q_*`` other than ``q_v``) and number (``N_*``) tracers."""
    return (name.startswith("q_") and name not in _KEEP_TRACERS) or name.startswith("N_")


def _stop_condensate_fields(fields):
    return {k: (v.replace(data=jax.lax.stop_gradient(v.data))
                if is_condensate_tracer(k) else v) for k, v in fields.items()}


def stop_condensate_state(state):
    """``state`` with no adjoint on its condensate and number tracers."""
    if getattr(state, "tracers", None) is None:
        return state
    return state._replace(tracers=_stop_condensate_fields(state.tracers))


def stop_carries(phys_state, names):
    """``phys_state`` with no adjoint on the carries ``names``."""
    if phys_state is None:
        return phys_state
    upd = {f: stop_tree(getattr(phys_state, f)) for f in names
           if getattr(phys_state, f, None) is not None}
    return phys_state._replace(**upd) if upd else phys_state


def _stop_condensate_tendencies(tend):
    tt = getattr(tend, "tracer_tendencies", None)
    if not tt:
        return tend
    return tend._replace(tracer_tendencies=_stop_condensate_fields(tt))


def wrap_physics_fn(physics_fn, cfg: PhysicsGradientConfig):
    """The combined physics call with ``cfg``'s condensate and carry stops at
    its entry and exit; ``physics_fn`` itself when there are none.  Every
    attribute of ``physics_fn`` (lifecycle hooks, markers) is kept."""
    if not (cfg.stop_condensate or cfg.stop_carries):
        return physics_fn
    names = cfg.stop_carries
    stop_q = cfg.stop_condensate

    @functools.wraps(physics_fn)
    def stopped_physics_fn(state, grid, sigma_coord, phys_state=None, forcing=None):
        if stop_q:
            state = stop_condensate_state(state)
        out = physics_fn(state, grid, sigma_coord, phys_state=stop_carries(phys_state, names),
                         forcing=forcing)
        tend, ps_out = out if type(out) is tuple else (out, None)
        if stop_q:
            tend = _stop_condensate_tendencies(tend)
        if type(out) is not tuple:
            return tend
        return tend, stop_carries(ps_out, names)
    return stopped_physics_fn


@jax.custom_jvp
def _pass_through(new, old):
    return new


@_pass_through.defjvp
def _pass_through_jvp(primals, tangents):
    # forward rule (JAX transposes it for reverse mode): the tangent of ``old``
    # passes, ``new``'s is dropped; so jax.jvp / jacfwd keep working (the TLM)
    # The primal output is the pass-through again, so an outer derivative
    # (Hessian-vector products, jvp of grad) also sees the identity, not the
    # correction's own Jacobian: frozen at every order, like stop_gradient.
    new, old = primals
    _, d_old = tangents
    return _pass_through(new, old), jax.lax.convert_element_type(d_old, new.dtype)


def apply_freeze_update(module: str, new, old, cfg):
    """``new`` (a state another step computed from ``old``, e.g. a positivity
    correction belonging to ``module``), with the correction ``new - old`` a
    constant for the derivative when ``module`` is frozen: forward ``new``
    bit for bit, derivative that of ``old`` (identity).  ``new`` itself when
    ``module`` is not frozen."""
    if module not in PHYSICS_MODULES:
        raise ValueError(f"unknown physics module {module!r}")
    if cfg is None or module not in cfg.freeze_modules:
        return new
    return jax.tree_util.tree_map(
        lambda n, o: (_pass_through(n, o)
                      if hasattr(n, "dtype") and jnp.issubdtype(n.dtype, jnp.inexact) else n),
        new, old)


def apply_stop_site(site: str, value, cfg):
    """``value`` with no adjoint when ``site`` is listed in ``cfg.stop_sites``."""
    if site not in GRADIENT_STOP_SITES:
        raise ValueError(f"unknown gradient stop site {site!r}")
    if cfg is None or site not in cfg.stop_sites:
        return value
    return stop_tree(value)


# --- frozen modules -----------------------------------------------------------
def _stop_traced(tree):
    # Tracers only: stop_gradient would turn concrete static leaves (mesh,
    # config) into tracers under jit.
    return jax.tree_util.tree_map(
        lambda x: (jax.lax.stop_gradient(x)
                   if isinstance(x, jax.core.Tracer) and jnp.issubdtype(x.dtype, jnp.inexact)
                   else x), tree)


def freeze_module(fn):
    """``fn`` (a physics module) with its output a constant for the derivative:
    no adjoint on its traced inputs and outputs.  Forward unchanged; the
    markers and signature the combined dispatcher reads are kept."""
    @functools.wraps(fn)
    def frozen_fn(*args, **kwargs):
        return _stop_traced(fn(*_stop_traced(args), **_stop_traced(kwargs)))
    return frozen_fn


def apply_freeze(module: str, fn, cfg):
    """``fn`` frozen when ``module`` is listed in ``cfg.freeze_modules``."""
    if module not in PHYSICS_MODULES:
        raise ValueError(f"unknown physics module {module!r}")
    if cfg is None or module not in cfg.freeze_modules:
        return fn
    return freeze_module(fn)


# --- kernel backward overrides ------------------------------------------------
def _zeros_ct(x):
    x = jnp.asarray(x) if not hasattr(x, "dtype") else x
    if jnp.issubdtype(x.dtype, jnp.inexact):
        return jnp.zeros_like(x)
    return np.zeros(np.shape(x), dtype=jax.dtypes.float0)


def _restrict_ct(ct, keep):
    """``ct`` with every leaf zeroed except those whose path satisfies ``keep``."""
    def f(path, x):
        if keep(path):
            return x
        if hasattr(x, "dtype") and x.dtype == jax.dtypes.float0:
            return x
        return jnp.zeros_like(x)
    return jax.tree_util.tree_map_with_path(f, ct)


def _attr_names(path):
    return [k.name for k in path if isinstance(k, jax.tree_util.GetAttrKey)]


def _keep_outputs(spec: _KernelSpec):
    def keep(path):
        if spec.output_index is not None:
            first = path[0] if path else None
            if not (isinstance(first, jax.tree_util.SequenceKey)
                    and first.idx == spec.output_index):
                return False
        names = _attr_names(path)
        return bool(names) and names[0] in spec.keep_outputs
    return keep


def _slot_tree(a_idx, k_idx, slot):
    """The argument at ``slot`` = (position, keyword) of a call, or None."""
    pos, key = slot
    return a_idx[pos] if len(a_idx) > pos else k_idx.get(key)


def with_backward(kernel_fn, name: str, treatment: str, state_bwd, keep_param_ct,
                  config_slot, *, param_partials: bool = True, param_subtree=None,
                  residual=None, exact_slots=()):
    """``kernel_fn`` with its derivative replaced (reverse mode).

    The forward calls ``kernel_fn``: values are bitwise unchanged.  The backward
    returns ``state_bwd(args, kwargs, res, ct, a_idx, k_idx) -> {leaf: cotangent}``
    for the traced inputs (leaf = index into the flattened ``(args, kwargs)``;
    ``a_idx`` / ``k_idx`` are the call's args/kwargs with every leaf replaced by
    that index; ``res = residual(output)`` or None).  When ``param_partials``
    and a SCALAR leaf of ``param_subtree(config)`` (default: the whole
    configuration, at positional slot / keyword ``config_slot``) is traced, the
    exact partials of the outputs kept by ``keep_param_ct(path)`` with respect
    to those leaves are added: one VJP of ``kernel_fn`` with the state held.
    ``exact_slots`` ((position, keyword) pairs) name boundary inputs (forcing,
    not carried state) whose exact single-call partial is added the same way,
    whatever ``param_partials`` says.  Every other traced input gets a zero
    cotangent.  The configuration and every value are read from the inputs
    SAVED by the forward pass, never closed over: a traced config leaf may live
    in an outer ``jax.checkpoint`` / ``lax.scan`` trace.

    Only 0-d leaves count as parameters: a traced array-valued leaf of the
    parameter subtree (a per-level or per-category table) gets a zero
    cotangent.  Cost: with no traced parameter the backward is
    ``state_bwd`` alone; with one, it re-runs ``kernel_fn`` once more and
    takes one VJP of it (two extra forwards under an outer ``jax.checkpoint``).
    Static Python-float config leaves (production) cost nothing.
    """
    @functools.wraps(kernel_fn)
    def wrapped(*args, **kw):
        leaves, treedef = jax.tree_util.tree_flatten((args, kw))
        dyn = [i for i, x in enumerate(leaves) if isinstance(x, jax.core.Tracer)]
        if not dyn:
            return kernel_fn(*args, **kw)
        a_idx, k_idx = jax.tree_util.tree_unflatten(treedef, list(range(len(leaves))))
        cfg_tree = _slot_tree(a_idx, k_idx, config_slot)
        if cfg_tree is not None and param_subtree is not None:
            cfg_tree = param_subtree(cfg_tree)
        cfg_leaves = set(jax.tree_util.tree_leaves(cfg_tree)) if cfg_tree is not None else set()
        cfg_dyn = [j for j, i in enumerate(dyn) if i in cfg_leaves and np.ndim(leaves[i]) == 0]
        bc_leaves = set()
        for slot in exact_slots:
            bc_tree = _slot_tree(a_idx, k_idx, slot)
            if bc_tree is not None:
                bc_leaves |= set(jax.tree_util.tree_leaves(bc_tree))
        bc_dyn = [j for j, i in enumerate(dyn) if i in bc_leaves]

        def rebuild(vals):
            ls = list(leaves)
            for i, v in zip(dyn, vals):
                ls[i] = v
            return jax.tree_util.tree_unflatten(treedef, ls)

        @jax.custom_vjp
        def kernel(*vals):
            a, k = rebuild(vals)
            return kernel_fn(*a, **k)

        def fwd(*vals):
            a, k = rebuild(vals)
            out = kernel_fn(*a, **k)
            return out, (vals, None if residual is None else residual(out))

        def bwd(saved, ct):
            vals, res = saved
            a, k = rebuild(vals)
            by_leaf = dict(state_bwd(a, k, res, ct, a_idx, k_idx))
            exact_js = (cfg_dyn if param_partials else []) + bc_dyn
            if exact_js:
                ct_p = _restrict_ct(ct, keep_param_ct)

                def f(*cv):
                    vv = list(vals)
                    for j, c in zip(exact_js, cv):
                        vv[j] = c
                    a2, k2 = rebuild(vv)
                    return kernel_fn(*a2, **k2)
                _, vjp = jax.vjp(f, *[vals[j] for j in exact_js])
                for j, gj in zip(exact_js, vjp(ct_p)):
                    by_leaf[dyn[j]] = gj
            return tuple(by_leaf[i] if by_leaf.get(i) is not None else _zeros_ct(x)
                         for i, x in zip(dyn, vals))

        kernel.defvjp(fwd, bwd)
        return kernel(*[leaves[i] for i in dyn])

    wrapped._gradient_backward = (name, treatment)
    return wrapped


def _no_state_derivative(a, k, res, ct, a_idx, k_idx):
    return {}


def apply_kernel_backward(kernel: str, kernel_fn, cfg):
    """The one call each kernel dispatch site makes: ``kernel_fn`` with the
    backward ``cfg.kernel_backward`` lists for ``kernel``; ``kernel_fn`` itself
    when it is not listed (or listed as ``exact``)."""
    if kernel not in BACKWARD_KERNELS:
        raise ValueError(f"unknown backward kernel {kernel!r}")
    treatment = "exact" if cfg is None else dict(cfg.kernel_backward).get(kernel, "exact")
    if treatment == "exact":
        return kernel_fn
    if treatment == "frozen":
        spec = _KERNELS[kernel]
        return with_backward(kernel_fn, kernel, treatment, _no_state_derivative,
                             _keep_outputs(spec), spec.config_slot,
                             param_partials=cfg.param_partials,
                             param_subtree=spec.param_subtree)
    raise ValueError(f"unknown backward treatment {treatment!r} for {kernel!r}")
