"""Increasing-window parameter calibration of the PRODUCTION MPAS AMIP step.

The reusable half of ``scripts/run/train_amip_params_era5.py``.  It sits on
``ModelDriver.export_mpas_step`` (the run loop's own physics variants, cadence,
post-step edits and forcing) and ``legoesm.driver.mpas_diff_step`` (one
production step), and adds what a calibration window needs:

* :func:`window_forcing` -- the per-step forcing of a window as an EXPLICIT
  traced argument (SegmentForcing doctrine): the radiation clock
  (``day_of_year``, ``seconds_of_day``) and the CAM6 prescribed-aerosol time
  weight ``fact1`` per step, from the driver's own host functions; everything
  else is the dict the run loop built at the export step.
* :func:`rollout` -- ``n_steps`` production steps in blocks of the radiation
  period (the cadence rule ``mpas_cadence`` picks each step's physics
  variant), ``jax.checkpoint`` on every step and a uniform or binomial
  schedule over blocks, and an optional pushforward prefix run without
  gradient.
* :func:`era5_state_loss` -- area- and mass-weighted MSE of T, q_v, u, v
  against an ERA5 state at the window end, normalised per variable and level.
* :func:`load_active_params`, :func:`fd_check` -- the trainable set from the
  PPE manifest and the finite-difference check of two parameters.

KNOWN DIFFERENCE FROM THE PRODUCTION LOOP (the main caveat, coordinator
decision 2026-10-29): inside the differentiated window the STATE-DEPENDENT
surface channels the eager loop refreshes between steps are HELD at their
values at the export step -- the multilayer land's skin temperature, albedo,
surface humidity, turbulent fluxes and stress (eager land step every
``land_update_seconds``), the prognostic sea-ice skin (every step) and its
melt albedo.  The window therefore starts after an EAGER prefix of the real
run loop (``export_mpas_step(prefix_steps=...)``), so the held values are the
loop's own (bootstrap land call done), never the zero seeds of a fresh start.
Land fluxes have a diurnal cycle: holding them is tolerable for windows up to
about 6 h and NOT for 24 h; the 24 h stage needs the per-step surface
coupling made pure and shared by the eager loop and this rollout (next PR).
Daily forcing fields (SST/SIC, ozone, aerosol optics, GHG, TSI) are those of
the export step's forcing day; a window that crosses a forcing-day boundary,
or a CAM6 aerosol record bracket, is REFUSED (the next day's fields are built
inside the run loop and are not exported).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.training.checkpoint_schedule import checkpointed_loop

__all__ = ["LOSS_VARS", "load_active_params", "cadence_period",
           "window_forcing", "rollout", "state_fields", "loss_weights",
           "era5_state_loss", "SegmentedWindow", "fd_check"]

#: The four state variables of the short-window loss (user 2026-10-29).
LOSS_VARS = ("T", "q_v", "u", "v")


# --------------------------------------------------------------------------
# trainable set
# --------------------------------------------------------------------------
def load_active_params(manifest_paths) -> dict:
    """``{qualified_name: (production_value, (lo, hi))}`` of every parameter
    whose PPE-manifest status is ACTIVE (INERT / UNREACHABLE excluded).

    Files are read in order and a LATER file supersedes an earlier one per
    parameter (the PPE's batch 2 re-probed batch-1 UNREACHABLE parameters
    after their ``--params`` route was added).  Within one file a parameter
    must carry one status and one (production value, bounds)."""
    rec = {}
    for p in manifest_paths:
        here = {}
        for m in json.loads(Path(p).read_text()):
            k = m["param_key"]
            r = (m["status"], float(m["production_value"]),
                 tuple(float(b) for b in m["bounds"]))
            if here.setdefault(k, r) != r:
                raise ValueError(f"{p}: {k} has inconsistent rows {here[k]} vs {r}")
        rec.update(here)
    return {k: (v, b) for k, (s, v, b) in rec.items() if s == "ACTIVE"}


# --------------------------------------------------------------------------
# per-step forcing (explicit traced argument)
# --------------------------------------------------------------------------
def cadence_period(exp: dict) -> int:
    """Steps after which the production cadence repeats (radiation period,
    itself a multiple of the physics period)."""
    r = exp["rad_update_steps"] if exp["subcycle_rad"] else 1
    p = exp["phys_update_steps"] if exp["hold_phys"] else 1
    return math.lcm(r, p)


def window_forcing(exp: dict, n_steps: int):
    """``(static, per_step)`` forcing of the ``n_steps`` from ``exp["step0"]``.

    ``static`` is the run loop's dict at the export step minus the per-step
    keys; ``per_step`` holds ``(n_steps,)`` arrays: ``day_of_year`` and
    ``seconds_of_day`` (``exp["calendar"]``, the loop's clock) and, with the
    CAM6 activation on, ``fact1`` (``exp["cam6_aerosol"]``, the loop's own
    host call).  Both go into :func:`rollout` as ARGUMENTS, so a jitted loss
    sees new forcing without recompiling (a closure would bake it in)."""
    from legoesm.forcing.time_utils import daily_forcing_bucket
    s0 = int(exp["step0"])
    f0 = exp["forcing"]
    if f0 is None:
        raise ValueError("window_forcing: the exported run loop builds no "
                         "forcing dict (nothing to thread)")
    steps = range(s0, s0 + int(n_steps))
    days = {daily_forcing_bucket(exp["force_day"](k)) for k in steps}
    if len(days) > 1:
        raise NotImplementedError(
            f"window crosses a forcing-day boundary (buckets {sorted(days)}): "
            "the daily SST/SIC/ozone/aerosol fields are exported for the "
            "export step's day only")
    cal = [exp["calendar"](k) for k in steps]
    per = {"day_of_year": jnp.asarray([c[0] for c in cal], jnp.float64),
           "seconds_of_day": jnp.asarray([c[1] for c in cal], jnp.float64)}
    static = {k: v for k, v in f0.items()
              if k not in ("day_of_year", "seconds_of_day")}
    if "cam6_aerosol" in f0:
        held, fact = None, []
        for k in steps:
            held_k, entry = exp["cam6_aerosol"](k, held)
            if held is not None and held_k[0] != held[0]:
                raise NotImplementedError(
                    f"window crosses a CAM6 aerosol record bracket "
                    f"({held[0]} -> {held_k[0]})")
            held = held_k
            fact.append(float(entry["fact1"]))
        if not np.isclose(fact[0], float(f0["cam6_aerosol"]["fact1"]),
                          rtol=0.0, atol=1e-12):
            raise RuntimeError("window_forcing: fact1 of the export step "
                               "disagrees with the exported forcing")
        per["fact1"] = jnp.asarray(fact, jnp.float64)
    return static, per


def _forcing_at(static: dict, per: dict, i):
    """The step-``i`` forcing dict (``i`` traced: a dynamic index)."""
    f = dict(static)
    f["day_of_year"] = per["day_of_year"][i]
    f["seconds_of_day"] = per["seconds_of_day"][i]
    if "fact1" in per:
        f["cam6_aerosol"] = dict(static["cam6_aerosol"], fact1=per["fact1"][i])
    return f


# --------------------------------------------------------------------------
# rollout
# --------------------------------------------------------------------------
def _block_runs(exp: dict, step0: int, period: int):
    """Consecutive runs ``(offset, length)`` of one block whose steps share
    a physics variant under ``mpas_cadence`` (the run loop's rule)."""
    from legoesm.driver.mpas_diff_step import mpas_cadence
    kw = dict(subcycle_rad=exp["subcycle_rad"],
              rad_update_steps=exp["rad_update_steps"],
              hold_phys=exp["hold_phys"],
              phys_update_steps=exp["phys_update_steps"])
    var = [mpas_cadence(step0 + j, **kw) for j in range(period)]
    runs, j0 = [], 0
    for j in range(1, period + 1):
        if j == period or var[j] != var[j0]:
            runs.append((j0, j - j0))
            j0 = j
    return runs


def _dtype_like(new, old):
    """``new`` with every floating leaf cast to the dtype of the same leaf of
    ``old``.  The traced parameters are strongly typed float64 arrays where
    the run loop's are weakly typed Python floats, so a single-precision path
    of the physics (the RRTMGP fp32 solve's held heating) comes back float64
    inside the trace; the carry keeps the production dtypes."""
    def cast(n, o):
        if hasattr(n, "dtype") and hasattr(o, "dtype") and n.dtype != o.dtype \
                and jnp.issubdtype(o.dtype, jnp.floating):
            return n.astype(o.dtype)
        return n
    return jax.tree_util.tree_map(cast, new, old)


def _identity_pass(new, old, old_sg):
    """``new + (old - sg(old))`` on floating leaves: value ``new`` exactly
    (``old - old`` is 0), gradient identity w.r.t. ``old``."""
    def f(n, o, osg):
        if hasattr(n, "dtype") and jnp.issubdtype(n.dtype, jnp.floating) \
                and hasattr(o, "dtype") and n.shape == o.shape:
            return n + (o - osg)
        return n
    return jax.tree_util.tree_map(f, new, old, old_sg)


def rollout(exp: dict, state, phys_state, static_forcing: dict, per_step: dict,
            n_steps: int, *, physics_fns=None, prefix_steps: int = 0,
            schedule: str = "uniform", checkpoints: int | None = None,
            carry_grad: str = "full"):
    """``(state, phys_state)`` after ``n_steps`` production steps from
    job-local ``exp["step0"]``.

    The window is advanced in blocks of :func:`cadence_period` steps (so the
    physics variant of every step is static).  ``schedule``: "uniform" wraps
    every step in ``jax.checkpoint`` (the reverse pass stores one carry per
    step and recomputes each step once); "binomial" additionally runs the
    blocks under the Griewank-Walther schedule of ``checkpointed_loop``
    (``checkpoints`` stored block carries, O(log) recompute); "none" stores
    every residual.  The first
    ``prefix_steps`` run under the same code and their end carry is passed
    through ``stop_gradient`` (pushforward: no gradient through the prefix).
    ``step0``, ``n_steps`` and ``prefix_steps`` must be multiples of the
    period.  ``per_step`` arrays are indexed by the step within the window.

    ``carry_grad="identity"`` (diagnostic, forward values unchanged): each
    step's input carry enters its physics/dynamics through ``stop_gradient``
    and is passed on by an identity, ``x_{k+1} = f(sg(x_k)) + (x_k - sg(x_k))``,
    so the parameter gradient is the sum of every step's direct parameter
    sensitivity propagated without the state-to-state Jacobians.
    """
    if carry_grad not in ("full", "identity"):
        raise ValueError(f"rollout: unknown carry_grad {carry_grad!r}")
    from legoesm.driver.mpas_diff_step import mpas_step
    period = cadence_period(exp)
    step0 = int(exp["step0"])
    for name, v in (("step0", step0), ("n_steps", n_steps),
                    ("prefix_steps", prefix_steps)):
        if v % period:
            raise ValueError(f"rollout: {name}={v} is not a multiple of the "
                             f"cadence period {period}")
    if not 0 <= prefix_steps < n_steps:
        raise ValueError(f"rollout: need 0 <= prefix_steps < n_steps, got "
                         f"{prefix_steps}, {n_steps}")
    n_have = int(per_step["day_of_year"].shape[0])
    if n_have != n_steps:
        raise ValueError(f"rollout: per_step forcing has {n_have} steps, "
                         f"window has {n_steps}")
    runs = _block_runs(exp, step0, period)
    target_mass = exp["model"].mass_target(state)

    def one(step_rep):
        def f(c, j):
            i, st, ps = c
            if carry_grad == "identity":
                st_in, ps_in = jax.lax.stop_gradient((st, ps))
            else:
                st_in, ps_in = st, ps
            st1, ps1, _ = mpas_step(exp, st_in, ps_in,
                                    _forcing_at(static_forcing, per_step, i + j),
                                    step_rep, target_mass, physics_fns)
            st1, ps1 = _dtype_like(st1, st), _dtype_like(ps1, ps)
            if carry_grad == "identity":
                st1, ps1 = _identity_pass((st1, ps1), (st, ps), (st_in, ps_in))
            return (i, st1, ps1), None
        return f if schedule == "none" else jax.checkpoint(f, prevent_cse=False)

    def block(c):
        for j0, n in runs:
            f = one(step0 + j0)
            if n == 1:
                c, _ = f(c, j0)
            else:
                c, _ = jax.lax.scan(f, c, jnp.arange(j0, j0 + n))
        i, st, ps = c
        return (i + period, st, ps)

    # per-step remat already bounds the tape at one carry per step; an outer
    # remat of the block would only duplicate the graph
    outer = "binomial" if schedule == "binomial" else "none"
    c = (jnp.asarray(0), state, phys_state)
    if prefix_steps:
        c = checkpointed_loop(block, c, prefix_steps // period,
                              schedule=outer, checkpoints=checkpoints)
        c = (c[0],) + jax.lax.stop_gradient(c[1:])
    c = checkpointed_loop(block, c, (n_steps - prefix_steps) // period,
                          schedule=outer, checkpoints=checkpoints)
    return c[1], c[2]


# --------------------------------------------------------------------------
# loss
# --------------------------------------------------------------------------
def state_fields(T, q_v, u_edge, mesh) -> dict:
    """The loss variables on cells: T, q_v and the cell (east, north) wind
    from the model's own Perot edge->cell reconstruction (the one its column
    physics and land coupling use), applied identically to model and ERA5."""
    from legoesm.grids.voronoi import reconstruct_cell_velocity
    u, v = reconstruct_cell_velocity(u_edge, mesh)
    return {"T": T, "q_v": q_v, "u": u, "v": v}


def loss_weights(target: dict, area, dp_target) -> tuple[dict, dict]:
    """``(weights, variance)``: weights ``area x dp`` of the ERA5 TARGET's own
    layer mass (fixed, so the loss is a quadratic in the model state), shared
    by the four variables; per variable the area-weighted variance per level
    of the target snapshot.  A level with zero variance is refused (no
    silent floor)."""
    w = jnp.asarray(area)[:, None] * jnp.asarray(dp_target)
    a = jnp.asarray(area)[:, None] / jnp.sum(area)
    var = {}
    for k in LOSS_VARS:
        y = target[k]
        mu = jnp.sum(a * y, axis=0)
        var[k] = jnp.sum(a * (y - mu) ** 2, axis=0)
        if not bool(jnp.all(var[k] > 0.0)):
            raise ValueError(f"loss_weights: ERA5 {k} has a level with zero "
                             "variance")
    return {k: w for k in LOSS_VARS}, var


def era5_state_loss(fields: dict, target: dict, weights: dict, variance: dict):
    """``(L, per_var)``: per variable the weighted mean over cells and levels
    of ``(x - y)^2 / var_level``; ``L`` the equal-weight mean of the four.
    The differentiated loss and the logged loss are this one function."""
    per = {}
    for k in LOSS_VARS:
        w = weights[k]
        per[k] = jnp.sum(w * (fields[k] - target[k]) ** 2 / variance[k]) / jnp.sum(w)
    return sum(per.values()) / len(per), per


# --------------------------------------------------------------------------
# segmented window: one compile serves every window length
# --------------------------------------------------------------------------
def _is_float(x):
    return hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact)


def _to_vjp_ct(ct, primal):
    """Carry cotangent as ``jax.vjp`` wants it: ``float0`` zeros for the
    integer / bool leaves (which travel between executables as ordinary
    zero arrays of their own dtype)."""
    return jax.tree_util.tree_map(
        lambda c, p: c if _is_float(p) or not hasattr(p, "dtype")
        else np.zeros(np.shape(p), jax.dtypes.float0), ct, primal)


def _from_vjp_ct(ct, primal):
    """Inverse of :func:`_to_vjp_ct` (float0 -> zeros of the primal dtype)."""
    return jax.tree_util.tree_map(
        lambda c, p: c if _is_float(p) or not hasattr(p, "dtype")
        else jnp.zeros(jnp.shape(p), p.dtype), ct, primal)


def _zero_cotangent(tree):
    return jax.tree_util.tree_map(
        lambda x: jnp.zeros_like(x) if hasattr(x, "dtype") else x, tree)


class SegmentedWindow:
    """A window of ``n_seg`` segments of ``seg_steps`` production steps.

    The segment map ``(raw, state, phys_state, forcing) -> (state,
    phys_state)`` (:func:`rollout` over one segment, ``physics_fns_of(raw)``
    rebuilding the physics from the traced parameters) is compiled ONCE
    forward and ONCE as its VJP; every window length is then a chain of the
    same two executables (the per-step forcing slice is an argument), with the
    segment-boundary carries kept on the device.  The reverse sweep runs the
    segment VJPs from the last segment back, adding each segment's parameter
    cotangent: the gradient of the exact loss of the whole window (the loss
    function of the end state is the evaluated one), with
    ``seg_steps``-level checkpointing.  The first ``prefix_segments`` are
    pushforward: run forward only, no gradient through them.
    """

    def __init__(self, exp, seg_steps, physics_fns_of, loss_of_state,
                 schedule="uniform", carry_grad="full"):
        self.exp, self.seg_steps = exp, int(seg_steps)

        def seg(raw, st, ps, static, per):
            return rollout(exp, st, ps, static, per, self.seg_steps,
                           physics_fns=physics_fns_of(raw), schedule=schedule,
                           carry_grad=carry_grad)

        def seg_vjp(raw, st, ps, static, per, ct_st, ct_ps):
            _, f = jax.vjp(lambda r, s, p: seg(r, s, p, static, per), raw, st, ps)
            g, cs, cp = f((_to_vjp_ct(ct_st, st), _to_vjp_ct(ct_ps, ps)))
            return g, _from_vjp_ct(cs, st), _from_vjp_ct(cp, ps)

        def loss_vg(st, target):
            (L, per), g = jax.value_and_grad(loss_of_state, has_aux=True)(st, target)
            return L, per, g

        self._fwd = jax.jit(seg)
        self._vjp = jax.jit(seg_vjp)
        self._loss = jax.jit(lambda st, target: loss_of_state(st, target))
        self._loss_vg = jax.jit(loss_vg)

    def _slice(self, per, k):
        a, b = k * self.seg_steps, (k + 1) * self.seg_steps
        return {kk: v[a:b] for kk, v in per.items()}

    def forward(self, raw, state, phys_state, static, per, n_seg):
        """Boundary carries ``[(state, phys_state)] * (n_seg + 1)``."""
        carries = [(state, phys_state)]
        for k in range(n_seg):
            carries.append(self._fwd(raw, *carries[-1], static, self._slice(per, k)))
        return carries

    def loss(self, raw, state, phys_state, static, per, n_seg, target):
        st, _ = self.forward(raw, state, phys_state, static, per, n_seg)[-1]
        return self._loss(st, target)

    def value_and_grad(self, raw, state, phys_state, static, per, n_seg, target,
                       prefix_segments=0):
        """``((L, per_var), grad_raw)`` of the loss at the end of ``n_seg``
        segments."""
        if not 0 <= prefix_segments < n_seg:
            raise ValueError("need 0 <= prefix_segments < n_seg")
        carries = self.forward(raw, state, phys_state, static, per, n_seg)
        L, per_var, ct_st = self._loss_vg(carries[-1][0], target)
        ct_st = _from_vjp_ct(ct_st, carries[-1][0])
        ct_ps = _zero_cotangent(carries[-1][1])
        g = jax.tree_util.tree_map(jnp.zeros_like, raw)
        for k in range(n_seg - 1, prefix_segments - 1, -1):
            gk, ct_st, ct_ps = self._vjp(raw, *carries[k], static,
                                         self._slice(per, k), ct_st, ct_ps)
            g = jax.tree_util.tree_map(jnp.add, g, gk)
        return (L, per_var), g


# --------------------------------------------------------------------------
# finite-difference check
# --------------------------------------------------------------------------
def fd_check(loss_fn, raw: dict, grads: dict, constraints, names, rel=0.05):
    """Central difference of ``loss_fn(raw) -> scalar`` per PHYSICAL value of
    each named parameter at ``value x (1 +- rel)``, against the reverse-mode
    gradient ``grads`` (w.r.t. the raw sigmoid coordinate) mapped by the
    chain rule.  Returns ``{name: {"fd", "ad", "ratio"}}``."""
    from legoesm.training.trainable_params import range_to_sigmoid, sigmoid_to_range
    con = {c.name: c for c in constraints}
    out = {}
    for n in names:
        c = con[n]
        if c.transform != "sigmoid":
            raise ValueError(f"fd_check: {n} is not sigmoid-transformed")
        z0 = float(raw[n])
        v0 = float(sigmoid_to_range(jnp.asarray(z0), c.min_val, c.max_val))
        vp, vm = v0 * (1 + rel), v0 * (1 - rel)
        lo, hi = sorted((vm, vp))
        if not (c.min_val < lo and hi < c.max_val):
            raise ValueError(f"fd_check: {n} +-{rel:.0%} leaves its bounds")
        lp = float(loss_fn(dict(raw, **{n: jnp.asarray(
            range_to_sigmoid(vp, c.min_val, c.max_val), raw[n].dtype)})))
        lm = float(loss_fn(dict(raw, **{n: jnp.asarray(
            range_to_sigmoid(vm, c.min_val, c.max_val), raw[n].dtype)})))
        fd = (lp - lm) / (vp - vm)
        s = float(jax.nn.sigmoid(z0))
        ad = float(grads[n]) / ((c.max_val - c.min_val) * s * (1.0 - s))
        out[n] = {"value": v0, "fd": fd, "ad": ad,
                  "ratio": fd / ad if ad != 0.0 else float("nan")}
    return out
