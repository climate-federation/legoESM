"""Ocean-WB arm (c): train the lat-lon ocean's physics knobs against daily ORAS5.

The model is run_omip's OWN 1-degree lat-lon production setup (captured at the entry of
``_run_omip_loop``, as the phase-1 probe does) on the eORCA1 L75 vertical grid, so ORAS5 level k
is model level k.  Trained: ``LATLON_DYNAMICS_TRAINABLE`` (8 knobs, user-approved limits),
started from the run's resolved values.  Loss: :func:`legoesm.training.oras5_ocean.l1_loss`
against every daily target of an N-day rollout, averaged over the days.

Pieces reused from the WB trainer: the no-inert gate (``assert_no_inert_over`` over every sample
before the first update), ``create_optimizer``, ``ema_update``,
and ``training_history.jsonl`` for ``scripts/plot/plot_wb_training_history.py``.

Forcing: only ``--forcing none`` exists so far.  An unforced run is PLUMBING ONLY: its loss is
never comparable with a forced run, and every output is labelled so.

Detail choices (votes author/codex/GLM, 2026-11-11): level k -> k with a 1 m guard (3-0); L75
thicknesses generated from the eORCA1 mesh mask, not committed (2-1); loss over every daily target
(3-0); Adam lr 1e-2, warmup 10, clip 1.0 (3-0); EMA 0.99 (3-0); smoke 2 days x 4 dates x 2
epochs (3-0); gate over all samples (3-0).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
NATIVE_MASK = Path("/work/bb1596/b309178/diffESM/ocean_wb/oras5_native_mask/thetao_oras_1993-01-01.nc")
MESH_MASK = Path("/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/data/grids/eORCA1.2_mesh_mask.nc")
# KPP smooth-switch widths of the six-case AD/FD check (AD/FD 0.98-1.01 for K_v, K_h, A_h)
KPP_TRAIN_WIDTHS = {"bl_edge_width": 0.3, "conv_n2_width": 4e-6, "zeta_join_width": 0.2,
                    "nonlocal_gate_width": 4e-8, "stability_branch_width": 4e-8,
                    "n2_floor_width": 1e-8, "crossing_weight_floor": 0.01,
                    # 20 (KPP default) leaves a 2-step h_bl cycle in shallow well-mixed columns
                    # whose tangent-linear model is unstable (6-day K_v AD/FD -1.4, A_v -32);
                    # 5: AD/FD 1.000 +- 0.001 at 6 and 8 days, loss 0.1567299 vs 0.1567315.
                    "crossing_sharpness": 5.0}
FD_GATE_EPS = (1e-5, 1e-6)   # both must agree: 1e-4 is finite-difference truncation noise for A_v
KPP_TRAIN_ARGV = [*(f"--kpp-{k.replace('_', '-')}={v}" for k, v in KPP_TRAIN_WIDTHS.items()),
                  "--kpp-crossing-linear-interp"]
# Equatorial A_h multiplier 1 - 0.95 exp(-(lat/7deg)^2), the shape of the OMIP production cards.
# "inside": the varying A_h sits inside the divergence and curl, so on full-thickness layers
# friction only removes energy (no thickness weighting at partial bottom cells).
EQ_VISC_TRAIN = {"A_h_eq_boost": 0.05, "A_h_eq_sigma_deg": 7.0, "A_h_scale_placement": "inside"}
EQ_VISC_TRAIN_ARGV = [f"--A-h-eq-boost={EQ_VISC_TRAIN['A_h_eq_boost']}",
                      f"--A-h-eq-sigma={EQ_VISC_TRAIN['A_h_eq_sigma_deg']}",
                      f"--A-h-scale-placement={EQ_VISC_TRAIN['A_h_scale_placement']}"]
# -w du/dz is the vertical partner of the vector-invariant core.  The flux form adds u' div_h(h v) / h,
# which made friction this weak run away within 6 to 15 days: the A_h lower bound relies on this.
# run_omip gives the depth mean a biharmonic friction of its own, 1e14; here it is next to none.
MOMENTUM_TRAIN = {"vertical_momentum_scheme": "upwind_advective",
                  "ke_gradient_scheme": "hollingsworth", "B_h_barotropic": 1e12}

# Convection switch on the true (adiabatic) stability, 10 times sharper than the model default,
# which is made for in-situ density: at 1e6, water stable by N2 = 1e-6 s-2 mixes at a quarter of
# full convection.  Summer surface error in one-year runs, 30-60 N / 30-60 S: -4.7 / -2.6 K at 1e6,
# -0.2 / +0.1 K at 1e7.
CONV_TRAIN = {"n2_mode": "adiabatic", "sigmoid_sharpness": 1e7}


def require_momentum_setup(config):
    """Refuse a built model without the friction shape and momentum forms the A_h lower bound relies on."""
    want = {**EQ_VISC_TRAIN, **MOMENTUM_TRAIN}
    got = {k: config.flat_get(k) for k in want}
    if got != want:
        raise ValueError(f"model momentum setup {got} is not the trainer's {want}")


def model_setup(config):
    """What gives a training's saved raw numbers their meaning: momentum setup and parameter limits."""
    from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE
    return {"momentum": {k: config.flat_get(k) for k in (*EQ_VISC_TRAIN, *MOMENTUM_TRAIN, "A_h_floor")},
            "limits": {s.constraint.name: [s.constraint.min_val, s.constraint.max_val]
                       for s in LATLON_DYNAMICS_TRAINABLE}}


def wall_call(phase, call, **metadata):
    """Opt-in synchronized wall timestamps; no change to computed values."""
    if not os.environ.get("OWB_WALL_TIMING"):
        return call()
    start_ns = time.time_ns()
    started = time.perf_counter()
    result = call()
    jax.block_until_ready(result)
    print("WALL " + json.dumps(dict(phase=phase, start_unix_ns=start_ns,
          end_unix_ns=time.time_ns(), elapsed_s=time.perf_counter()-started,
          **metadata)), flush=True)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", required=True, type=Path, help="ORAS5 L75 day store")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--forcing", required=True, choices=("none", "bulk", "prescribed"),
                   help="'none' = unforced, PLUMBING ONLY; 'bulk' = ERA5 state + coupler bulk "
                        "formulas; 'prescribed' = ERA5's own fluxes")
    p.add_argument("--era5-store", type=Path,
                   default=Path("/work/bb1596/b309178/diffESM/ocean_wb/era5_daily"))
    p.add_argument("--clim-dir", type=Path,
                   default=Path("/work/bb1596/b309178/diffESM/ocean_wb/climatology_cons"))
    p.add_argument("--mesh-mask", type=Path, default=MESH_MASK)
    p.add_argument("--native-mask", type=Path, default=NATIVE_MASK,
                   help="one day of native 0.25-degree ORAS5 thetao: its NaNs define the face walls")
    p.add_argument("--dz-file", type=Path,
                   default=Path("/work/bb1596/b309178/diffESM/ocean_wb/eorca1_L75_dz.txt"))
    p.add_argument("--days", type=int, default=2, help="rollout length [days]")
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--gate-grad-samples", type=int, default=0,
                   help="startup gradient checks on the first N samples (0 = all, unchanged "
                        "default); remaining samples get daily forward field/loss finiteness "
                        "checks only, which cannot detect adjoint-only failures on those dates")
    p.add_argument("--first-year", type=int, default=1993)
    p.add_argument("--last-year", type=int, default=2017)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--dt", type=float, default=1800.0)
    p.add_argument("--curriculum", type=str, default=None,
                   help="deterministic rollout curriculum 'days:epochs,...' (replaces --days/--epochs "
                        "for that phase), e.g. '2:4,5:4,10:4'")
    p.add_argument("--stat-epochs", type=int, default=0,
                   help="statistical-phase epochs after the deterministic ones: multivariate "
                        "energy score of an IC-perturbed ensemble's window mean, variance and "
                        "zonal spectra against ORAS5's")
    p.add_argument("--stat-spinup-days", type=int, default=0,
                   help="days run without gradient before the statistics window")
    p.add_argument("--tbptt-days", type=int, default=0,
                   help="truncated backprop: no gradient through the carried state across each "
                        "block of this many days (0 = full backprop)")
    p.add_argument("--stat-window-days", type=int, default=10,
                   help="statistics window [days]; gradients flow through it")
    p.add_argument("--stat-members", type=int, default=4)
    p.add_argument("--stat-ic-noise-K", type=float, default=1e-3,
                   help="white initial-temperature noise per member [K]")
    p.add_argument("--resume-history", type=Path, default=None,
                   help="continue from the last row (raw params + EMA) of a training_history.jsonl "
                        "written before checkpoints existed; fresh Adam moments, the schedule over "
                        "this run's --epochs, epochs numbered on")
    p.add_argument("--eval-history", type=Path, default=None,
                   help="score only (no training): the last row of this training_history.jsonl vs "
                        "the initial parameters, same loss, on this run's sample dates")
    p.add_argument("--eval-which", choices=("params", "ema_params"), default="params")
    p.add_argument("--continue-checkpoint", type=Path, default=None,
                   help="continue past a finished run: params, EMA and Adam moments from the "
                        "checkpoint, a NEW warmup+cosine schedule over --epochs, epochs numbered on")
    p.add_argument("--resume-checkpoint", type=Path, default=None,
                   help="exact resume from a checkpoint.pkl (params, EMA, Adam state, epoch); "
                        "pass the interrupted run's --epochs and other flags unchanged")
    p.add_argument("--energy-stage2", action="store_true",
                   help="reviewed energy pilot: clean tree and statistical access gate")
    p.add_argument("--energy-eval-manifest", type=Path)
    p.add_argument("--energy-eval-arm", choices=("before", "final", "ema"))
    p.add_argument("--energy-training-dir", type=Path)
    p.add_argument("--energy-before-dir", type=Path)
    a = p.parse_args(argv)
    if a.energy_stage2 or a.energy_eval_arm:
        conflicts = [k for k, v in os.environ.items()
                     if k.startswith("OWB_") and v and k != "OWB_WALL_TIMING"]
        if conflicts or a.curriculum or a.eval_history or a.continue_checkpoint:
            p.error("energy stage2 excludes other probe/eval/curriculum/continuation modes")
        if (a.days != 6 or a.stat_spinup_days != 0 or a.stat_window_days != 10
                or a.stat_members != 4 or a.stat_ic_noise_K != 0.001
                or a.tbptt_days != 0 or a.seed != 0 or a.dt != 1800
                or a.forcing != "bulk" or a.gate_grad_samples != 0):
            p.error("energy pilot requires the preregistered six/ten-day bulk configuration")
        if a.energy_eval_arm:
            if (a.energy_stage2 or not a.energy_eval_manifest or not a.energy_training_dir
                    or a.resume_history or a.resume_checkpoint
                    or a.epochs != 0 or a.stat_epochs != 0 or a.n_samples != 32
                    or (a.first_year, a.last_year) != (2018, 2022)
                    or (a.energy_eval_arm != "before" and not a.energy_before_dir)):
                p.error("energy eval requires manifest/training dir, 32 held-out dates, no training")
        elif (a.epochs != 0 or a.stat_epochs != 8 or a.n_samples != 4
              or (a.first_year, a.last_year) != (1993, 2017)
              or a.lr != 0.05 or a.warmup != 10 or a.ema_decay != 0.99
              or not (a.resume_history or a.resume_checkpoint)):
            p.error("energy stage2 requires the preregistered eight-epoch/four-sample run")
    elif any((a.energy_eval_manifest, a.energy_training_dir, a.energy_before_dir)):
        p.error("energy evaluation paths require --energy-eval-arm")
    if os.environ.get("OWB_ENERGY_PROBE"):
        conflicts = [k for k in os.environ if k.startswith("OWB_")
                     and k not in ("OWB_ENERGY_PROBE", "OWB_WALL_TIMING")
                     and os.environ[k]]
        if (a.epochs != 0 or a.stat_epochs != 1 or a.curriculum or a.eval_history
                or a.resume_checkpoint or a.continue_checkpoint or conflicts):
            p.error("OWB_ENERGY_PROBE requires --epochs 0 --stat-epochs 1, excludes "
                    "curriculum/eval/checkpoint/other OWB probe modes, and never trains")
    n_gate_samples = (len(os.environ["OWB_SAMPLE_DATES"].split(","))
                      if os.environ.get("OWB_SAMPLE_DATES") else a.n_samples)
    if not 0 <= a.gate_grad_samples <= n_gate_samples:
        p.error("--gate-grad-samples must be between 0 (all) and the sample count")
    if a.tbptt_days < 0:
        p.error("--tbptt-days must be >= 0")
    if a.stat_epochs > 0 and a.stat_members < 2:
        p.error("--stat-members must be >= 2: the energy score needs member pairs")
    n = round(86400.0 / a.dt) if a.dt > 0 else 0
    if n < 1 or abs(n * a.dt - 86400.0) > 1e-9 * 86400.0:
        p.error(f"--dt {a.dt} s must divide a day; each scored day is 86400 s")
    return a


FD_NOISE = 1e-8   # measured scatter of the central difference itself (fdeps_29691442: 2e-9..1.6e-8)


def fd_agrees(ad, fd, tol=0.02, atol=FD_NOISE):
    """Pass rule of the AD/FD check: |AD/FD - 1| <= tol, or |AD - FD| inside the finite
    difference's own measured scatter; an exact zero needs AD == 0."""
    return ad == 0.0 if fd == 0.0 else abs(ad / fd - 1.0) <= tol or abs(ad - fd) <= atol


def write_dz_file(mesh_mask, path):
    """eORCA1 L75 ``e3t_1d`` -> text thicknesses for run_omip's ``--dz-ref-file``."""
    if not path.exists():
        import xarray as xr
        e = np.asarray(xr.open_dataset(mesh_mask)["e3t_1d"].values, np.float64).ravel()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(f"# e3t_1d from {mesh_mask}\n" + "\n".join(f"{x:.9f}" for x in e) + "\n")
        tmp.replace(path)
    return np.loadtxt(path)


def capture_model(argv):
    """run_omip's production model + initial state at ``_run_omip_loop`` entry."""
    sys.path.insert(0, str(REPO / "scripts/run"))
    import run_omip as RO

    class _Captured(Exception):
        pass

    def _capture(model, state, grid_type, grid, z_coord, dt, *a, **k):
        raise _Captured((model, state, grid, z_coord, dt))

    args = RO.parse_args(argv)
    # T/S polar filtering off: every AD/FD gradient check so far ran without it.
    args.polar_filter_tracers = False
    # Sea level unfiltered: every AD/FD gradient check ran that way.
    args.polar_filter_eta = False
    saved, RO._run_omip_loop = RO._run_omip_loop, _capture
    try:
        RO.run_omip_single("latlon", args)
    except _Captured as c:
        return c.args[0]
    finally:
        RO._run_omip_loop = saved
    raise SystemExit("run_omip_single returned without reaching _run_omip_loop")


def make_step(model, dt):
    """``model.step``'s restoring-mode path with a (possibly traced) config override."""
    pc = model.config

    def step(s, cfg, fw=None, sf=None):
        n = model._step_impl(s, dt, freshwater=fw, surface_forcing=sf, config=cfg)
        if pc.polar_filter.use_polar_filter:
            n = model._apply_polar_filter(n, dt)
        if pc.freeze_floor:
            n = model._apply_freeze_floor(n)
        if getattr(pc, "ew_cyclic_overlap", False):
            n = model._apply_ew_cyclic_overlap(n)
        return n
    return step


def gate_failure(loss, grads):
    """Non-finite loss or gradient on ONE sample -> message, else None (the gate's max over
    samples uses fmax, which would hide a NaN sample)."""
    bad = [n for n, g in grads.items() if not np.isfinite(float(g))]
    if np.isfinite(float(loss)) and not bad:
        return None
    return f"loss {float(loss)}, non-finite gradient for {bad}"


def sample_mean_lead_mae(lead_mae, params, samples, fields, wall_call, tag):
    """One rollout per sample; preserve the historical per-field np.mean inputs/order.

    Timing records use layout=one_call_per_sample; older epoch_mae records were
    emitted once per field per sample. Only the small diagnostic arrays are kept.
    """
    values = [{k: np.asarray(v) for k, v in wall_call(
        "epoch_mae", lambda: lead_mae(params, x), tag=tag, sample=j,
        layout="one_call_per_sample").items()} for j, x in enumerate(samples)]
    return {k: np.mean([v[k] for v in values], axis=0) for k in fields}


def forward_finite_loss(run_day, state, cfg, x, forcing, O):
    """Score the forward rollout and reduce T/S/u/v/eta finiteness at EVERY day."""
    def day(c, tw):
        c = run_day(c, cfg, tw[2])
        fields = O.state_fields(c)
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in fields.values()]))
        return c, (O.l1_loss(fields, tw[0], tw[1], x["std"]), finite)

    _, (losses, finite) = scan_days(day, O.set_state_fields(state, x["ic"]),
                                   (x["tgt"], x["w"], forcing))
    return jnp.mean(losses), jnp.all(finite)


def startup_gate_samples(vg, forward_check, params, samples, names, grad_samples,
                         wall_call, dates):
    """Yield the existing gradient gate or opt-in daily forward check per date.

    Sample order is deterministic, before training shuffles. A finite forward
    pass cannot certify finite gradients on dates without an adjoint check.
    """
    count = grad_samples or len(samples)
    if not 1 <= count <= len(samples):
        raise ValueError("gradient sample count must be in [1, sample count]")
    for j, x in enumerate(samples):
        if j < count:
            loss, g = wall_call("startup_gate", lambda: vg(params, x),
                                sample=j, date=str(dates[j]))
            grads = {n: g.raw[i] for i, n in enumerate(names)}
            msg = gate_failure(loss, grads)
        else:
            loss, finite = wall_call("startup_forward_gate", lambda: forward_check(params, x),
                                     sample=j, date=str(dates[j]))
            grads = None
            msg = (None if np.isfinite(float(loss)) and bool(finite)
                   else f"loss {float(loss)}, non-finite daily forward fields")
        yield j, loss, grads, msg


def _first_nan_op(step, s, cfg, fw, sf):
    """Re-run ONE step eagerly under jax_debug_nans; the first primitive that makes a NaN
    raises.  May name a NaN in a branch a ``where`` later discards (then look further)."""
    import traceback
    jax.config.update("jax_debug_nans", True)
    try:
        with jax.disable_jit():
            step(s, cfg, fw, sf)
        return "none raised eagerly"
    except FloatingPointError as e:
        fr = [f for f in traceback.extract_tb(e.__traceback__) if "/packages/" in f.filename]
        return f"{e} | " + " <- ".join(f"{f.filename.split('/')[-1]}:{f.lineno} {f.name}"
                                      for f in fr[::-1][:6])
    finally:
        jax.config.update("jax_debug_nans", False)


def first_nonfinite(step, cfg, s, x, day_forcing, spd, days, forcing, O, lat_c, wet3=None,
                    s0_T=None, s0_S=None, hfull=None):
    """Step the forward model un-differentiated and name the first non-finite field
    (step, field, count, first index with its latitude); also checks the IC and targets."""
    for k in O.FIELDS:
        for what, arr in (("ic", x["ic"][k]), ("target", x["tgt"][k]), ("weight", x["w"][k])):
            n = int((~np.isfinite(np.asarray(arr))).sum())
            if n:
                return f"{what} {k}: {n} non-finite"
    jstep = jax.jit(lambda s_, fw_, sf_: step(s_, cfg, fw_, sf_))
    print("  locator IC: " + " ".join(f"{k}[{np.min(np.asarray(v)):.3g},{np.max(np.asarray(v)):.3g}]"
                                      for k, v in x["ic"].items()), flush=True)
    if wet3 is not None and forcing == "none":
        # control: same IC, but dry (below-seabed / land) T,S taken from the model's own
        # setup state instead of 0 -- does step 1 still produce the eta shock?
        d3 = jnp.asarray(~wet3)
        s_ctl = s._replace(T=s.T.replace(data=jnp.where(d3, s0_T, s.T.data)),
                           S=s.S.replace(data=jnp.where(d3, s0_S, s.S.data)))
        s_rest = s._replace(u=s.u.replace(data=jnp.zeros_like(s.u.data)),
                            v=s.v.replace(data=jnp.zeros_like(s.v.data)))
        s_flat = s._replace(eta=s.eta.replace(data=jnp.zeros_like(s.eta.data)))
        for lab, st in (("IC as built", s), ("dry T,S from setup state", s_ctl),
                        ("u=v=0", s_rest), ("eta=0", s_flat)):
            o = jstep(st, None, None)
            e = np.asarray(o.eta.data)
            print(f"  locator control [{lab}] step 1 eta[{e.min():.3g},{e.max():.3g}] "
                  f"u[{np.asarray(o.u.data).min():.3g},{np.asarray(o.u.data).max():.3g}]", flush=True)
        r = s_rest
        for i in range(spd):
            r = jstep(r, None, None)
        print(f"  locator control [u=v=0] after {spd} steps: " + " ".join(
            f"{k}[{np.nanmin(np.asarray(v)):.3g},{np.nanmax(np.asarray(v)):.3g}]"
            for k, v in O.state_fields(r).items()), flush=True)
        r2 = s._replace(u=s_rest.u, v=s_rest.v, eta=s_flat.eta)
        T0, S0, w3 = np.asarray(s.T.data), np.asarray(s.S.data), np.asarray(wet3)
        for nm, A in (("S", S0), ("T", T0)):
            for ax, axn in ((1, "lon"), (0, "lat")):
                if ax == 1:
                    d = np.abs(np.roll(A, -1, 1) - A); ok = w3 & np.roll(w3, -1, 1)
                else:
                    d = np.zeros_like(A); d[:-1] = np.abs(A[1:] - A[:-1])
                    ok = np.zeros_like(w3); ok[:-1] = w3[1:] & w3[:-1]
                d = np.where(ok, d, 0.0)
                for f in np.argsort(d.ravel())[-4:][::-1]:
                    j = np.unravel_index(f, d.shape)
                    print(f"  locator IC jump {nm} along {axn} at {tuple(int(q) for q in j)} "
                          f"(lat {lat_c[j[0]]:.1f}): |d{nm}|={d[j]:.3g} value {A[j]:.4g}, "
                          f"wet levels in column {int(w3[j[:2]].sum())}", flush=True)
        def _down_fill(A, ok):
            # PROBE ONLY: invalid wet cells copy the nearest valid value above in the same column
            A = A.copy(); have = ok[..., 0].copy(); last = A[..., 0].copy()
            for l in range(1, A.shape[-1]):
                okl = ok[..., l]
                A[..., l] = np.where(okl, A[..., l], np.where(have & w3[..., l], last, A[..., l]))
                last = np.where(okl, A[..., l], last); have |= okl
            return A
        okT = np.asarray(x["w"]["T"][0]) > 0
        print(f"  locator IC: {int((w3 & ~okT).sum())} of {int(w3.sum())} wet T cells lack ORAS5 data; "
              f"cell (96,121,59) has data: {bool(okT[96, 121, 59])}, (96,122,59): {bool(okT[96, 122, 59])}",
              flush=True)
        r3 = s._replace(T=s.T.replace(data=jnp.asarray(_down_fill(T0, okT))),
                        S=s.S.replace(data=jnp.asarray(_down_fill(S0, np.asarray(x["w"]["S"][0]) > 0))),
                        u=s_rest.u, v=s_rest.v, eta=s_flat.eta)
        for i in range(0):
            r3 = jstep(r3, None, None)
            if i in (0, 1, 5) or i % 12 == 11:
                print(f"  locator control [ORAS5 T,S filled downward, rest] step {i + 1}: " + " ".join(
                    f"{k}[{np.nanmin(np.asarray(v)):.3g},{np.nanmax(np.asarray(v)):.3g}]"
                    for k, v in O.state_fields(r3).items()), flush=True)
        from legoesm import constants as C
        from legoesm.ocean.eos import wright_eos
        zmid = np.cumsum(hfull) - 0.5 * hfull
        rho = np.asarray(wright_eos(jnp.asarray(T0), jnp.asarray(S0), jnp.asarray(C.rho_ocean * C.g * zmid)))
        pk = C.g * (np.cumsum(rho * hfull, -1) - 0.5 * rho * hfull)   # hydrostatic, full cells, eta=0
        dlat = np.deg2rad(abs(lat_c[1] - lat_c[0]))
        for ax, axn in ((1, "lon"), (0, "lat")):
            if ax == 1:
                dp = np.roll(pk, -1, 1) - pk; ok = w3 & np.roll(w3, -1, 1)
                dx = (C.R_earth * np.cos(np.deg2rad(lat_c)) * dlat)[:, None, None]
            else:
                dp = np.zeros_like(pk); dp[:-1] = pk[1:] - pk[:-1]
                ok = np.zeros_like(w3); ok[:-1] = w3[1:] & w3[:-1]
                dx = C.R_earth * dlat
            acc = np.where(ok, np.abs(dp) / C.rho_ocean / dx, 0.0)
            v_ = acc[ok]
            print(f"  locator IC baroclinic accel along {axn} (full cells, eta=0): median {np.median(v_):.2e} "
                  f"p99 {np.percentile(v_, 99):.2e} p99.99 {np.percentile(v_, 99.99):.2e} m/s2", flush=True)
            for f in np.argsort(acc.ravel())[-5:][::-1]:
                j = np.unravel_index(f, acc.shape)
                j2 = (j[0], (j[1] + 1) % acc.shape[1], j[2]) if ax == 1 else (j[0] + 1, j[1], j[2])
                print(f"    {acc[j]:.2e} at {tuple(int(q) for q in j)} (lat {lat_c[j[0]]:.1f}) lev {j[2]}: "
                      f"T {T0[j]:.3g}/{T0[j2]:.3g} S {S0[j]:.3g}/{S0[j2]:.3g} "
                      f"ORAS5 data {bool(okT[j])}/{bool(okT[j2])} wet levels {int(w3[j[:2]].sum())}/{int(w3[j2[:2]].sum())}",
                      flush=True)
        polar = jnp.asarray(np.broadcast_to((np.abs(lat_c) >= 60.0)[:, None, None], w3.shape))
        r4 = s._replace(T=s.T.replace(data=jnp.where(polar, s0_T, s.T.data)),
                        S=s.S.replace(data=jnp.where(polar, s0_S, s.S.data)),
                        u=s_rest.u, v=s_rest.v, eta=s_flat.eta)
        for i in range(0):
            r4 = jstep(r4, None, None)
            if i in (0, 1, 5, 11, 23, 47):
                print(f"  locator control [ORAS5 T,S only |lat|<60, rest] step {i + 1}: " + " ".join(
                    f"{k}[{np.nanmin(np.asarray(v)):.3g},{np.nanmax(np.asarray(v)):.3g}]"
                    for k, v in O.state_fields(r4).items()), flush=True)
        nw = w3.sum(-1)
        bot = np.zeros_like(w3); ii, jj = np.nonzero(nw > 0); bot[ii, jj, nw[ii, jj] - 1] = True
        for i in range(spd):
            r2 = jstep(r2, None, None)
            if i < 4:
                Tn = np.asarray(r2.T.data)
                lo, hi = T0[w3].min() - 0.5, T0[w3].max() + 0.5
                badc = w3 & ((Tn < lo) | (Tn > hi))
                if badc.any():
                    j = np.unravel_index(np.argmin(np.where(w3, Tn, np.inf)), Tn.shape)
                    lv = np.bincount(np.nonzero(badc)[2], minlength=w3.shape[2])
                    print(f"  locator rest step {i + 1} T out of IC range [{lo:.3g},{hi:.3g}]: {int(badc.sum())} cells; "
                          f"levels with most: {[(int(q), int(lv[q])) for q in np.argsort(lv)[-5:][::-1]]}; "
                          f"min T {Tn[j]:.3g} at {tuple(int(q) for q in j)} (lat {lat_c[j[0]]:.1f}), "
                          f"wet levels {int(w3[j[:2]].sum())}, cell thickness {hfull[j[2]]:.3g} m, "
                          f"T column IC lev-1..+1 {[round(float(T0[j[0], j[1], q]), 2) for q in range(max(j[2] - 1, 0), min(j[2] + 2, w3.shape[2]))]}",
                          flush=True)
            if i in (0, 1, 3, 5, 11, 23):
                for k in ("u", "v"):
                    a_ = np.abs(np.asarray(getattr(r2, k).data))
                    sl = (slice(None), slice(0, w3.shape[1])) if k == "u" else (slice(0, w3.shape[0]),)
                    a_ = a_[sl]
                    b_, n_ = np.where(bot & w3, a_, 0), np.where(~bot & w3, a_, 0)
                    top = np.argsort(np.where(w3, a_, 0).ravel())[-1000:]
                    print(f"  locator rest step {i + 1} |{k}|: max bottom-cell {b_.max():.3g}, max interior "
                          f"{n_.max():.3g} at {tuple(int(q) for q in np.unravel_index(np.argmax(n_), n_.shape))}; "
                          f"share of top-1000 that are bottom cells {bot.ravel()[top].mean():.2f} "
                          f"(bottom cells are {bot.sum() / w3.sum():.3f} of wet)", flush=True)
            if i in (0, 1):
                for k in ("eta", "v", "u"):
                    a_ = np.abs(np.asarray(getattr(r2, k).data))
                    j = np.unravel_index(np.argmax(a_), a_.shape)
                    col = tuple(int(q) for q in j[:2])
                    lv = int(j[2]) if a_.ndim == 3 else 0
                    print(f"  locator rest step {i + 1} max|{k}| {a_[j]:.3g} at {tuple(int(q) for q in j)} "
                          f"(lat {lat_c[j[0]]:.1f}), wet levels {int(w3[col].sum())}; "
                          f"T,S there at lev {lv}: {T0[col + (lv,)]:.3g},{S0[col + (lv,)]:.3g}; "
                          f"S neighbours E/W/N/S: " + ",".join(
                              f"{S0[(col[0] + a) % S0.shape[0], (col[1] + b) % S0.shape[1], lv]:.3g}"
                              f"{'' if w3[(col[0] + a) % S0.shape[0], (col[1] + b) % S0.shape[1], lv] else '(dry)'}"
                              for a, b in ((0, 1), (0, -1), (1, 0), (-1, 0))), flush=True)
            if i < 6 or i % 6 == 5:
                print(f"  locator control [ORAS5 T,S, u=v=eta=0] step {i + 1}: " + " ".join(
                    f"{k}[{np.nanmin(np.asarray(v)):.3g},{np.nanmax(np.asarray(v)):.3g}]"
                    for k, v in O.state_fields(r2).items()), flush=True)
        z = s._replace(T=s.T.replace(data=s0_T), S=s.S.replace(data=s0_S),
                       u=s_rest.u, v=s_rest.v, eta=s_flat.eta)
        for i in range(spd):
            z = jstep(z, None, None)
        print(f"  locator control [setup T,S, u=v=eta=0] after {spd} steps: " + " ".join(
            f"{k}[{np.nanmin(np.asarray(v)):.3g},{np.nanmax(np.asarray(v)):.3g}]"
            for k, v in O.state_fields(z).items()), flush=True)
        print(f"  locator setup state dry S range [{float(jnp.where(d3, s0_S, jnp.inf).min()):.3g},"
              f"{float(jnp.where(d3, s0_S, -jnp.inf).max()):.3g}]", flush=True)
    for d in range(days):
        f = jax.tree.map(lambda v: v[d], x["frc"]) if forcing != "none" else None
        for i in range(spd):
            fw, sf = day_forcing(s, f) if f is not None else (None, None)
            prev, s = s, jstep(s, fw, sf)
            sfd = {k: np.asarray(v) for k, v in O.state_fields(s).items()}
            if i < 3:
                for k in ("S", "eta"):
                    j = np.unravel_index(np.argmin(sfd[k]), sfd[k].shape)
                    ic_v = np.asarray(x["ic"][k])[j]
                    print(f"  locator step {i + 1} min {k} at {tuple(int(q) for q in j)} "
                          f"(lat {lat_c[j[0]]:.1f}): {sfd[k][j]:.4g}, IC there {ic_v:.4g}, "
                          f"wet3 there {None if wet3 is None else bool(wet3[j] if wet3.ndim == len(j) else wet3[j + (0,)])}, "
                          f"wet levels in column {None if wet3 is None else int(wet3[j[:2]].sum())}", flush=True)
            print(f"  locator step {i + 1}: " + " ".join(
                f"{k}[{np.nanmin(v):.3g},{np.nanmax(v):.3g}]" for k, v in sfd.items()), flush=True)
            if wet3 is not None:   # PROBE ONLY: where wet T leaves [-3, 35] degC
                Tw = np.where(wet3, sfd["T"], np.nan)
                bad = wet3 & ((sfd["T"] < -3.0) | (sfd["T"] > 35.0))
                if bad.any():
                    j = np.unravel_index(np.nanargmax(np.abs(Tw - 16.0)), Tw.shape)
                    nw = int(wet3[j[:2]].sum())
                    print(f"  locator step {i + 1} wet T outside [-3,35]: {int(bad.sum())} cells, "
                          f"levels {np.unique(np.nonzero(bad)[2])[:8].tolist()}; worst {Tw[j]:.3g} at "
                          f"{tuple(int(q) for q in j)} (lat {lat_c[j[0]]:.1f}), wet levels {nw}, "
                          f"bottom cell {j[2] == nw - 1}, IC T {float(np.asarray(x['ic']['T'])[j]):.3g}, "
                          f"|u|,|v| there {abs(sfd['u'][j]):.3g},{abs(sfd['v'][j]):.3g}", flush=True)
                if hfull is not None:   # PROBE ONLY: vertical Courant |w| dt / h
                    cw = np.where(wet3, np.abs(np.asarray(s.w.data)) * (86400.0 / spd) / hfull, 0.0)
                    jw = np.unravel_index(np.argmax(cw), cw.shape)
                    msg = (f"  locator step {i + 1} vertical Courant: max per level 0-9 "
                           f"{[round(float(cw[..., k].max()), 2) for k in range(10)]}; global max "
                           f"{cw[jw]:.3g} at {tuple(int(q) for q in jw)}; cells >1 {int((cw > 1).sum())}")
                    if bad.any():
                        msg += f"; at worst-T cell {cw[j]:.3g}, column max {cw[j[:2]].max():.3g}"
                    print(msg, flush=True)
                if os.environ.get("OWB_LOCATE_UMAX"):   # PROBE ONLY: where |u|,|v| peak; mask window there
                    for k in ("u", "v"):
                        A = np.abs(sfd[k]); jm = np.unravel_index(np.nanargmax(A), A.shape)
                        print(f"  locator step {i + 1} max|{k}| {A[jm]:.3g} at {tuple(int(q) for q in jm)} "
                              f"(lat {lat_c[jm[0]]:.1f}); |u|,|v| at (95,125,5): "
                              f"{abs(sfd['u'][95, 125, 5]):.3g},{abs(sfd['v'][95, 125, 5]):.3g}", flush=True)
                    print(f"  locator step {i + 1} u at face (95,126) levels 0-9: "
                          f"{np.round(np.asarray(s.u.data)[95, 126, :10], 3).tolist()}; eta (95,125/126) "
                          f"{np.round(np.asarray(s.eta.data)[95, 125:127], 3).tolist()}", flush=True)
                    if i == 0:
                        um_, vm_ = np.asarray(s.u_mask.data), np.asarray(s.v_mask.data)
                        for nm, M in (("wet levels", wet3.sum(-1)),
                                      ("u_mask", um_.sum(-1) if um_.ndim == 3 else um_),
                                      ("v_mask", vm_.sum(-1) if vm_.ndim == 3 else vm_)):
                            print(f"  locator {nm} rows 98..92 (N->S) cols 122..129:\n" + "\n".join(
                                "    " + " ".join(f"{int(M[r, c]):3d}" for c in range(122, 130))
                                for r in range(98, 91, -1)), flush=True)
            # EVERY carried float leaf, every step (not only the five scored fields)
            leaves = jax.tree_util.tree_flatten_with_path(s)[0]
            for kp, arr in leaves:
                if not jnp.issubdtype(jnp.asarray(arr).dtype, jnp.floating):
                    continue
                k = jax.tree_util.keystr(kp)
                bad = ~np.isfinite(np.asarray(arr))
                if bad.any():
                    idx = tuple(int(v[0]) for v in np.nonzero(bad))
                    return (f"day {d} step {i + 1} leaf {k}: {int(bad.sum())} of {bad.size}, first "
                            f"{idx}; "
                            f"first NaN-producing operation: {_first_nan_op(step, prev, cfg, fw, sf)}")
    return "none: the forward state stays finite"


STAT_TERMS = ("mean", "var", "spec")


def energy_digest(value):
    """Content identity for JSON configuration or an array (shape/dtype included)."""
    import hashlib
    if isinstance(value, np.ndarray):
        value = (str(value.dtype).encode() + str(value.shape).encode()
                 + np.ascontiguousarray(value).tobytes())
    elif not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, default=str).encode()
    return hashlib.sha256(value).hexdigest()


def same_model_source(training, now, repo=REPO):
    """May code version ``now`` score a training made with version ``training``?  Yes if both are
    clean commits that differ in nothing but this script and the tests, so the packages (model, loss
    terms, data) are the same.  This script assembles the step and the loss: whoever changes it must
    see that those stay as they were, and the receipt names both versions."""
    if training == now:
        return True
    if training["dirty"] or now["dirty"]:
        return False
    changed = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", training["commit"], now["commit"]],
        check=True, capture_output=True, text=True).stdout.splitlines()
    return all(f == "scripts/run/train_ocean_wb_physics.py" or f.startswith("tests/") for f in changed)


def energy_write_json(path, value):
    """Atomic partial receipts; JSON NaN is deliberately preserved, as in eval.json."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str))
    tmp.replace(path)


def energy_manifest(path):
    """Bind the ordered dates to both historical eval artifacts, without resampling."""
    manifest = json.loads(Path(path).read_text())
    dates = manifest["dates"]
    if len(dates) != 32 or len(set(dates)) != 32:
        raise ValueError("energy evaluation requires exactly 32 distinct dates")
    for source in manifest["sources"]:
        data = Path(source["path"]).read_bytes()
        if energy_digest(data) != source["sha256"]:
            raise ValueError("historical eval artifact digest changed")
        if [r["date"] for r in json.loads(data)["per_date"]] != dates:
            raise ValueError("historical eval dates differ from manifest")
        for name, digest in source["geometry_sha256"].items():
            if energy_digest((Path(source["path"]).parent / name).read_bytes()) != digest:
                raise ValueError("historical eval geometry artifact digest changed")
    if {s["name"] for s in manifest["sources"]} != {"eval5a", "eval5b"}:
        raise ValueError("both eval5a and eval5b sources are required")
    return manifest


def state_finiteness(state):
    """Every array leaf, including unscored prognostic memory, labelled by pytree path."""
    return {jax.tree_util.keystr(path): jnp.all(jnp.isfinite(leaf))
            for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]
            if hasattr(leaf, "dtype")}


GRADIENT_CHECK = {"eps": FD_GATE_EPS[1], "draws": 8}   # agreement: fd_agrees


def checked_gradient(vg, loss_fn, params, sample, label=""):
    """``vg(params, sample)`` for a noise draw whose gradient a finite difference confirms.

    A few ocean columns amplify tiny changes 1e5 times and more within the window (vertical mixing, e.g.
    at the base of the shallow mixed layer off Ecuador).  On a draw that hits one, the adjoint grows
    without bound (4 of 40 gradients in two trainings, K_v and A_v up to 1e4 times too large) or the
    loss bends within ``eps``.  Such draws are refused, so the training sees only starts without them.
    Every parameter is stepped by ``eps`` along the sign of its gradient, so the loss must rise by
    ``eps * sum|g|``.  An error below 2 % of ``sum|g|`` passes, which can still be large relative to
    a weak parameter's own gradient (K_v, B_h).  On disagreement the initial noise is redrawn; the
    gradient is None once every draw is rejected."""
    import equinox as eqx
    eps, draws = GRADIENT_CHECK["eps"], GRADIENT_CHECK["draws"]
    for draw in range(draws):
        x = sample if draw == 0 else dict(sample, key=jax.random.fold_in(sample["key"], 1000 + draw))
        (loss, aux), g = vg(params, x)
        lost = [k for k, v in aux["finite"].items() if not np.all(np.asarray(v))]
        if lost:   # the loss does not see every field on every day
            raise SystemExit(f"[{label}] not finite on some day: {lost}")
        if not np.isfinite(float(loss)):
            return (loss, aux), g                    # the callers stop on a non-finite loss
        raw = np.asarray(g.raw)
        expected, slope = float(np.abs(raw).sum()), float("nan")
        if np.isfinite(expected):
            stepped = eqx.tree_at(lambda q: q.raw, params, params.raw + eps * np.sign(raw))
            slope = (float(loss_fn(stepped, x)) - float(loss)) / eps
        ok = bool(np.isfinite(slope)) and fd_agrees(expected, slope)
        print(f"[{label}] gradient check draw {draw}: reverse mode {expected:.6e} finite difference "
              f"{slope:.6e} {'accepted' if ok else 'REJECTED'}", flush=True)
        if ok:
            return (loss, aux), g
    return (loss, aux), None


def energy_access_gate(vg, params, samples, names, epoch, seed):
    """All samples must be finite; every named knob must be live before any update.

    Cache ONLY the first shuffled update, at the exact same parameter/sample objects.
    The other gradients describe the start point and are never used after an update.
    A sample without a confirmed gradient is left out, as in every later epoch; a run without a
    single confirmed gradient stops.
    """
    from legoesm.training.inert_params import assert_no_inert_over
    order = np.random.default_rng(seed + 1 + epoch).permutation(len(samples))
    per, first = [], None
    for i in order:
        result = wall_call("statistical_access_gate", lambda: vg(params, samples[i]),
                           epoch=int(epoch), sample=int(i))
        (loss, aux), g = result
        grads = {} if g is None else {n: g.raw[j] for j, n in enumerate(names)}
        bad = gate_failure(loss, grads)
        if bad or not all(np.all(np.asarray(v)) for v in aux["finite"].values()):
            raise SystemExit(f"statistical GATE FAILED sample {i}: {bad or 'nonfinite daily state'}")
        if g is not None:
            per.append(grads)
        if first is None:
            first = (params, samples[i], np.asarray(params.raw).copy(),
                     np.asarray(samples[i]["key"]).copy(), result)
    if not per:
        raise SystemExit("statistical GATE FAILED: no sample gave a gradient that a finite difference confirms")
    assert_no_inert_over(per)
    maxima = {n: max(abs(float(g[n])) for g in per) for n in names}
    print(f"statistical GATE PASSED, gradient confirmed for {len(per)} of {len(samples)} samples: {maxima}", flush=True)
    return first, maxima


def energy_cached_gradient(cache, vg, params, sample):
    """Consume a gate gradient once, only for the identical first update."""
    if cache:
        p0, x0, raw, key, result = cache.pop()
        if (params is not p0 or sample is not x0
                or not np.array_equal(np.asarray(params.raw), raw)
                or not np.array_equal(np.asarray(sample["key"]), key)):
            raise ValueError("statistical gate cache does not match first update")
        return result
    return vg(params, sample)


def energy_evaluate(params, samples, dates, deterministic, statistical, build_stat,
                    scales, protocol, out, before=None):
    """Terminal held-out lane; retain every date and partial failure atomically."""
    if before is not None and before["protocol"] != protocol:
        raise ValueError("energy before/candidate protocol differs (dates/scales/geometry/start)")
    rows = [{"date": str(d), "status": "UNMEASURED"} for d in dates]
    receipt = {"status": "UNMEASURED", "protocol": protocol, "per_date": rows}
    path = Path(out) / "energy_eval.json"
    energy_write_json(path, receipt)
    for j, (date, sample) in enumerate(zip(dates, samples)):
        try:
            losses, finite6 = deterministic(params, sample)
            sx = build_stat(j, date)
            terms, finite10 = statistical(params, sx)
            raw = {k: float(terms[k]) for k in STAT_TERMS}
            rows[j] = dict(date=str(date), status="COMPLETE",
                           deterministic_daily=np.asarray(losses).tolist(),
                           deterministic_loss=float(np.mean(np.asarray(losses))),
                           energy_terms=raw,
                           energy_loss=sum(raw[k] / scales[k] for k in STAT_TERMS) / 3.0,
                           finite_6d={k: np.asarray(v).tolist() for k, v in finite6.items()},
                           finite_10d={k: np.asarray(v).tolist() for k, v in finite10.items()})
            rows[j]["all_fields_finite"] = all(
                np.all(v) for group in (finite6, finite10) for v in group.values())
            rows[j]["all_fields_finite"] = bool(rows[j]["all_fields_finite"])
            print(f"energy eval {date}: {rows[j]}", flush=True)
        except Exception as exc:
            rows[j]["error"] = repr(exc)
            energy_write_json(path, receipt)
            raise
        energy_write_json(path, receipt)
    receipt.update(status="COMPLETE", deterministic_mean=float(np.mean(
        [r["deterministic_loss"] for r in rows])), energy_mean=float(np.mean(
        [r["energy_loss"] for r in rows])),
        no_blowup=all(r["all_fields_finite"] for r in rows))
    if before is not None:
        complete = before["status"] == "COMPLETE" and len(before["per_date"]) == len(rows)
        for metric in ("deterministic", "energy"):
            b, c = before.get(metric + "_mean", float("nan")), receipt[metric + "_mean"]
            receipt[metric + "_verdict"] = ("UNMEASURED" if not complete or not
                (np.isfinite(b) and np.isfinite(c)) else "CONFIRM" if c < b else "REFUTE")
        receipt["no_blowup_verdict"] = "CONFIRM" if receipt["no_blowup"] else "REFUTE"
        receipt["joint_verdict"] = ("REFUTE" if not receipt["no_blowup"] else
            "CONFIRM" if all(receipt[m + "_verdict"] == "CONFIRM"
                             for m in ("deterministic", "energy")) else
            "REFUTE" if any(receipt[m + "_verdict"] == "REFUTE"
                            for m in ("deterministic", "energy")) else "UNMEASURED")
    energy_write_json(path, receipt)
    return receipt


def save_checkpoint(path, ep, params, ema, opt_state, meta):
    """Full resumable state after epoch ``ep`` (written every epoch, atomically)."""
    import pickle
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"epoch": ep, "raw": np.asarray(params.raw), "ema_raw": np.asarray(ema.raw),
                     "opt_state": jax.tree.map(np.asarray, opt_state), **meta}, fh)
    tmp.replace(path)


def load_checkpoint(path, setup):
    """Refuses a state saved with another ``model_setup``: its raw numbers mean other parameters here."""
    import pickle
    with open(path, "rb") as fh:
        ck = pickle.load(fh)
    if ck.get("model_setup") != setup:
        raise ValueError(f"{path}: saved with model setup {ck.get('model_setup')}, now {setup}")
    return ck


def restart_schedule(opt_state):
    """Adam moments and bias-correction count kept; the learning-rate schedule's step count
    reset to 0 so a new warmup + cosine runs over the continued epochs."""
    import optax
    return jax.tree.map(
        lambda x: x._replace(count=jnp.zeros_like(x.count))
        if isinstance(x, optax.ScaleByScheduleState) else x,
        opt_state, is_leaf=lambda x: isinstance(x, optax.ScaleByScheduleState))


def run_epochs(vg, params, ema, opt, opt_state, samples, epochs, seed, ema_decay, on_step=None,
               on_epoch=None):
    """Adam over ``epochs`` (an iterable of epoch numbers), one sample per update in the order
    ``default_rng(seed + 1 + epoch).permutation``; stops on a non-finite loss, gradient or
    parameter.  ``on_epoch(ep, mean_loss, params, ema, opt_state)`` after each epoch."""
    import optax
    from legoesm.training.ema import ema_update
    for ep in epochs:
        losses, skipped = [], 0
        ss = samples(ep) if callable(samples) else samples   # callable: curriculum / phases
        for i in np.random.default_rng(seed + 1 + ep).permutation(len(ss)):
            loss, g = wall_call("training_gradient", lambda: vg(params, ss[i]),
                                epoch=int(ep), sample=int(i))
            if on_step is not None:
                on_step(ep, len(losses), i, loss, g)
            if g is None:   # no confirmed gradient (checked_gradient): no update from this sample
                losses.append(float(loss))
                skipped += 1
                if skipped == len(ss):
                    raise SystemExit(f"epoch {ep}: no sample gave a confirmed gradient")
                continue
            if not (np.isfinite(float(loss)) and np.all(np.isfinite(np.asarray(g.raw)))):
                raise SystemExit(f"non-finite loss or gradient at epoch {ep} sample {i}, "
                                 f"parameters {params.as_dict()}")
            upd, opt_state = wall_call("adam", lambda: opt.update(g, opt_state, params),
                                       epoch=int(ep), sample=int(i))
            params = wall_call("apply_updates", lambda: optax.apply_updates(params, upd),
                               epoch=int(ep), sample=int(i))
            if not np.all(np.isfinite(np.asarray(params.raw))):
                raise SystemExit(f"non-finite parameters after the update at epoch {ep} "
                                 f"sample {i}: update {upd.raw}")
            ema = wall_call("ema", lambda: ema_update(ema, params, ema_decay),
                            epoch=int(ep), sample=int(i))
            losses.append(float(loss))
        if on_epoch is not None:
            on_epoch(ep, float(np.mean(losses)), params, ema, opt_state)
    return params, ema, opt_state


def d20_mae(model, oras5, keep, cosw):
    """Area-weighted mean |model - ORAS5| D20 per lead over the scored cells; arrays
    (sample, lead, lat, lon), ``cosw`` (lat, lon).  Unscored (incl. dry, NaN) cells drop out."""
    w = cosw[None, None] * keep
    err = np.where(keep, np.abs(model - oras5), 0.0)
    return (err * w).sum(axis=(0, 2, 3)) / w.sum(axis=(0, 2, 3))


def sample_dates(first_year, last_year, days, n, seed):
    lo = np.datetime64(f"{first_year}-01-01")
    hi = np.datetime64(f"{last_year}-12-31") - np.timedelta64(days, "D")
    span = int((hi - lo) / np.timedelta64(1, "D")) + 1
    pick = np.random.default_rng(seed).choice(span, size=n, replace=False)
    return [lo + np.timedelta64(int(i), "D") for i in sorted(pick)]


def noleap_day(date):
    """Noleap day-of-year index (Feb 29 pooled with Feb 28), as the climatologies."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from scripts.data.build_ocean_wb_climatologies import noleap_doy
    return noleap_doy(date)


RUNOFF_ROUTING = {"scheme": "spread", "radius_m": 5.0e5}   # river water on model land (votes 2026-12-25)


def runoff_routing(clim_dir, ocean, area, lat2d, lon2d, label):
    """Routing plan for the runoff climatology that lands outside the connected ``ocean`` (on model
    land or in a sealed pool, whose sea level would rise without end), with its budget printed."""
    from legoesm.ocean.forcing.runoff_mapper import build_runoff_map
    ref = np.asarray(np.load(clim_dir / "runoff_jra55do_daily.npy", mmap_mode="r")).mean(0, dtype=np.float64)
    area = np.asarray(area, np.float64)
    rmap = build_runoff_map(ocean, area, np.asarray(lat2d), np.asarray(lon2d),
                            reference_runoff=ref, **RUNOFF_ROUTING)
    total, outside = (ref * area).sum(), (ref * area)[~ocean].sum()
    print(f"[{label}] river runoff {total / 1e9:.3f} Sv, {outside / 1e9:.3f} Sv outside the connected "
          f"ocean; routed ({RUNOFF_ROUTING}); left out as inland basins "
          f"{rmap.unrouted_fraction * total / 1e9:.4f} Sv", flush=True)
    return rmap


# River water, rain and evaporation change the sea level and dilute by volume; no salt is added or
# removed.  The virtual salt flux at a fixed 35 g/kg freshened river mouths too much (test 2026-12-25).
FRESHWATER = {"freshwater_closure": "real_freshwater", "normalize_freshwater": False}


def runoff_depth(clim_dir, rmap, H_bathy, label):
    """Depth [m] over which each cell's routed river water enters (NEMO ``ln_rnf_depth_ini``); its
    largest monthly mean is taken over twelve equal parts of the year, not calendar months."""
    from legoesm.ocean.forcing.runoff_depth import nemo_runoff_depth_map
    from legoesm.ocean.forcing.runoff_mapper import apply_runoff_map
    daily = np.load(clim_dir / "runoff_jra55do_daily.npy", mmap_mode="r")
    monthly = np.stack([np.asarray(apply_runoff_map(np.asarray(m).mean(0, dtype=np.float64), rmap))
                        for m in np.array_split(daily, 12)])
    depth = nemo_runoff_depth_map(monthly, H_bathy)
    print(f"[{label}] freshwater {FRESHWATER}; river entry depth max {depth.max():.1f} m, cells deeper "
          f"than 1 / 5 / 10 m: {(depth > 1).sum()} / {(depth > 5).sum()} / {(depth > 10).sum()}", flush=True)
    return depth


def saved_args(a):
    """The command line as strings; the routing table hung on ``a`` is recorded by its settings."""
    return {k: str(v) for k, v in vars(a).items() if k != "runoff_map"}


def forcing_arrays(a, date, days, lat_rad, lon_rad):
    """Per rollout day k (ERA5 of date+k): ERA5 channels, ice climatology, runoff climatology
    routed to wet cells by ``a.runoff_map``."""
    from legoesm.ocean.forcing.runoff_mapper import apply_runoff_map
    from legoesm.forcing.jra55_do import jra55_cos_zenith
    from legoesm.training.era5_ocean_forcing import load_era5_day
    from legoesm.training.oras5_ocean import check_climatology
    check_climatology(a.clim_dir, a.store)
    ice = np.load(a.clim_dir / "siconc_oras5_1993_2017_daily.npy", mmap_mode="r")
    ro = np.load(a.clim_dir / "runoff_jra55do_daily.npy", mmap_mode="r")
    ds = [date + np.timedelta64(k, "D") for k in range(days)]
    doy = [noleap_day(d) for d in ds]
    return {"era5": jnp.asarray(np.stack([load_era5_day(a.era5_store, d) for d in ds]), jnp.float64),
            "ice": jnp.asarray(np.stack([ice[k] for k in doy]), jnp.float64),
            "runoff": jax.vmap(lambda r: apply_runoff_map(r, a.runoff_map))(
                jnp.asarray(np.stack([ro[k] for k in doy]), jnp.float64)),
            # zenith at local-calendar noon of each day (uses the day of year only),
            # computed here on the host: the date conversion cannot run inside the scan
            "cos_z": jnp.stack([jra55_cos_zenith(lat_rad, lon_rad, k + 0.5, ref_year=1993)
                                for k in doy]).astype(jnp.float64)}



def scan_days(f, c, xs):
    """``jax.lax.scan`` over days; a single day is applied directly, because a length-1 scan of
    the model day hits CUDA_ERROR_ILLEGAL_ADDRESS on the A100s (XLA; 2-day scans run)."""
    if jax.tree.leaves(xs)[0].shape[0] != 1:
        return jax.lax.scan(f, c, xs)
    c, y = f(c, jax.tree.map(lambda v: v[0], xs))
    return c, jax.tree.map(lambda v: v[None], y)

def sample_face_masks(state0, grid, wet3):
    """u/v-face masks for the samples: the model's own per-level face closure, i.e. the
    2-D state masks times the level masks from ``wet3`` (closed below a shallower
    neighbour's seabed and below a depth-limited wall).  The model holds those face
    levels at rest, so ORAS5 velocity there is neither an initial condition nor a
    loss target."""
    from legoesm.ocean.dynamics.latlon_cgrid_operators import compute_face_masks_3d
    um, vm = compute_face_masks_3d(jnp.asarray(wet3), grid)
    return (np.asarray(um * state0.u_mask.data[..., None]),
            np.asarray(vm * state0.v_mask.data[..., None]))


def build_sample(O, store, date, days, wet3, um, vm, base, place):
    a0 = O.load_day(store, date)
    ic, ic_val = O.day_to_fields(a0, wet3, um, vm)
    x_ic = dict(ic)
    x_ic["T"], x_ic["S"] = place(a0)
    tgts, ws = [], []
    for k in range(1, days + 1):
        t, tv = O.day_to_fields(O.load_day(store, date + np.timedelta64(k, "D")), wet3, um, vm)
        tgts.append({f: np.asarray(t[f]) for f in O.FIELDS})
        ws.append({f: np.asarray(v) for f, v in
                   O.weights(base, {f: tv[f] & ic_val[f] for f in O.FIELDS}).items()})
    # host arrays: a curriculum's long rollouts would not fit on the device for every sample
    stack = lambda xs: {f: np.stack([x[f] for x in xs]) for f in O.FIELDS}
    return ({"ic": {f: jnp.asarray(x_ic[f]) for f in O.FIELDS}, "tgt": stack(tgts),
             "w": stack(ws)}, ic, O.weights(base, ic_val))


def build_stat_sample(O, store, date, spinup, window, wet3, um, vm, base, place):
    """Statistical-phase sample: IC on ``date``; ORAS5 window mean and variance per cell over
    days ``date + spinup + 1 .. + window`` (sea level with each day's weighted mean removed);
    weights where ORAS5 is valid on the IC day and every window day."""
    a0 = O.load_day(store, date)
    ic, ic_val = O.day_to_fields(a0, wet3, um, vm)
    ic["T"], ic["S"] = place(a0)
    valid = dict(ic_val)
    s1 = s2 = None
    etas = []
    for k in range(spinup + 1, spinup + window + 1):
        t, tv = O.day_to_fields(O.load_day(store, date + np.timedelta64(k, "D")), wet3, um, vm)
        valid = {f: valid[f] & tv[f] for f in O.FIELDS}
        etas.append(t["eta"])
        s1 = dict(t) if s1 is None else {f: s1[f] + t[f] for f in O.FIELDS}
        s2 = {f: t[f] ** 2 for f in O.FIELDS} if s2 is None else {f: s2[f] + t[f] ** 2 for f in O.FIELDS}
    w = {f: np.asarray(v) for f, v in O.weights(base, valid).items()}
    etas = [np.asarray(O.stats_fields({"eta": e}, w["eta"])["eta"]) for e in etas]  # as the model side
    s1["eta"], s2["eta"] = sum(etas), sum(e ** 2 for e in etas)
    mean, var = O.window_stats(s1, s2, window)
    return {"ic": {f: jnp.asarray(ic[f]) for f in O.FIELDS}, "w": w,
            "tmean": {f: np.asarray(v) for f, v in mean.items()},
            "tvar": {f: np.asarray(v) for f, v in var.items()}}


# PROBE ONLY: ocean regions of the region-split AD/FD check (vote 2-1, GLM's split); first match
# wins, the last row takes every remaining column. (name, lat_lo, lat_hi, lon ranges [0, 360))
FD_REGIONS = (("eq_pacific", -5, 5, ((120, 280),)),
              ("eq_atl_ind", -5, 5, ((0, 360),)),
              ("southern", -90, -45, ((0, 360),)),
              ("natl_deepconv", 50, 80, ((280, 360), (0, 30))),
              ("gulf_stream", 30, 50, ((280, 320),)),
              ("kuroshio", 25, 50, ((120, 180),)),
              ("arctic_okhotsk_bering", 50, 90, ((0, 360),)),
              ("remainder", -90, 90, ((0, 360),)))


def _edges(c):
    c = np.asarray(c, np.float64)
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[2 * c[0] - mid[0]], mid, [2 * c[-1] - mid[-1]]])


def install_cg_monitor():
    """PROBE ONLY: wrap ``jax.scipy.sparse.linalg.cg`` so every solve reports its true relative
    residual ||b - A x|| / ||b|| (jax's ``info`` is always None); the summary prints at exit, split
    by caller: the custom adjoint solve (``_cg_bwd``) vs every other solve (forward). Solves inside
    stock ``cg``'s own VJP are not seen (none on the implicit free-surface path)."""
    import atexit
    import inspect
    import jax.scipy.sparse.linalg as jsl
    orig, rec = jsl.cg, {True: [], False: []}

    def cg(A, b, x0=None, **kw):
        x, info = orig(A, b, x0=x0, **kw)
        res = jnp.linalg.norm(b - A(x)) / jnp.maximum(jnp.linalg.norm(b), 1e-300)
        adj = any(f.function == "_cg_bwd" for f in inspect.stack()[1:4])   # static, at trace time
        jax.debug.callback(lambda r: rec[adj].append(float(r)), res)
        return x, info

    def report():
        for adj, name in ((True, "adjoint (_cg_bwd)"), (False, "forward")):
            r = np.asarray(rec[adj])
            if r.size:
                print(f"CG MONITOR {name}: n {r.size} max rel residual {r.max():.3e} "
                      f"median {np.median(r):.3e} n>1e-8 {(r > 1e-8).sum()} n>1e-4 {(r > 1e-4).sum()}",
                      flush=True)
    jsl.cg = cg
    atexit.register(report)


def region_masks(lat_c, lon_c, shape=None):
    """(n_regions, *shape) 0/1 masks partitioning the grid by :data:`FD_REGIONS`; ``shape`` picks
    centres (ny, nx), u faces (ny, nx+1) or v faces (ny+1, nx) (face coordinates = centre midpoints)."""
    ny, nx = len(lat_c), len(lon_c)
    shape = shape or (ny, nx)
    la = {ny: np.asarray(lat_c, np.float64), ny + 1: _edges(lat_c)}[shape[0]][:, None]
    lo = np.mod({nx: np.asarray(lon_c, np.float64), nx + 1: _edges(lon_c)}[shape[1]], 360.0)[None, :]
    free = np.ones(shape, bool)
    out = []
    for _, y0, y1, lons in FD_REGIONS:
        m = (la >= y0) & (la <= y1) & np.any([(lo >= x0) & (lo < x1) for x0, x1 in lons], axis=0)
        m &= free
        free &= ~m
        out.append(m)
    assert not free.any(), "regions must cover the grid"
    return np.stack(out).astype(np.float64)


def region_fd_probe(a, O, params, base_cfg, state0, run_day, day_inputs, loss_fn, x, kn, check, lat_c,
                    lon_c, label):
    """PROBE ONLY: split the deterministic loss into each region's additive share (the same
    weighted |error| sum over that region's columns, divided by the global weight sum; sea level
    keeps its global-mean removal), then AD vs central FD of every share. A region with an
    eps-stable FD and AD/FD != 1 holds a wrong derivative (or an exact L1 tie, |p - t| = 0, where
    AD takes a subgradient); an eps-dependent FD marks rugged columns."""
    if a.tbptt_days or os.environ.get("OWB_FD_STAT"):
        raise SystemExit("OWB_FD_REGIONS needs --tbptt-days 0 and the deterministic loss (no OWB_FD_STAT)")
    ny, nx = len(lat_c), len(lon_c)   # NumPy masks built before any tracing (centres, u, v faces)
    masks = {sh: region_masks(lat_c, lon_c, sh) for sh in ((ny, nx), (ny, nx + 1), (ny + 1, nx))}
    R = masks.__getitem__

    def shares(pred, tgt, w, std):
        out = 0.0
        for k in O.FIELDS:
            p, t, wk = pred[k], tgt[k], w[k]
            sw = jnp.sum(wk)
            if k == "eta":
                p, t = p - jnp.sum(wk * p) / sw, t - jnp.sum(wk * t) / sw
            e = wk * jnp.abs(p - t)
            e = e.sum(-1) if e.ndim == 3 else e            # column sums (ny, nx)
            out = out + jnp.sum(R(e.shape) * e, axis=(1, 2)) / sw / std[k]
        return out / len(O.FIELDS)

    def region_loss(p_, x):
        cfg = p_.to_latlon_config(base_cfg)

        @jax.checkpoint
        def day(c, tw):
            c = run_day(c, cfg, tw[2])
            return c, shares(O.state_fields(c), tw[0], tw[1], x["std"])
        s = O.set_state_fields(state0, x["ic"])
        return jnp.mean(scan_days(day, s, (x["tgt"], x["w"], day_inputs(x)))[1], axis=0)

    lv = jax.jit(region_loss)
    gr = jax.jit(jax.grad(lambda p_, x, r: region_loss(p_, x)[r]))
    l0 = np.asarray(lv(params, x))
    print(f"[{label}] region shares {dict(zip((r[0] for r in FD_REGIONS), l0.round(8)))} "
          f"sum {l0.sum():.10f}", flush=True)
    total = float(jax.jit(loss_fn)(params, x))
    if not np.isclose(l0.sum(), total, rtol=1e-10, atol=0.0):   # the split must add up to the loss
        raise SystemExit(f"[{label}] region shares sum {l0.sum():.12e} != loss {total:.12e}")
    if os.environ.get("OWB_VJP_LINEAR"):   # PROBE ONLY: is the reverse pass linear + deterministic?
        gs = jax.jit(jax.grad(lambda p_, x, s: s * region_loss(p_, x).sum()))
        for n in check:
            i = kn.index(n)
            g1, g2 = (float(gs(params, x, 1.0).raw[i]) for _ in range(2))
            gh = {s: float(gs(params, x, s).raw[i]) / s for s in (2.0, 1e-6)}
            gr_sum = sum(float(gr(params, x, r).raw[i]) for r in range(len(FD_REGIONS)))
            gt = float(jax.jit(jax.grad(loss_fn))(params, x).raw[i])
            print(f"[{label}] LINEAR {n}: grad(total) {g1:+.10e} repeat {g2:+.10e} | grad(2L)/2 "
                  f"{gh[2.0]:+.10e} grad(1e-6 L)*1e6 {gh[1e-6]:+.10e} | sum of region grads "
                  f"{gr_sum:+.10e} | grad(loss_fn) {gt:+.10e}", flush=True)
        return
    for n in check:
        i = kn.index(n)
        fds = {}
        for eps in (1e-4, 1e-5, 1e-6):
            lp, lm = (np.asarray(lv(eqx.tree_at(lambda q: q.raw, params, params.raw.at[i].add(e)), x))
                      for e in (eps, -eps))
            fds[eps] = (lp - lm) / (2 * eps)
        for r, (name, *_) in enumerate(FD_REGIONS):
            ad = float(gr(params, x, r).raw[i])
            print(f"[{label}] REGION {n} {name:22s} AD {ad:+.4e} " + " ".join(
                f"FD(eps {e:g}) {fds[e][r]:+.4e} ratio {ad / fds[e][r] if fds[e][r] else float('nan'):.4f}"
                for e in fds), flush=True)


def adjoint_day_probe(O, params, base_cfg, state0, run_day, day_inputs, ref_raw, ref_loss, x, kn,
                      check, label):
    """PROBE ONLY: the deterministic loss's reverse pass unrolled one model day at a time.
    Prints, per day k, the parameter-gradient contribution of day k's step and the largest
    entries of the state cotangent dL/ds_k (leaf, max |.|, argmax index), so a jump in the
    adjoint names its day, field and cell.  The per-day contributions must add up to the
    whole-loss gradient ``ref_raw`` (checked, rtol 1e-6).  ``OWB_ADJ_CELL="j,i"`` also prints
    that column's state and cotangent (top 10 levels) every day."""
    frc, D = day_inputs(x), x["tgt"]["T"].shape[0]
    at = lambda tree, k: jax.tree.map(lambda v: v[k], tree)
    step = jax.jit(lambda c, p_, f: run_day(c, p_.to_latlon_config(base_cfg), f))
    if os.environ.get("OWB_ADJ_KCELL"):   # mixing coefficients at one column, every call, to see the K_max cap
        import legoesm.ocean.physics.vertical_mixing.integration as VMI
        kj, ki = (int(v) for v in os.environ["OWB_ADJ_KCELL"].split(","))
        kpp_orig = VMI.kpp_vertical_mixing
        def kpp_logged(*args, **kw):
            out = kpp_orig(*args, **kw)
            jax.debug.callback(lambda kv, av: print(
                f"[{label}] ADJ KCELL K_v {np.array2string(np.asarray(kv), precision=16)} "
                f"A_v {np.array2string(np.asarray(av), precision=16)}", flush=True),
                out.K_v[kj, ki, :6], out.A_v[kj, ki, :6])
            return out
        VMI.kpp_vertical_mixing = kpp_logged
        if os.environ.get("OWB_ADJ_KBL"):   # BL-depth switch margins at the same column
            import legoesm.ocean.physics.vertical_mixing.kpp as KPPM
            bld_orig = KPPM._boundary_layer_depth
            def bld_logged(*args, **kw):
                h, d = bld_orig(*args, **{**kw, "return_intermediates": True})
                fmt = lambda a: np.array2string(np.ravel(np.asarray(a)), precision=12)
                jax.debug.callback(lambda h_, hc, bl, ws, ri, bf: print(
                    f"[{label}] ADJ KBL h {fmt(h_)} h_cross {fmt(hc)} blend {fmt(bl)} "
                    f"w_sum {fmt(ws)} B_f {fmt(bf)} Ri_b {fmt(ri)}".replace("\n", " "),
                    flush=True),
                    h[kj, ki], d["h_crossing"][kj, ki], d["blend"][kj, ki], d["w_sum"][kj, ki],
                    args[8][kj, ki], d["Ri_b"][kj, ki, :10])
                return h
            KPPM._boundary_layer_depth = bld_logged
    remat = jax.checkpoint if os.environ.get("OWB_ADJ_REMAT") else (lambda g: g)   # as loss_fn wraps each day
    step_vjp = jax.jit(lambda c, p_, f, lam: jax.vjp(
        lambda c_, q: (lambda cfg: remat(lambda c2: run_day(c2, cfg, f)))(q.to_latlon_config(base_cfg))(c_),
        c, p_)[1](lam))
    day_loss_grad = jax.jit(jax.grad(lambda c, t, w: O.l1_loss(O.state_fields(c), t, w, x["std"]),
                                     allow_int=True))
    isf = lambda v: jnp.issubdtype(v.dtype, jnp.inexact)   # integer/bool state leaves: float0 cotangent
    def top_cot(lam, n=4):   # largest |entry| per float leaf, top n leaves: name, value, index
        top = []
        for path, v in jax.tree_util.tree_flatten_with_path(lam)[0]:
            v = np.asarray(v)
            if v.dtype.kind == "f" and v.size and np.any(v):
                j = int(np.argmax(np.abs(v)))
                top.append((float(np.abs(v).ravel()[j]), jax.tree_util.keystr(path),
                            tuple(int(i) for i in np.unravel_index(j, v.shape))))
        top.sort(key=lambda t: t[0], reverse=True)
        return "; ".join(f"{nm} {m:.3e} at {ix}" for m, nm, ix in top[:n])

    def l2(lam):   # L2 norm per float leaf
        return {jax.tree_util.keystr(pa): float(np.linalg.norm(np.asarray(v)))
                for pa, v in jax.tree_util.tree_flatten_with_path(lam)[0]
                if np.asarray(v).dtype.kind == "f"}

    cell = os.environ.get("OWB_ADJ_CELL")
    cj, ci = (int(v) for v in cell.split(",")) if cell else (None, None)

    def col(tree, tag, k):   # one column of T, S, u, v (top 10 levels) and eta
        if cell is None:
            return
        f = O.state_fields(tree)
        for nm in ("T", "S", "u", "v", "eta"):
            v = np.asarray(f[nm])[cj, ci]
            print(f"[{label}] ADJ CELL {tag} day {k} {nm}: " + (f"{float(v):+.4e}" if v.ndim == 0 else
                  " ".join(f"{float(e):+.3e}" for e in v.ravel()[:10])), flush=True)

    cs = [O.set_state_fields(state0, x["ic"])]
    for k in range(D):
        cs.append(step(cs[-1], params, at(frc, k)))
    for k in range(D + 1):
        col(cs[k], "state", k)
    day_loss = jax.jit(lambda c, t, w: O.l1_loss(O.state_fields(c), t, w, x["std"]))
    lu = sum(float(day_loss(cs[k], at(x["tgt"], k - 1), at(x["w"], k - 1))) for k in range(1, D + 1)) / D
    print(f"[{label}] ADJ loss unrolled per day {lu:.15e} | scanned loss_fn {float(ref_loss):.15e} "
          f"| rel diff {abs(lu - float(ref_loss)) / abs(float(ref_loss)):.3e}", flush=True)
    lam = jax.tree.map(lambda v: jnp.zeros_like(v) if isf(v) else np.zeros(v.shape, jax.dtypes.float0),
                       cs[-1])
    idx = [kn.index(n) for n in check]
    total = np.zeros(len(idx))
    for k in range(D, 0, -1):
        dl = day_loss_grad(cs[k], at(x["tgt"], k - 1), at(x["w"], k - 1))
        lam = jax.tree.map(lambda a_, b_: a_ + b_ / D if a_.dtype != jax.dtypes.float0 else a_, lam, dl)   # dL/ds_k incl. day k's own term
        print(f"[{label}] ADJ top |dL/ds_{k}|: {top_cot(lam)}", flush=True)
        col(lam, "dL/ds", k)
        n_in = l2(lam)
        lam, pbar = step_vjp(cs[k - 1], params, at(frc, k - 1), lam)
        n_out = l2(lam)   # per-leaf growth of the cotangent across day k's step (unit-free)
        print(f"[{label}] ADJ day {k} step amplification |dL/ds_{k - 1}|/|dL/ds_{k}| per leaf: "
              + "; ".join(f"{nm} {n_out[nm] / n_in[nm]:.3e}" for nm in n_in if n_in[nm] and nm in n_out),
              flush=True)
        contrib = np.asarray(pbar.raw)[idx]
        total += contrib
        print(f"[{label}] ADJ day {k}: param grad from this day's step "
              + " ".join(f"{n} {c:+.4e}" for n, c in zip(check, contrib)), flush=True)
    print(f"[{label}] ADJ top |dL/ds_0|: {top_cot(lam)}", flush=True)
    col(lam, "dL/ds", 0)
    ref = np.asarray(ref_raw)[idx]
    print(f"[{label}] ADJ sum over days " + " ".join(f"{n} {t:+.10e}" for n, t in zip(check, total))
          + " | grad(loss_fn) " + " ".join(f"{n} {r:+.10e}" for n, r in zip(check, ref)), flush=True)
    if not (np.all(np.isfinite(total)) and np.allclose(total, ref, rtol=1e-6, atol=0.0)):
        raise SystemExit(f"[{label}] ADJ per-day contributions do not add up to the whole-loss gradient")


def ens_probe(a, O, params, base_cfg, state0, run_day, wet3, um, vm, base, place, lat_rad, lon_rad,
              z_full, lat_c):
    """PROBE ONLY: members ``OWB_ENS_MEMBERS`` ("i-j") of an ``OWB_ENSEMBLE``-member ensemble from
    ORAS5 on ``OWB_ENS_DATE``, each with white T noise ``OWB_ENS_SIGMA`` K (seed = member) on every
    wet cell, run ``OWB_ENS_DAYS`` days under identical ERA5 forcing at ``params``; daily surface
    T/S/u/v/eta and T near 100 m saved per member (float32) for the predictability analysis.
    ``OWB_ENS_PROFILES``: also every 5 days the area-mean T profile of 30-60 N and 30-60 S, model and ORAS5
    on the same cells (``Tprof``/``Tprof_o``: record, band, level)."""
    import os
    date = np.datetime64(os.environ["OWB_ENS_DATE"])
    n_days = int(os.environ.get("OWB_ENS_DAYS", "365"))
    sigma = float(os.environ.get("OWB_ENS_SIGMA", "1e-3"))
    lo, hi = (int(s) for s in os.environ["OWB_ENS_MEMBERS"].split("-"))
    k100 = int(np.argmin(np.abs(np.abs(z_full) - 100.0)))
    ic = build_sample(O, a.store, date, 1, wet3, um, vm, base, place)[0]["ic"]
    # params traced, as in training: the trained-knob gates take the active branch
    one_day = jax.jit(lambda c, p, f: run_day(c, p.to_latlon_config(base_cfg), f))
    frc = [jax.tree.map(lambda v: v[0], forcing_arrays(a, date + np.timedelta64(k, "D"), 1,
                                                        lat_rad, lon_rad)) for k in range(n_days)]
    prof = bool(os.environ.get("OWB_ENS_PROFILES"))
    lat_d = np.asarray(lat_c)
    bands = [np.cos(np.deg2rad(lat_d)) * ((b * lat_d > 30.0) & (b * lat_d < 60.0)) for b in (1, -1)]
    for m in range(lo, hi + 1):
        noise = np.random.default_rng(m).standard_normal(wet3.shape) * sigma * wet3
        c = O.set_state_fields(state0, dict(ic, T=ic["T"] + jnp.asarray(noise)))
        out = {k: [] for k in ("T0", "S0", "u0", "v0", "eta", "T100")}
        if prof:
            out.update(Tprof=[], Tprof_o=[])
        t0 = time.time()
        for k in range(n_days):
            c = one_day(c, params, frc[k])
            f = O.state_fields(c)
            day = {"T0": f["T"][..., 0], "S0": f["S"][..., 0], "u0": f["u"][..., 0],
                   "v0": f["v"][..., 0], "eta": f["eta"], "T100": f["T"][..., k100]}
            if prof and k % 5 == 4:   # every 5th day: reading ORAS5 is slow
                o, ov = O.day_to_fields(O.load_day(a.store, date + np.timedelta64(k + 1, "D")), wet3, um, vm)
                w = np.stack([b[:, None, None] * ov["T"] for b in bands])
                n = np.maximum(w.sum((1, 2)), 1e-30)   # 0 cells on a level -> profile value 0
                day["Tprof"] = (w * np.asarray(f["T"])).sum((1, 2)) / n
                day["Tprof_o"] = (w * o["T"]).sum((1, 2)) / n
            day = {key: np.asarray(arr, np.float32) for key, arr in day.items()}
            if not all(np.isfinite(v).all() for v in day.values()):   # never save a non-finite day
                print(f"[ens] member {m} non-finite at day {k + 1}: TRUNCATED", flush=True)
                break
            for key, arr in day.items():
                out[key].append(arr)
        np.savez(a.out / f"ens_{date}_m{m:02d}.npz", lat=lat_c, k100=k100, z100=float(z_full[k100]), z_full=z_full,
                 sigma=sigma, params=json.dumps({k: float(v) for k, v in params.as_dict().items()}), wet0=wet3[..., 0],
                 wet100=wet3[..., k100], um0=np.asarray(um)[..., 0], vm0=np.asarray(vm)[..., 0],
                 requested_days=n_days, **{k: np.stack(v) for k, v in out.items()})
        print(f"[ens] member {m} {len(out['T0'])} days in {time.time() - t0:.0f} s", flush=True)


def main(argv=None):
    a = parse_args(argv)
    energy_mode = a.energy_stage2 or a.energy_eval_arm is not None
    energy_source = None
    if energy_mode:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                               check=True, capture_output=True, text=True).stdout
        print(f"ENERGY_SOURCE SHA={commit} dirty={len(dirty.splitlines())}", flush=True)
        if dirty:
            raise SystemExit("energy pilot requires a clean source tree")
        energy_source = {"commit": commit, "dirty": 0}
    profile_started = time.perf_counter()
    profile_marks = {}
    jax.config.update("jax_enable_x64", True)
    import os   # main imports os locally further down, which makes the name local to all of main
    if os.environ.get("OWB_CG_MONITOR"):   # PROBE ONLY: residual of every CG solve, forward and adjoint
        install_cg_monitor()
    from legoesm.ml.training import TrainingConfig, create_optimizer
    from legoesm.training import oras5_ocean as O
    from legoesm.training.ema import ema_update, init_ema
    from legoesm.training.inert_params import assert_no_inert_over
    from legoesm.training.trainable_ocean_params import (
        LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams, names)
    import optax

    label = "PLUMBING ONLY (unforced)" if a.forcing == "none" else a.forcing
    stages = ([tuple(int(v) for v in st.split(":")) for st in a.curriculum.split(",")]
              if a.curriculum else [(a.days, a.epochs)])
    a.days, det_epochs = stages[0][0], sum(n for _, n in stages)
    span = max([d for d, _ in stages] + ([a.stat_spinup_days + a.stat_window_days]
                                        if a.stat_epochs else []))
    a.out.mkdir(parents=True, exist_ok=True)
    dz = write_dz_file(a.mesh_mask, a.dz_file)
    argv_omip = ["--grid", "latlon", "--resolution", "180x360", "--nlev", str(dz.size),
                 "--dz-ref-file", str(a.dz_file), "--H-max", f"{dz.sum():.9f}",
                 "--dt", str(a.dt), "--days", "1",
                 "--bathymetry", str(REPO / "data/bathymetry/etopo_1deg.nc"),
                 "--implicit-vertical-mixing", "--north-cap-lat", "80", "--precision", "fp64",
                 # The global fixer resets heat and salt to the previous step's totals, so
                 # it cancels the net surface heat flux and freshwater dilution training
                 # is forced with.  Off here; the model's own drift is the budget probe's
                 # number (unforced: +0.23 W/m2, -7.8e-10 psu m/s, volume to round-off).
                 "--no-conservation-fixer",
                 # Smooth KPP switches (RULE 5) at the widths the six-case AD/FD check passed
                 # with; the KPP defaults are the hard switches, whose gradients are erratic.
                 *KPP_TRAIN_ARGV, *EQ_VISC_TRAIN_ARGV,
                 "--output", str(a.out / "omip_setup")]
    import os
    extra = os.environ.get("OWB_EXTRA_OMIP_ARGV", "").split()   # PROBE ONLY: overrides the argv above
    probe_physics = [v for v in ("OWB_EXTRA_OMIP_ARGV", "OWB_KPP_OVERRIDE", "OWB_FREEZE_COL", "OWB_FREEZE_HBL", "OWB_HBL_CYCLE", "OWB_CONV_SHARPNESS", "OWB_STAT_TERM",
                                 "OWB_SAMPLE_DATES")
                     if os.environ.get(v)]
    if probe_physics and not any(os.environ.get(v) for v in ("OWB_FD_CHECK", "OWB_GRAD_ONLY", "OWB_ENSEMBLE")):
        raise SystemExit(f"{probe_physics} change the physics or the loss and are for probes only "
                         "(OWB_FD_CHECK / OWB_GRAD_ONLY / OWB_ENSEMBLE); refusing a training run")
    argv_omip += extra
    if os.environ.get("OWB_WOA_NC"):   # PROBE ONLY: setup T,S placed by the OMIP driver from this file
        argv_omip += ["--woa-init", "--woa-t", os.environ["OWB_WOA_NC"], "--woa-s", os.environ["OWB_WOA_NC"],
                      "--woa-t-var", "thetao", "--woa-s-var", "so"]
    dates = sample_dates(a.first_year, a.last_year, span, a.n_samples, a.seed)
    manifest = None
    if a.energy_eval_arm:
        manifest = energy_manifest(a.energy_eval_manifest)
        dates = [np.datetime64(d) for d in manifest["dates"]]
    if os.environ.get("OWB_SAMPLE_DATES"):   # PROBE ONLY: fixed start dates (same date across lengths)
        dates = [np.datetime64(d) for d in os.environ["OWB_SAMPLE_DATES"].split(",")]
    cap, n_gap = O.depth_cap([O.load_day(a.store, d) for d in dates], dz)
    cap_file = a.dz_file.with_name("oras5_depth_cap.npy")
    np.save(cap_file, cap)
    print(f"[{label}] ORAS5 depth cap -> {cap_file} ({int((cap > 0).sum())} wet columns, "
          f"{n_gap} with valid cells below a gap, ignored)", flush=True)
    argv_omip += ["--depth-cap-file", str(cap_file)]
    import xarray as xr
    nat = xr.open_dataset(a.native_mask)["thetao_oras"].isel(time=0)
    nat = nat.transpose("depth", "latitude", "longitude")
    fu, fv = O.face_walls(np.isfinite(nat.values), nat.latitude.values, nat.longitude.values)
    wall_file = a.dz_file.with_name("oras5_face_walls.npz")
    np.savez(wall_file, face_nlev_u=fu, face_nlev_v=fv, source=str(a.native_mask))
    for name, (j, c, uv) in {"Gibraltar 36N 354.5E": (125, 355, "u"),
                             "Bab-el-Mandeb 12.5N 43.5E": (102, 44, "u"),
                             "Makassar 2S 118E": (88, 118, "v"),
                             "Denmark Strait 66N 333E": (156, 333, "v")}.items():
        print(f"[{label}] face walls: {name} open levels {int((fu if uv == 'u' else fv)[j, c])}",
              flush=True)
    argv_omip += ["--face-wall-file", str(wall_file)]
    profile_marks["geometry_and_input_io_s"] = time.perf_counter() - profile_started
    model, state0, grid, z_coord, dt_run = capture_model(argv_omip)
    # The walls above look at cell edges only.  Close the faces that join waters the native
    # mask separates inside a cell; this needs the model's own wet levels, hence a second setup.
    wet_nlev = ((np.asarray(state0.land_mask.data)[..., None] > 0)
                & np.asarray(model.z_coord.is_active)).sum(axis=-1)
    fu_mask, fv_mask = fu, fv            # as read off the native mask, before the repair
    fu, fv, closed = O.close_false_openings(
        np.isfinite(nat.values), nat.latitude.values, nat.longitude.values, fu, fv, wet_nlev)
    print(f"[{label}] false coastal openings closed: {len(closed)} faces, "
          f"{sum(d for *_, d in closed)} face levels", flush=True)
    np.savez(wall_file, face_nlev_u=fu, face_nlev_v=fv, source=str(a.native_mask),
             closed_kind=np.array([c[0] for c in closed]),
             closed_row_col_levels=np.array([c[1:] for c in closed]).reshape(-1, 3))
    model, state0, grid, z_coord, dt_run = capture_model(argv_omip)
    assert not model.config.use_conservation_fixer, "OceanBench trains with the global fixer off"
    assert float(dt_run) == a.dt, dt_run
    O.check_levels(a.store, z_coord.z_full_ref)
    lat_c = np.rad2deg(np.asarray(grid.lat)).ravel()
    O.check_grid(a.store, lat_c, np.rad2deg(np.asarray(grid.lon)).ravel())
    # the model's own wet geometry: partial bottom cells, nothing below its seabed
    zc = model.z_coord
    wet3 = (np.asarray(state0.land_mask.data)[..., None] > 0) & np.asarray(zc.is_active)
    n_bad = int((wet3 & ~np.isfinite(np.moveaxis(np.asarray(O.load_day(a.store, dates[0])[:O.NLEV]), 0, -1))).sum())
    if n_bad:
        raise SystemExit(f"[{label}] {n_bad} model-wet cells where ORAS5 has no T despite the depth cap")
    um, vm = sample_face_masks(state0, model.grid, wet3)
    base = O.base_weights(lat_c, np.asarray(zc.h_partial) * wet3)
    from legoesm.ocean.vertical import compute_centroid_depth
    H = jnp.asarray(state0.H_bathy.data, jnp.float64)
    cell_depths = np.asarray(compute_centroid_depth(jnp.zeros_like(H), jnp.maximum(H, 1e-3), zc))
    meta = O.read_meta(a.store)
    place = lambda a0: O.place_ts(a0, meta, grid, zc, cell_depths, state0.land_mask.data)
    profile_marks["model_setup_s"] = time.perf_counter() - profile_started - sum(profile_marks.values())
    built = [build_sample(O, a.store, d, a.days, wet3, um, vm, base, place) for d in dates]
    std = O.field_std([b[1] for b in built], [b[2] for b in built])    # fixed, pooled IC days
    samples = [dict(b[0], std={f: jnp.asarray(std[f]) for f in O.FIELDS}) for b in built]
    print(f"[{label}] loss normaliser std {std}", flush=True)
    lat_rad = jnp.asarray(np.deg2rad(lat_c))[:, None]
    lon_rad = jnp.asarray(np.deg2rad(np.rad2deg(np.asarray(grid.lon)).ravel()))[None, :]
    if a.forcing != "none":
        a.runoff_map = runoff_routing(a.clim_dir, O.connected_ocean(state0.land_mask.data, fu, fv),
                                      grid.area, grid.lat2d, grid.lon2d, label)
        river_depth = runoff_depth(a.clim_dir, a.runoff_map, np.asarray(state0.H_bathy.data), label)
        for x, d in zip(samples, dates):
            x["frc"] = forcing_arrays(a, d, a.days, lat_rad, lon_rad)
    jax.block_until_ready(samples)
    profile_marks["samples_and_forcing_s"] = time.perf_counter() - profile_started - sum(profile_marks.values())
    # The convection switch is read at model construction, so the model is rebuilt from the
    # changed config.
    conv_want = dict(CONV_TRAIN)
    if os.environ.get("OWB_CONV_SHARPNESS"):   # PROBE ONLY
        conv_want["sigmoid_sharpness"] = float(os.environ["OWB_CONV_SHARPNESS"])
    _ph = model.config.physics
    _ph = _ph._replace(convection=_ph.convection._replace(
        enhanced_diffusion=_ph.convection.enhanced_diffusion._replace(**conv_want)))
    if os.environ.get("OWB_KPP_OVERRIDE"):   # PROBE ONLY: "field=value,..." on the KPP config
        _ov = {k: float(v) for k, v in (kv.split("=") for kv in os.environ["OWB_KPP_OVERRIDE"].split(","))}
        _ph = _ph._replace(vertical_mixing=_ph.vertical_mixing._replace(
            kpp=_ph.vertical_mixing.kpp._replace(**_ov)))
    fresh = {} if a.forcing == "none" else {**FRESHWATER, "runoff_depth_spread_map": river_depth}
    model = type(model)(model.grid, model.z_coord,
                        model.config.replace_flat(physics=_ph, **MOMENTUM_TRAIN, **fresh),
                        iwm_forcing=getattr(model, "_iwm_forcing", None))
    if not extra:
        require_momentum_setup(model.config)
    kpp = model.config.physics.vertical_mixing.kpp
    assert extra or os.environ.get("OWB_KPP_OVERRIDE") or all(getattr(kpp, k) == v for k, v in KPP_TRAIN_WIDTHS.items()) and kpp.crossing_linear_interp, kpp
    conv = model.config.physics.convection.enhanced_diffusion
    assert {k: getattr(conv, k) for k in conv_want} == conv_want, conv
    print(f"[{label}] resolved KPP config: {kpp}; vertical mixing "
          f"{model.config.physics.vertical_mixing.scheme}; convection {conv}; probe argv {extra}", flush=True)
    model.prime_step_caches(O.set_state_fields(state0, samples[0]["ic"]))
    base_cfg = model.config
    # Constant eddy coefficient (kappa_GM = kappa_Redi as configured), Visbeck adaptive
    # coefficient off: with it on, the reverse-mode gradient of a 2-day rollout is wrong
    # on some start dates (2008-12-01: AD/FD 234 for A_h, 3e6 for K_v; 1.0003 with it
    # off).  KNOWN DEFECT, cause not identified; see the commit that added this line.
    base_cfg = base_cfg.replace_flat(gm_redi=base_cfg.gm_redi._replace(
        visbeck=base_cfg.gm_redi.visbeck._replace(enabled=False)))
    print(f"[{label}] eddy mixing: constant coefficient kappa_GM {base_cfg.gm_redi.kappa_GM} "
          f"kappa_Redi {base_cfg.gm_redi.kappa_Redi} (Visbeck adaptive coefficient off)", flush=True)
    setup = model_setup(base_cfg)
    print(f"[{label}] model setup: {setup}", flush=True)
    print(f"[{label}] polar filter: use {base_cfg.polar_filter.use_polar_filter}, "
          f"tracers {base_cfg.polar_filter.polar_filter_tracers}, "
          f"sea level {base_cfg.polar_filter.polar_filter_eta}", flush=True)
    import os
    if os.environ.get("OWB_PCG_MAXITER"):   # PROBE ONLY: sea-level solver iteration cap
        base_cfg = base_cfg.replace_flat(
            barotropic_implicit_pcg_maxiter=int(os.environ["OWB_PCG_MAXITER"]))
        print(f"[{label}] PROBE: barotropic_implicit_pcg_maxiter = "
              f"{base_cfg.barotropic.barotropic_implicit_pcg_maxiter}", flush=True)
    if os.environ.get("OWB_PROFILE") and os.environ.get("OWB_PROFILE_PRECISION") == "fp32":
        # Preserve fp64 setup/grid validation; cast the ENTIRE scan carry, including
        # geometry and masks. The profiler verifies the compiled arithmetic dtype.
        state0 = jax.tree.map(lambda v: v.astype(jnp.float32) if hasattr(v, "dtype")
                             and jnp.issubdtype(v.dtype, jnp.floating) else v, state0)
    step = make_step(model, a.dt)
    from legoesm.coupler.config import CouplerConfig
    from legoesm.training.era5_ocean_forcing import surface_forcing
    # OMIP's LY09 bulk config, with ERA5's reference heights: wind 10 m, T/q 2 m
    from legoesm.core.bulk_flux import NCAR_OCEAN_DTHV_WIDTH, NCAR_OCEAN_NEUTRAL_WIDTH
    coupler_cfg = CouplerConfig(bulk_scheme="large_yeager", z_ref=10.0, z_t_atm=2.0,
                                z_q_atm=2.0, ocean_albedo=0.06,
                                # ocean-only forcing: the ocean Large-Yeager widths (ruling 2026-11-20)
                                large_yeager_dthv_width=NCAR_OCEAN_DTHV_WIDTH,
                                large_yeager_neutral_width=NCAR_OCEAN_NEUTRAL_WIDTH)
    print(f"[{label}] Large-Yeager widths dthv {coupler_cfg.large_yeager_dthv_width} K, neutral "
          f"{coupler_cfg.large_yeager_neutral_width}", flush=True)
    ocean2 = jnp.asarray(wet3[..., 0])

    def day_forcing(c, f):
        """(freshwater, surface_forcing) for one model day, or (None, None) unforced."""
        if a.forcing == "none":
            return None, None
        return surface_forcing(a.forcing, f["era5"], c.T.data[..., 0], f["runoff"], f["ice"],
                               ocean2, cos_zenith=f["cos_z"], coupler_cfg=coupler_cfg)
    spd = round(86400.0 / a.dt)

    def run_day(c, cfg, f):
        """One model day; forcing (if any) recomputed every step from the current SST."""
        @jax.checkpoint
        def stp(cc, _):
            fw, sf = day_forcing(cc, f)
            return step(cc, cfg, fw, sf), None
        return jax.lax.scan(stp, c, None, length=spd)[0]

    def day_inputs(x):
        return x["frc"] if a.forcing != "none" else jnp.zeros(x["tgt"]["T"].shape[0])

    def truncate(c, k):
        """Cut the gradient path through the carried state at the start of every
        ``--tbptt-days`` block (truncated backprop for chaotic rollouts)."""
        if a.tbptt_days <= 0:
            return c
        cut = (k > 0) & (k % a.tbptt_days == 0)
        return jax.tree.map(lambda v: jnp.where(cut, jax.lax.stop_gradient(v), v), c)

    def loss_fn(params, x):
        cfg = params.to_latlon_config(base_cfg)

        @jax.checkpoint
        def day(c, tw):
            c = run_day(truncate(c, tw[3]), cfg, tw[2])
            return c, O.l1_loss(O.state_fields(c), tw[0], tw[1], x["std"])

        s = O.set_state_fields(state0, x["ic"])
        n = x["tgt"]["T"].shape[0]
        return jnp.mean(scan_days(day, s, (x["tgt"], x["w"], day_inputs(x), jnp.arange(n)))[1])

    @jax.jit
    def forward_check(params, x):
        """Opt-in gate: finite T/S/u/v/eta at every day, plus finite scored loss."""
        return forward_finite_loss(run_day, state0, params.to_latlon_config(base_cfg),
                                   x, day_inputs(x), O)

    def stat_terms(params, x, which=None, diagnostics=False):
        """Multivariate energy score of an IC-perturbed ensemble's window mean, variance and the
        window mean's zonal spectra vs ORAS5's; the spin-up runs without gradient, the window with it."""
        cfg = params.to_latlon_config(base_cfg)
        S, W = a.stat_spinup_days, a.stat_window_days
        frc = day_inputs_n(x, S + W)
        means, vars_, finite_members = [], [], []
        for m in range(a.stat_members):
            noise = jax.random.normal(jax.random.fold_in(x["key"], m), wet3.shape) * a.stat_ic_noise_K
            c = O.set_state_fields(state0, dict(x["ic"], T=x["ic"]["T"] + noise * jnp.asarray(wet3)))
            if S:
                def spin_day(cc, f):
                    cc = run_day(cc, cfg, f)
                    return cc, state_finiteness(cc) if diagnostics else None
                c, spin_finite = scan_days(spin_day, c, jax.tree.map(lambda v: v[:S], frc))
                c = jax.lax.stop_gradient(c)

            @jax.checkpoint
            def day(carry, fk):
                cc, s1, s2 = carry
                cc = run_day(truncate(cc, fk[1]), cfg, fk[0])
                q = O.stats_fields(O.state_fields(cc), x["w"]["eta"])
                return (cc, {k: s1[k] + q[k] for k in O.FIELDS},
                        {k: s2[k] + q[k] ** 2 for k in O.FIELDS}), (state_finiteness(cc)
                                                                               if diagnostics else None)
            z = {k: jnp.zeros_like(v) for k, v in O.state_fields(c).items()}
            (_, s1, s2), finite = scan_days(day, (c, z, z), (jax.tree.map(lambda v: v[S:], frc), jnp.arange(W)))
            if diagnostics:
                finite_members.append({k: jnp.concatenate((spin_finite[k], v)) if S else v
                                       for k, v in finite.items()})
            mean, var = O.window_stats(s1, s2, W)
            means.append(mean); vars_.append(var)
        std2 = {k: x["std"][k] ** 2 for k in O.FIELDS}
        terms = {"mean": lambda: O.energy_loss(means, x["tmean"], x["w"], x["std"]),
                 "var": lambda: O.energy_loss(vars_, x["tvar"], x["w"], std2, demean_eta=False),
                 "spec": lambda: O.spectra_energy_loss(means, x["tmean"], x["w"])}
        result = {k: terms[k]() for k in (which or STAT_TERMS)}
        if diagnostics:
            return result, {k: jnp.stack([f[k] for f in finite_members])
                            for k in finite_members[0]}
        return result

    def stat_loss_with_terms(params, x):
        terms, finite = stat_terms(params, x, diagnostics=True)
        return (sum(terms[k] / x["scale"][k] for k in STAT_TERMS) / 3.0,
                {"terms": terms, "finite": finite})

    def stat_loss_fn(params, x):
        """Equal thirds of the three terms, each divided by its sample-mean value at the start of
        the statistical phase (``x["scale"]``), so each contributes ~1/3 there."""
        only = os.environ.get("OWB_STAT_TERM")   # PROBE ONLY: one unscaled term alone (gradient checks)
        if only is not None and only not in STAT_TERMS:
            raise SystemExit(f"OWB_STAT_TERM={only!r}: expected one of {STAT_TERMS}")
        if only:
            return stat_terms(params, x, (only,))[only]
        t = stat_terms(params, x)
        return sum(t[k] / x["scale"][k] for k in STAT_TERMS) / 3.0

    def day_inputs_n(x, n):
        return x["frc"] if a.forcing != "none" else jnp.zeros(n)

    def loss_any(params, x):   # the sample's keys pick the phase (static under jit)
        return stat_loss_fn(params, x) if "tmean" in x else loss_fn(params, x)

    params = TrainableOceanParams.from_values(
        {n: float(base_cfg.flat_get(n)) for n in names(LATLON_DYNAMICS_TRAINABLE)},
        LATLON_DYNAMICS_TRAINABLE)
    kn = names(LATLON_DYNAMICS_TRAINABLE)
    ep0, resume_row = 0, None
    if a.resume_history is not None:
        resume_row = [json.loads(ln) for ln in a.resume_history.read_text().splitlines() if ln.strip()][-1]
        if resume_row["params"] is not None:   # null params = keep the model defaults (probe control)
            params = TrainableOceanParams.from_values(resume_row["params"], LATLON_DYNAMICS_TRAINABLE)
        ep0 = resume_row["epoch"] + 1
        print(f"[{label}] resumed from {a.resume_history} epoch {resume_row['epoch']}: "
              f"{resume_row['params']}", flush=True)

    if a.energy_eval_arm:
        training = json.loads((a.energy_training_dir / "run_meta.json").read_text())
        scale_receipt = json.loads((a.energy_training_dir / "energy_scales.json").read_text())
        scales = scale_receipt["scales"]
        if scale_receipt["source"] != training["energy_source"] or not same_model_source(
                training["energy_source"], energy_source):
            raise ValueError("energy evaluation source differs from training/BEFORE scales")
        if training.get("model_setup") != setup:
            raise ValueError(f"trained with model setup {training.get('model_setup')}, evaluated with {setup}")
        if scale_receipt["train_dates"] != training["dates"]:
            raise ValueError("BEFORE scale training dates differ from training metadata")
        if not all(np.isfinite(scales[k]) and scales[k] > 0 for k in STAT_TERMS):
            raise ValueError("invalid BEFORE statistical scales")
        params = TrainableOceanParams.from_values(training["start_values"], LATLON_DYNAMICS_TRAINABLE)
        if scale_receipt["start_values"] != training["start_values"]:
            raise ValueError("statistical scales were not measured at START parameters")
        if a.energy_eval_arm != "before":
            ck = load_checkpoint(a.energy_training_dir / "checkpoint.pkl", setup)
            if ck["epoch"] + 1 != ck["end_epoch"] or ck["stat_scale"] != scales:
                raise ValueError("incomplete training or checkpoint/BEFORE scales mismatch")
            raw = ck["raw"] if a.energy_eval_arm == "final" else ck["ema_raw"]
            params = eqx.tree_at(lambda q: q.raw, params, jnp.asarray(raw))
        geometry = {k: energy_digest(np.asarray(v)) for k, v in
                    dict(depth_cap=cap, dz=dz, face_u=fu, face_v=fv, wet3=wet3,
                         um=um, vm=vm, thickness=zc.h_partial,
                         lat=lat_c, lon=np.asarray(grid.lon)).items()}
        for source in manifest["sources"]:
            old = Path(source["path"]).parent
            old_faces = np.load(old / "oras5_face_walls.npz")
            for name, actual, historical in (
                    ("depth cap", cap, np.load(old / "oras5_depth_cap.npy")),
                    ("dz", dz, np.loadtxt(old / "dz.txt")),
                    ("face u", fu_mask, old_faces["face_nlev_u"]),
                    ("face v", fv_mask, old_faces["face_nlev_v"])):
                if not np.array_equal(actual, historical):
                    raise ValueError(f"historical eval geometry differs: {name}")
        protocol = dict(manifest_sha256=energy_digest(a.energy_eval_manifest.read_bytes()),
                        dates=[str(d) for d in dates], geometry=geometry, normalizers=std,
                        start_values=training["start_values"], scales=scales,
                        scale_receipt_sha256=energy_digest(scale_receipt),
                        noise_epoch=scale_receipt["noise_epoch"], seed=a.seed,
                        deterministic_days=a.days, stat_window_days=a.stat_window_days,
                        members=a.stat_members, noise_K=a.stat_ic_noise_K,
                        forcing=a.forcing, dt=a.dt, config=energy_digest(str(base_cfg)),
                        source=energy_source, training_source=training["energy_source"],
                        historical_normalizers="UNVERIFIED: historical numeric std not saved; "
                        "recomputed by unchanged six-day pooled IC normalizer")
        before = (json.loads((a.energy_before_dir / "energy_eval.json").read_text())
                  if a.energy_eval_arm != "before" else None)

        @jax.jit
        def deterministic(p, x):
            cfg = p.to_latlon_config(base_cfg)
            def day(c, tw):
                c = run_day(c, cfg, tw[2])
                return c, (O.l1_loss(O.state_fields(c), tw[0], tw[1], x["std"]),
                           state_finiteness(c))
            return scan_days(day, O.set_state_fields(state0, x["ic"]),
                             (x["tgt"], x["w"], day_inputs(x)))[1]

        def heldout_stat(j, date):
            return dict(build_stat_sample(O, a.store, date, a.stat_spinup_days,
                                          a.stat_window_days, wet3, um, vm, base, place),
                        std=samples[j]["std"],
                        key=jax.random.fold_in(jax.random.PRNGKey(a.seed * 1000 + j),
                                               scale_receipt["noise_epoch"]),
                        frc=forcing_arrays(a, date, a.stat_window_days, lat_rad, lon_rad))

        energy_evaluate(params, samples, dates, deterministic,
                        jax.jit(lambda p, x: stat_terms(p, x, diagnostics=True)), heldout_stat,
                        scales, protocol, a.out, before)
        print(f"ENERGY_EVAL_DONE arm={a.energy_eval_arm}", flush=True)
        return

    if os.environ.get("OWB_ENERGY_PROBE"):
        # Terminal measurement path: identical statistical objective, no updates.
        sys.path.insert(0, str(REPO / "scripts/bench"))
        from profile_ocean_wb import profile_stat_sample
        j = int(np.random.default_rng(a.seed + 1 + ep0).permutation(len(samples))[0])
        n = a.stat_spinup_days + a.stat_window_days
        started = time.perf_counter()
        x = dict(build_stat_sample(O, a.store, dates[j], a.stat_spinup_days,
                                   a.stat_window_days, wet3, um, vm, base, place),
                 std=samples[j]["std"],
                 key=jax.random.fold_in(jax.random.PRNGKey(a.seed * 1000 + j), ep0),
                 **({"frc": forcing_arrays(a, dates[j], n, lat_rad, lon_rad)}
                    if a.forcing != "none" else {}))
        jax.block_until_ready(x)
        profile_marks["statistical_sample_s"] = time.perf_counter() - started
        profile_marks["total_setup_s"] = time.perf_counter() - profile_started
        profile_stat_sample(stat_terms, stat_loss_fn, params, x, a.out,
                            metadata=dict(date=str(dates[j]), dates=[str(d) for d in dates],
                                          sample_index=j, epoch=ep0, setup_s=profile_marks,
                                          args=saved_args(a),
                                          normalizers=std, names=list(kn)))
        return

    # gate: every trained knob carries a finite nonzero gradient on the samples (any sample)
    vg = jax.jit(jax.value_and_grad(loss_any))

    @jax.jit
    def lead_mae(p_, x):
        """Per lead day, each field's weighted MAE in its own units (T K, S psu, u/v/eta m)."""
        cfg = p_.to_latlon_config(base_cfg)

        def day(c, tw):
            c = run_day(c, cfg, tw[2])
            return c, O.field_mae(O.state_fields(c), tw[0], tw[1])
        return scan_days(day, O.set_state_fields(state0, x["ic"]),
                         (x["tgt"], x["w"], day_inputs(x)))[1]

    def mae_table(p_, tag):
        """Sample-mean MAE per lead day; u, v, eta printed in cm/s and cm."""
        m = sample_mean_lead_mae(lead_mae, p_, samples, O.FIELDS, wall_call, tag)
        scale = {"T": 1.0, "S": 1.0, "u": 100.0, "v": 100.0, "eta": 100.0}
        for d in range(a.days):
            print(f"[{label}] MAE {tag} lead day {d + 1}: " + " ".join(
                f"{k} {m[k][d] * scale[k]:.4g}" for k in O.FIELDS) + "  (T K, S psu, u v cm/s, eta cm)",
                flush=True)
        return {k: (m[k] * scale[k]).tolist() for k in O.FIELDS}
    if os.environ.get("OWB_PROFILE"):
        if a.stat_epochs or a.eval_history or a.resume_checkpoint or a.continue_checkpoint:
            raise SystemExit("OWB_PROFILE measures the deterministic loss; checkpoint/eval/stat flags excluded")
        sys.path.insert(0, str(REPO / "scripts/bench"))
        from profile_ocean_wb import profile_loss, profile_real6, profile_mae_pair
        if os.environ.get("OWB_PROFILE_MAE_PAIR"):
            selected = np.random.default_rng(a.seed + 1 + ep0).permutation(len(samples))[:2]
            profile_mae_pair(lead_mae, sample_mean_lead_mae, params,
                             [samples[i] for i in selected], O.FIELDS, wall_call, a.out,
                             days=a.days, dates=[str(dates[i]) for i in selected],
                             sample_indices=selected.tolist(), epoch=ep0, dt=a.dt,
                             normalizers=std, setup=profile_marks)
            return
        if os.environ.get("OWB_PROFILE_REAL6"):
            first = int(np.random.default_rng(a.seed + 1 + ep0).permutation(len(samples))[0])
            profile_real6(vg, lead_mae, params, samples[first], a.out,
                          days=a.days, date=str(dates[first]), names=kn, fields=O.FIELDS,
                          setup=profile_marks, sample_index=first, epoch=ep0, wall_call=wall_call,
                          loss=loss_any)
            return
        profile_marks["remaining_setup_s"] = time.perf_counter() - profile_started - sum(profile_marks.values())
        # Initialized Adam has the production checkpoint structure; no updates are run.
        profile_opt = create_optimizer(TrainingConfig(lr=a.lr, warmup_steps=a.warmup,
                                                      total_steps=max(16, a.warmup + 1),
                                                      optimizer="adam", grad_clip_norm=1.0))
        profile_opt_state = profile_opt.init(params)
        checkpoint_call = lambda: save_checkpoint(a.out / "profile_checkpoint.pkl", 0,
                                                 params, params, profile_opt_state,
                                                 {"probe_only": True})
        profile_loss(loss_any, params, samples[0], a.out, profile_marks,
                     days=a.days, date=str(dates[0]), names=kn,
                     fd_eps=FD_GATE_EPS, fd_agrees=fd_agrees,
                     eval_fn=lead_mae, checkpoint_fn=checkpoint_call, dt=a.dt)
        return

    t0 = time.time()
    per = []
    import os
    if a.eval_history is not None:
        row = [json.loads(ln) for ln in a.eval_history.read_text().splitlines() if ln.strip()][-1]
        trained = TrainableOceanParams.from_values(row[a.eval_which], LATLON_DYNAMICS_TRAINABLE)
        lf = jax.jit(loss_fn)
        ema_p = TrainableOceanParams.from_values(row["ema_params"], LATLON_DYNAMICS_TRAINABLE)

        @jax.jit
        def final_fields(p_, x):   # model state at the end of the rollout (last scored day)
            cfg = p_.to_latlon_config(base_cfg)
            c = scan_days(lambda c, f: (run_day(c, cfg, f), None),
                             O.set_state_fields(state0, x["ic"]), day_inputs(x))[0]
            return O.state_fields(c)
        acc = {}
        for x in samples:
            for tag, f in (("initial", final_fields(params, x)), ("trained", final_fields(trained, x)),
                           ("oras5", {k: v[-1] for k, v in x["tgt"].items()}),
                           ("weight", {k: v[-1] for k, v in x["w"].items()})):
                for k, v in f.items():
                    acc[f"{tag}_{k}"] = acc.get(f"{tag}_{k}", 0.0) + np.asarray(v) / len(samples)
        np.savez(a.out / "eval_fields.npz", lat=lat_c, z=np.asarray(z_coord.z_full_ref),
                 wet3=wet3, **acc)
        res = [{"date": str(dates[j]), "initial": float(lf(params, x)), "trained": float(lf(trained, x)),
                "trained_ema": float(lf(ema_p, x))} for j, x in enumerate(samples)]
        for r_ in res:
            print(f"[{label}] eval {r_['date']} initial {r_['initial']:.6f} trained {r_['trained']:.6f}",
                  flush=True)
        ini, trn = np.array([r_["initial"] for r_ in res]), np.array([r_["trained"] for r_ in res])
        mae_i, mae_t = mae_table(params, "initial"), mae_table(trained, "trained")
        summ = {"mae_initial_by_lead": mae_i, "mae_trained_by_lead": mae_t,
                "mae_units": "T K, S psu, u v cm/s, eta cm (weighted mean removed)",
                "history": str(a.eval_history), "epoch": row["epoch"], "which": a.eval_which,
                "n": len(res), "initial_mean": float(ini.mean()), "trained_mean": float(trn.mean()),
                "improved_fraction": float((trn < ini).mean()),
                "trained_ema_mean": float(np.mean([r_["trained_ema"] for r_ in res])),
                "normaliser": "pooled std of these held-out samples (same for both parameter sets)",
                "per_date": res}
        (a.out / "eval.json").write_text(json.dumps(summ, indent=1))
        print(f"[{label}] EVAL mean initial {ini.mean():.6f} trained {trn.mean():.6f} "
              f"({100 * (1 - trn.mean() / ini.mean()):.1f}% lower), trained better on "
              f"{int((trn < ini).sum())}/{len(res)} dates", flush=True)
        raise SystemExit(0)
    if (os.environ.get("OWB_ENSEMBLE") or os.environ.get("OWB_GRAD_ONLY")) and (
            a.resume_checkpoint or a.continue_checkpoint):
        raise SystemExit("the probes read parameters from --resume-history only")
    if os.environ.get("OWB_ENSEMBLE"):   # PROBE ONLY: IC-perturbed ensemble spread (predictability)
        ens_probe(a, O, params, base_cfg, state0, run_day, wet3, um, vm, base, place, lat_rad, lon_rad,
                  np.asarray(z_coord.z_full_ref), lat_c)
        raise SystemExit(0)
    if os.environ.get("OWB_LOCATE_ONLY"):   # PROBE ONLY: forward locator, no gradient
        x = samples[int(os.environ.get("OWB_LOCATE_SAMPLE", "0"))]
        lcfg = base_cfg.replace_flat(**{k: float(v) for k, v in (   # "name=value,..." overrides
            kv.split("=") for kv in os.environ.get("OWB_LOCATE_PARAMS", "").split(",") if kv)})
        if os.environ.get("OWB_LOCATE_TERMS"):   # PROBE ONLY: per-term du/dt at the u face (95,126)
            st = O.set_state_fields(state0, x["ic"])
            f0 = jax.tree.map(lambda v: v[0], x["frc"]) if a.forcing != "none" else None
            for i in range(5):
                fw, sf = day_forcing(st, f0) if f0 is not None else (None, None)
                _, dg = model.tendencies_with_diagnostics(st, surface_forcing=sf, dt=a.dt,
                                                          config=lcfg)
                for fld in dg._fields:
                    arr = getattr(dg, fld)
                    arr = getattr(arr, "data", arr)
                    if fld.endswith("_u") and arr is not None and np.ndim(arr) == 3:
                        print(f"  terms step {i} {fld} at (95,126) lev 0/8: "
                              f"{float(arr[95, 126, 0]):+.3e} {float(arr[95, 126, 8]):+.3e}", flush=True)
                print(f"  terms step {i} u lev 0/8 {float(st.u.data[95, 126, 0]):+.4f} "
                      f"{float(st.u.data[95, 126, 8]):+.4f}", flush=True)
                st = step(st, lcfg, fw, sf)
        print(f"[{label}] first non-finite forward state: "
              f"{first_nonfinite(step, lcfg, O.set_state_fields(state0, x['ic']), x, day_forcing, spd, a.days, a.forcing, O, lat_c, wet3, state0.T.data, state0.S.data, np.asarray(model.z_coord.h_partial).max(axis=(0, 1)))}",
              flush=True)
        raise SystemExit(0)
    if os.environ.get("OWB_FREEZE_COL"):   # PROBE ONLY: no gradient through KPP outputs at one column
        import legoesm.ocean.physics.vertical_mixing.integration as VMI
        fj, fi = (int(v) for v in os.environ["OWB_FREEZE_COL"].split(","))
        kpp_unfrozen = VMI.kpp_vertical_mixing
        ff = set(os.environ.get("OWB_FREEZE_FIELDS", "du_dt,dv_dt,dT_dt,dS_dt,K_v,A_v").split(","))
        def kpp_frozen(*args, **kw):
            out = kpp_unfrozen(*args, **kw)
            print(f"[{label}] FREEZE traced at ({fj},{fi}) fields {sorted(ff)}", flush=True)
            return out._replace(**{f: (v.at[fj, fi].set(jax.lax.stop_gradient(v[fj, fi]))
                                       if hasattr(v, "ndim") and v.ndim >= 2 and f in ff else v)
                                   for f, v in out._asdict().items()})
        VMI.kpp_vertical_mixing = kpp_frozen
    if os.environ.get("OWB_HBL_CYCLE"):   # PROBE ONLY: record h_bl of every KPP call of one forward rollout
        import legoesm.ocean.physics.vertical_mixing.kpp as KPPM
        hbl_calls, bld_plain = [], KPPM._boundary_layer_depth
        def bld_recorded(*args, **kw):
            h = bld_plain(*args, **kw)
            jax.debug.callback(lambda h_: hbl_calls.append(np.asarray(h_)), h, ordered=True)
            return h
        KPPM._boundary_layer_depth = bld_recorded
    if os.environ.get("OWB_FREEZE_HBL"):   # PROBE ONLY: no gradient through the KPP boundary-layer depth at one column
        import legoesm.ocean.physics.vertical_mixing.kpp as KPPM
        hj, hi = (int(v) for v in os.environ["OWB_FREEZE_HBL"].split(","))
        bld_unfrozen = KPPM._boundary_layer_depth
        def bld_frozen(*args, **kw):
            h = bld_unfrozen(*args, **kw)
            print(f"[{label}] FREEZE h_bl traced at ({hj},{hi})", flush=True)
            return h.at[hj, hi].set(jax.lax.stop_gradient(h[hj, hi]))
        KPPM._boundary_layer_depth = bld_frozen
    if os.environ.get("OWB_FD_CHECK") or os.environ.get("OWB_GRAD_ONLY"):   # PROBE ONLY
        if os.environ.get("OWB_HBL_CYCLE"):   # PROBE ONLY: how many columns have a 2-step h_bl cycle
            x = samples[int(os.environ.get("OWB_FD_SAMPLE", "0"))]
            float(jax.jit(loss_any)(params, x))   # forward only: the recorder does not survive reverse mode on GPU
            steps = a.days * int(round(86400 / a.dt))
            per = len(hbl_calls) / steps
            print(f"[{label}] HBL calls {len(hbl_calls)} steps {steps} calls/step {per}", flush=True)
            if per != int(per):
                raise SystemExit("h_bl calls are not a whole number per step")
            h = np.stack(hbl_calls).reshape(steps, int(per), *hbl_calls[0].shape)
            np.save(a.out / "hbl_calls.npy", h.astype(np.float32))
            for slot in range(int(per)):
                hs = h[-2 * int(round(86400 / a.dt)):, slot]          # last two days, one call slot
                d = np.diff(hs, axis=0)
                moving = np.abs(d).max(0) > 0                          # h_bl changes at all (wet columns)
                flip = (d[1:] * d[:-1] < 0).mean(0)                    # share of steps whose change reverses
                amp = np.abs(d).mean(0) / hs.mean(0)                   # mean step change / mean depth
                print(f"[{label}] HBL slot {slot}: columns with changing h_bl {int(moving.sum())}; "
                      + "; ".join(f"flip>={f:.1f} & amp>={q:g}: {int((moving & (flip >= f) & (amp >= q)).sum())}"
                                  for f in (0.9, 0.5) for q in (0.3, 0.1, 0.01)), flush=True)
                jj, ii = np.unravel_index(np.argmax(np.where(flip >= 0.9, amp, 0)), amp.shape)
                print(f"[{label}] HBL slot {slot}: largest cycle at ({jj},{ii}) amp {amp[jj, ii]:.3f} "
                      f"h last 8 steps {np.array2string(hs[-8:, jj, ii], precision=3)}; "
                      f"(102,101) flip {flip[102, 101]:.2f} amp {amp[102, 101]:.3f} "
                      f"last 8 {np.array2string(hs[-8:, 102, 101], precision=3)}", flush=True)
            raise SystemExit(0)
        g_all, l_all = [], []
        for j, xs in enumerate(samples):
            ls, gs = vg(params, xs)
            g_all.append(gs)
            l_all.append(ls)
            print(f"[{label}] sample {j} ({dates[j]}) days {a.days} loss {float(ls):.6f} raw-space grad "
                  f"{ {n: float(gs.raw[i]) for i, n in enumerate(kn)} }", flush=True)
        if os.environ.get("OWB_GRAD_ONLY"):   # gradient size vs rollout length only
            raise SystemExit(0)
        js = int(os.environ.get("OWB_FD_SAMPLE", "0"))
        x = samples[js]
        if os.environ.get("OWB_FD_STAT"):   # check the statistical phase's gradient instead
            if 0 < a.tbptt_days < a.stat_window_days:
                raise SystemExit("OWB_FD_STAT has no truncated-objective reference: use --tbptt-days 0 "
                                 "or >= --stat-window-days")
            if a.stat_spinup_days:   # AD detaches the spin-up by design; FD would not
                raise SystemExit("OWB_FD_STAT needs --stat-spinup-days 0")
            n = a.stat_spinup_days + a.stat_window_days
            x = dict(build_stat_sample(O, a.store, dates[js], a.stat_spinup_days, a.stat_window_days,
                                       wet3, um, vm, base, place), std=x["std"],
                     key=jax.random.PRNGKey(js), scale={k: jnp.asarray(1.0) for k in STAT_TERMS},
                     **({"frc": forcing_arrays(a, dates[js], n, lat_rad, lon_rad)}
                                                    if a.forcing != "none" else {}))
        lf = jax.jit(loss_any)
        if a.tbptt_days > 0 and not os.environ.get("OWB_FD_STAT"):
            # truncated objective: each block starts from the state the UNPERTURBED params reach,
            # which is what the stop_gradient at the block start differentiates
            # (probe only: unrolled, O(D^2/W) model days; params0 passed traced, not closed over)
            W = a.tbptt_days

            def trunc_ref_loss(p_, p0, x):
                cfg, cfg0 = p_.to_latlon_config(base_cfg), p0.to_latlon_config(base_cfg)
                s0, tot = O.set_state_fields(state0, x["ic"]), 0.0
                frc, D = day_inputs(x), x["tgt"]["T"].shape[0]
                for k0 in range(0, D, W):
                    c = s0
                    for k in range(k0):
                        c = run_day(c, cfg0, jax.tree.map(lambda v: v[k], frc))
                    for k in range(k0, min(k0 + W, D)):
                        c = run_day(c, cfg, jax.tree.map(lambda v: v[k], frc))
                        tot = tot + O.l1_loss(O.state_fields(c), jax.tree.map(lambda v: v[k], x["tgt"]),
                                              jax.tree.map(lambda v: v[k], x["w"]), x["std"])
                return tot / D
            lf0 = jax.jit(trunc_ref_loss)
            lf = lambda p_, x: lf0(p_, params, x)
        if os.environ.get("OWB_ADJ_DAYS"):   # PROBE ONLY: per-day adjoint localization
            if a.tbptt_days or os.environ.get("OWB_FD_STAT"):
                raise SystemExit("OWB_ADJ_DAYS needs --tbptt-days 0 and the deterministic loss")
            adjoint_day_probe(O, params, base_cfg, state0, run_day, day_inputs, g_all[js].raw, l_all[js], x, kn,
                              os.environ["OWB_FD_CHECK"].split(","), label)
            raise SystemExit(0)
        if os.environ.get("OWB_FD_REGIONS"):   # PROBE ONLY: AD vs FD of each region's loss share
            region_fd_probe(a, O, params, base_cfg, state0, run_day, day_inputs, loss_fn, x, kn,
                            os.environ["OWB_FD_CHECK"].split(","), lat_c,
                            np.rad2deg(np.asarray(grid.lon)).ravel(), label)
            raise SystemExit(0)
        l0, g = vg(params, x)
        print(f"[{label}] FD check, sample {js} ({dates[js]}), loss {float(l0):.10f}", flush=True)
        bad = []
        for n in os.environ["OWB_FD_CHECK"].split(","):
            i = kn.index(n)
            for eps in ([float(e) for e in os.environ["OWB_FD_EPS"].split(",")] if os.environ.get("OWB_FD_EPS")
                        else (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)):   # OWB_FD_EPS: probe-only step sweep
                lp, lm = (float(lf(eqx.tree_at(lambda q: q.raw, params, params.raw.at[i].add(e)), x))
                          for e in (eps, -eps))
                fd = (lp - lm) / (2 * eps)
                print(f"[{label}] FD {n}: eps {eps:g} raw-space AD {float(g.raw[i]):+.6e} "
                      f"FD {fd:+.6e} ratio {float(g.raw[i]) / fd if fd else float('nan'):.4f} "
                      f"one-sided {(lp - float(l0)) / eps:+.6e} {(float(l0) - lm) / eps:+.6e}", flush=True)
                if eps in FD_GATE_EPS and not fd_agrees(float(g.raw[i]), fd) and n not in bad:
                    bad.append(n)
        if bad:
            raise SystemExit(f"[{label}] FD check FAILED (eps {FD_GATE_EPS}, |AD/FD - 1| > 0.02): {bad}")
        raise SystemExit(0)
    def deterministic_gate():
        per = []
        for j, l0, grads, msg in startup_gate_samples(
                vg, forward_check, params, samples, kn, a.gate_grad_samples, wall_call, dates):
            x = samples[j]
            if grads is not None:
                per.append(grads)
            if msg:
                if not np.isfinite(float(l0)):
                    print(f"[{label}] first non-finite forward state: "
                          f"{first_nonfinite(step, base_cfg, O.set_state_fields(state0, x['ic']), x, day_forcing, spd, a.days, a.forcing, O, lat_c, wet3, state0.T.data, state0.S.data, np.asarray(model.z_coord.h_partial).max(axis=(0, 1)))}",
                          flush=True)
                raise SystemExit(f"[{label}] GATE FAILED: sample {j} ({dates[j]}) {msg}")
        gate = {n: float(max(abs(float(p[n])) for p in per)) for n in kn}
        print(f"[{label}] gate |grad| max over {len(per)} gradient samples: {gate}; "
              f"{len(samples) - len(per)} forward-only dates (daily T/S/u/v/eta + loss)", flush=True)
        assert_no_inert_over(per)
        print(f"[{label}] GATE PASSED ({time.time() - t0:.0f} s)", flush=True)
        return per, gate

    if not a.energy_stage2:
        per, gate = deterministic_gate()

    steps = (det_epochs + a.stat_epochs) * len(samples)
    opt = create_optimizer(TrainingConfig(lr=a.lr, warmup_steps=min(a.warmup, steps - 1),
                                          total_steps=steps, optimizer="adam",
                                          grad_clip_norm=1.0))
    opt_state = opt.init(params)
    ema = init_ema(params) if resume_row is None else TrainableOceanParams.from_values(
        resume_row["ema_params"], LATLON_DYNAMICS_TRAINABLE)
    ck_meta = {"total_steps": steps, "warmup": a.warmup, "lr": a.lr, "seed": a.seed,
               "ema_decay": a.ema_decay, "dates": [str(d) for d in dates], "names": list(kn),
               "model_setup": setup}
    energy_start = {n: float(v) for n, v in params.as_dict().items()}
    if a.energy_stage2:
        excluded = {"out", "dz_file", "resume_history", "resume_checkpoint"}
        ck_meta["energy_config"] = {k: v for k, v in saved_args(a).items() if k not in excluded}
        ck_meta.update(energy_source=energy_source, normalizers=std,
                       noise_recipe="fold_in(PRNGKey(seed*1000+sample_index), epoch); redraw r of a "
                                    "rejected gradient: fold_in(that, 1000 + r)",
                       gradient_check=GRADIENT_CHECK)
    if a.curriculum or a.stat_epochs:
        ck_meta.update(curriculum=stages, stat=[a.stat_epochs, a.stat_spinup_days, a.stat_window_days,
                                                a.stat_members, a.stat_ic_noise_K, "energy"])
    first_epoch, end_epoch = ep0, ep0 + det_epochs + a.stat_epochs
    ck_scale = None
    if a.resume_checkpoint is not None:
        if a.resume_history is not None:
            raise SystemExit("--resume-checkpoint and --resume-history are exclusive")
        ck = load_checkpoint(a.resume_checkpoint, setup)
        bad = {k: (ck.get(k), v) for k, v in ck_meta.items() if ck.get(k) != v}
        bad.update({k: (ck[k], None) for k in ("curriculum", "stat") if k in ck and k not in ck_meta})
        if bad:
            raise SystemExit(f"[{label}] checkpoint does not match this run: {bad}")
        params = eqx.tree_at(lambda q: q.raw, params, jnp.asarray(ck["raw"]))
        ema = eqx.tree_at(lambda q: q.raw, ema, jnp.asarray(ck["ema_raw"]))
        opt_state = jax.tree.map(jnp.asarray, ck["opt_state"])
        ep0, end_epoch = ck["epoch"] + 1, ck["end_epoch"]
        ck_scale = ck.get("stat_scale")
        if a.energy_stage2:
            energy_start = ck["energy_start"]
            if energy_digest((a.out / "energy_scales.json").read_bytes()) != ck["energy_scales_sha256"]:
                raise ValueError("BEFORE scale receipt changed since checkpoint")
            for name, ep in (("sample_order", ck["epoch"]), ("next_sample_order", ck["epoch"] + 1)):
                expected = np.random.default_rng(a.seed + 1 + ep).permutation(len(samples)).tolist()
                if ck[name] != expected:
                    raise ValueError(f"checkpoint {name} differs from deterministic sample order")
        # checkpoints written before the curriculum: the run started end_epoch - its epochs
        first_epoch = ck.get("first_epoch", end_epoch - (det_epochs + a.stat_epochs))
        if ck_scale is None and ck["epoch"] + 1 - first_epoch > det_epochs:
            raise SystemExit(f"[{label}] {a.resume_checkpoint} is inside the statistical phase but "
                             "holds no term scales; an exact resume is impossible")
        print(f"[{label}] resumed exactly from {a.resume_checkpoint} after epoch {ck['epoch']}",
              flush=True)
    if a.continue_checkpoint is not None:
        if a.resume_checkpoint is not None or a.resume_history is not None:
            raise SystemExit("--continue-checkpoint excludes the other resume flags")
        ck = load_checkpoint(a.continue_checkpoint, setup)
        bad = {k: (ck.get(k), ck_meta[k]) for k in ("dates", "names", "seed")
               if ck.get(k) != ck_meta[k]}
        if bad:
            raise SystemExit(f"[{label}] checkpoint does not match this run's samples: {bad}")
        params = eqx.tree_at(lambda q: q.raw, params, jnp.asarray(ck["raw"]))
        ema = eqx.tree_at(lambda q: q.raw, ema, jnp.asarray(ck["ema_raw"]))
        opt_state = restart_schedule(jax.tree.map(jnp.asarray, ck["opt_state"]))
        ep0 = ck["epoch"] + 1
        first_epoch, end_epoch = ep0, ep0 + det_epochs + a.stat_epochs
        print(f"[{label}] continued from {a.continue_checkpoint} after epoch {ck['epoch']}: Adam "
              f"moments kept, new schedule (and curriculum, if any) over {end_epoch - ep0} epochs",
              flush=True)
    if a.energy_stage2:
        per, gate = deterministic_gate()
    hist_path = a.out / "training_history.jsonl"
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    energy_write_json(a.out / "run_meta.json", {   # atomic: held-out scoring may read it meanwhile
        "label": label, "forcing": a.forcing, "commit": commit, "dates": [str(d) for d in dates],
        "energy_source": energy_source, "normalizers": std, "model_setup": setup,
        **({"historical_source_metadata": {k: resume_row[k] for k in
            ("train_loss", "mae_by_lead") if k in resume_row}} if a.energy_stage2 and resume_row else {}),
        "args": saved_args(a), "omip_argv": argv_omip,
        "runoff_routing": RUNOFF_ROUTING if a.forcing != "none" else None,
        "freshwater": {"closure": base_cfg.freshwater_closure, "normalize": base_cfg.normalize_freshwater,
                       "river_depth_max_m": float(river_depth.max()) if fresh else None},
        "coriolis_time_scheme": base_cfg.coriolis_time_scheme, "false_openings_closed": len(closed),
        "kpp": dict(kpp._asdict()), "convection": dict(conv._asdict()),
        "large_yeager_widths": [coupler_cfg.large_yeager_dthv_width,
                                coupler_cfg.large_yeager_neutral_width],
        "resumed_from": None if resume_row is None else {"history": str(a.resume_history),
                                                         "epoch": resume_row["epoch"]},
        "resumed_from_checkpoint": None if a.resume_checkpoint is None else str(a.resume_checkpoint),
        "continued_from_checkpoint": None if a.continue_checkpoint is None else str(a.continue_checkpoint),
        "gate_abs_grad_max": gate,
        "gate_coverage": {"mode": "all_gradients" if len(per) == len(samples) else "gradient_and_forward",
                          "gradient_sample_indices": list(range(len(per))),
                          "gradient_count": len(per), "forward_only_count": len(samples) - len(per)},
        "start_values": energy_start if a.energy_stage2 else
                        {n: float(v) for n, v in params.as_dict().items()}})
    if a.resume_checkpoint is None and a.continue_checkpoint is None:
        hist_path.write_text("")

    def on_step(ep, k, i, loss, g):
        if a.energy_stage2:
            epoch_terms.append(dict(sample=int(i), updated=g is not None, **last_terms))
        print(f"[{label}] epoch {ep} step {k} sample {i} ({dates[i]}) loss {float(loss):.6f} "
              f"raw-space grad { None if g is None else {n: float(g.raw[j]) for j, n in enumerate(kn)} }", flush=True)

    def on_epoch(ep, mean_loss, p_, e_, o_):
        row = {"epoch": ep, "train_loss": mean_loss, "label": label,
               "params": {n: float(v) for n, v in p_.as_dict().items()},
               "ema_params": {n: float(v) for n, v in e_.as_dict().items()}}
        row["mae_by_lead"] = mae_table(p_, f"epoch {ep}")
        if a.energy_stage2:
            row["stat_terms_by_step"] = list(epoch_terms)
            row["stat_terms_mean"] = {k: float(np.mean([r[k] for r in epoch_terms]))
                                      for k in STAT_TERMS}
            epoch_terms.clear()
        with open(hist_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        latest["p"] = p_
        save_checkpoint(a.out / "checkpoint.pkl", ep, p_, e_, o_,
                        {**ck_meta, "end_epoch": end_epoch, "first_epoch": first_epoch,
                         "stat_scale": stat_scale,
                         **({"energy_start": energy_start,
                             "energy_scales_sha256": energy_digest(
                                 (a.out / "energy_scales.json").read_bytes()),
                             "sample_order": np.random.default_rng(
                                 a.seed + 1 + ep).permutation(len(samples)).tolist(),
                             "next_sample_order": np.random.default_rng(
                                 a.seed + 2 + ep).permutation(len(samples)).tolist()}
                            if a.energy_stage2 else {})})
        print(f"[{label}] epoch {ep} mean loss {mean_loss:.6f} (checkpoint saved)", flush=True)

    cache, latest = {}, {"p": params}
    stat_scale = ck_scale
    gate_cache, last_terms, epoch_terms = [], {}, []
    statistical_gate_done = a.resume_checkpoint is not None   # done by the first link; its scale receipt is verified above
    if a.energy_stage2:
        unchecked_vg = jax.jit(jax.value_and_grad(stat_loss_with_terms, has_aux=True))
        stat_loss = jax.jit(lambda p, x: stat_loss_with_terms(p, x)[0])
        stat_vg = lambda p, x: checked_gradient(unchecked_vg, stat_loss, p, x, label)

    def training_vg(p, x):
        (loss, aux), g = energy_cached_gradient(gate_cache, stat_vg, p, x)
        last_terms.clear()
        last_terms.update({k: float(v) for k, v in aux["terms"].items()})
        return loss, g

    def scale_terms(xs):
        """Sample-mean value of each statistical term at the current parameters (fixed for the
        run: checkpointed, and read back on an exact resume)."""
        tf = jax.jit(stat_terms)
        vals = [{k: float(v) for k, v in tf(latest["p"], x).items()} for x in xs]
        sc = {k: float(np.mean([v[k] for v in vals])) for k in STAT_TERMS}
        if not all(np.isfinite(v) and v > 0 for v in sc.values()):
            raise SystemExit(f"[{label}] statistical term scales must be finite and > 0: {sc}")
        return sc

    def samples_for(ep):
        """This epoch's samples: the curriculum stage's rollout length, then the statistical
        phase; built once per stage (the previous stage's are dropped)."""
        nonlocal stat_scale, statistical_gate_done
        if not (a.curriculum or a.stat_epochs):
            return samples
        r = ep - first_epoch
        key = ("stat",) if r >= det_epochs else ("det", O.curriculum_days(r, stages))
        if key not in cache:
            cache.clear()
            if key[0] == "det" and key[1] == a.days:
                cache[key] = samples
            elif key[0] == "det":
                cache[key] = [dict(build_sample(O, a.store, d, key[1], wet3, um, vm, base, place)[0],
                                   std=x["std"], **({"frc": forcing_arrays(a, d, key[1], lat_rad, lon_rad)}
                                                    if a.forcing != "none" else {}))
                              for d, x in zip(dates, samples)]
            else:
                n = a.stat_spinup_days + a.stat_window_days
                cache[key] = [dict(build_stat_sample(O, a.store, d, a.stat_spinup_days,
                                                     a.stat_window_days, wet3, um, vm, base, place),
                                   std=x["std"], key=jax.random.PRNGKey(a.seed * 1000 + j),
                                   **({"frc": forcing_arrays(a, d, n, lat_rad, lon_rad)}
                                      if a.forcing != "none" else {}))
                              for j, (d, x) in enumerate(zip(dates, samples))]
            print(f"[{label}] epoch {ep}: samples {key}", flush=True)
        if key[0] == "stat":   # fresh IC perturbations every epoch
            for j, x in enumerate(cache[key]):
                x["key"] = jax.random.fold_in(jax.random.PRNGKey(a.seed * 1000 + j), ep)
            if stat_scale is None:
                stat_scale = scale_terms(cache[key])
                print(f"[{label}] statistical term scales at epoch {ep} parameters: {stat_scale}",
                      flush=True)
            for x in cache[key]:
                x["scale"] = {k: jnp.asarray(v) for k, v in stat_scale.items()}
            if a.energy_stage2 and not statistical_gate_done:
                first, maxima = energy_access_gate(stat_vg, params, cache[key], kn, ep, a.seed)
                gate_cache.append(first)
                energy_write_json(a.out / "energy_scales.json", dict(
                    scales=stat_scale, start_values=energy_start,
                    train_dates=[str(d) for d in dates], noise_epoch=first_epoch,
                    source=energy_source, statistical_gate_abs_grad_max=maxima,
                    first_update_reuses_gate_gradient=True))
                statistical_gate_done = True
        return cache[key]

    params, ema, opt_state = run_epochs(training_vg if a.energy_stage2 else vg,
                                        params, ema, opt, opt_state, samples_for,
                                        range(ep0, end_epoch), a.seed, a.ema_decay, on_step, on_epoch)
    # D20 DIAGNOSTIC (not in the loss): ORAS5 vs model, same isotherm_depth on both, scored where
    # ORAS5 crosses 20 C; EMA parameters, every sample and lead day.
    from legoesm.ocean.diagnostics import isotherm_depth
    z_c = jnp.abs(jnp.asarray(z_coord.z_full_ref))
    wet_j = jnp.asarray(wet3)
    cosw = np.cos(np.deg2rad(lat_c))[:, None] * np.ones((1, wet3.shape[1]))

    @jax.jit
    def rollout_T(p, x):
        cfg = p.to_latlon_config(base_cfg)
        def day(c, f):
            c = run_day(c, cfg, f)
            return c, c.T.data
        return scan_days(day, O.set_state_fields(state0, x["ic"]), day_inputs(x))[1]

    d20_o, d20_m, keep = [], [], []
    for x in samples:
        Tm = rollout_T(ema, x)
        o = np.asarray(isotherm_depth(x["tgt"]["T"], z_c, wet_mask=wet_j[None]))
        m = np.asarray(isotherm_depth(Tm, z_c, wet_mask=wet_j[None]))
        Tt = np.asarray(x["tgt"]["T"])
        obs = np.all((np.asarray(x["w"]["T"]) > 0) | ~wet3[None], axis=-1)   # no filled level
        k = ((Tt[..., 0] > 20.0) & np.any((Tt <= 20.0) & wet3[None], axis=-1)
             & wet3[None, ..., 0] & obs)                    # ORAS5 crosses 20 C, observed column
        d20_o.append(o); d20_m.append(m); keep.append(k)
    d20_o, d20_m, keep = map(np.stack, (d20_o, d20_m, keep))       # (sample, lead, lat, lon)
    mae = d20_mae(d20_m, d20_o, keep, cosw)
    np.savez(a.out / "d20_diagnostic.npz", oras5=d20_o, model=d20_m, scored=keep,
             mae_by_lead_m=mae, lead_days=np.arange(1, a.days + 1), lat=lat_c,
             dates=np.array([str(d) for d in dates]), label=label, width_K=0.5)
    print(f"[{label}] D20 area-weighted MAE by lead day [m]: {mae.round(2).tolist()}", flush=True)
    print(f"[{label}] TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
