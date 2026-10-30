#!/usr/bin/env python
"""Increasing-window gradient calibration of the PRODUCTION MPAS AMIP lane.

Short-window loss (user 2026-10-29): ERA5 state error only -- T, q_v, u, v at
the window end (radiation not in the loss), all 53 ACTIVE parameters of the
PPE manifest trained at once, sigmoid box transform to their spec bounds.

HOW THE PRODUCTION STEP IS REUSED, NOT RE-DERIVED: ``run_amip.main`` runs with
the production run's own launch arguments (its ``run_manifest.json``) plus this
window's ERA5 initial condition, start day and land IC; ``ModelDriver.run`` is
intercepted and replaced by ``export_mpas_step(prefix_steps=P)``, which runs
the first ``P`` steps of the EAGER run loop (land cadence incl. its bootstrap
call, ice skin, land stress) and hands back the loop's own closures at step
``P``.  The physics is rebuilt by the loop's own builder from the resolved
``PhysicsConfig`` with the 53 leaves spliced in TRACED inside the loss
(SegmentForcing doctrine; the per-step clock and CAM6 aerosol weight are an
explicit traced argument, ``amip_calib.window_forcing``).

Main caveat (see ``legoesm.training.amip_calib``): land and sea-ice skin
channels are HELD at their step-``P`` values inside the window -- tolerable
up to ~6 h, not for 24 h.

Modes
  grad    one value_and_grad at ``--window-hours``: per-variable loss, gradient
          per parameter, no-inert gate, FD check (ZM tau, CLUBB C8, +-5 %),
          compile and run wall time.
  growth  adjoint norm vs window (``--windows-hours``) for one date.
  train   stage ladder (``--stages``), one optimiser per stage (LR restart),
          ``--iters-per-stage`` iterations, JSON/CSV log.
Every mode writes into ``--out``.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FD_PARAMS = ("atm.conv.ZhangMcFarlaneConfig.tau", "atm.turb.CLUBBParams.C8")
# Flags of the production launch the calibration replaces with its own.
_DROP = {"--output": 2, "--restart-from": 2, "--days": 2,
         "--max-wallclock-seconds": 2, "--checkpoint-days": 2,
         "--ic-path": 2, "--land-ic": 2, "--start-day": 2, "--distributed": 1}


class _Captured(BaseException):
    """Escapes run_amip.main's ``except Exception`` handlers."""


def _run_amip():
    spec = importlib.util.spec_from_file_location(
        "run_amip_calib", REPO / "scripts" / "run" / "run_amip.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def launch_argv(manifest: Path, *, ic_path, land_ic, start_day, out,
                extra=()) -> list[str]:
    """The production run's argv with this window's IC / land IC / start day,
    one day long, serial, no checkpoints."""
    argv = list(json.loads(Path(manifest).read_text())["run"]["argv"][1:])
    i = 0
    kept = []
    while i < len(argv):
        n = _DROP.get(argv[i])
        if n:
            i += n
            continue
        kept.append(argv[i])
        i += 1
    land = ["--land-ic", "" if land_ic is None else str(land_ic)]
    return kept + ["--ic-path", str(ic_path), *land,
                   "--start-day", repr(float(start_day)), "--days", "1",
                   "--output", str(out), *extra]


def start_day_of(date: str) -> float:
    """0-based day of the (noleap) model year of ``date`` 00 UTC."""
    d = dt.date.fromisoformat(date)
    if d.month == 2 and d.day == 29:
        raise ValueError("Feb 29 has no noleap day")
    return float((dt.date(2001, d.month, d.day) - dt.date(2001, 1, 1)).days)


def capture(argv: list[str], prefix_steps: int):
    """``(driver, exp)``: run_amip.main's own setup, then the exported step
    after ``prefix_steps`` eager steps of its run loop."""
    from legoesm.driver.model_driver import ModelDriver
    ra = _run_amip()
    box = {}
    real_run = ModelDriver.run

    def export_instead(self, start_step=0, start_day=None, **_kw):
        box["driver"] = self
        box["exp"] = self.export_mpas_step(start_step, start_day,
                                           prefix_steps=prefix_steps)
        raise _Captured()
    ModelDriver.run = export_instead
    try:
        ra.main(argv)
    except _Captured:
        pass
    finally:
        ModelDriver.run = real_run
    if "exp" not in box:
        raise SystemExit("run_amip.main returned without calling driver.run")
    return box["driver"], box["exp"]


def trainable(names, prod):
    """The 53 parameters as a TrainablePhysicsParams seeded at production."""
    from legoesm.training.param_collector import build_trainable_params
    tp = build_trainable_params(tier=0, include=tuple(sorted(names)),
                                init_values=dict(prod), dtype=jnp.float64)
    if sorted(tp.raw_values) != sorted(names):
        raise SystemExit("trainable set differs from the requested names")
    bad = [c.name for c in tp.constraints if c.transform != "sigmoid"]
    if bad:
        raise SystemExit(f"not sigmoid-boxed: {bad}")
    return tp


def physics_fns(exp, tp, raw):
    """(full, norad, held) rebuilt by the run loop's builder with ``raw``
    spliced into the resolved PhysicsConfig (traced inside the loss)."""
    from legoesm.atmosphere.physics.combined import held_physics_variant
    from legoesm.training.aimip_params import _splice_scheme_overrides
    trial = type(tp)(raw_values=raw, constraints=tp.constraints)
    cfg = _splice_scheme_overrides(exp["phys_cfg"], trial.to_overrides())
    full = exp["build_physics"](cfg)
    norad = (exp["build_physics"](cfg, need_rad=False)
             if exp["physics_fn_norad"] is not None else None)
    held = (held_physics_variant(full)
            if exp["physics_fn_held"] is not None else None)
    return full, norad, held


def mesh_target(zarr: Path, driver, cache_dir: Path):
    """ERA5 snapshot on the model mesh/levels through the IC converter the
    driver itself uses (``era5_to_mpas_carry``, terrain product of the run),
    cached as npz."""
    cache = cache_dir / (Path(zarr).stem + f"_mesh{driver.config.grid.resolution}"
                         f"L{driver.config.grid.nlev}.npz")
    if cache.exists():
        return dict(np.load(cache))
    from legoesm.training.era5_to_state import era5_to_mpas_carry, load_era5_ic
    cfg = driver.config
    sl = load_era5_ic(str(zarr), cfg.start_year,
                      allow_flat_phis=cfg.era5_allow_flat_phis)
    c = era5_to_mpas_carry(sl, driver.grid, driver.sigma,
                           target_phis=driver._phis_data)
    out = {k: np.asarray(getattr(c, k)) for k in ("u", "T", "p_s", "q_v")}
    np.savez(cache, **out)
    return out


def target_data(exp, driver, target):
    """Loss inputs of one ERA5 target (weights and variances fixed by it)."""
    from legoesm.training.amip_calib import loss_weights, state_fields
    mesh = exp["model"].mesh
    tf = state_fields(jnp.asarray(target["T"]), jnp.asarray(target["q_v"]),
                      jnp.asarray(target["u"]), mesh)
    dp = driver.sigma.layer_thickness_dp(jnp.asarray(target["p_s"]))
    w, var = loss_weights(tf, jnp.asarray(mesh.areaCell), dp)
    return {"target": tf, "w": w, "var": var}


def segmented(a, exp, tp):
    """The segment chain shared by every mode: one radiation period per
    segment, compiled once forward and once as a VJP."""
    from legoesm.training.amip_calib import (
        SegmentedWindow, cadence_period, era5_state_loss, state_fields)
    mesh = exp["model"].mesh

    def loss_of_state(st, td):
        f = state_fields(st.T.data, st.tracers["q_v"].data, st.u.data, mesh)
        return era5_state_loss(f, td["target"], td["w"], td["var"])
    seg = cadence_period(exp)
    return SegmentedWindow(exp, seg, lambda r: physics_fns(exp, tp, r),
                           loss_of_state, schedule=a.schedule,
                           carry_grad=a.carry_grad), seg


def _n_seg(hours, exp, seg):
    n = hours * 3600.0 / exp["dt"]
    if abs(n - round(n)) > 1e-9 or round(n) % seg:
        raise SystemExit(f"{hours} h is not a whole number of {seg}-step segments")
    return int(round(n)) // seg


def _value_and_grad(sw, raw, exp, static, per, n_seg, td, prefix_seg=0):
    t0 = time.time()
    (L, pv), g = sw.value_and_grad(raw, exp["state"], exp["phys_state"], static,
                                   per, n_seg, td, prefix_segments=prefix_seg)
    jax.block_until_ready(g)
    return L, pv, g, time.time() - t0


def run_grad(a, exp, driver, tp, target, log):
    from legoesm.training.amip_calib import fd_check, rollout, window_forcing
    from legoesm.training.inert_params import assert_no_inert
    sw, seg = segmented(a, exp, tp)
    ns = _n_seg(a.window_hours, exp, seg)
    static, per = window_forcing(exp, ns * seg)
    td = target_data(exp, driver, target)
    raw = dict(tp.raw_values)
    L, pv, g, t_first = _value_and_grad(sw, raw, exp, static, per, ns, td)
    _, _, _, t_g = _value_and_grad(sw, raw, exp, static, per, ns, td)
    rec = {"window_hours": a.window_hours, "n_steps": ns * seg, "loss": float(L),
           "per_var": {k: float(v) for k, v in pv.items()},
           "grad": {k: float(v) for k, v in g.items()},
           "grad_l2": float(jnp.sqrt(sum(v ** 2 for v in g.values()))),
           "first_call_s_incl_compile": t_first, "grad_wall_s": t_g,
           "peak_gib": _peak()}
    log(rec)
    print(f"GRAD window={a.window_hours}h n={ns * seg} L={float(L):.6e} "
          f"per_var={rec['per_var']} |g|={rec['grad_l2']:.3e} "
          f"first_call(incl. compile)={t_first:.0f}s grad={t_g:.0f}s "
          f"peak={rec['peak_gib']:.1f}GiB", flush=True)
    for k in sorted(g, key=lambda k: -abs(float(g[k]))):
        print(f"  dL/dz {k:55s} {float(g[k]):+.4e}", flush=True)
    if a.parity:
        ref = jax.jit(lambda: rollout(exp, exp["state"], exp["phys_state"],
                                      static, per, ns * seg)[0])()
        reb = sw.forward(raw, exp["state"], exp["phys_state"], static, per, ns)[-1][0]
        par = {k: float(jnp.max(jnp.abs(x - y)) / jnp.max(jnp.abs(x)))
               for k, x, y in (("T", ref.T.data, reb.T.data),
                               ("u", ref.u.data, reb.u.data),
                               ("q_v", ref.tracers["q_v"].data,
                                reb.tracers["q_v"].data))}
        print(f"PARITY traced-parameter physics vs exported physics, max|diff|/max "
              f"at the window end: {par}", flush=True)
        log({"parity": par})
    if not a.no_fd:
        t0 = time.time()
        names = sorted(raw) if a.fd_params == ["all"] else (a.fd_params or list(FD_PARAMS))
        fd_all = {}
        for rel in a.fd_rels:
            fd = fd_check(lambda r: sw.loss(r, exp["state"], exp["phys_state"],
                                            static, per, ns, td)[0],
                          raw, g, tp.constraints, names, rel=rel)
            for k, v in fd.items():
                print(f"FD rel={rel:g} {k} value={v['value']:.6g} fd={v['fd']:+.6e} "
                      f"ad={v['ad']:+.6e} fd/ad={v['ratio']:.4f}", flush=True)
            fd_all[str(rel)] = fd
        log({"fd": fd_all, "fd_wall_s": time.time() - t0})
        for rel, fd in fd_all.items():
            r = np.array([v["ratio"] for v in fd.values()])
            bad = sorted(k for k, v in fd.items() if not abs(v["ratio"] - 1.0) <= 0.05)
            print(f"FD SUMMARY rel={rel}: n={r.size} median={np.nanmedian(r):.4f} "
                  f"min={np.nanmin(r):.4f} max={np.nanmax(r):.4f} outside5%={bad}",
                  flush=True)
    assert_no_inert(g)     # last, so the per-parameter table prints first
    print("NO_INERT_GATE passed", flush=True)


def run_growth(a, exp, driver, tp, targets, log):
    from legoesm.training.amip_calib import window_forcing
    from legoesm.training.grad_horizon import (
        blowup_horizon, estimate_growth_rate, global_grad_norm,
        grad_max_norm, leaf_grad_report)
    sw, seg = segmented(a, exp, tp)
    nss = [_n_seg(h, exp, seg) for h in a.windows_hours]
    static, per = window_forcing(exp, max(nss) * seg)
    raw = dict(tp.raw_values)
    norms = {}
    for h, ns, target in zip(a.windows_hours, nss, targets):
        L, pv, g, t_g = _value_and_grad(sw, raw, exp, static, per, ns,
                                        target_data(exp, driver, target))
        gmax = grad_max_norm(leaf_grad_report(g))
        norms[ns * seg] = gmax
        rec = {"window_hours": h, "n_steps": ns * seg, "loss": float(L),
               "per_var": {k: float(v) for k, v in pv.items()},
               "grad_max": gmax, "grad_l2": float(global_grad_norm(g)),
               "grad": {k: float(v) for k, v in g.items()},
               "wall_s_incl_first_compile": t_g, "peak_gib": _peak()}
        log(rec)
        print(f"GROWTH {h}h n={ns * seg} L={float(L):.5e} max|g|={gmax:.4e} "
              f"|g|2={rec['grad_l2']:.4e} wall={t_g:.0f}s "
              f"peak={rec['peak_gib']:.1f}GiB", flush=True)
    rate = estimate_growth_rate(norms)
    log({"growth_rate_per_step": rate, "blowup_horizon": blowup_horizon(norms)})
    print(f"GROWTH rate {rate:.4e} /step, blowup horizon {blowup_horizon(norms)}",
          flush=True)


def run_train(a, exp, driver, tp, targets, log, out):
    import optax
    from legoesm.ml.training import TrainingConfig, create_optimizer
    from legoesm.training.amip_calib import window_forcing
    from legoesm.training.curriculum import parse_curriculum
    from legoesm.training.inert_params import assert_no_inert
    sw, seg = segmented(a, exp, tp)
    stages = parse_curriculum([{"rollout_hours": h, "n_epochs": a.iters_per_stage,
                                "pushforward_no_grad_steps": a.prefix_window_steps}
                               for h in a.stages])
    raw = dict(tp.raw_values)
    con = {c.name: c for c in tp.constraints}
    names = sorted(raw)
    first = True
    with open(out / "trajectory.csv", "w", newline="") as traj:
        wr = csv.writer(traj)
        wr.writerow(["stage", "hours", "iter", "loss",
                     *(f"L_{v}" for v in ("T", "q_v", "u", "v")), "grad_l2",
                     "wall_s", *(f"box_{k}" for k in names)])
        for si, (stage, target) in enumerate(zip(stages, targets)):
            ns = _n_seg(stage.rollout_hours, exp, seg)
            if stage.pushforward_no_grad_steps % seg:
                raise SystemExit("--prefix-window-steps must be whole segments")
            pseg = stage.pushforward_no_grad_steps // seg
            static, per = window_forcing(exp, ns * seg)
            td = target_data(exp, driver, target)
            opt = create_optimizer(TrainingConfig(
                lr=a.lr * stage.lr_scale, warmup_steps=a.warmup,
                total_steps=stage.n_epochs, optimizer=a.optimizer,
                grad_clip_norm=a.clip, weight_decay=a.weight_decay))
            st = opt.init(raw)           # per-stage restart (moments + schedule)
            for it in range(stage.n_epochs):
                L, pv, g, t_g = _value_and_grad(sw, raw, exp, static, per, ns,
                                                td, pseg)
                bad = sorted(k for k, v in g.items() if not bool(jnp.isfinite(v)))
                if bad or not bool(jnp.isfinite(L)):
                    raise SystemExit(
                        f"stage {si} iter {it}: non-finite loss/gradient "
                        f"(loss={float(L)}, leaves {bad[:5]}...); refusing to "
                        "apply the update")
                if first:
                    assert_no_inert(g)
                    first = False
                upd, st = opt.update(g, st, raw)
                raw_new = optax.apply_updates(raw, upd)
                box = {k: float(jax.nn.sigmoid(raw[k])) for k in names}
                gl2 = float(jnp.sqrt(sum(v ** 2 for v in g.values())))
                log({"stage": si, "hours": stage.rollout_hours, "iter": it,
                     "loss": float(L), "per_var": {k: float(v) for k, v in pv.items()},
                     "grad_l2": gl2, "grad_wall_s": t_g, "peak_gib": _peak(),
                     "grad": {k: float(v) for k, v in g.items()},
                     "value": {k: float(con[k].min_val + (con[k].max_val
                                                         - con[k].min_val) * box[k])
                               for k in names}, "box": box})
                wr.writerow([si, stage.rollout_hours, it, float(L),
                             *(float(pv[v]) for v in ("T", "q_v", "u", "v")), gl2,
                             t_g, *(box[k] for k in names)])
                traj.flush()
                print(f"STAGE {si} {stage.rollout_hours}h iter {it} L={float(L):.6e} "
                      f"|g|={gl2:.3e} wall={t_g:.0f}s", flush=True)
                raw = raw_new
            if a.eval_after:
                L1 = float(sw.loss(raw, exp["state"], exp["phys_state"], static,
                                   per, ns, td)[0])
                log({"stage": si, "loss_after_update": L1, "loss_before": float(L)})
                print(f"STAGE {si} loss after update {L1:.6e} (before "
                      f"{float(L):.6e})", flush=True)


def _peak():
    try:
        return jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**30
    except Exception:
        return float("nan")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=("grad", "growth", "train"))
    ap.add_argument("--run-manifest", required=True,
                    help="run_manifest.json of the production run to copy")
    ap.add_argument("--members", nargs="+", required=True,
                    help="PPE manifest JSON files (ACTIVE entries are trained)")
    ap.add_argument("--date", required=True, help="window start date YYYY-MM-DD")
    ap.add_argument("--land-ic", required=True,
                    help="land IC npz, or 'none' for the deck's cold start "
                         "(small-mesh CPU tests: the production IC is res 6)")
    ap.add_argument("--era5-dir", required=True,
                    help="build_era5_calib_states.py output root")
    ap.add_argument("--prefix-steps", type=int, required=True,
                    help="EAGER run-loop steps before the window (land bootstrap)")
    ap.add_argument("--prefix-window-steps", type=int, default=0,
                    help="train mode, pushforward: leading window steps without "
                         "gradient (whole segments)")
    ap.add_argument("--schedule", default="uniform",
                    choices=("uniform", "binomial", "none"))
    ap.add_argument("--carry-grad", default="full", choices=("full", "identity"),
                    help="diagnostic: 'identity' cuts the state-to-state "
                         "Jacobians (amip_calib.rollout)")
    ap.add_argument("--window-hours", type=float)
    ap.add_argument("--windows-hours", type=float, nargs="+")
    ap.add_argument("--stages", type=float, nargs="+")
    ap.add_argument("--iters-per-stage", type=int, default=1)
    ap.add_argument("--optimizer")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--clip", type=float)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--eval-after", action="store_true")
    ap.add_argument("--fd-rels", type=float, nargs="+", default=[0.05],
                    help="relative FD steps in the physical value (each reported)")
    ap.add_argument("--fd-params", nargs="+", default=None,
                    help="parameters to FD-check ('all' = every trainable; "
                         "default ZM tau and CLUBB C8)")
    ap.add_argument("--no-fd", action="store_true")
    ap.add_argument("--no-loop-remat", action="store_true",
                    help="diagnostic: replace the physics sub-step loop remat "
                         "(_shared.loop_remat) by the identity in the three "
                         "modules that use it (memory x6, same math)")
    ap.add_argument("--parity", action="store_true",
                    help="grad mode: forward with the exported physics vs the "
                         "rebuilt traced-parameter physics at production values")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-amip-extra", nargs=argparse.REMAINDER, default=[],
                    help="extra run_amip flags (e.g. --resolution 2 for a CPU test)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    from legoesm.training.amip_calib import load_active_params
    if not jax.config.jax_enable_x64:
        raise SystemExit("set JAX_ENABLE_X64=1 (the production run is fp64)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.jsonl", "a")

    def log(rec):
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    hours = {"grad": [a.window_hours], "growth": a.windows_hours,
             "train": a.stages}[a.mode]
    if not hours or any(h is None for h in hours):
        raise SystemExit(f"--mode {a.mode} needs its window list")
    if a.mode == "train" and None in (a.optimizer, a.lr, a.warmup, a.clip):
        raise SystemExit("--mode train needs --optimizer --lr --warmup --clip")
    if a.no_loop_remat:
        import importlib
        for m in ("legoesm.atmosphere.physics.microphysics.output",
                  "legoesm.atmosphere.physics.turbulence.clubb",
                  "legoesm.atmosphere.physics.microphysics.cam6_dropmixnuc"):
            importlib.import_module(m).loop_remat = lambda fn: fn
        print("loop remat OFF (diagnostic)", flush=True)
    prod = load_active_params(a.members)
    print(f"{len(prod)} ACTIVE parameters from {a.members}", flush=True)
    era5 = Path(a.era5_dir) / a.date
    t0 = dt.datetime.fromisoformat(a.date)
    ic = era5 / f"era5_{t0:%Y%m%d%H}.zarr"
    argv_run = launch_argv(a.run_manifest, ic_path=ic,
                           land_ic=None if a.land_ic == "none" else a.land_ic,
                           start_day=start_day_of(a.date),
                           out=out / f"driver_{time.strftime('%Y%m%dT%H%M%S')}",
                           extra=a.run_amip_extra)
    log({"argv": argv_run, "prefix_steps": a.prefix_steps, "mode": a.mode,
         "schedule": a.schedule, "hours": hours, "params": prod,
         "backend": jax.default_backend()})
    t_cap = time.time()
    driver, exp = capture(argv_run, a.prefix_steps)
    print(f"captured at job-local step {exp['step0']} in {time.time() - t_cap:.0f}s; "
          f"dt={exp['dt']} rad every {exp['rad_update_steps']} physics every "
          f"{exp['phys_update_steps']}; forcing keys {sorted(exp['forcing'])}",
          flush=True)
    tp = trainable(prod, {k: v[0] for k, v in prod.items()})
    t_start = t0 + dt.timedelta(seconds=exp["step0"] * exp["dt"])
    targets = []
    for h in hours:
        te = t_start + dt.timedelta(hours=h)
        z = era5 / f"era5_{te:%Y%m%d%H}.zarr"
        if not z.exists():
            raise SystemExit(f"missing ERA5 target {z} (window end {te})")
        targets.append(mesh_target(z, driver, era5))
    {"grad": lambda: run_grad(a, exp, driver, tp, targets[0], log),
     "growth": lambda: run_growth(a, exp, driver, tp, targets, log),
     "train": lambda: run_train(a, exp, driver, tp, targets, log, out)}[a.mode]()
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
