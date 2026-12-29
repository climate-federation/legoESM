#!/usr/bin/env python
"""WeatherBench scale training (Derecho / Levante), data-parallel across ranks.

Multi-node data-parallel: one MPI rank per GPU, each rank trains the SAME
replicated model on a distinct ERA5 shard; gradients are averaged across ranks
each step via ``legoesm.training.data_parallel`` (mpi4jax ``global_sum_mpi``).
Modes ``--mode physics|neural_gcm|sfno_full``; ``sfno_full`` (an SFNO
replacing the whole atmosphere, 6-24 h steps) runs on the spectral core only.

Launch: ``scripts/cluster/{derecho/train_wb.pbs, levante/train_wb.slurm}``.
Single-process (no MPI) also works (num_processes == 1 -> the serial path), for a
single-GPU smoke.

The arg-parse / config layer (``build_scale_config_from_args``) is import-light
and JAX-free (unit-tested on the login node); all heavy imports live inside
``main`` so ``--help`` and the CLI test do not pull in JAX.
"""
from __future__ import annotations

import argparse
import os as _os
from typing import NamedTuple

VALID_MODES = ("physics", "neural_gcm", "sfno_full")
# Historical CLI defaults, now the LAST fallback behind the campaign YAML
# (single source: parser help, resolver and tests all read these).
_DEFAULT_LR = 3.0e-4
_DEFAULT_OPTIMIZER = "adamw"
_DEFAULT_N_EPOCHS = 40
VALID_TRAINING_CORES = ("latlon", "spectral", "mpas")


class ScaleConfig(NamedTuple):
    mode: str
    config_path: str
    resolution_deg: float
    n_epochs: int
    multi_step_hours: tuple
    lr: float
    optimizer: str
    grad_accum: int
    out_dir: str
    resume: bool
    eval_wb2: bool
    smoke: bool
    # #817 blocker 1: 'latlon' = the explicit C-grid production core;
    # 'spectral' = the Gaussian semi-implicit training core whose implicit
    # gravity-wave treatment keeps the training adjoint bounded (and whose
    # grid has no pole-cell CFL clamp).  Appended AFTER the original fields
    # so positional construction in existing tests stays valid.
    training_core: str = "latlon"
    # #1047 ask a: training-window length [days] per train year. None = fall
    # back to YAML ``n_training_days`` then 3 (the historical hardcoded value
    # that data-starved the column MLP). --smoke still forces 1. Appended last
    # so positional construction in existing tests stays valid.
    n_days: int | None = None
    # None = take the deck's ``warmup_steps``. An explicit value lets one
    # campaign arm depart from a deck its sibling arms share. Appended last so
    # positional construction in existing tests stays valid.
    warmup_steps: int | None = None
    # Held-out windows scored after every epoch (0 = no validation pass).
    n_val_windows: int = 0
    # >0: ONE sample per step, its columns split over this many GPUs (all
    # processes of the job form one mesh). 0 = one sample per MPI rank.
    column_devices: int = 0
    # Differentiate only the LAST n model steps of the rollout (0 = all). The
    # forecast and target are unchanged; only the gradient window shrinks.
    adjoint_steps: int = 0
    # Scenes the start-of-run reachability freeze probes (None = every one).
    probe_scenes: int | None = None
    # Rolling mid-epoch checkpoint every n training steps (0 = epoch ends only).
    checkpoint_every_steps: int = 20
    gate_only: bool = False
    # Parameters another run ended with, as this run's start (new optimizer).
    init_from: str | None = None
    # Position of the shuffled epoch 0 this run begins with.
    first_sample: int = 0


# Scenes used for the POST-TRAINING reachability report.  A subsample, not the
# whole shard, because this one only REPORTS -- the freeze decision itself
# reads every sample (see the block in ``_main``), so no sampling question
# touches what the run trains.  Spread evenly rather than taken from the front,
# because consecutive WeatherBench samples are six hours apart and are nearly
# the same weather.  How much of the year that spread covers is the config's
# business, not this constant's: the campaign deck lists 60 one-day windows at
# twelve month-starts, while config/wb/scale/train_07deg.yaml leaves its
# train_windows commented out and gets three days of one January.
_N_REACHABILITY_REPORT = 24


def _checkpoint_paths(out_dir, epoch):
    """The three files one epoch's checkpoint is made of.

    Parameters alone are not a resumable state.  AdamW carries a first and
    second moment per leaf and the step count that drives the warmup-cosine
    schedule, so a run restarted from parameters only restarts the optimizer
    COLD and the learning rate back at warmup — it looks like a resume and
    silently is not.  The frozen-leaf list is here for the same reason: the
    trainable set is decided by a measurement on the initial parameters, and
    re-deriving it on resumed parameters could pick a DIFFERENT set, which the
    saved optimizer state would no longer match.
    """
    import os

    base = os.path.join(out_dir, f"epoch_{epoch:04d}")
    return base + ".eqx", base + ".opt.eqx", base + ".frozen.json"


def _ema_path(out_dir, epoch):
    """The epoch's EMA weights (deck ``ema_decay`` > 0), in the same on-disk
    layout as its parameters; written before the manifest, so a complete
    epoch of an EMA run always has one."""
    return _checkpoint_paths(out_dir, epoch)[0][:-len(".eqx")] + "_ema.eqx"


def _write_weights(path, tree, dycore_options):
    """Write an epoch's weights (parameters or their EMA) with both records
    beside them.  Returns the stamp with which the caller commits the dycore
    record once the epoch is complete; until then a resume refuses the file.

    On-disk view: frozen (float) knobs as arrays, so the file also loads into
    an all-array template.  A stale knob record goes only once the new payload
    is written: a failed write keeps the old payload and its record."""
    import equinox as eqx
    from legoesm.ml.checkpoint_io import (
        knob_record_path, write_dycore_record, write_knob_record)
    from legoesm.ml.training import checkpoint_view

    stamp = []
    _atomic_write(path, lambda t: eqx.tree_serialise_leaves(t, checkpoint_view(tree)),
                  before_replace=lambda tmp: (
                      stamp.append(write_dycore_record(
                          path, dycore_options, payload=tmp, committed=False)),
                      knob_record_path(path).unlink(missing_ok=True)))
    write_knob_record(tree, path)
    return stamp[0]


def _partial_manifest_path(out_dir):
    import os

    return os.path.join(out_dir, "partial.json")


def _save_partial(out_dir, manifest, write_params, write_opt,
                  write_record=None, before_params_replace=None, *,
                  write_ema=None):
    """Write one rolling mid-epoch checkpoint generation.

    The state files carry the epoch and step in their names and the manifest,
    replaced last, names them; the previous generation is deleted only after
    that.  A kill at any point leaves a manifest whose files exist, so it never
    costs more than the steps since the previous save.
    """
    import glob
    import json as _json
    import os
    import pathlib as _pathlib

    tag = f"partial.e{int(manifest['epoch']):04d}.s{int(manifest['step']):06d}"
    names = {"params_file": tag + ".eqx", "opt_file": tag + ".opt.eqx"}
    efile = None
    if write_ema is not None:
        names["ema_file"] = tag + ".ema.eqx"
        efile = os.path.join(out_dir, names["ema_file"])
        if before_params_replace is None:
            _atomic_write(efile, write_ema)
        else:
            _atomic_write(efile, write_ema,
                          before_replace=lambda tmp: before_params_replace(efile, tmp))
    pfile = os.path.join(out_dir, names["params_file"])
    if before_params_replace is None:
        _atomic_write(pfile, write_params)
    else:
        _atomic_write(pfile, write_params,
                      before_replace=lambda tmp: before_params_replace(pfile, tmp))
    _atomic_write(os.path.join(out_dir, names["opt_file"]), write_opt)
    payload = _json.dumps({**manifest, **names})
    _atomic_write(_partial_manifest_path(out_dir),
                  lambda t: _pathlib.Path(t).write_text(payload))
    # records last: an uncommitted dycore record (before_params_replace) is
    # refused until the whole generation is published
    if write_record is not None:
        write_record(pfile)
        if efile is not None:
            write_record(efile)
    keep = {*names.values(), tag + ".knobs.json", tag + ".eqx.dycore.json",
            tag + ".ema.eqx.dycore.json"}
    for f in (glob.glob(os.path.join(out_dir, "partial.e*.eqx"))
              + glob.glob(os.path.join(out_dir, "partial.e*.knobs.json"))
              + glob.glob(os.path.join(out_dir, "partial.e*.dycore.json"))):
        if os.path.basename(f) not in keep:
            try:
                os.remove(f)
            except OSError:
                pass


def _read_partial(out_dir, epoch, n_samples, expect_fp, content):
    """``(manifest, params_path, opt_path)`` of a mid-epoch checkpoint that
    continues ``epoch``, or None.  One for another epoch is stale (that epoch
    completed, or never started) and is ignored; one written by a differently
    configured run, or on different samples, is a hard error, as for an epoch
    checkpoint."""
    import json as _json
    import math
    import os

    mp = _partial_manifest_path(out_dir)
    try:
        with open(mp) as fh:
            obj = _json.load(fh)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"resume: {mp} is unreadable ({exc}); it may hold "
                           "this epoch's progress, so it is not skipped. "
                           "Remove it to restart the epoch.") from exc
    if not (isinstance(obj, dict) and obj.get("epoch") == epoch):
        return None
    if not (_manifest_is_valid(obj, expect_keys=expect_fp)
            and obj["fingerprint"] == expect_fp
            and _content_matches(obj, content)):
        raise RuntimeError(
            f"resume: {mp} continues epoch {epoch} but was written by a run "
            "configured differently or on different samples. Start a fresh "
            "output directory, or re-run with the original settings.")
    step, losses, skipped = obj.get("step"), obj.get("losses"), obj.get("skipped")
    pf, of = obj.get("params_file"), obj.get("opt_file")
    if (isinstance(step, bool) or not isinstance(step, int)
            or not 0 < step < n_samples
            or not isinstance(losses, list)
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                       and math.isfinite(x) for x in losses)
            or isinstance(skipped, bool) or not isinstance(skipped, int)
            or skipped < 0
            or len(losses) + skipped != step
            or not (isinstance(pf, str) and isinstance(of, str))
            or os.path.basename(pf) != pf or os.path.basename(of) != of
            or not (os.path.exists(os.path.join(out_dir, pf))
                    and os.path.exists(os.path.join(out_dir, of)))
            or ("ema_file" in obj and not (
                isinstance(obj["ema_file"], str)
                and os.path.basename(obj["ema_file"]) == obj["ema_file"]
                and os.path.exists(os.path.join(out_dir, obj["ema_file"]))))):
        raise RuntimeError(f"resume: {mp} is malformed or its state files "
                           "are missing")
    return obj, os.path.join(out_dir, pf), os.path.join(out_dir, of)


def _manifest_is_valid(obj, expect_keys=None):
    """Whether a checkpoint manifest is one this trainer would resume from.

    Structure only unless ``expect_keys`` is given: ``schema`` an int that is
    not a bool (``True == 1`` in Python), ``frozen`` a list of names, and a
    fingerprint mapping.  With ``expect_keys`` the fingerprint's key set must
    match exactly, which is the check the resume path adds once it knows what
    the current run looks like.
    """
    if not isinstance(obj, dict):
        return False
    schema = obj.get("schema")
    if isinstance(schema, bool) or not isinstance(schema, int):
        return False
    if schema != _MANIFEST_SCHEMA:
        return False
    frozen = obj.get("frozen")
    if not isinstance(frozen, list) or not all(isinstance(x, str) for x in frozen):
        return False
    fp = obj.get("fingerprint")
    if not isinstance(fp, dict):
        return False
    return expect_keys is None or set(fp) == set(expect_keys)


def _read_manifest(path):
    """The parsed manifest, or ``None`` if it is absent, truncated or invalid."""
    import json as _json

    try:
        with open(path) as fh:
            obj = _json.load(fh)
    except (OSError, ValueError):
        return None
    return obj if _manifest_is_valid(obj) else None


def _latest_complete_checkpoint(out_dir):
    """The newest epoch whose parameters, optimizer state AND frozen list all
    exist, or ``None``.

    Walking DOWN rather than refusing on the newest is what keeps a chained run
    alive.  A job killed between the three writes leaves the newest epoch
    incomplete, and older runs wrote parameters only — refusing outright would
    make every resumed link fail while the self-chaining wrapper resubmits it,
    forever.  Stepping back costs one epoch of recompute and always terminates.
    """
    import os
    import re

    if not os.path.isdir(out_dir):
        return None
    try:
        names = os.listdir(out_dir)
    except OSError:
        return None
    epochs = sorted(
        (int(m.group(1)) for m in
         (re.fullmatch(r"epoch_(\d+)\.eqx", f) for f in names)
         if m is not None),
        reverse=True)
    for ep in epochs:
        pp, op, fp = _checkpoint_paths(out_dir, ep)
        if (os.path.exists(pp) and os.path.exists(op)
                and _read_manifest(fp) is not None):
            return ep
    return None


def print_latest_complete_signature(root):
    """Print a change signature for the newest COMPLETE epoch under ``root``.

    The self-chaining job wrapper calls this instead of re-implementing what a
    complete epoch is.  It used to grep the manifest for a substring, which
    counted a truncated file as progress and missed a differently formatted
    one — so the wrapper would chain a link the trainer then refused, and the
    pair looped while reporting a chained run.

    ``root`` and its immediate subdirectories are searched, because a campaign
    gives each family its own directory under one output root.  Prints nothing
    when there is no complete epoch, so an empty signature means "no progress".
    """
    import os

    # Never raises: the caller is a shell that treats an empty answer as "no
    # progress", so an unreadable directory must look like nothing rather than
    # like a crash it would then have to interpret.
    try:
        children = sorted(os.listdir(root)) if os.path.isdir(root) else []
    except OSError:
        return
    best = None
    for d in [root] + [os.path.join(root, x) for x in children]:
        try:
            if not os.path.isdir(d):
                continue
            ep = _latest_complete_checkpoint(d)
            if ep is None:
                continue
            st = os.stat(_checkpoint_paths(d, ep)[2])
        except OSError:
            continue
        path = _checkpoint_paths(d, ep)[2]
        cand = (st.st_mtime_ns, f"{path}:{st.st_mtime_ns}:{st.st_size}")
        if best is None or cand[0] > best[0]:
            best = cand
    # A mid-epoch checkpoint is resumable progress too, or an epoch longer
    # than one link would stop the chain despite saved steps.
    for d in [root] + [os.path.join(root, x) for x in children]:
        path = _partial_manifest_path(d)
        try:
            st = os.stat(path)
        except OSError:
            continue
        cand = (st.st_mtime_ns, f"{path}:{st.st_mtime_ns}:{st.st_size}")
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        # A persisted reachability-probe result IS resumable progress: the
        # next link restores it and skips the ~9 h probe (see
        # _read_probe_freeze). Without this, a link that finished only the
        # probe would trip the wrapper's epoch-0 restart-loop guard and the
        # chain would stop exactly where resuming has the most to save.
        # A partial probe (probe_progress.json, rewritten every scene) counts
        # too, or a link that ends mid-probe would stop the chain.
        for d in [root] + [os.path.join(root, x) for x in children]:
            for path in (_probe_freeze_path(d), _probe_progress_path(d)):
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                cand = (st.st_mtime_ns,
                        f"{path}:{st.st_mtime_ns}:{st.st_size}")
                if best is None or cand[0] > best[0]:
                    best = cand
    if best is not None:
        print(best[1])


# Schema 2, 2026-08-26: the terrain-reconciliation fix changed the CONTENT of
# every ingested sample while leaving the config fingerprint unchanged (the
# ingest transform is code, not YAML) — a schema-1 checkpoint or probe result
# was measured on pre-fix data and must not resume against post-fix samples.
_MANIFEST_SCHEMA = 2


def _cloud_table_identity(cfg, yml):
    """SHA-256 over the RRTMGP cloud-optics tables this run loads, or ``None``
    when it runs no RRTMGP: only ``physics`` mode runs it (``neural_gcm``
    replaces the physics with the network on every core), and a gray smoke run
    loads no tables.

    User decision 2026-11-06 (option 1, after #2395 replaced the tables): the
    tables are data, not config, so swapping them leaves the deck hash
    unchanged while every cloudy radiative flux moves. A resume across such a
    swap must be refused, not continued as if it were the same experiment.
    The paths come from the loader's own resolution (a NetCDF file or a Zarr
    store directory), so the hash covers what the solver reads.
    """
    import hashlib
    from pathlib import Path

    if cfg.mode != "physics" or str(yml.get("radiation", "rrtmgp")) != "rrtmgp":
        return None
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import (
        cloud_table_paths,
    )

    h = hashlib.sha256()
    for path in map(Path, cloud_table_paths(RRTMGPConfig())):
        if path.is_dir() and any(f.is_symlink() and f.is_dir()
                                 for f in path.rglob("*")):
            # rglob does not descend linked directories, so their chunks
            # would go unhashed: refuse rather than fingerprint part of it.
            raise RuntimeError(
                f"RRTMGP cloud table store {path} contains a linked "
                "directory; its content cannot be fingerprinted for resume.")
        files = (sorted(f for f in path.rglob("*") if f.is_file())
                 if path.is_dir() else [path] if path.is_file() else [])
        if not files:
            raise RuntimeError(
                f"RRTMGP cloud table {path} is not a readable file or store; "
                "the run's radiation cannot be fingerprinted for resume.")
        for f in files:
            h.update(str(f.relative_to(path) if path.is_dir() else
                         f.name).encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:32]


def _run_fingerprint(cfg, yml, warmup, roll_steps, n_global_samples, nproc):
    """What the restored optimizer state was built for.

    The Equinox templates only check the SHAPE of the tree, so a resume with a
    different learning rate, optimizer, epoch count, sample set or rank count
    loads happily and then runs the restored Adam moments and step count under
    a schedule they were never part of — a continuation that looks clean and is
    a different experiment.

    The experiment is identified by the CONTENT of the resolved YAML, not by
    its path: editing a value in the same file changes the run while leaving a
    pathname identical, and ``config/x.yaml`` versus ``./config/x.yaml`` is the
    same run under two names.  The resolved warmup and rollout length are
    carried explicitly because they reach the schedule and the loss without
    necessarily changing anything else here.
    """
    import hashlib
    import json as _json

    from legoesm.ml.training import TrainingConfig
    from legoesm.training.scale_build import deck_digest

    # Exactly the defaults ``create_optimizer`` reads, and no more. They are
    # CODE rather than config, and a supported optimizer can hang its whole
    # behaviour on one of them (the muon variants scale learning rate and
    # weight decay by their own fields), so a changed default must not match an
    # old checkpoint. Hashing unrelated fields instead would churn the
    # fingerprint and refuse resumes that are perfectly valid.
    _t = TrainingConfig()
    _defaults = {k: getattr(_t, k) for k in
                 ("weight_decay", "grad_clip_norm", "adamw_lr_scale",
                  "adamw_weight_decay_scale", "muon_lr_scale",
                  "muon_weight_decay_scale")}
    # The muon routing threshold is a module constant rather than a config
    # field, and it decides which parameters muon touches at all.
    try:
        from legoesm.ml import training as _tr

        _defaults["muon_min_dim"] = getattr(_tr, "_MUON_MIN_DIM_DEFAULT", None)
    except Exception:                                   # pragma: no cover
        _defaults["muon_min_dim"] = None
    fp = {
        "optimizer_defaults": hashlib.sha256(
            _json.dumps(_defaults, sort_keys=True).encode()).hexdigest()[:16],
        "config_sha256": deck_digest(yml), "mode": cfg.mode,
        "training_core": cfg.training_core, "n_epochs": int(cfg.n_epochs),
        "lr": float(cfg.lr), "optimizer": str(cfg.optimizer),
        "smoke": bool(cfg.smoke), "warmup_steps": int(warmup),
        "rollout_steps": int(roll_steps),
        "n_global_samples": int(n_global_samples), "nproc": int(nproc),
    }
    # Only when set, so runs written before these knobs still resume.
    if getattr(cfg, "adjoint_steps", 0):
        fp["adjoint_steps"] = int(cfg.adjoint_steps)
    if getattr(cfg, "probe_scenes", None) is not None:
        fp["probe_scenes"] = int(cfg.probe_scenes)
    if getattr(cfg, "init_from", None):
        from legoesm.ml.checkpoint_io import checkpoint_path
        fp["init_from_crc32"] = _file_crc(checkpoint_path(cfg.init_from))
    if getattr(cfg, "first_sample", 0):
        fp["first_sample"] = int(cfg.first_sample)
    # The scored leads are an objective change the deck hash alone can miss
    # (an unchanged legacy multi_step_hours deck now trains all its leads).
    from legoesm.training.scale_build import supervised_leads
    _leads = supervised_leads(yml, cfg.training_core)
    if _leads:
        fp["train_leads_hours"] = list(_leads)
    # Present only for runs that run RRTMGP; a manifest written before this
    # key existed then fails the exact key-set check and is refused, since it
    # cannot show which tables its state was trained with.
    _tables = _cloud_table_identity(cfg, yml)
    if _tables is not None:
        fp["cloud_tables_sha256"] = _tables
    for _k in ("latlon_ah_pressure_surfaces",
               "spectral_t_damping_pressure_surfaces"):
        if yml.get(_k) is True:
            fp[_k] = True
    return fp


def _val_yaml(yml: dict, n_windows: int) -> dict:
    from legoesm.training.scale_build import wb_validation_yaml
    return wb_validation_yaml(yml, n_windows)


def wb_validation_spec(yml):
    from legoesm.training.scale_build import wb_validation_spec as _s
    return _s(yml)


def _device_sample(sample):
    """One host-resident sample, moved to the device for a no-gradient score.

    The training loop does exactly this per step (#1286 fix A keeps the shard
    on the host); the validation pass must not diverge from it, or the two
    losses would not be the same measurement.
    """
    import jax

    return jax.device_put(sample)


def _physical_params(params) -> dict:
    """Every trained parameter in PHYSICAL units, by qualified name.

    Read from the live pytree through each bundle's own constraint transforms,
    so the recorded numbers are the ones the physics saw -- not raw sigmoid
    pre-images that need the bounds to interpret.
    """
    import numpy as np

    out = {}
    params = getattr(params, "core", params)    # WithHead: the arm's own
    for _attr in ("classical", "schemes"):
        _part = getattr(params, _attr, None)
        _as_dict = getattr(_part, "as_dict", None)
        if _as_dict is None:
            continue
        for _k, _v in _as_dict().items():
            _arr = np.asarray(_v)
            out[f"{_attr}.{_k}"] = (float(_arr) if _arr.ndim == 0
                                    else _arr.reshape(-1).tolist())
    if not out:
        _as_dict = getattr(params, "as_dict", None)
        if _as_dict is not None:
            for _k, _v in _as_dict().items():
                _arr = np.asarray(_v)
                out[_k] = (float(_arr) if _arr.ndim == 0
                           else _arr.reshape(-1).tolist())
    return out


def _probe_freeze_path(out_dir):
    import os

    return os.path.join(out_dir, "probe_freeze.json")


def _content_matches(obj, content, rtol=None):
    """True when a saved probe payload was measured on ``content`` -- the
    ``_sample_fingerprint`` of the probed samples and parameters (crc exact,
    every moment to ``rtol`` of the leaf's magnitude sum)."""
    import numpy as np

    rtol = _SAMPLE_AGREE_RTOL if rtol is None else rtol
    try:
        crc = int(obj["content_crc"])
        mom = np.asarray(obj["content_moments"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return False
    if crc != content[0] or mom.shape != content[1].shape:
        return False
    if not mom.size:
        return True
    scale = np.maximum(np.abs(mom[:, 2]), np.finfo(np.float64).tiny)
    return bool(np.max(np.abs(mom - content[1]) / scale[:, None]) <= rtol)


def _content_payload(content):
    return {"content_crc": int(content[0]),
            "content_moments": content[1].tolist()}


def _read_probe_freeze(out_dir, expect_fp, content):
    """The persisted reachability-probe result, or None.

    Honoured only when its fingerprint matches the CURRENT run exactly — the
    frozen set is a measurement on the initial parameters, shard and config,
    so any drift invalidates it the same way it invalidates an optimizer
    state.
    """
    import json as _json

    try:
        with open(_probe_freeze_path(out_dir)) as fh:
            obj = _json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("frozen"), list):
        return None
    if obj.get("schema") != _MANIFEST_SCHEMA:
        return None          # unknown schema fails toward re-probing (GLM)
    if obj.get("fingerprint") != expect_fp:
        return None
    if not all(isinstance(x, str) for x in obj["frozen"]):
        return None
    if not _content_matches(obj, content):
        return None
    return obj["frozen"]


def _probe_progress_path(out_dir):
    import os

    return os.path.join(out_dir, "probe_progress.json")


def _read_probe_progress(out_dir, expect_fp, content):
    """``(n_done, absmax, n_used)`` of a reachability probe a previous link
    did not finish, or None.  Gated on the config fingerprint and on
    ``content`` (see ``_content_matches``): the fingerprint sees only the
    sample count."""
    import json as _json

    try:
        with open(_probe_progress_path(out_dir)) as fh:
            obj = _json.load(fh)
    except (OSError, ValueError):
        return None
    if (not isinstance(obj, dict) or obj.get("schema") != _MANIFEST_SCHEMA
            or obj.get("fingerprint") != expect_fp
            or not _content_matches(obj, content)):
        if isinstance(obj, dict):
            import logging
            logging.getLogger(__name__).warning(
                "reachability probe: %s exists but was measured on "
                "different config or inputs -- probing from scratch",
                _probe_progress_path(out_dir))
        return None
    try:
        return (int(obj["n_done"]), [float(a) for a in obj["absmax"]],
                int(obj["n_used"]))
    except (KeyError, TypeError, ValueError):
        return None


def _atomic_write(path, write_fn, before_replace=None):
    """Write via a temporary file and rename, so a job killed mid-write leaves
    the PREVIOUS checkpoint intact rather than a truncated one that resume
    would happily load.  ``before_replace(tmp)`` runs after a successful
    write, just before the rename, with the temp file's path."""
    import os
    import socket

    # PID alone collides across nodes: two ranks or two jobs on different hosts
    # can share one, and they see the same shared filesystem.
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
    write_fn(tmp)
    if before_replace is not None:
        before_replace(tmp)
    os.replace(tmp, path)


def _uses_reachability_freeze(mode: str) -> bool:
    """Whether ``mode``'s parameters may be frozen on a zero-gradient probe.

    ONLY the scheme-parameter mode.  There, a zero gradient over the whole
    shard is strong evidence that the selected schemes do not read that knob at
    all — usually because it belongs to a scheme or a mode this run does not
    select — and that is a property of the configuration, which training does
    not change.  It is EVIDENCE, not proof: a knob behind a physical gate that
    no scene opens looks identical, which is what the post-training
    re-measurement exists to catch.

    A NEURAL model must never be filtered this way.  ``neural_gcm`` scales its
    output by 0.01 at initialization; a neural weight's zero
    gradient is a property of the CURRENT weights, which the next update
    changes, not of the configuration.  Only a scheme knob can be unreachable
    in a way that training will never fix.
    """
    return mode == "physics"


def _parse_hours(s):
    if not s:
        return ()
    return tuple(int(x) for x in str(s).split(",") if x != "")


def _clamped_warmup(total_steps: int, desired_warmup: int) -> int:
    """Warmup step count safe for ``optax.warmup_cosine_decay_schedule``.

    The schedule builds its cosine phase with ``decay_steps - warmup_steps``
    (``decay_steps`` == ``total_steps`` here), which optax requires to be
    strictly positive.  A tiny run (``--smoke`` gives ``total_steps`` of a few)
    otherwise trips ``cosine_decay_schedule requires positive decay_steps``.

    Honor the configured warmup verbatim whenever it is valid, only capping at
    ``total_steps - 1`` so ``decay_steps >= 1`` (this is the *sole* constraint
    optax imposes — no silent hyperparameter coercion beyond it).  The cap binds
    only when ``desired >= total_steps``, e.g. the degenerate ``total_steps == 1``
    (one epoch over a single local sample) -> warmup 0.  A YAML
    ``warmup_steps: <negative>`` is floored to 0 (no warmup), never passed
    through as a negative to optax.
    """
    return min(max(0, int(desired_warmup)), max(0, total_steps - 1))


def _rank_aware_warmup(desired_warmup: int, nproc: int) -> int:
    """Rank-invariant per-rank warmup from a GLOBAL-schedule ``warmup_steps``.

    ``total_steps`` fed to the cosine schedule is PER-RANK
    (``n_epochs * len(local)`` with ``len(local) == n_global_samples / nproc``),
    but ``warmup_steps`` in the YAML is sized against the GLOBAL schedule
    (``n_epochs * n_global_samples``).  Passed through verbatim it is therefore
    ``nproc`` times too large as a FRACTION of the per-rank schedule — 17% of
    the schedule at 1 rank becomes 69% at 4 ranks and ~100% at 16, where the
    learning rate never leaves warmup and never enters cosine decay (the #1464
    T106 defect, and the same latent bug in the other multi-rank WB configs).

    Dividing by ``nproc`` restores the configured warmup FRACTION at any rank
    count: ``warmup/(n_epochs*len(local)) ≈ warmup_steps/(n_epochs*n_global)``,
    to the NEAREST INTEGER warmup step (``round`` ties-to-even) — e.g. T106 at
    16 ranks resolves ``round(1000/16)=62`` for ``62/360=17.2%`` against an
    intended ``17.36%``, the closest a whole-step warmup can sit.
    Because the shards are balanced (``_sharded_indices`` drops the remainder,
    so every rank has the SAME ``len(local)`` and therefore the same
    ``total_steps``), that fraction is exact and identical on every rank — no
    per-rank schedule divergence.  At a single rank the division is the
    identity, so serial runs are unchanged; only the multi-rank schedule —
    where the bug lives — moves.  The result still passes through
    :func:`_clamped_warmup` for the optax positivity constraint.

    CONVENTION: this holds the warmup FRACTION of the schedule invariant, which
    is the right target under this trainer's FIXED peak LR (it is equivalent to
    holding the number of SAMPLES seen during warmup constant across rank
    count).  It would be the WRONG target under a linear-LR-scaling rule
    (LR ∝ nproc), where warmup should instead be held constant in steps — this
    trainer does not scale LR with rank count.  Note the schedule LENGTH in
    optimizer steps is still ``1/nproc`` (fewer, larger-batch updates over the
    same data): that is the standard large-batch trade, by design, not a bug
    this fixes — runs at different rank counts are not step-for-step equivalent.

    A YAML that intends a literal per-rank warmup can set ``nproc``-scaled
    values, but the global-fraction reading matches every committed WB config
    and the trainer's own ``n_global_samples`` fingerprint.

    ``desired <= 0`` stays 0 (no warmup, as configured).  A positive warmup
    floors at 1 rather than rounding away to 0 at very large rank counts: the
    bug being fixed is warmup SWALLOWING the run, and silently deleting it
    entirely at high ``nproc`` is the same class of surprise in the other
    direction.  The upper bound (``< total_steps``) is left to
    :func:`_clamped_warmup`.
    """
    d = max(0, int(desired_warmup))
    if d == 0:
        return 0
    return max(1, round(d / max(1, int(nproc))))


def _resolve_warmup(desired_warmup: int, total_steps: int, nproc: int) -> int:
    """The warmup the optimizer actually gets: rank-aware, then optax-clamped.

    The single resolution the training loop uses — kept as one named seam so a
    test covers the PRODUCTION path (not just the pieces): reverting the call
    site to the raw YAML ``warmup_steps`` moves this function's output at
    ``nproc > 1`` and fails ``test_resolve_warmup_is_rank_aware_at_the_call_site``.
    """
    return _clamped_warmup(total_steps, _rank_aware_warmup(desired_warmup, nproc))


def _apply_smoke_overrides(cfg: ScaleConfig, yml: dict) -> ScaleConfig:
    """Shrink ``yml`` (in place) + ``cfg`` to a fast single-GPU wiring check.

    A ~minutes pipeline check, per the runbook: a tiny 32x64x8 grid, one epoch,
    and **gray radiation** in place of rrtmgp.  The full rrtmgp k-distribution
    graph's JIT compile alone exceeds a 40-min single-GPU walltime inside the
    differentiable checkpointed rollout (issue #797 item 6); gray flows through
    the identical wiring under test (``compute_radiation_core``'s lat/lon
    flatten, the q_v smoothing gate) but compiles in seconds, so the smoke
    actually completes.  Opt back into the heavy path (to smoke the rrtmgp
    compile itself, with a bumped walltime) via ``smoke_radiation: rrtmgp``.
    """
    yml["n_lat"], yml["n_lon"], yml["nlev"] = 32, 64, 8
    # The spectral core takes its grid from ``spectral.n_max`` and only falls
    # back to n_lat; drop it so the smoke runs the same small grid (T21).
    if "spectral" in yml:
        yml["spectral"] = {k: v for k, v in yml["spectral"].items()
                           if k != "n_max"}
    yml["radiation"] = str(yml.get("smoke_radiation", "gray"))
    return cfg._replace(n_epochs=1)


def build_scale_config_from_args(argv=None) -> ScaleConfig:
    """Parse CLI into a ScaleConfig. Import-light + JAX-free (login-node testable)."""
    p = argparse.ArgumentParser(description="WeatherBench data-parallel scale training")
    p.add_argument("--mode", choices=VALID_MODES, default="neural_gcm")
    p.add_argument("--config", default="config/wb/scale/train_07deg.yaml")
    # The model grid comes from the YAML (n_lat/n_lon/nlev or spectral.n_max),
    # NOT from this flag — a --resolution that silently disagreed with the YAML
    # was the #817 papercut ("--resolution is a no-op on the model grid").
    # Default None = derive from the YAML for logging; an explicit value that
    # mismatches the YAML grid is now a hard error in main() instead of a
    # silent no-op.
    p.add_argument("--resolution", type=float, default=None, dest="resolution_deg",
                   help="Informational check only: must match the YAML grid "
                        "(180/n_lat). To change resolution, edit the YAML.")
    p.add_argument("--training-core", choices=VALID_TRAINING_CORES,
                   default="latlon", dest="training_core",
                   help="latlon = explicit C-grid production core; spectral = "
                        "Gaussian semi-implicit training core (#817 blocker 1: "
                        "bounded adjoint, no pole-cell dt clamp); mpas = Voronoi "
                        "mesh (deck key mpas_level, neural_gcm only).")
    # None = YAML ``n_epochs``, else the historical 40 (same contract as --lr).
    p.add_argument("--epochs", type=int, default=None, dest="n_epochs")
    p.add_argument("--n-days", type=int, default=None, dest="n_days",
                   help="Training-window length [days] per train year (#1047). "
                        "Default None = YAML n_training_days, else 3. More days = "
                        "more samples (the WB arm was data-starved at 3). --smoke "
                        "forces 1.")
    p.add_argument("--multi-step-hours", default="6,12", dest="multi_step_hours")
    # None = take the campaign YAML's ``lr`` / ``optimizer`` (falling back to
    # the historical 3e-4 / adamw).  The CLI default used to be 3e-4 outright,
    # which silently overrode the YAML: the wb_classical_v2 campaign asked for
    # lr 1.5e-3 in its deck and trained at 3e-4 (checkpoint manifest proof).
    p.add_argument("--lr", type=float, default=None,
                   help=f"Peak LR. Default: YAML `lr`, else {_DEFAULT_LR}.")
    p.add_argument("--optimizer", default=None,
                   help="adamw (the only one the gradient-access gate can "
                        "verify). Default: YAML `optimizer`, else "
                        f"{_DEFAULT_OPTIMIZER}.")
    # None = the deck's ``n_val_windows`` (else 0).  The default used to be 0
    # outright, so a deck asking for validation trained unscored whenever the
    # trainer was launched directly (NGCM v9, 2026-11-06).
    p.add_argument("--val-windows", type=int, default=None, dest="n_val_windows",
                   help="Held-out windows (from the deck's eval_years) scored "
                        "WITHOUT gradient after every epoch, so the run has a "
                        "generalisation curve rather than only a training "
                        "one. Default: the deck's n_val_windows (0 = no "
                        "validation pass).")
    p.add_argument("--warmup-steps", type=int, default=None,
                   dest="warmup_steps",
                   help="Global-schedule warmup steps, overriding the deck's "
                        "`warmup_steps`. Lets one campaign arm depart from a "
                        "deck other arms share. Every link of a chained run "
                        "must pass the same value (the resume fingerprint "
                        "covers the schedule).")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--out", default="results/wb_scale", dest="out_dir")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-wb2", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--column-devices", type=int, default=0,
                   dest="column_devices",
                   help="Split each sample's columns over this many GPUs "
                        "(one process per node, all local GPUs visible). "
                        "Every process trains the same single sample per "
                        "step; no MPI data parallelism. 0 (default) = one "
                        "sample per MPI rank, as before.")
    p.add_argument("--adjoint-steps", type=int, default=0, dest="adjoint_steps",
                   help="Differentiate only the LAST n model steps (0 = all). "
                        "The forecast still runs the full horizon against the "
                        "same target; only the gradient window shrinks.")
    p.add_argument("--probe-scenes", type=int, default=None,
                   dest="probe_scenes",
                   help="Scenes the start-of-run reachability probe reads "
                        "(spread evenly over the shard). Default: all.")
    p.add_argument("--checkpoint-every-steps", type=int, default=20,
                   dest="checkpoint_every_steps",
                   help="Save a rolling mid-epoch checkpoint every n steps so "
                        "a walltime kill loses at most n steps (0 = only at "
                        "epoch ends). Single logical trainer only.")
    p.add_argument("--init-from", default=None, dest="init_from",
                   help="Start from the parameters in this checkpoint (names, "
                        "ranges and dycore options are checked) with a new "
                        "optimizer and schedule. Every link of a chained run "
                        "passes it; --resume then restores the run's own state.")
    p.add_argument("--first-sample", type=int, default=0, dest="first_sample",
                   help="Epoch 0 begins at this position of its shuffled order "
                        "and ends with the samples before it, so that a run "
                        "that goes on from another (--init-from) does not see "
                        "the same samples again. Needs the deck's shuffle_seed.")
    p.add_argument("--gate-only", action="store_true", dest="gate_only",
                   help="Run the gradient-access gate on the run's next real "
                        "steps, report, and exit (0 = every trainable "
                        "parameter has access) without training.")
    a = p.parse_args(argv)
    if a.checkpoint_every_steps < 0:
        raise SystemExit("--checkpoint-every-steps must be >= 0, got "
                         f"{a.checkpoint_every_steps}")
    if a.adjoint_steps < 0:
        raise SystemExit(f"--adjoint-steps must be >= 0, got {a.adjoint_steps}")
    if a.adjoint_steps and a.mode == "sfno_full":
        raise SystemExit("--adjoint-steps (truncated adjoint) is not supported "
                         "for --mode sfno_full; drop it and use the default "
                         "full backprop, which recomputes every step "
                         "(checkpointed).")
    if a.probe_scenes is not None and a.probe_scenes < 1:
        raise SystemExit(f"--probe-scenes must be >= 1, got {a.probe_scenes}")
    if a.column_devices < 0:
        raise SystemExit(f"--column-devices must be >= 0, got {a.column_devices}")
    if a.init_from and a.mode == "sfno_full":
        raise SystemExit("--init-from is not supported for --mode sfno_full: its "
                         "normalisation statistics are not in the checkpoint")
    if a.first_sample < 0:
        raise SystemExit(f"--first-sample must be >= 0, got {a.first_sample}")
    # --mode is already restricted by argparse ``choices=VALID_MODES`` (exits 2
    # on an unknown value), so no manual membership guard is needed here.
    if a.n_epochs is not None and a.n_epochs < 1:
        # total_steps = n_epochs * n_local_samples feeds optax's cosine
        # decay_steps, which must be positive; a zero/negative epoch count
        # would make it non-positive.
        raise SystemExit(f"--epochs must be >= 1, got {a.n_epochs}")
    if a.n_days is not None and a.n_days < 1:
        raise SystemExit(f"--n-days must be >= 1, got {a.n_days}")
    return ScaleConfig(
        mode=a.mode, config_path=a.config, resolution_deg=a.resolution_deg,
        n_epochs=a.n_epochs, multi_step_hours=_parse_hours(a.multi_step_hours),
        lr=a.lr, optimizer=a.optimizer, grad_accum=a.grad_accum,
        warmup_steps=a.warmup_steps, n_val_windows=a.n_val_windows,
        out_dir=a.out_dir, resume=a.resume, eval_wb2=a.eval_wb2, smoke=a.smoke,
        training_core=a.training_core, n_days=a.n_days,
        column_devices=a.column_devices,
        adjoint_steps=a.adjoint_steps, probe_scenes=a.probe_scenes,
        checkpoint_every_steps=a.checkpoint_every_steps,
        gate_only=a.gate_only, init_from=a.init_from, first_sample=a.first_sample,
    )


def _yaml_resolution_deg(cfg, yml) -> float:
    """Nominal grid spacing [deg] of the deck: 180/n_lat,
    sqrt(4 pi / nCells) on MPAS."""
    if getattr(cfg, "training_core", "latlon") == "mpas":
        # nominal: sqrt(mean cell area) on the unit sphere, nCells =
        # 10*4**L + 2 (not the minimum edge spacing; voted 3-0)
        from legoesm.training.scale_build import wb_mpas_level
        n_cells = 10 * 4 ** wb_mpas_level(yml) + 2
        import math
        return math.degrees(math.sqrt(4.0 * math.pi / n_cells))
    return 180.0 / float(yml["n_lat"])


def _check_resolution_matches_yaml(cfg: ScaleConfig, yml: dict) -> float:
    """Resolve the run's resolution [deg] from the YAML grid; reject a
    mismatched explicit ``--resolution`` (the #817 no-op papercut).

    The model grid is built from ``yml["n_lat"]/["n_lon"]`` (lat-lon core) or
    ``yml["spectral"]["n_max"]`` (spectral core); ``--resolution`` never fed it.
    ``None`` (the default) derives 180/n_lat for logging.  An explicit value
    that disagrees by more than 5% is a HARD error — the old behaviour trained
    at the YAML grid while logging the flag's value.
    """
    derived = _yaml_resolution_deg(cfg, yml)
    if cfg.resolution_deg is None:
        return derived
    if abs(cfg.resolution_deg - derived) > 0.05 * derived:
        raise SystemExit(
            f"--resolution {cfg.resolution_deg:g} deg does not match the YAML "
            f"grid ({derived:.3g} deg). The grid comes from the YAML; edit "
            f"n_lat/n_lon (and nlev) there "
            f"instead of passing --resolution.")
    return cfg.resolution_deg


def _xla_rank_device_ids(environ) -> list[int]:
    """The one GPU of a rank whose gradient mean is an XLA collective.

    NCCL needs every process of a node to see ALL of the node's GPUs: under a
    per-task binding (``--gpu-bind=map_gpu``, one visible GPU each) it fails
    with ``Cuda failure 101 'invalid device ordinal'`` (job 28900184).  So the
    launcher leaves the GPUs unbound and each rank takes the one at its
    node-local task index.  No visible-GPU list (CPU runs): ``[0]``.
    """
    visible = [v for v in environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
               if v.strip()]
    if not visible:
        return [0]
    local = int(environ["SLURM_LOCALID"])
    if local >= len(visible):
        raise SystemExit(
            f"sfno_full averages the gradient on the GPUs (NCCL), which needs "
            f"every rank to see all GPUs of its node: node-local task {local} "
            f"sees only CUDA_VISIBLE_DEVICES={','.join(visible)}. Launch one "
            f"task per GPU with srun --gpu-bind=none (scripts/cluster/levante/"
            f"train_wb.slurm does for multi-rank WB_MODE=sfno_full).")
    return [local]


def _init_distributed(n_devices: int, local_device_ids=None) -> None:
    """Join every process of the job; call BEFORE anything imports legoesm or
    touches a JAX backend (both can initialise XLA).

    One process per node: JAX's SLURM auto-detection would otherwise give each
    process ONE local GPU.  ``local_device_ids`` overrides the default
    first-``n_devices // n_proc`` GPUs of each process.
    """
    import os

    import jax

    n_proc = int(os.environ.get("SLURM_NTASKS", "1"))
    if n_devices % n_proc:
        raise SystemExit(f"--column-devices {n_devices} is not a multiple of "
                         f"the {n_proc} processes")
    if n_proc > 1:
        jax.distributed.initialize(
            local_device_ids=list(range(n_devices // n_proc))
            if local_device_ids is None else local_device_ids)


def _init_column_mesh(n_devices: int):
    """The ``n_devices`` column mesh over every process's GPUs (after
    :func:`_init_distributed`)."""
    import jax
    from legoesm.parallel.column_shard import create_column_mesh

    if jax.device_count() != n_devices:
        raise SystemExit(f"--column-devices {n_devices} but JAX sees "
                         f"{jax.device_count()} devices over "
                         f"{jax.process_count()} processes")
    return create_column_mesh(n_devices)


def _column_placers(mesh, n_lat: int, ncol: int):
    """``(place_sample, place_replicated, replicate_in_trace)`` for ``mesh``.

    Sample leaves whose leading axis is latitude or column are split over the
    mesh; everything else, and every parameter, is replicated.
    """
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from legoesm.parallel.mesh import multiprocess_safe_device_put

    rep = NamedSharding(mesh, P())

    def _spec(x):
        shape = np.shape(x)
        if shape and shape[0] in (n_lat, ncol):
            return NamedSharding(mesh, P("col", *((None,) * (len(shape) - 1))))
        return rep

    def place_sample(tree):
        return jax.tree.map(lambda x: multiprocess_safe_device_put(x, _spec(x)),
                            tree)

    def place_replicated(tree):
        return jax.tree.map(
            lambda x: multiprocess_safe_device_put(x, rep)
            if isinstance(x, (jax.Array, np.ndarray)) else x, tree)

    def replicate_in_trace(tree):
        # The transpose of a sharding constraint applies it to the cotangent,
        # so this also makes the GRADIENT come out replicated.
        return jax.tree.map(
            lambda x: jax.lax.with_sharding_constraint(x, rep)
            if isinstance(x, jax.Array) else x, tree)

    return place_sample, place_replicated, replicate_in_trace


# Each process builds its own copy of the ERA5 samples (regridded on its own
# GPU); job 27738351 showed the copies are not bit-identical. Bound for the
# per-leaf relative difference, owner-approved 2026-09-28 (measured value is
# logged on every run).
_SAMPLE_AGREE_RTOL = 1e-9


def _file_crc(path) -> int:
    import zlib
    with open(path, "rb") as fh:
        return zlib.crc32(fh.read())


def _crc_names(names) -> int:
    import zlib
    return zlib.crc32(",".join(sorted(names)).encode())


class _Chained:
    """``len`` + iteration over two sequences without copying either."""

    def __init__(self, a, b):
        self._a, self._b = a, b

    def __len__(self):
        return len(self._a) + len(self._b)

    def __iter__(self):
        yield from self._a
        yield from self._b


def _windows_per_update(yml, column_devices):
    """The deck's ``batch_windows`` (default 1)."""
    k = _yml_int(yml, "batch_windows", 1)
    if k < 1 or (k > 1 and column_devices):
        raise SystemExit(f"batch_windows={k} must be >= 1, and 1 with "
                         "--column-devices (one window over several GPUs)")
    return k


class _Batches:
    """``samples`` in batches of ``k`` windows, stacked when read.  Batch ``i`` of
    ``n`` holds the windows ``i, i + n, i + 2n, ...``, far apart in time; the last
    ``len(samples) % k`` windows are left out."""

    def __init__(self, samples, k):
        self._samples, self._k, self._n = samples, k, len(samples) // k
        if not self._n:
            raise SystemExit(f"batch_windows={k} exceeds the {len(samples)} "
                             "windows of this process")

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        import jax
        import numpy as np
        if not 0 <= i < self._n:
            raise IndexError(i)
        return jax.tree.map(lambda *x: np.stack(x), *(
            self._samples[i + m * self._n] for m in range(self._k)))


def _mean_over_windows(loss_fn, k):
    """``loss_fn(params, window)`` -> its mean over a batch of ``k`` windows."""
    if k == 1:
        return loss_fn
    import jax
    return lambda params, batch: jax.vmap(lambda s: loss_fn(params, s))(batch).mean()


def _sample_fingerprint(samples):
    """``(structure_crc, moments)`` of a host sample list.

    ``structure_crc`` covers count, tree structure, leaf shapes and dtypes and
    must match exactly.  ``moments`` holds, per leaf, the sum, a
    position-weighted sum (so a reordering shows), the sum of magnitudes
    (the scale the others are compared against) and a second, quadratically
    weighted sum.  It is a tolerant sketch, not a hash: last-bit regridding
    differences between nodes rule out exact hashing, and contrived inputs
    can still match every moment.
    """
    import zlib

    import jax
    import numpy as np

    if isinstance(samples, _Chained):
        (h1, m1), (h2, m2) = (_sample_fingerprint(samples._a),
                              _sample_fingerprint(samples._b))
        return zlib.crc32(str(h2).encode(), h1), np.concatenate([m1, m2])
    key = getattr(samples, "content_key", None)
    if key is not None:
        # A state-cache-backed list: identified by its store and indices
        # (scale_build._state_cached_samples) plus the content sketch of its
        # first and last samples only, which catches a change in any input
        # mixed into every sample at read time (aerosol, flux climatology)
        # without reading every record.  (Voted 3-0: Claude, GLM, codex.)
        h, m = _sample_fingerprint([samples[0], samples[len(samples) - 1]])
        return zlib.crc32(repr(key).encode(), h), m

    h = zlib.crc32(str(len(samples)).encode())
    moments = []
    for i, s in enumerate(samples):
        leaves, treedef = jax.tree.flatten(s)
        h = zlib.crc32(f"{i}:{treedef}".encode(), h)
        for x in leaves:
            a = np.asarray(x)
            h = zlib.crc32(f"{a.shape}:{a.dtype}".encode(), h)
            f = a.astype(np.float64).ravel()
            w = np.arange(1, f.size + 1, dtype=np.float64) / max(f.size, 1)
            moments.append((f.sum(), (f * w).sum(), np.abs(f).sum(),
                            (f * w * w).sum()))
    return h, np.asarray(moments, dtype=np.float64).reshape(-1, 4)


def _assert_samples_agree(samples, what: str, rtol: float) -> float:
    """Every process must hold the same samples, to ``rtol`` of each leaf's
    magnitude sum; returns the largest relative difference seen.  Raises on
    every process on disagreement."""
    import jax
    import numpy as np

    crc, mom = _sample_fingerprint(samples)
    if jax.process_count() == 1:
        return 0.0
    from jax.experimental import multihost_utils
    _assert_processes_agree([crc], f"{what} structure")
    g = np.asarray(multihost_utils.process_allgather(mom))   # (P, n, 3)
    scale = np.maximum(np.abs(g[0][:, 2]), np.finfo(np.float64).tiny)
    rel = float(np.max(np.abs(g[:, :, :2] - g[0][None, :, :2])
                       / scale[None, :, None])) if g.size else 0.0
    if not rel <= rtol:
        raise AssertionError(
            f"column-sharded processes hold different {what}: largest "
            f"relative difference {rel:.3g} > {rtol:g}")
    return rel


def _assert_processes_agree(values, what: str) -> None:
    """Raise on EVERY process if the processes hold different ``values``."""
    import jax
    import numpy as np

    if jax.process_count() > 1:
        from jax.experimental import multihost_utils
        multihost_utils.assert_equal(
            np.asarray(values, dtype=np.int64),
            f"column-sharded processes disagree on the {what}")


def _grad_reduce_for(mode: str, nproc: int) -> str:
    """How the data-parallel gradient mean runs: ``"xla"`` (on the GPUs,
    NCCL) for multi-rank ``sfno_full`` (user decision 2026-11-10), else
    ``"mpi"`` (host-staged mpi4jax)."""
    return "xla" if mode == "sfno_full" and nproc > 1 else "mpi"


def _mpi_rank_size():
    """(rank, num_processes) — shared impl in legoesm.training.data_parallel
    (one copy for both this driver and the AIMIP chunked DP loop)."""
    from legoesm.training.data_parallel import mpi_rank_size
    return mpi_rank_size()



def main(argv=None):
    """Entry point, wrapped so that under a MULTI-rank job a rank which dies
    anywhere (data load, the reachability probe, the training loop) MPI_Aborts
    the whole job instead of leaving its peers blocked forever in the next
    collective (#985).  Transparent at a single rank."""
    import sys

    # The job wrapper asks THIS script what a complete epoch is, rather than
    # re-implementing the answer in shell. Handled before anything heavy is
    # imported: it runs once per link, on a login-class shell.
    args = list(sys.argv[1:] if argv is None else argv)
    # FIRST argument only: scanning the whole list let any OTHER option's VALUE
    # select the query mode, so a job wrapper whose CONFIG/OUT happened to hold
    # this token printed a signature and exited 0 having trained nothing.
    if args[:1] == ["--print-latest-complete"]:
        if len(args) < 2:
            print("--print-latest-complete needs a directory", file=sys.stderr)
            raise SystemExit(2)
        print_latest_complete_signature(args[1])
        return 0

    # The training package's import initialises XLA, so the processes must
    # join before it (job 27736774 died on exactly this).
    _cfg0 = build_scale_config_from_args(argv)
    _cols = _cfg0.column_devices
    _ntasks = int(_os.environ.get("SLURM_NTASKS", "1"))
    if _cols:
        _init_distributed(_cols)
    elif _cfg0.mode == "sfno_full" and _ntasks > 1:
        # One process per rank, each owning its one GPU, joined so the
        # gradient mean can run as an XLA collective (NCCL).  Decided on the
        # MPI world size, the source _main's rank count comes from: a plain
        # `python` in a multi-task allocation is ONE rank and must not wait
        # for peers.  JAX takes each process's id from SLURM, so every rank
        # must be its own srun task (an mpirun inside the allocation is not);
        # agreed collectively, else nobody joins and _main's check refuses
        # the run.
        from mpi4py import MPI
        _w = MPI.COMM_WORLD
        _n = _w.Get_size()
        _ok = (_n == _ntasks and _grad_reduce_for(_cfg0.mode, _n) == "xla"
               and _os.environ.get("SLURM_PROCID") == str(_w.Get_rank()))
        if all(_w.allgather(_ok)):
            _init_distributed(_n, _xla_rank_device_ids(_os.environ))
    from legoesm.training.data_parallel import mpi_abort_on_uncaught
    return mpi_abort_on_uncaught(_main)(argv)


def _epoch_order_from(seed, n, first=0):
    """``epoch -> order of its n samples`` (deck ``shuffle_seed``), or None = the
    stored order: a pure function of the epoch, so every process and every
    mid-epoch resume draws the same one.  Epoch 0 begins at position ``first``."""
    import numpy as np

    from legoesm.training.data_parallel import epoch_permutation

    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise SystemExit(f"shuffle_seed must be an integer, got {seed!r}")
    if first and (seed is None or first >= n):
        raise SystemExit(f"--first-sample {first} needs the deck's shuffle_seed and "
                         f"more than {first} samples (seed {seed}, {n} samples)")
    if seed is None:
        return None
    return lambda e: np.roll(epoch_permutation(seed, e, n), 0 if e else -first)


def _yml_int(yml, key, default):
    """Integer YAML value; bools and non-integral numerics are hard errors
    rather than silent truncation (``n_epochs: 1.9`` used to train ONE epoch).
    """
    v = _yml_or(yml, key, default)
    if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()) \
            or not isinstance(v, (int, float)):
        raise SystemExit(f"YAML {key}={v!r} is not an integer")
    return int(v)


def _yml_or(yml, key, default):
    """YAML value unless the key is absent OR present-but-null.  An explicit
    ``lr:`` with no value parses as None, and ``float(None)``/``str(None)``
    would crash or produce the string "None" (GLM diff review)."""
    v = yml.get(key)
    return default if v is None else v


def _resolve_training_keys(cfg, yml):
    """Resolve lr/optimizer from CLI-else-YAML and read the optimizer keys the
    YAML owns.  Returns ``(cfg, weight_decay, grad_clip_norm)`` where the two
    floats are ``None`` when the YAML is silent (caller substitutes
    ``TrainingConfig`` defaults, which live behind a JAX import).

    Every campaign YAML carries ``lr``/``optimizer``/``weight_decay``/
    ``grad_clip_norm``/``grad_accum``; until 2026-08-23 only ``warmup_steps``
    was actually read, so a deck could change its schedule and the run would
    silently keep the CLI defaults.  ``grad_accum`` has no implementation in
    this trainer, so any resolved value other than 1 is a hard error rather
    than a silently-ignored knob.
    """
    n_epochs = cfg.n_epochs if cfg.n_epochs is not None \
        else _yml_int(yml, "n_epochs", _DEFAULT_N_EPOCHS)
    if n_epochs < 1:
        raise SystemExit(f"n_epochs must be >= 1, got {n_epochs}")
    n_val = (cfg.n_val_windows if cfg.n_val_windows is not None
             else _yml_int(yml, "n_val_windows", 0))
    if n_val < 0:
        raise SystemExit(f"n_val_windows must be >= 0, got {n_val}")
    cfg = cfg._replace(
        n_val_windows=n_val,
        lr=float(_yml_or(yml, "lr", _DEFAULT_LR)) if cfg.lr is None else cfg.lr,
        optimizer=(str(_yml_or(yml, "optimizer", _DEFAULT_OPTIMIZER))
                   if cfg.optimizer is None else cfg.optimizer),
        n_epochs=n_epochs,
    )
    # BOTH sources hard-error on != 1: gradient accumulation has no
    # implementation here, and it used to be a silent no-op from either side
    # (every prior run with the flag had a smaller effective batch than its
    # owner believed).
    for src, accum in (("--grad-accum", int(cfg.grad_accum)),
                       ("YAML grad_accum", _yml_int(yml, "grad_accum", 1))):
        if accum != 1:
            raise SystemExit(
                f"{src}={accum} requested but gradient accumulation is not "
                "implemented in train_weatherbench_scale; remove it or "
                "implement it (a silently-ignored optimizer knob is how the "
                "v2 campaign trained at the wrong learning rate).")
    wd = _yml_or(yml, "weight_decay", None)
    clip = _yml_or(yml, "grad_clip_norm", None)
    return (cfg, None if wd is None else float(wd),
            None if clip is None else float(clip))


def _main(argv=None):
    cfg = build_scale_config_from_args(argv)

    # Heavy imports here so --help / the CLI test stay JAX-free.
    import logging
    import pathlib

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import yaml
    from legoesm.ml.training import TrainingConfig, create_optimizer
    from legoesm.training.data_parallel import mpi_data_parallel_training_loop

    column_mesh = None
    if cfg.column_devices:
        column_mesh = _init_column_mesh(cfg.column_devices)
        # One logical trainer: every process loads the SAME samples and the
        # SPMD program already returns the global gradient.
        rank, nproc = jax.process_index(), 1
    else:
        rank, nproc = _mpi_rank_size()
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING)
    log = logging.getLogger("wb_scale")
    grad_reduce = _grad_reduce_for(cfg.mode, nproc)
    if grad_reduce == "xla":
        from legoesm.training.data_parallel import check_xla_grad_reduce
        check_xla_grad_reduce(nproc)
    log.info("gradient mean over %d ranks: %s", nproc, grad_reduce)

    yml = yaml.safe_load(open(cfg.config_path))
    from legoesm.training.scale_build import validate_wb_campaign_yaml
    validate_wb_campaign_yaml(yml)
    cfg, _wd, _clip = _resolve_training_keys(cfg, yml)
    _val_ranks = 0
    if cfg.gate_only and int(cfg.n_val_windows or 0) > 0:
        # Voted 2026-11-09 (me, codex; GLM preferred loading them): the gate
        # never scores, so it neither loads the held-out windows nor checks
        # their scoring ranks -- a 1-rank gate of a deck that scores on 8 must
        # not need a --val-windows 0 workaround. The real launch still checks.
        log.info("--gate-only: validation skipped (%d windows; the gate never "
                 "scores them)", int(cfg.n_val_windows))
        cfg = cfg._replace(n_val_windows=0)
    if int(cfg.n_val_windows or 0) > 0:
        # Preflight: fail before the model, optics and training data are built
        # (the loader re-checks on the windows it actually builds).
        from legoesm.training.scale_build import validation_scoring_ranks
        _val_ranks = validation_scoring_ranks(yml, int(cfg.n_val_windows), nproc)
        log.info("validation: %d windows scored on %d of %d ranks (%d each); "
                 "the other ranks are idle while scoring",
                 int(cfg.n_val_windows), _val_ranks, nproc,
                 int(cfg.n_val_windows) // _val_ranks)
    _t_defaults = TrainingConfig()
    weight_decay = _t_defaults.weight_decay if _wd is None else _wd
    grad_clip_norm = _t_defaults.grad_clip_norm if _clip is None else _clip
    _per_part = _yml_or(yml, "grad_clip_per_part", _t_defaults.grad_clip_per_part)
    if not isinstance(_per_part, bool):
        raise SystemExit(f"grad_clip_per_part must be true or false, got {_per_part!r}")
    if cfg.smoke:  # tiny, gray-radiation single-GPU wiring check (see helper)
        cfg = _apply_smoke_overrides(cfg, yml)
    # Logged AFTER the smoke override so n_epochs is what the run executes.
    if _wd is not None and cfg.optimizer in ("adam", "muon"):
        # TrainingConfig documents decay as ignored for adam; plain muon
        # applies it only through its (default-zero) scale fields.
        log.warning("YAML weight_decay=%g with optimizer=%s is partially or "
                    "fully inert (see TrainingConfig)", _wd, cfg.optimizer)
    log.info("training keys resolved: lr=%g optimizer=%s n_epochs=%d "
             "weight_decay=%g grad_clip_norm=%g%s "
             "(CLI overrides YAML; YAML overrides defaults)",
             cfg.lr, cfg.optimizer, cfg.n_epochs, weight_decay, grad_clip_norm,
             " for each part of the model" if _per_part else "")
    from legoesm.training.inert_params import GATE_OPTIMIZERS
    if cfg.optimizer not in GATE_OPTIMIZERS:
        raise SystemExit(f"optimizer {cfg.optimizer!r}: the gradient-access gate "
                         f"every run passes verifies {GATE_OPTIMIZERS} only")
    # Resolution comes FROM the YAML grid; an explicit mismatched --resolution
    # is a hard error, not a silent no-op (#817 papercut). Under --smoke the
    # lat-lon grid is forced to 32x64, so the derived value is used verbatim.
    res_deg = (_yaml_resolution_deg(cfg, yml) if cfg.smoke
               else _check_resolution_matches_yaml(cfg, yml))
    log.info("WB scale train: mode=%s core=%s res=%.2fdeg ranks=%d",
             cfg.mode, cfg.training_core, res_deg, nproc)

    # --- build grid / sigma / physics pipeline / model / mode loss_fn ---
    #  (reuses the same package builders run_aimip_latlon uses; the mode differs
    #   only in the make_run_seg factory, per training_driver._build_train_step)
    from legoesm.training.scale_build import build_mode_components  # thin adapter (below)
    model, grid, sigma, params, make_run_seg, loss_config, dt = build_mode_components(
        cfg, yml, column_mesh=column_mesh)
    # Dycore options of this run, recorded beside every params checkpoint and
    # checked before any checkpoint is loaded (a legacy checkpoint = all off).
    from legoesm.ml.checkpoint_io import (
        load_checked, load_checkpoint_or_fail, write_dycore_record,
    )
    from legoesm.training.campaign_driver import pressure_surface_flags
    _dyo = pressure_surface_flags(yml, cfg.training_core,
                                  where="WB campaign YAML")
    if cfg.init_from:
        params = load_checked(
            cfg.init_from, _dyo, lambda: load_checkpoint_or_fail(
                cfg.init_from, params, what="--init-from"), what="--init-from")
        log.info("parameters start from %s, with a new optimizer", cfg.init_from)
    from legoesm.training.column_units import column_units, natural_units, to_model
    _units = column_units(yml, params) if cfg.mode == "neural_gcm" else None
    if _units is not None and not cfg.init_from:
        params = to_model(params, _units)     # a new network is random in them
    place_sample, place_rep, _in_trace_rep = True, None, None
    if column_mesh is not None:
        _n_lat, _n_lon = int(grid.n_lat), int(grid.n_lon)
        if _n_lat % cfg.column_devices:
            raise SystemExit(f"n_lat={_n_lat} is not divisible by "
                             f"--column-devices {cfg.column_devices}")
        place_sample, place_rep, _in_trace_rep = _column_placers(
            column_mesh, _n_lat, _n_lat * _n_lon)
        log.info("column sharding: %d devices over %d processes",
                 cfg.column_devices, jax.process_count())

    # Warm the RRTMGP optics-table cache with a CONCRETE build, before anything
    # traced runs.  RRTMGP reads its NetCDF gas-optics tables on first use and
    # stashes them in a module-level cache keyed on static file paths and gas
    # concentrations.  The classical arm constructs that stack inside
    # ``make_run_seg``, which ``loss_fn`` below reaches under
    # ``eqx.filter_jit(jax.value_and_grad(...))`` (data_parallel.py) — and
    # inside a trace ``jnp.array(<numpy table>)`` is a tracer, so the loader's
    # own ``np.asarray`` on it dies with TracerArrayConversionError (job
    # 26905933, after the 6-minute ERA5 load; reproduced standalone on JAX
    # 0.10.0).  One concrete call here fills the cache — its key holds only
    # static paths/flags, never a trained leaf, so the in-trace build hits it
    # and skips the load.  It is also where a broken physics config now fails,
    # seconds in rather than minutes.  ``neural_gcm`` builds a cheap
    # closure here and are unaffected.  Mirrors the warm-up the AIMIP trainer
    # runs before its train step (``neural_gcm_spectral.main``).
    # Single-rank by construction in this campaign (ranks=1); at >1 rank every
    # rank reads its own copy of the tables, because the cache is per-process.
    # ``RRTMGP.preload_mpi`` (rank 0 reads + broadcasts) would avoid that, but
    # it needs the arm's RRTMGPConfig, which is built inside the physics factory
    # and not exposed here — wire it through if WB ever trains multi-rank.
    make_run_seg(params)

    # --- ERA5 IC/target/forcing samples, sharded across ranks ---
    # #1286: the loader builds ONLY this rank's contiguous shard (fix B — never
    # the full global list) and keeps it HOST-resident (fix A — the training
    # loop device_puts one sample at a time).  The rank's slice is byte-for-byte
    # the old ``shard_samples(build_all(), rank, nproc)`` partition, so gradient
    # semantics are unchanged; we no longer materialize the global GPU-resident
    # set that OOM'd at T106.
    from legoesm.training.scale_build import load_era5_samples
    local = load_era5_samples(cfg, yml, grid, sigma,
                              rank=rank, nproc=nproc, host_resident=True)
    if nproc > 1 and len(local) == 0:
        raise RuntimeError(
            f"rank {rank}: empty local shard (ranks={nproc} > global samples); "
            "reduce ranks or add training data")
    log.info("ERA5 samples: %d local/rank (host-resident, sharded-at-build)",
             len(local))
    # Several windows per process and update, computed side by side: one window
    # leaves a GPU idle most of the time (many small kernels).
    _k_win, _windows = _windows_per_update(yml, cfg.column_devices), local
    if _k_win > 1:
        local = _Batches(local, _k_win)
        log.info("%d windows per process and update: %d updates per epoch",
                 _k_win, len(local))
    _epoch_order = _epoch_order_from(yml.get("shuffle_seed"), len(local),
                                     cfg.first_sample)

    # --- data-parallel loss over Equinox array-leaves ---
    from legoesm.training.losses import combined_loss, combined_loss_terms
    from legoesm.training.scale_build import rollout_hours
    sigma_full = jnp.asarray(sigma.sigma_full)

    # The rollout horizon MUST match the target's lead time: load_era5_samples
    # pairs each IC with the state rollout_hours later (the first
    # multi_step_hours lead, default 6 h).  A fixed 24 h single_day_rollout here
    # would score a 24 h forecast against a 6 h target.
    from legoesm.training.scale_build import (
        check_leads_on_model_step, supervised_leads)
    check_leads_on_model_step(
        supervised_leads(yml, cfg.training_core) or (rollout_hours(cfg, yml),),
        dt)
    roll_steps = int(rollout_hours(cfg, yml) * 3600.0 / dt)
    # MEMORY PROBE ONLY: override the scan trip count so the compiled gradient
    # can be measured at several rollout lengths with EVERY other thing --
    # shapes, physics, dt, loss -- held identical. The only difference between
    # arms is how many times the remat'd step is scanned, which is exactly the
    # variable that separates "the unrolled rollout holds the memory" from
    # "one step's physics does". Never set in a training run; the forecast it
    # produces would no longer match the target's lead.
    if _os.environ.get("LEGOESM_WB_ROLL_STEPS"):
        roll_steps = int(_os.environ["LEGOESM_WB_ROLL_STEPS"])
        print(f"MEMPROBE roll_steps OVERRIDDEN to {roll_steps}", flush=True)

    if cfg.adjoint_steps:
        if cfg.training_core != "spectral":
            raise SystemExit("--adjoint-steps needs --training-core spectral")
        if cfg.adjoint_steps > roll_steps:
            raise SystemExit(f"--adjoint-steps {cfg.adjoint_steps} exceeds the "
                             f"{roll_steps}-step rollout")
        # User 2026-11-06: radiation must always be differentiated.  It is
        # refreshed every rad_update_interval_steps and cached between, and
        # the adjoint cut detaches the cache, so a window shorter than the
        # interval can hold no radiation refresh at all (the 1-step CAM6
        # adjoint left every radiation-only knob with an exactly-zero
        # gradient).  A window of >= interval steps always holds one.
        if cfg.mode == "physics":
            _ri = int((yml.get("classical") or {}).get(
                "rad_update_interval_steps", 6))
            if cfg.adjoint_steps < _ri:
                raise SystemExit(
                    f"--adjoint-steps {cfg.adjoint_steps} is shorter than the "
                    f"radiation interval ({_ri} steps): the differentiated "
                    "window would contain no radiation refresh. Use >= "
                    f"{_ri} (or 0 = the whole rollout).")
        log.info("truncated adjoint: forecasting %d steps, differentiating the "
                 "last %d; target and scored objective unchanged. The "
                 "gradient-access gate sees the SAME windowed gradient: a leaf "
                 "reachable only before the window aborts the run.",
                 roll_steps, cfg.adjoint_steps)

    from legoesm.training.scale_build import (
        curriculum_n_segs,
        multi_lead_loss,
        supervised_leads,
        wb_needs_surface_targets,
    )
    _leads = supervised_leads(yml, cfg.training_core)
    if wb_needs_surface_targets(yml) and not _leads:
        raise SystemExit("the near-surface loss (w_t2m/u10/v10/mslp) needs "
                         "loss.train_leads_hours: it is scored per lead.")
    if _leads and roll_steps * dt != _leads[0] * 3600.0:
        raise SystemExit(f"rollout horizon {roll_steps * dt / 3600.0} h != the "
                         f"first train_leads_hours lead {_leads[0]} h "
                         "(--multi-step-hours sets the first).")
    if _leads and cfg.training_core != "spectral":
        raise SystemExit("loss.train_leads_hours needs --training-core spectral")
    # Stage k of the lead curriculum trains on the first _curriculum[k] leads.
    _curriculum = curriculum_n_segs(yml, _leads, cfg.n_epochs) if _leads else (None,)
    from legoesm.training.scale_build import wb_lead_weights
    _lead_w = wb_lead_weights(yml, _leads) if _leads else None
    if not _leads and (yml.get("loss") or {}).get("lead_weighting", "equal") != "equal":
        raise SystemExit("loss.lead_weighting weights loss.train_leads_hours; "
                         "this deck scores a single lead.")
    _diagnose = None
    if _leads:
        import pathlib as _pl
        import sys as _sys_m
        _sys_root = str(_pl.Path(__file__).resolve().parents[2])
        if _sys_root not in _sys_m.path:
            _sys_m.path.insert(0, _sys_root)
        from evaluations.wb_forecast import diagnose_headline_fields as _diagnose

    def _loss(trainable, sample, terms=False, n_segs=None):
        if _in_trace_rep is not None:
            trainable = _in_trace_rep(trainable)
        ic, target, forcing = sample
        if _leads:
            from legoesm.training.scale_build import lead_diagnose_fn
            _diag = lead_diagnose_fn(_diagnose, trainable, forcing,
                                     roll_steps * dt)
            return multi_lead_loss(
                make_run_seg(trainable), ic, target, forcing,
                n_segs=n_segs or _curriculum[0], seg_steps=roll_steps, sigma_full=sigma_full,
                grid=grid, sigma=sigma, loss_config=loss_config,
                diagnose_fn=_diag, adjoint_steps=cfg.adjoint_steps or 0,
                terms=terms, lead_segs=tuple(h // _leads[0] for h in _leads),
                lead_weights=_lead_w)
        # Only the spectral segment takes the kwarg (checked above).
        _kw = {"adjoint_steps": cfg.adjoint_steps} if cfg.adjoint_steps else {}
        pred = make_run_seg(trainable).raw(ic, roll_steps, forcing, **_kw)
        if terms:
            return combined_loss_terms(pred, target, sigma_full, grid=grid,
                                       config=loss_config)
        return combined_loss(pred, target, sigma_full, grid=grid, config=loss_config)

    # Sized here rather than next to the optimizer because the resume check
    # below fingerprints the schedule: a run that changed its warmup or its
    # step count must not silently continue on restored Adam moments.
    total_steps = cfg.n_epochs * max(len(local), 1)
    # Make the YAML warmup RANK-AWARE before clamping: warmup_steps is sized
    # against the global schedule but total_steps is per-rank, so a literal
    # count balloons to ~nproc x its intended fraction (see
    # ``_rank_aware_warmup``; identity at nproc==1).  Then clamp safely below
    # total_steps (``_clamped_warmup``): the cosine schedule needs
    # decay_steps > 0, which the tiny --smoke run otherwise violates.
    warmup = _resolve_warmup(
        cfg.warmup_steps if cfg.warmup_steps is not None
        else yml.get("warmup_steps", TrainingConfig().warmup_steps),
        total_steps, nproc * _k_win)

    # --- resume from the last completed epoch --------------------------------
    # Restored BEFORE the freeze, and the frozen set is restored WITH the
    # parameters rather than re-measured, so that a resume changes WALLTIME and
    # nothing else. Re-probing would make the trainable set a function of where
    # the scheduler happened to kill the job: a chained run would then diverge
    # from an uninterrupted one, and two chains killed at different points
    # would diverge from each other. (It also keeps the set matched to the
    # optimizer state that was built for it, and skips the probe's cost.)
    import json

    # Probe results are measurements on these exact samples and initial
    # parameters; saved ones are honoured only if these still match.
    # A sized, lazy view: list(local) would load every streamed sample at once.
    _probe_content = _sample_fingerprint(_Chained(_windows, [jax.device_get(
        jax.tree.leaves(eqx.filter(params, eqx.is_inexact_array)))]))
    start_epoch, resumed_frozen = 0, None
    if cfg.resume:
        _ep = _latest_complete_checkpoint(cfg.out_dir)
        if _ep is None:
            # Either nothing has been written yet, or every epoch present is
            # missing its optimizer state (an older run, or a job killed
            # between writes). Both start from zero: a parameters-only restore
            # would restart AdamW cold with the learning rate back at warmup
            # while reporting a resumed run.
            # The reachability probe result IS restorable on its own: at T63
            # with si_substeps=3 the probe alone costs ~9 h, so a link killed
            # between probe and first-epoch write would otherwise re-measure
            # forever inside a 12 h walltime (job 27194893). The probe is a
            # pure function of the initial parameters + shard + config, all
            # covered by the fingerprint, so restoring it changes WALLTIME
            # and nothing else.
            _now_fp = _run_fingerprint(cfg, yml, warmup, roll_steps,
                                       len(local) * nproc, nproc)
            # Single-process only: under MPI an uncoordinated restore (one
            # rank reads the file, another hits an OSError and re-probes)
            # would leave ranks in different collectives and hang (codex).
            # Multi-rank WB training re-probes until a root-read + broadcast
            # exists. The fingerprint sees the sample COUNT; the content gate
            # sees the samples and initial parameters themselves.
            _pf = (_read_probe_freeze(cfg.out_dir, _now_fp, _probe_content)
                   if nproc == 1 else None)
            if _pf is not None:
                resumed_frozen = set(_pf)
                log.info("resume: no complete epoch, but a fingerprint-"
                         "matched probe result exists (%d frozen leaves) -- "
                         "skipping the reachability probe, training from "
                         "epoch 0", len(resumed_frozen))
            else:
                log.info("resume: no COMPLETE epoch checkpoint under %s -- "
                         "starting from epoch 0", cfg.out_dir)
        else:
            _pp, _op, _fp = _checkpoint_paths(cfg.out_dir, _ep)
            from legoesm.ml.checkpoint_io import deserialise_knob_aware
            params = load_checked(
                _pp, _dyo, lambda: deserialise_knob_aware(_pp, params),
                what="epoch resume")
            _manifest = json.loads(open(_fp).read())
            _saved_fp = (_manifest.get("fingerprint")
                         if isinstance(_manifest, dict) else None)
            _now_fp = _run_fingerprint(cfg, yml, warmup, roll_steps,
                                       len(local) * nproc, nproc)
            # An absent or partial fingerprint is NOT a match. Accepting one
            # would restore parameters and optimizer state with no
            # compatibility check at all, which is the failure this exists to
            # prevent -- and it is exactly what a checkpoint written before
            # this manifest existed looks like.
            if not _manifest_is_valid(_manifest, expect_keys=_now_fp):
                raise RuntimeError(
                    f"resume: {_fp} is not a schema-{_MANIFEST_SCHEMA} "
                    "manifest with a complete run fingerprint (it predates "
                    "this format, or was truncated). Its optimizer state "
                    "cannot be checked for compatibility, so continuing from "
                    "it would silently risk a different experiment. Start a "
                    "fresh output directory.")
            _drift = {k: (v, _now_fp.get(k)) for k, v in _saved_fp.items()
                      if _now_fp.get(k) != v}
            if _drift:
                raise RuntimeError(
                    f"resume: {_pp} was written by a run configured "
                    f"differently -- {_drift} (saved, now). The restored Adam "
                    "moments and step count belong to that schedule, so "
                    "continuing would silently run a different experiment. "
                    "Start a fresh output directory, or re-run with the "
                    "original settings.")
            resumed_frozen = set(_manifest["frozen"])
            start_epoch = _ep + 1
            log.info("resume: epoch %d restored from %s (%d frozen leaves); "
                     "training epochs %d..%d",
                     _ep, _pp, len(resumed_frozen), start_epoch,
                     cfg.n_epochs - 1)
            if start_epoch >= cfg.n_epochs:
                log.info("resume: already at the requested %d epochs -- "
                         "nothing to do", cfg.n_epochs)

    # Mid-epoch resume: a rolling checkpoint that continues ``start_epoch``
    # replaces the epoch-end state.  Single logical trainer only: under MPI
    # data parallelism each rank holds its own running losses.
    # Every process reads the files on its own; a failure is held until the
    # processes have compared outcomes, so one cannot raise while the rest
    # wait in a collective.
    start_step, start_losses, start_skipped, _partial_opt = 0, [], 0, None
    _partial_ema = None
    _partial_err, _partial_crc = None, (0, 0, 0)
    if cfg.resume and nproc == 1 and start_epoch < cfg.n_epochs:
        try:
            _part = _read_partial(
                cfg.out_dir, start_epoch, len(local),
                _run_fingerprint(cfg, yml, warmup, roll_steps,
                                 len(local) * nproc, nproc), _probe_content)
        except RuntimeError as _e:
            _part, _partial_err = None, _e
        if _part is not None:
            _pm_, _ppath, _partial_opt = _part
            try:
                if (resumed_frozen is not None
                        and set(_pm_["frozen"]) != resumed_frozen):
                    raise RuntimeError(
                        "resume: the mid-epoch checkpoint's frozen set "
                        "differs from the epoch checkpoint's")
                from legoesm.ml.checkpoint_io import deserialise_knob_aware
                params = load_checked(
                    _ppath, _dyo, lambda: deserialise_knob_aware(_ppath, params),
                    what="mid-epoch resume")
                import zlib as _zlib
                _partial_crc = (
                    _file_crc(_ppath), _file_crc(_partial_opt),
                    _zlib.crc32(json.dumps(_pm_, sort_keys=True).encode()))
                resumed_frozen = set(_pm_["frozen"])
                start_step = int(_pm_["step"])
                start_losses = [float(x) for x in _pm_["losses"]]
                start_skipped = int(_pm_["skipped"])
                if "ema_file" in _pm_:
                    _partial_ema = _os.path.join(cfg.out_dir, _pm_["ema_file"])
                log.info("resume: epoch %d continues after step %d/%d from "
                         "%s", start_epoch, start_step, len(local), _ppath)
            except Exception as _e:   # noqa: BLE001 -- re-raised after agreement
                _partial_err = RuntimeError(
                    f"resume: cannot restore {_ppath}: {_e}")

    # A reachability probe longer than one job link continues where the last
    # link stopped (single logical trainer only: under MPI data parallelism
    # each rank would need its own saved partial measurement).
    _probe_fp = dict(_run_fingerprint(cfg, yml, warmup, roll_steps,
                                      len(local) * nproc, nproc),
                     column_devices=int(cfg.column_devices))
    _probe_resume = (_read_probe_progress(cfg.out_dir, _probe_fp,
                                          _probe_content)
                     if cfg.resume and resumed_frozen is None and nproc == 1
                     else None)
    if _probe_resume is not None:
        log.info("resume: reachability probe continues after %d of %d scenes",
                 _probe_resume[0], len(local))

    if _partial_err is not None and place_rep is None:
        raise _partial_err
    if place_rep is not None:
        params = place_rep(params)
        # Every process read the checkpoint/probe files and built its sample
        # list on its own. Agree BEFORE the first collective (the freeze
        # probe), or a disagreeing process would hang the others.
        _assert_processes_agree(
            [start_epoch, start_step, int(_partial_err is not None),
             *_partial_crc,
             -1 if resumed_frozen is None else len(resumed_frozen),
             _crc_names(resumed_frozen or ()),
             -1 if _probe_resume is None else _probe_resume[0]],
            "resume point, restored frozen set or probe progress")
        if _partial_err is not None:
            raise _partial_err
        _rel = _assert_samples_agree(local, "training samples",
                                     _SAMPLE_AGREE_RTOL)
        log.info("training samples agree across processes (largest relative "
                 "difference %.3g)", _rel)

    # sfno_full: the state channels' z-score stats, from every rank's training
    # initial states, saved in --out; a resumed run reuses the saved file.
    _norm_record = {}   # what the manifests say about it
    if cfg.mode == "sfno_full":
        from legoesm.training.scale_build import (
            norm_stats_crc32, wb_sfno_full_norm_stats)
        make_run_seg.set_norm_stats(wb_sfno_full_norm_stats(
            _windows, grid, sigma, cfg.out_dir,
            checkpoint=(_ppath if start_step > 0 else
                        _checkpoint_paths(cfg.out_dir, start_epoch - 1)[0]
                        if start_epoch > 0 else None),
            rank=rank, nproc=nproc))
        if rank == 0:
            _norm_record["norm_stats_crc32"] = norm_stats_crc32(cfg.out_dir)
        log.info("sfno_full: norm stats %s (%s)",
                 "reused" if (start_epoch > 0 or start_step > 0) else "computed",
                 _os.path.join(cfg.out_dir, "norm_stats.npz"))

    # --- NO INERT PARAMETERS: freeze what this configuration cannot reach ---
    # Unselected families' knobs, the option-unread spec fields and (ERA5
    # fluxes) the surface knobs are already OUT of the differentiated tree,
    # by name, at build time (scale_build); this probe judges the rest.
    # Before that (2026-10-15) the bundle carried a knob for every family and for the
    # switched-off modes of the families that ARE selected, so a large part of
    # it has no gradient path in any one run: measured on the classical arm,
    # 110 of 157 leaves had an exactly-zero gradient on all 48 probe scenes.
    # Left in the optimized set they land in the checkpoint and the tuned
    # report next to the parameters the loss actually moved, with nothing to
    # tell them apart — the run ships "tuned" values for parameters it never
    # trained.  (They also drift under AdamW's decoupled weight decay, but only
    # by ~1e-5 relative over the campaign's 12 epochs: real, and not the
    # reason.)  They are frozen here instead: still applied to the physics,
    # never updated, and named in the log.
    #
    # Reachability is MEASURED, because a hand-kept list of scheme names and
    # mode flags rots the moment a scheme gains a switch.  It is a GLOBAL
    # property under MPI, or the ranks would partition differently and the
    # per-step gradient allreduce would mismatch.  Cost: one extra compile of
    # the probe program, plus one forward+adjoint per probe scene before the
    # epoch loop and again after it.
    if _uses_reachability_freeze(cfg.mode):
        from legoesm.training.inert_params import (
            measure_leaf_reachability,
            mpi_max_reduce,
            probe_indices,
        )
        _probe_static = eqx.partition(params, eqx.is_inexact_array)[1]
        # Probed on the LAST curriculum stage: its loss holds every lead, so a
        # leaf reachable at any stage's horizon has a gradient here.
        # Kept alive past the freeze: the same program re-measures on the
        # TRAINED parameters at the end of the run (no second compile).
        # A near-surface head is probed with its zero last layer perturbed
        # (near_surface_head.probe_view): at the zero init every other head
        # leaf has an exactly-zero gradient that the first update removes.
        from legoesm.training.near_surface_head import probe_view
        _probe_vg = eqx.filter_jit(jax.value_and_grad(_mean_over_windows(
            lambda a, s: _loss(probe_view(eqx.combine(a, _probe_static)), s,
                               n_segs=_curriculum[-1]), _k_win)))
        # --probe-scenes N probes N evenly spread scenes instead, which brings
        # the sampling risk below back in exchange for time (owner, 2026-10-12).
        # n_probe=None (--probe-scenes unset) => every sample in the shard.  That costs one extra
        # forward+adjoint pass over the data (one epoch-equivalent of the
        # twelve a link trains) and removes the SAMPLING risk entirely: a leaf
        # is frozen iff it is zero on every scene in the shard.  It does NOT
        # make the answer exact for the whole run -- the gradients are those of
        # the INITIAL parameters, and a gate that opens as the live parameters
        # move is exactly the case the post-training report below exists to
        # catch.  The loss carries no parameter regularizer and the probe
        # applies no gradient clipping, so an exactly-zero gradient here is a
        # real disconnection on these scenes, not a value clipped to zero.
        # POLICY freeze on top of the MEASURED one: with ERA5 surface fluxes
        # prescribed the classical surface leaves (bulk exchange coefficients,
        # roughness, albedo, emissivity, the spatial surface field) are inert
        # by construction, and a low-sun column can still leak a tiny albedo
        # gradient that the zero-gradient probe would not freeze.  Applied on
        # BOTH branches (idempotent on resume) and BEFORE the persist below,
        # so the saved list is the effective trainable set.
        def _policy_freeze(arr_, static_, frozen_):
            from legoesm.training.inert_params import (
                apply_forced_freeze,
                surface_policy_frozen_names,
            )
            forced, why = surface_policy_frozen_names(yml, params)
            if why is None:
                return arr_, static_, frozen_
            if rank == 0 and forced:
                log.info("FROZEN BY POLICY (%s): %s", why, ", ".join(forced))
            return apply_forced_freeze(params, frozen_, forced)

        if resumed_frozen is not None:
            # Same trainable set as the job that wrote the optimizer state.
            # A manifest from before the gradient-access gate may list leaves
            # frozen by the old measured zero-gradient probe, with no stated
            # reason: refused (only the policy freeze is a reasoned exclusion).
            from legoesm.training.inert_params import surface_policy_frozen_names
            _pol = set(surface_policy_frozen_names(yml, params)[0] or ())
            _legacy = sorted(set(resumed_frozen) - _pol)
            if _legacy:
                raise SystemExit(
                    "resume: the checkpoint's trainable set froze leaves by the "
                    "old zero-gradient probe, without a stated reason "
                    f"({len(_legacy)}: {', '.join(_legacy)}); refusing to "
                    "continue it under the gradient-access gate. Start fresh.")
            from legoesm.training.inert_params import trainable_filter_spec

            _arr_all = eqx.partition(params, eqx.is_inexact_array)[0]
            _names = [jax.tree_util.keystr(pth)
                      for pth, _ in jax.tree.leaves_with_path(_arr_all)]
            _absmax = [0.0 if nm in resumed_frozen else 1.0 for nm in _names]
            arr, static = eqx.partition(
                params, trainable_filter_spec(params, _absmax, _names))
            frozen_names = [nm for nm in _names if nm in resumed_frozen]
            if len(frozen_names) != len(resumed_frozen):
                raise RuntimeError(
                    f"resume: {len(resumed_frozen)} frozen leaf names were "
                    f"saved but only {len(frozen_names)} match this run's "
                    "parameter tree; the configuration has changed since that "
                    "checkpoint and its optimizer state no longer applies.")
            n_probe_used = None          # nothing was probed; it was restored
            arr, static, frozen_names = _policy_freeze(arr, static, frozen_names)
        else:
            if _os.environ.get("LEGOESM_WB_MEM_PROBE") == "1":
                import sys as _sys
                _sys.path.insert(0, "scripts/tmp")
                import _probe_wb_mem_total as _pm
                _pm.run(_probe_vg, eqx.partition(params, eqx.is_inexact_array)[0],
                        local[0], label=_os.environ.get("LEGOESM_WB_MEM_ARM", "?"))
            # The measured zero-gradient freeze is GONE (user 2026-11-05: the
            # silent freeze becomes an abort).  Only the POLICY freeze, whose
            # reason is stated, removes leaves; the gradient-access gate before
            # training aborts on any other leaf the loss cannot move.
            arr, static = eqx.partition(params, eqx.is_inexact_array)
            frozen_names, n_probe_used = [], 0
            arr, static, frozen_names = _policy_freeze(arr, static, frozen_names)
            # Persist the measurement immediately: at T63/si_substeps=3 the
            # probe costs ~9 h, and a link killed between here and the first
            # epoch write would otherwise re-measure on every chained resume
            # (job 27194893 died exactly there). Fingerprint-gated on read.
            if rank == 0:
                _os.makedirs(cfg.out_dir, exist_ok=True)
                _pf_payload = {
                    "schema": _MANIFEST_SCHEMA,
                    "fingerprint": _run_fingerprint(
                        cfg, yml, warmup, roll_steps, len(local) * nproc,
                        nproc),
                    "frozen": sorted(frozen_names),
                    **_content_payload(_probe_content),
                }
                import pathlib as _pathlib

                _atomic_write(
                    _probe_freeze_path(cfg.out_dir),
                    lambda t: _pathlib.Path(t).write_text(
                        json.dumps(_pf_payload)))
        n_live = len(jax.tree.leaves(arr))
        if n_probe_used is None:
            log.info("trainable leaves: %d live, %d frozen (RESTORED from the "
                     "checkpoint, not re-measured -- a resume must not change "
                     "the trainable set)", n_live, len(frozen_names))
        else:
            log.info("trainable leaves: %d live, %d frozen by policy "
                     "(reason logged above)", n_live, len(frozen_names))
        if n_live == 0:
            raise RuntimeError(
                "every trainable leaf is unreachable in this configuration -- "
                "the run would optimize nothing. Check the selected schemes "
                "and the rollout length before relaunching.")
    else:
        arr, static = eqx.partition(params, eqx.is_inexact_array)
        frozen_names, _probe_vg = [], None

    # One function object PER curriculum stage: the training loop jits the
    # loss once per call, and a shared object would reuse a stale trace.
    def _stage_loss_fns(n_segs):
        def loss_fn(arr_leaves, sample):
            return _loss(eqx.combine(arr_leaves, static), sample, n_segs=n_segs)

        def loss_terms_fn(arr_leaves, sample):
            return _loss(eqx.combine(arr_leaves, static), sample, terms=True,
                         n_segs=n_segs)
        # The validation windows are scored one by one.
        return _mean_over_windows(loss_fn, _k_win), loss_terms_fn

    _stage_fns = [_stage_loss_fns(n) for n in _curriculum]

    def _stage_of(epoch):
        return int(epoch) * len(_curriculum) // max(int(cfg.n_epochs), 1)

    # ONE TrainingConfig: the optimizer and the gradient-access gate's view of
    # its learning-rate schedule come from the same object.
    _train_cfg = TrainingConfig(
        lr=cfg.lr, optimizer=cfg.optimizer,
        warmup_steps=warmup, total_steps=total_steps,
        weight_decay=weight_decay, grad_clip_norm=grad_clip_norm,
        grad_clip_per_part=_per_part,
    )
    optimizer = natural_units(create_optimizer(_train_cfg), _units)
    _fingerprint = _run_fingerprint(cfg, yml, warmup, roll_steps,
                                    len(local) * nproc, nproc)
    # The convection scheme that RAN, as resolved (a deck that names none
    # resolves to the recorded default; user decision 2026-11-06).  The
    # lat-lon lane reads the top-level key in every mode; the spectral lane
    # reads classical.convection in physics mode only.
    _resolved_schemes = {"convection": (
        yml.get("convection")
        if cfg.training_core in ("latlon", "mpas")
        else (yml.get("classical") or {}).get("convection")
        if cfg.mode == "physics" else None)}
    opt_state = optimizer.init(arr)
    _opt_err = None
    if _partial_opt is not None:
        try:
            opt_state = eqx.tree_deserialise_leaves(_partial_opt, opt_state)
        except Exception as _e:   # noqa: BLE001 -- re-raised after agreement
            _opt_err = RuntimeError(f"resume: cannot load {_partial_opt}: {_e}")
    elif start_epoch > 0:
        # The moments AND the schedule step live here; restoring parameters
        # without this is a cold restart wearing a resumed run's name.
        opt_state = eqx.tree_deserialise_leaves(
            _checkpoint_paths(cfg.out_dir, start_epoch - 1)[1], opt_state)
    if _opt_err is not None and place_rep is None:
        raise _opt_err
    if place_rep is not None:
        _assert_processes_agree([int(_opt_err is not None)],
                                "mid-epoch optimizer state restore")
        if _opt_err is not None:
            raise _opt_err
        opt_state = place_rep(opt_state)
        _assert_processes_agree([len(frozen_names), _crc_names(frozen_names)],
                                "frozen parameter set")

    # EMA of the trained weights (deck ``ema_decay``; vote 2026-11-06: copy of
    # the parameters at the first step, no debiasing).  A resume continues the
    # saved EMA and refuses to start without it: re-seeding it from the
    # resumed parameters would silently restart the average.
    from legoesm.training.scale_build import wb_ema_decay
    _ema_decay = wb_ema_decay(yml)
    _ema = None
    if _ema_decay > 0.0:
        _ema = {"tree": None}            # None: copied from the first step's parameters
        _ema_err = None
        if _partial_opt is not None or start_epoch > 0:
            _ema_src = (_partial_ema if _partial_opt is not None
                        else _ema_path(cfg.out_dir, start_epoch - 1))
            # EMA files carry no knob record: use the one of the params
            # checkpoint saved with them (same modules, same ranges).
            _ema_rec = (_ppath if _partial_opt is not None
                        else _checkpoint_paths(cfg.out_dir, start_epoch - 1)[0])
            try:
                if _ema_src is None or not _os.path.exists(_ema_src):
                    raise FileNotFoundError("no EMA file saved with this checkpoint")
                from legoesm.ml.checkpoint_io import deserialise_knob_aware
                _ema_full = load_checked(
                    _ema_src, _dyo, lambda: deserialise_knob_aware(
                        _ema_src, eqx.combine(arr, static), record_path=_ema_rec),
                    what="EMA weights")
                _ema["tree"] = eqx.filter(_ema_full, jax.tree.map(
                    lambda x: x is not None, arr, is_leaf=lambda x: x is None))
                del _ema_full            # no second device copy during the gate
            except Exception as _e:   # noqa: BLE001 -- re-raised after agreement
                _ema_err = RuntimeError(
                    f"resume: ema_decay={_ema_decay} but the EMA weights of the "
                    f"checkpoint cannot be restored ({_ema_src}: {_e}). Start a "
                    "fresh output directory.")
        if place_rep is not None:
            _assert_processes_agree([int(_ema_err is not None)], "EMA restore")
        if _ema_err is not None:
            raise _ema_err
        if _ema["tree"] is not None:
            # Host-parked until training starts (the gate rehearses with the
            # parameters and optimizer state alone on the device).
            _ema["tree"] = (jax.device_get(_ema["tree"]) if place_rep is None
                            else place_rep(_ema["tree"]))
        log.info("EMA of the weights on (decay %g), %s", _ema_decay,
                 "restored" if _ema["tree"] is not None else "starting as a copy")

    import os
    os.makedirs(cfg.out_dir, exist_ok=True)

    # --- held-out samples, scored without gradient after each epoch --------
    # A training curve alone cannot say whether the parameters are learning
    # the physics or the training scenes: both fall. These come from the
    # deck's EVAL years, the same ones the scorecard uses, so the two agree
    # about what "held out" means.
    val_samples = []
    if int(getattr(cfg, "n_val_windows", 0)) > 0:
        # The windows split exactly over the scoring ranks (the loader raises
        # otherwise, user decision 2026-11-09); ranks past them hold none and
        # still join the reduction.
        val_samples = load_era5_samples(
            cfg, _val_yaml(yml, int(cfg.n_val_windows)), grid, sigma,
            rank=rank, nproc=nproc, host_resident=True)
        log.info("validation samples: %d local/rank from years %s",
                 len(val_samples), wb_validation_spec(yml)["years"])
        if column_mesh is not None:
            # Validation runs collective forwards: the lists must match too.
            _rel = _assert_samples_agree(val_samples, "validation samples",
                                         _SAMPLE_AGREE_RTOL)
            log.info("validation samples agree across processes (largest "
                     "relative difference %.3g)", _rel)

    # Sharded: the same placement as training, and one compiled forward (an
    # eager rollout of this deck does not fit on the mesh).
    # Same forward as the training loss, returning each weighted term too, so
    # the per-term curves add up to the validation loss.
    # Validation always scores the LAST curriculum stage's objective (every
    # lead, to 24 h; owner 2026-11-01), so the held-out curve is one quantity
    # across stages and checkpoints are selected on the full horizon.
    _val_loss = (_stage_fns[-1][1] if column_mesh is None
                 else eqx.filter_jit(_stage_fns[-1][1]))
    _val_place = _device_sample if column_mesh is None else place_sample

    def _validation_loss(cur_arr):
        # Every rank reaches the reduction, idle ones included (it is a
        # collective). Returns (mean loss, {term: mean}).
        from legoesm.training.data_parallel import reduce_validation_loss
        total, sums = 0.0, {}
        for _s in val_samples:
            _l, _t = _val_loss(cur_arr, _val_place(_s))
            total += float(_l)
            for _k, _v in _t.items():
                sums[_k] = sums.get(_k, 0.0) + float(_v)
        return reduce_validation_loss(total, len(val_samples), sums, nproc)

    _history_path = os.path.join(cfg.out_dir, "training_history.jsonl")
    _static_h = static if column_mesh is None else jax.device_get(static)

    def on_epoch(epoch, mean_loss, cur_arr, cur_opt_state):
        # Every rank runs the validation pass: it ends in a collective.
        val_loss, val_terms = _validation_loss(cur_arr)
        # The EMA is scored on the same held-out samples (vote 2026-11-06:
        # both curves; checkpoints are selected and evaluated on the EMA).
        cur_ema = None if _ema is None else _ema["tree"]
        val_ema, val_terms_ema = ((None, {}) if cur_ema is None
                                  else _validation_loss(cur_ema))
        if column_mesh is not None:
            # Host copies: rank 0 alone must not launch computations on
            # arrays that span every process.
            cur_arr, cur_opt_state, cur_ema = jax.device_get(
                (cur_arr, cur_opt_state, cur_ema))
        if rank == 0:
            if val_loss is None:
                log.info("Epoch %4d: loss=%.6f", epoch, mean_loss)
            else:
                log.info("Epoch %4d: loss=%.6f val=%.6f%s",
                         epoch, mean_loss, val_loss,
                         "" if val_ema is None else f" val_ema={val_ema:.6f}")
            # One line per epoch: the two losses and every trained parameter
            # in PHYSICAL units, so the run's parameter trajectory can be read
            # without loading a checkpoint and inverting the transforms.
            _row = {"epoch": int(epoch), "train_loss": float(mean_loss),
                    "val_loss": None if val_loss is None else float(val_loss),
                    "val_terms": val_terms,
                    **({} if cur_ema is None else
                       {"val_loss_ema": None if val_ema is None else float(val_ema),
                        "val_terms_ema": val_terms_ema}),
                    "params": _physical_params(eqx.combine(cur_arr, _static_h))}
            if _leads:
                # What each loss scored: the stage's leads vs the full horizon.
                _row["train_leads_hours"] = list(
                    _leads[:_curriculum[_stage_of(epoch)]])
                _row["val_leads_hours"] = list(_leads)
            # A link killed after this row but before the manifest replays the
            # epoch, so the row is replaced rather than appended twice.
            _rows = []
            if os.path.exists(_history_path):
                with open(_history_path) as _fh:
                    for ln in (x for x in _fh if x.strip()):
                        try:
                            _obj = json.loads(ln)
                            if not isinstance(_obj, dict):
                                raise ValueError("not an object")
                            _ep_ln = _obj.get("epoch")
                        except ValueError:
                            log.warning("history: dropping unreadable line "
                                        "%r", ln[:80])
                            continue
                        if _ep_ln != int(epoch):
                            _rows.append(ln if ln.endswith("\n") else ln + "\n")
            _rows.append(json.dumps(_row) + "\n")
            _atomic_write(_history_path, lambda t: pathlib.Path(t).write_text(
                "".join(_rows)))
            ppath, opath, fpath = _checkpoint_paths(cfg.out_dir, epoch)
            # Parameters, optimizer state and the trainable set together --
            # any one of them missing makes the other two unresumable.
            _dy_stamp = _write_weights(ppath, eqx.combine(cur_arr, _static_h), _dyo)
            _atomic_write(opath, lambda t: eqx.tree_serialise_leaves(
                t, cur_opt_state))
            if cur_ema is not None:
                _epath = _ema_path(cfg.out_dir, epoch)
                _ema_dy_stamp = _write_weights(
                    _epath, eqx.combine(cur_ema, _static_h), _dyo)
            # Written LAST: it is the marker that says this epoch is
            # complete, and the chain wrapper keys its progress check off it.
            _atomic_write(fpath, lambda t: pathlib.Path(t).write_text(
                json.dumps({"schema": _MANIFEST_SCHEMA,
                            "frozen": frozen_names,
                            "fingerprint": _fingerprint,
                            **_norm_record,
                            "resolved_schemes": _resolved_schemes})))
            # dycore commit last: until the epoch is fully published its
            # record stays uncommitted (refused on resume)
            write_dycore_record(ppath, _dyo, stamp=_dy_stamp)
            if cur_ema is not None:
                write_dycore_record(_epath, _dyo, stamp=_ema_dy_stamp)

    _every = int(cfg.checkpoint_every_steps)

    def on_step(epoch, n_done, losses, n_skipped, cur_arr, cur_opt_state):
        if (nproc != 1 or not _every or n_done % _every
                or n_done >= len(local)):
            return
        cur_ema = None if _ema is None else _ema["tree"]
        if column_mesh is not None:
            cur_arr, cur_opt_state, cur_ema = jax.device_get(
                (cur_arr, cur_opt_state, cur_ema))
        if rank != 0:
            return
        from legoesm.ml.checkpoint_io import write_knob_record
        from legoesm.ml.training import checkpoint_view
        _pdy_stamp = {}   # phase-1 stamps of the partial's dycore records, by file
        _save_partial(
            cfg.out_dir,
            {"schema": _MANIFEST_SCHEMA, "frozen": frozen_names,
             "fingerprint": _fingerprint, "epoch": int(epoch),
             "step": int(n_done), "losses": [float(x) for x in losses],
             "skipped": int(n_skipped), **_norm_record,
             **_content_payload(_probe_content)},
            lambda t: eqx.tree_serialise_leaves(
                t, checkpoint_view(eqx.combine(cur_arr, _static_h))),
            lambda t: eqx.tree_serialise_leaves(t, cur_opt_state),
            write_ema=None if cur_ema is None else (
                lambda t: eqx.tree_serialise_leaves(
                    t, checkpoint_view(eqx.combine(cur_ema, _static_h)))),
            write_record=lambda p: (
                None if p.endswith(".ema.eqx")
                else write_knob_record(eqx.combine(cur_arr, _static_h), p),
                write_dycore_record(p, _dyo, stamp=_pdy_stamp[p])),   # commit
            # two-phase record: uncommitted, stamped from the temp payload
            before_params_replace=lambda p, tmp: _pdy_stamp.__setitem__(
                p, write_dycore_record(p, _dyo, payload=tmp, committed=False)))

    # Gradient-access gate (user rule 2026-11-05), before ANY training and
    # again at every curriculum stage switch (each stage has its own
    # objective): the run's own next steps are rehearsed and discarded; a
    # trainable element the loss or the update cannot reach aborts the run on
    # every rank.
    from legoesm.ml.training import make_lr_schedule
    from legoesm.training.data_parallel import build_dp_value_and_grad
    from legoesm.training.inert_params import gradient_access_gate

    _stage_vg = {}

    def _vg_of(k):
        # One compiled value-and-grad per stage, shared with the training loop.
        if k not in _stage_vg:
            _stage_vg[k] = build_dp_value_and_grad(_stage_fns[k][0])
        return _stage_vg[k]

    def _units_from(e_start, s_start):
        # Exactly the units the training loop visits from (e_start, s_start).
        for _e in range(e_start, int(cfg.n_epochs)):
            _order = (range(len(local)) if _epoch_order is None
                      else _epoch_order(_e))
            for _i, _kk in enumerate(_order):
                if _e == e_start and _i < s_start:
                    continue
                yield _vg_of(_stage_of(_e)), local[_kk]

    def _gate_from(e_start, s_start):
        nonlocal arr, opt_state
        # The rehearsal must not hold a second device copy of the parameters
        # and optimizer state beside its own: park the run's copy on the host
        # and hand the gate the only device reference (exact round trip).
        # Column-sharded runs keep their placement (their parameters are
        # small; the activations are what is sharded).
        if column_mesh is None:
            arr, opt_state = jax.device_get((arr, opt_state))
            if _ema is not None:
                _ema["tree"] = jax.device_get(_ema["tree"])
            _start = list(jax.device_put((arr, opt_state)))
        else:
            _start = [arr, opt_state]
        for _path, _leaf in jax.tree_util.tree_flatten_with_path(arr)[0]:
            if hasattr(_leaf, "size"):
                log.info("trainable leaf %s: %d el",
                         jax.tree_util.keystr(_path), int(_leaf.size))
        gradient_access_gate(
            _units_from(e_start, s_start), _start, optimizer,
            make_lr_schedule(_train_cfg), optimizer_name=cfg.optimizer,
            num_processes=nproc,
            place=jax.device_put if column_mesh is None else place_sample,
            # Elements zero by construction (sfno_full: the m = 0 imaginary
            # spectral weights); None for every other mode.
            excluded=(make_run_seg.gate_excluded(arr)
                      if hasattr(make_run_seg, "gate_excluded") else None),
            log=log, grad_reduce=grad_reduce)
        if column_mesh is None:
            arr, opt_state = jax.device_put((arr, opt_state))
            if _ema is not None:
                _ema["tree"] = jax.device_put(_ema["tree"])

    _n_st = len(_curriculum)
    _k_first = (_stage_of(start_epoch) if start_epoch < cfg.n_epochs
                else _n_st)
    if cfg.gate_only:
        # Every remaining stage's objective, from the starting parameters.
        for _k in range(_k_first, _n_st):
            _e0 = _k * cfg.n_epochs // _n_st
            if start_epoch >= _e0:
                _gate_from(start_epoch, start_step)
            else:
                _gate_from(_e0, 0)
        if _k_first >= _n_st:
            raise SystemExit("--gate-only: no training left in this run "
                             "(start epoch past the last stage); nothing "
                             "was verified")
        log.info("--gate-only: gate passed for %d stage(s), exiting without "
                 "training", _n_st - _k_first)
        return None

    # Curriculum: stage k runs epochs [k, k+1) * n_epochs / n_stages with its
    # own objective; the optimizer state and schedule carry straight through.
    history = []
    for _k in range(_k_first, _n_st):
        _e0 = _k * cfg.n_epochs // _n_st
        _e1 = (_k + 1) * cfg.n_epochs // _n_st
        _first = start_epoch >= _e0
        _gate_from(start_epoch if _first else _e0, start_step if _first else 0)
        if _ema is not None and _ema["tree"] is None:
            _ema["tree"] = arr            # copy-init (arrays are immutable)
        if _leads:
            log.info("curriculum stage %d/%d: epochs %d-%d score leads %s h",
                     _k + 1, _n_st, _e0, _e1 - 1, list(_leads[:_curriculum[_k]]))
        arr, opt_state, _hist = mpi_data_parallel_training_loop(
            _stage_fns[_k][0], arr, opt_state, optimizer, local, _e1, nproc,
            on_epoch=on_epoch, start_epoch=max(start_epoch, _e0),
            place=None if column_mesh is None else place_sample,
            on_step=on_step,
            start_step=start_step if _first else 0,
            start_losses=start_losses if _first else (),
            start_skipped=start_skipped if _first else 0,
            epoch_order=_epoch_order, value_and_grad_fn=_vg_of(_k),
            ema=_ema, ema_decay=_ema_decay, grad_reduce=grad_reduce)
        history += list(_hist)
    params = eqx.combine(arr, static)
    log.info("training done: final loss=%.6f", history[-1] if history else float("nan"))

    # The freeze was decided on the UNTRAINED model.  A leaf can become
    # reachable once the live parameters move and open a gate no probe scene
    # opened — the clear case here is the microphysics, which is dead only
    # because every sample starts with exactly zero cloud condensate.  Nothing
    # unfreezes mid-run (that would rebuild the optimizer state and recompile),
    # so measure it now and SAY so, rather than let the next run inherit the
    # same blind spot silently.  Same probe program as before, hence no new
    # compile; every rank runs it because it ends in a collective.
    if frozen_names:
        _after, _names_after, _n_checked = measure_leaf_reachability(
            _probe_vg, params,
            [local[i] for i in probe_indices(len(local),
                                             _N_REACHABILITY_REPORT)],
            n_probe=_N_REACHABILITY_REPORT, reduce=mpi_max_reduce(nproc),
            device_put=place_sample)
        _frozen = set(frozen_names)
        # Report the MAGNITUDE and every NAME, not a yes/no: a gradient of
        # 1e-30 is numerical dust, and the only non-arbitrary scale for "big
        # enough to matter" comes from the parameters this run actually
        # trained.
        # Finite positives only: a leaf can carry the probe's "connected but
        # the scene was poisoned" infinity, and that is a sentinel, not a
        # magnitude — it must not enter the scale.
        _live = [m for nm, m in zip(_names_after, _after)
                 if nm not in _frozen and 0.0 < m < float("inf")]
        # A low QUANTILE rather than the minimum: one trained parameter sitting
        # at 1e-20 of numerical dust would otherwise collapse the scale and
        # make every wakeup look material (GLM).  Nearest-rank 5th percentile,
        # which IS the minimum when fewer than 20 parameters are live -- there
        # is no lower order statistic to take.
        _floor = (sorted(_live)[max(0, -(-len(_live) // 20) - 1)]
                  if _live else 0.0)
        # The infinity is the probe's "connected, but that scene's gradient
        # was non-finite" marker, NOT a magnitude — reported separately rather
        # than printed as an enormous gradient.
        woke = sorted(((m, nm) for nm, m in zip(_names_after, _after)
                       if nm in _frozen and 0.0 < m < float("inf")),
                      reverse=True)
        woke_poisoned = sorted(nm for nm, m in zip(_names_after, _after)
                               if nm in _frozen and m == float("inf"))
        if rank == 0:
            if woke:
                log.warning(
                    "%d of the %d frozen parameters are REACHABLE on the "
                    "trained model and were NOT trained; %d of them carry a "
                    "gradient at least as large as the fifth-percentile "
                    "gradient among the parameters this run did train (%.3g). "
                    "The magnitudes are in the raw "
                    "pre-constraint space, so read each against that scale, "
                    "not against each other. Relaunch with these in the "
                    "trainable set to use them: %s",
                    len(woke), len(frozen_names),
                    sum(1 for m, _ in woke if m >= _floor), _floor,
                    ", ".join(f"{nm} ({m:.3g})" for m, nm in woke))
            if woke_poisoned:
                log.warning(
                    "%d further frozen parameters were reached by a NON-FINITE "
                    "gradient on the trained model: connected, but carrying no "
                    "usable magnitude: %s",
                    len(woke_poisoned), ", ".join(woke_poisoned))
            if not woke and not woke_poisoned:
                log.info("all %d frozen parameters are still unreachable on "
                         "the trained model, over the %d scene(s) this check "
                         "measured (a subsample of the shard: a leaf that "
                         "wakes only on one of the others would not show up "
                         "here)", len(frozen_names), _n_checked)

    if cfg.eval_wb2 and rank == 0:
        log.info("running WB2 scorecard on the held-out window ...")
        from legoesm.training.scale_build import evaluate_wb2
        evaluate_wb2(cfg, yml, model, params, make_run_seg, grid, sigma)


if __name__ == "__main__":
    main()
