"""Mode-specific model / ERA5 / loss builders for WeatherBench scale training.

Thin adapter that reuses the INSTALLED lat-lon training stack (the reference
``run_aimip_latlon.py`` is WIP against a newer API, so this binds to the real
package signatures) and exposes exactly what
``scripts/run/train_weatherbench_scale.py`` needs for the data-parallel loop:

    build_mode_components(cfg, yml) -> (model, grid, sigma, params, make_run_seg, loss_config, dt)
    load_era5_samples(cfg, yml, grid, sigma) -> list[(ic, target, forcing)]
    evaluate_wb2(cfg, yml, model, params, make_run_seg, grid, sigma)

The two modes differ ONLY in the ``make_run_seg`` factory (per
``training_driver._build_train_step``): physics feeds
``TrainablePhysicsParams.to_segment_kwargs()``; neural_gcm builds a
``NeuralPhysics`` step. On the SPECTRAL
core, ``physics`` is the six-family classical model shared with AIMIP
(``make_aimip_classical_spectral_physics``), not the old 6-knob
``TrainablePhysicsParams`` stack — that one survives only on the lat-lon path
below and in ``train_physics_params_spectral``.

End-to-end validation is the single-GPU smoke (``--mode physics --smoke``) +
the cluster launch; the data-parallel gradient average is unit-tested separately.
"""
from __future__ import annotations

import calendar
import hashlib
import importlib.util
import json
import math
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np

import logging

logger = logging.getLogger(__name__)
# One-shot process flag: the hold-fixed warning fires once, not per shard/epoch.
_WARNED_ERA5_FLUX_HOLD_FIXED = False

_REPO = Path(__file__).resolve().parents[4]   # packages/ml/legoesm/training/ -> repo root


def deck_digest(yml: dict) -> str:
    """Digest of a WB deck's CONTENT, the ``config_sha256`` of a run's records."""
    def canon(o):
        # A bare ``str`` fallback is not canonical: a YAML ``!!set`` renders in
        # iteration order, which moves with PYTHONHASHSEED, so the same config
        # would hash differently between two jobs.
        return sorted(map(str, o)) if isinstance(o, (set, frozenset)) else str(o)
    blk = yml.get("sfno_full")
    if isinstance(blk, dict):
        # What every deck written before these keys did: such runs still resume.
        yml = {**yml, "sfno_full": {
            k: v for k, v in blk.items()
            if (k, v) not in (("filter_lnps", True), ("predicts", "state"))}}
    return hashlib.sha256(json.dumps(
        yml, sort_keys=True, default=canon).encode()).hexdigest()[:32]


def _resolve_n_days(cfg, yml):
    """Training-window length [days] per train year (#1047 ask a).

    Precedence: explicit ``cfg.n_days`` (CLI ``--n-days``) > YAML
    ``n_training_days`` > 3 (the historical hardcoded default). ``--smoke``
    always forces 1 (single-window wiring check). This replaced a hardcoded
    ``n_days = 3`` in both ERA5 loaders that capped every WeatherBench arm at
    ~60 samples/year and left the column-MLP data-starved (#1047 finding 2).
    """
    if getattr(cfg, "smoke", False):
        return 1
    n = getattr(cfg, "n_days", None)
    if n is None:
        n = yml.get("n_training_days", 3)
    n = int(n)
    if n < 1:
        raise ValueError(f"n_days (training window) must be >= 1, got {n}")
    return n


def _resolve_windows(cfg, yml):
    """Scattered training windows as ``[(year, day_offset, n_days), ...]`` or None.

    Precedence: ``cfg.windows`` > YAML ``train_windows`` > None. ``None`` selects
    the consecutive back-compat mode (the first ``n_days`` of each ``train_years``
    entry). A window list instead scatters MANY SHORT windows across the calendar
    -- the AIMIP scale config's ``(year, day_offset, n_days)`` house pattern --
    so a WB arm sees independent synoptic scenes in every season rather than one
    autocorrelated January block (#1047 finding 2 / design note 1). ``--smoke``
    is honoured downstream (one window), so it is not special-cased here.
    """
    raw = getattr(cfg, "windows", None)
    if raw is None:
        raw = yml.get("train_windows")
    if not raw:
        return None
    out = []
    for w in raw:
        if len(w) != 3:
            raise ValueError(
                f"train window must be (year, day_offset, n_days), got {w!r}")
        year, off, nd = int(w[0]), int(w[1]), int(w[2])
        if off < 0 or nd < 1:
            raise ValueError(
                f"train window needs day_offset>=0 and n_days>=1, got {w!r}")
        # The IC days must stay within `year`: otherwise the window silently pulls
        # samples from the NEXT year while still labelling them `year`, and the
        # forcing calendar (DOY relative to year-01-01) is then wrong / leap-
        # phase-shifted. Targets may cross New Year (i_ic + stride is only a few
        # hours ahead); it is the IC span that is validated.
        days_in_year = 366 if calendar.isleap(year) else 365
        if off + nd > days_in_year:
            raise ValueError(
                f"train window ICs must stay within {year}: "
                f"day_offset+n_days={off + nd} > {days_in_year} days, got {w!r}")
        out.append((year, off, nd))
    return out


def _training_sample_indices(cfg, yml, times, snaps_per_day, stride):
    """Yield ``(year, i_ic, i_tg)`` ERA5 index pairs for the training samples.

    Shared by both the lat-lon and spectral loaders so the window logic lives in
    ONE place. Scattered mode (``_resolve_windows`` -> a list) walks each
    ``(year, day_offset, n_days)`` window; consecutive mode (default) walks the
    first ``n_days`` days of each ``train_years`` entry. A pair whose target
    index runs past the ERA5 record, or falls in a held-out ``eval_years``
    year, is skipped; ``cfg.smoke`` stops after the first window (single-window
    wiring check, matching the prior behaviour).
    """
    held_out = {int(y) for y in (yml.get("eval_years") or [])}

    def _keep(i_tg):
        # A target in a held-out test year would train on the test data.
        return int(str(np.datetime64(times[i_tg], "Y"))) not in held_out

    inits = yml.get(_VAL_INITS_KEY)
    if inits is not None:
        # Validation protocol: explicit single-time inits [year, hour offset].
        for year, hour in inits:
            want = (np.datetime64(f"{int(year)}-01-01")
                    + np.timedelta64(int(hour), "h"))
            i_ic = int(np.searchsorted(times, want))
            if i_ic >= len(times) or times[i_ic] != want:
                raise ValueError(f"validation init {want} is not in the ERA5 store.")
            i_tg = i_ic + stride
            if i_tg >= len(times) or not _keep(i_tg):
                raise ValueError(f"validation init {year} +{hour} h has its "
                                 "target outside the store or in a test year.")
            yield int(year), i_ic, i_tg
        return
    windows = _resolve_windows(cfg, yml)
    if windows is None:
        n_days = _resolve_n_days(cfg, yml)
        windows = [(int(y), 0, n_days) for y in yml["train_years"]]
    for (year, day_offset, n_days) in windows:
        base = int(np.searchsorted(times, np.datetime64(f"{year}-01-01")))
        start = base + int(day_offset) * snaps_per_day
        for d in range(int(n_days) * snaps_per_day):
            i_ic, i_tg = start + d, start + d + stride
            if i_tg >= len(times):
                break
            if _keep(i_tg):
                yield year, i_ic, i_tg
        if getattr(cfg, "smoke", False):
            break


# Validation of a deck without a ``validation`` block (owner 2026-11-01).
_LEGACY_VALIDATION = {"years": [2014], "n_inits": 24, "init_stride_hours": 360}

# Internal (never a deck key): the validation deck's explicit init list.
_VAL_INITS_KEY = "_val_inits"


def wb_validation_spec(yml: dict) -> dict:
    """The deck's validation protocol (its block, or the legacy default)."""
    val = yml["validation"] if "validation" in yml else dict(_LEGACY_VALIDATION)
    if not isinstance(val, dict) or not {"years", "n_inits",
                                         "init_stride_hours"} <= set(val):
        raise ValueError("validation needs years, n_inits and init_stride_hours.")
    return val


def wb_validation_yaml(yml: dict, n_windows: int) -> dict:
    """The deck, with its training windows replaced by HELD-OUT ones.

    The ``validation`` block's single held-out year, scored with the test
    protocol (``n_inits`` single-time inits, ``init_stride_hours`` apart from
    1 January 00 UTC); a deck without the block validates on
    ``_LEGACY_VALIDATION`` (owner 2026-11-01: never on the test year).
    Everything else (grid, cadence, lead time, loss) is the deck's own, because
    a validation loss computed under a different protocol than the training
    loss is not comparable to it.
    """
    val = wb_validation_spec(yml)
    years = [int(y) for y in val["years"]]
    n, stride = int(val["n_inits"]), int(val["init_stride_hours"])
    if set(years) & {int(y) for y in (yml.get("eval_years") or [])}:
        raise ValueError("validation.years must not overlap eval_years.")
    if set(years) & {int(y) for y in (yml.get("train_years") or [])}:
        raise ValueError("validation.years must not overlap train_years.")
    if int(n_windows) != n:
        raise ValueError(f"--val-windows {n_windows} != validation.n_inits {n}.")
    out = dict(yml)
    out.pop("train_windows", None)
    out["train_years"] = years
    if len(years) != 1:
        raise ValueError("validation.years must name exactly one year "
                         "(the test protocol scores one year).")
    out[_VAL_INITS_KEY] = [[years[0], k * stride] for k in range(n)]
    return out


def validation_scoring_ranks(yml: dict, n_windows: int, nproc: int) -> int:
    """How many of the run's ``nproc`` ranks score the ``n_windows`` held-out
    windows; ranks at or above this index hold none and sit idle (they still
    join the reduction).

    User decisions 2026-11-09: held-out windows are never dropped, so the
    split must be exact; when they do not divide over every rank, the deck
    names a subset with ``validation.scoring_ranks`` (v9 decks: 8 ranks x 3 of
    24 windows on a 32-rank job). Voted rule (me, codex, GLM): an explicit key
    is a contract -- it must divide the windows and fit the job (a smaller job
    than the key is an error, never a silent fallback); with no key, every
    rank scores and the rank count must divide the windows. Errors name both
    counts.
    """
    n, nproc = int(n_windows), max(int(nproc), 1)
    key = wb_validation_spec(yml).get("scoring_ranks")
    if key is None:
        if n % nproc:
            raise ValueError(
                f"{n} validation windows do not divide evenly over {nproc} "
                "ranks; the split would drop some. Name a rank count that "
                "divides them in validation.scoring_ranks, or change the job's "
                "rank count or validation.n_inits.")
        return nproc
    if isinstance(key, bool) or not isinstance(key, int) or key < 1:
        raise ValueError(f"validation.scoring_ranks must be a positive integer, "
                         f"got {key!r}.")
    if key > nproc:
        raise ValueError(
            f"validation.scoring_ranks {key} exceeds the job's {nproc} ranks "
            f"({n} validation windows). Run on at least {key} ranks, or pass "
            "--val-windows 0 to skip validation.")
    if n % key:
        raise ValueError(
            f"{n} validation windows do not divide evenly over "
            f"validation.scoring_ranks {key}; the split would drop some.")
    return key


def _sharded_indices(cfg, yml, times, snaps_per_day, stride, rank, nproc):
    """This rank's contiguous shard of the ``(year, i_ic, i_tg)`` index list.

    #1286 fix B: the ERA5 index tuples are cheap (no GPU arrays), so we
    materialize the full ORDERED list here and hand each rank ONLY its slice —
    the loaders then build carries for that slice alone, never the global set.
    The partition is BIT-IDENTICAL to the previous
    ``shard_samples(build_all(), rank, nproc)`` (data_parallel.shard_samples,
    drop_remainder): contiguous ``per = n // nproc``, rank ``p`` gets
    ``idx[p*per:(p+1)*per]``.  Single process -> the full list.
    """
    idx = list(_training_sample_indices(cfg, yml, times, snaps_per_day, stride))
    if yml is not None and _VAL_INITS_KEY in yml:
        # Held-out windows: an EXACT split over the scoring ranks (every
        # window once, none dropped); the remaining ranks get none.
        k = validation_scoring_ranks(yml, len(idx), nproc)
        if nproc <= 1:
            # One logical trainer (incl. column-sharded runs, whose processes
            # pass their PHYSICAL rank with nproc=1): every process scores all.
            return idx
        if rank >= k:
            return []
        per = len(idx) // k
        return idx[rank * per:(rank + 1) * per]
    if nproc <= 1:
        return idx
    per = len(idx) // nproc          # drop_remainder: balanced shards
    start = rank * per
    return idx[start:start + per]


# --- local ERA5 snapshot cache (deck ``cache_dir``) --------------------------
# Variables a WB sample reads beyond the TrainingERA5Config defaults, measured
# with an xarray __getitem__ probe on the CAM6 deck (cloud + fluxes on),
# 2026-10-22. A variable missing here does not silently change training: the
# first-sample gate compares a cache-built sample against a remote-built one.
_ERA5_CACHE_EXTRA_STATE_VARS = (
    "2m_temperature", "land_sea_mask", "sea_surface_temperature")
_ERA5_CACHE_SURFACE_TARGET_VARS = (
    "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
    "mean_sea_level_pressure")
_ERA5_CACHE_CLOUD_VARS = (
    "specific_cloud_liquid_water_content", "specific_cloud_ice_water_content")
_ERA5_CACHE_FLUX_VARS = (
    "mean_eastward_turbulent_surface_stress",
    "mean_northward_turbulent_surface_stress",
    "mean_surface_latent_heat_flux",
    "mean_surface_sensible_heat_flux",
    "mean_surface_downward_long_wave_radiation_flux",
    "mean_surface_downward_short_wave_radiation_flux",
    "mean_surface_net_long_wave_radiation_flux",
    "mean_surface_net_short_wave_radiation_flux",
)
_CACHE_HEARTBEAT_S = 60      # builder touches its heartbeat this often
_CACHE_STALE_S = 15 * 60     # waiters give up when the heartbeat is this old
_CACHE_POLL_S = 30


def wb_era5_cache_root(yml):
    """The deck's ``cache_dir`` as an absolute path, or None (no cache).

    A relative path resolves against the repo root of the running code, never
    the working directory. ``LEGOESM_ERA5_LOCAL_CACHE=0`` switches it off.
    """
    root = yml.get("cache_dir")
    if not root or os.environ.get("LEGOESM_ERA5_LOCAL_CACHE") == "0":
        return None
    p = Path(root)
    return p if p.is_absolute() else _REPO / p


def _era5_store_groups(era5_cfg, sst_cfg):
    """``{store path: (pressure vars, surface vars)}`` a sample reads.

    Mirrors load_era5_slice's store choice: an empty cloud/flux store path
    means "read it from the state store".
    """
    groups = {}

    def add(path, pv=(), sv=()):
        p0, s0 = groups.get(path, ((), ()))
        groups[path] = (p0 + tuple(v for v in pv if v not in p0),
                        s0 + tuple(v for v in sv if v not in s0))

    state = era5_cfg.zarr_store
    add(state, era5_cfg.pressure_variables,
        tuple(era5_cfg.surface_variables) + _ERA5_CACHE_EXTRA_STATE_VARS)
    if era5_cfg.load_surface_targets:
        add(state, (), _ERA5_CACHE_SURFACE_TARGET_VARS)
    if sst_cfg.load_soil_moisture:
        add(state, (), ("volumetric_soil_water_layer_1",))
    if era5_cfg.load_cloud_condensate:
        add(era5_cfg.cloud_zarr or state, _ERA5_CACHE_CLOUD_VARS)
    if sst_cfg.load_surface_fluxes:
        add(sst_cfg.flux_zarr or state, (), _ERA5_CACHE_FLUX_VARS)
    if sst_cfg.load_surface_fluxes or sst_cfg.load_land_frac:
        # the loader falls back to the flux store for the land mask when the
        # state store lacks it; a store without it is simply not given one
        add(sst_cfg.flux_zarr or state, (), ("land_sea_mask",))
    return groups


def _ensure_era5_store_cache(era5_cfg, path, pv, sv, stamps, root):
    """Window-scoped local copy of ``path`` at exactly ``stamps``."""
    from legoesm.training.era5_to_state import (
        ensure_local_cache, open_era5_zarr)

    rt = np.asarray(open_era5_zarr(path).time.values, dtype="datetime64[ns]")
    idx = np.searchsorted(rt, stamps)
    hit = idx < len(rt)
    if not (hit.all() and np.array_equal(rt[idx], stamps)):
        raise ValueError(
            f"ERA5 store {path} lacks {int((~hit).sum()) or 'some'} of the "
            "requested analysis times; it cannot be cached for this deck.")
    fp = hashlib.sha256(json.dumps({
        "store": path, "pressure": list(pv), "surface": list(sv),
        "levels": [float(lv) for lv in era5_cfg.levels],
        "times": stamps.astype("int64").tolist(),
    }).encode()).hexdigest()
    cfg = era5_cfg._replace(
        zarr_store=path, pressure_variables=tuple(pv),
        surface_variables=tuple(sv))
    return ensure_local_cache(cfg, root / f"era5_{fp[:16]}",
                              time_selection=idx.tolist(), fingerprint=fp)


_HEARTBEAT_STARTED = set()
# Per-(base, rank) call count: every rank calls in the same order, so the
# count names one attempt across ranks and an earlier attempt's markers can
# never be read as this one's.
_BUILD_ATTEMPTS: dict = {}


def _start_job_heartbeat(beat):
    """Rank 0 touches ``beat`` every _CACHE_HEARTBEAT_S for the rest of the
    process: liveness is per JOB, so a rank waiting on a later load (training
    then validation) never mistakes a busy rank 0 for a dead one."""
    if beat in _HEARTBEAT_STARTED:
        return
    _HEARTBEAT_STARTED.add(beat)
    beat.parent.mkdir(parents=True, exist_ok=True)
    beat.touch()

    def _beat():
        while True:
            time.sleep(_CACHE_HEARTBEAT_S)
            beat.touch()

    threading.Thread(target=_beat, daemon=True).start()


def _wb_build_or_wait(build, base, rank, nproc):
    """Rank 0 runs ``build``; other ranks wait for it, then run it themselves
    (a complete cache returns at once). Waiters fail loudly when the builder
    reports failure or rank 0's job heartbeat goes stale."""
    if nproc <= 1:
        return build()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise RuntimeError(
            "the ERA5 cache needs SLURM_JOB_ID to coordinate ranks in a "
            "multi-process run; launch with srun or set "
            "LEGOESM_ERA5_LOCAL_CACHE=0.")
    # a requeued job keeps its id; the restart count keeps its markers fresh
    tag = (f"{job}.{os.environ.get('SLURM_STEP_ID', '0')}."
           f"{os.environ.get('SLURM_RESTART_COUNT', '0')}")
    beat = base.parent / f".heartbeat.{tag}"
    attempt = _BUILD_ATTEMPTS.get((base, rank), 0)
    _BUILD_ATTEMPTS[(base, rank)] = attempt + 1
    ready, failed = (base.with_name(f"{base.name}.{k}.{tag}.{attempt}")
                     for k in ("ready", "failed"))
    if rank == 0:
        _start_job_heartbeat(beat)
        try:
            out = build()
        except BaseException as exc:
            failed.write_text(repr(exc))
            raise
        ready.touch()
        return out
    t0 = time.time()
    while True:
        if failed.exists():
            raise RuntimeError(
                f"rank 0 failed to build the ERA5 cache: {failed.read_text()}")
        if ready.exists():
            return build()
        last = beat.stat().st_mtime if beat.exists() else t0
        if time.time() - last > _CACHE_STALE_S:
            raise RuntimeError(
                f"rank 0 went silent (no heartbeat at {beat} for "
                f"{_CACHE_STALE_S} s) while building the ERA5 cache; it "
                "probably died.")
        time.sleep(_CACHE_POLL_S)


def _store_size_gb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*")
               if f.is_file()) / 1e9


def _wb_local_stores(cfg, yml, era5_cfg, sst_cfg, times, snaps_per_day,
                     stride, rank, nproc, lead_offsets=None):
    """Local ``(ds, cloud_ds, flux_ds, at)`` replacing the remote stores, or
    None when the deck names no cache. ``at`` maps a remote time index to its
    position in the local state store; every mapping is verified by timestamp.
    """
    root = wb_era5_cache_root(yml)
    if root is None:
        return None
    from legoesm.training.era5_to_state import open_era5_zarr

    # Multi-lead samples read every intermediate lead's analysis too.
    _offs = tuple(lead_offsets or (stride,))
    all_idx = sorted({i for _, a, _b in _training_sample_indices(
        cfg, yml, times, snaps_per_day, stride)
        for i in (a, *(a + o for o in _offs))})
    if not all_idx:
        return None
    stamps = times[np.asarray(all_idx)]
    groups = _era5_store_groups(era5_cfg, sst_cfg)
    tag = hashlib.sha256(json.dumps([
        sorted((k, list(v[0]), list(v[1])) for k, v in groups.items()),
        [float(lv) for lv in era5_cfg.levels],
        stamps.astype("int64").tolist()]).encode()).hexdigest()[:16]
    logger.info("ERA5 local cache at %s: %d snapshots from %d store(s)",
                root, len(stamps), len(groups))
    import jax
    # Column-sharded runs pass nproc=1 (one logical trainer) from several
    # processes; the cache still needs one builder among all of them.
    paths = _wb_build_or_wait(
        lambda: {p: _ensure_era5_store_cache(era5_cfg, p, pv, sv, stamps, root)
                 for p, (pv, sv) in groups.items()},
        root / f".build_{tag}", rank, max(nproc, jax.process_count()))
    if rank == 0:
        for p, c in paths.items():
            logger.info("ERA5 cache %s -> %s (%.1f GB)", p, c, _store_size_gb(c))
    local = {p: open_era5_zarr(str(c)) for p, c in paths.items()}
    ds_l = local[era5_cfg.zarr_store]
    lt = np.asarray(ds_l.time.values, dtype="datetime64[ns]")
    pos = np.minimum(np.searchsorted(lt, stamps), len(lt) - 1)
    if not np.array_equal(lt[pos], stamps):
        raise RuntimeError(
            f"ERA5 cache {paths[era5_cfg.zarr_store]} does not hold every "
            "requested analysis time; delete it and rerun.")
    at = dict(zip(all_idx, pos.tolist())).__getitem__
    state = era5_cfg.zarr_store
    cloud_l = (local[era5_cfg.cloud_zarr or state]
               if era5_cfg.load_cloud_condensate else None)
    flux_l = (local[sst_cfg.flux_zarr or state]
              if sst_cfg.load_surface_fluxes or sst_cfg.load_land_frac
              else None)
    return ds_l, cloud_l, flux_l, at


def _assert_same_sample(remote, cached):
    """Hard error unless the cache-read inputs of the first sample equal the
    remote-read ones exactly (structure, dtype, shape, every value; NaN == NaN).
    Inputs, not built samples: a GPU build is not bit-reproducible run to run."""
    import jax

    ra, rt = jax.tree.flatten(remote)
    ca, ct = jax.tree.flatten(cached)
    if rt != ct:
        raise RuntimeError(
            "ERA5 cache gate: the cache-read inputs have a different "
            "structure than the remote-read ones.")
    for k, (a, b) in enumerate(zip(ra, ca)):
        a, b = np.asarray(a), np.asarray(b)
        same = (a.dtype == b.dtype and a.shape == b.shape and np.array_equal(
            a, b, equal_nan=a.dtype.kind in "fc"))
        if not same:
            raise RuntimeError(
                f"ERA5 cache gate: leaf {k} of the first sample differs "
                f"between cache and remote store (dtype {a.dtype}/{b.dtype}, "
                f"shape {a.shape}/{b.shape}). Set LEGOESM_ERA5_LOCAL_CACHE=0 "
                "to train from the remote store.")
    logger.info("ERA5 cache gate passed: first sample inputs identical to remote.")


def _sample_inputs(era5_cfg, sst_cfg, i_ic, i_tg, ds, cloud_ds, flux_ds, at,
                   lead_offsets=None):
    """The three ERA5 slices one WB sample is built from (IC, target, and the
    IC-time surface/forcing slice). The loaders build from these and the cache
    gate compares them, so the gate checks exactly what training reads.

    With ``lead_offsets`` (snapshots after ``i_ic``) the target is the TUPLE
    of every lead's slice; the last offset is ``i_tg - i_ic``."""
    from legoesm.training.era5_to_state import load_era5_slice

    def _state(i):
        return load_era5_slice(era5_cfg, at(i), ds=ds, cloud_ds=cloud_ds)
    if lead_offsets is not None and i_ic + lead_offsets[-1] != i_tg:
        raise ValueError(f"last lead offset {lead_offsets[-1]} != {i_tg - i_ic}")
    tg = (_state(i_tg) if lead_offsets is None else tuple(
        _state(i_ic + o) for o in lead_offsets))
    return (_state(i_ic), tg,
            load_era5_slice(sst_cfg, at(i_ic), ds=ds, flux_ds=flux_ds))


def _sample_to_host(sample):
    """Pull a built ``(ic, target, forcing)`` off-device to host numpy leaves.

    #1286 fix A: the per-run ``samples`` list is kept host-resident so the whole
    training set is NOT parked in device memory; the training loop
    ``device_put``s one sample at a time.  ``jax.device_get`` converts every
    device-array leaf to numpy and passes non-array leaves through unchanged;
    the build's transient device allocation is freed once this returns.
    """
    import jax
    return jax.device_get(sample)


def _load_run_amip():
    """Exec scripts/run/run_amip.py as a module to reuse its arg parser + config builder."""
    path = _REPO / "scripts" / "run" / "run_amip.py"
    spec = importlib.util.spec_from_file_location("run_amip_for_scale", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _validated_wb_radiation(cfg, yml) -> str:
    """The WB campaign's radiation backend, pinned to rrtmgp.

    Shared by both training cores so neither can drift; ``--smoke`` keeps the
    cheap gray path (see campaign_driver.validate_campaign_radiation).
    """
    from legoesm.training.campaign_driver import validate_campaign_radiation

    return validate_campaign_radiation(
        str(yml.get("radiation", "rrtmgp")), campaign="wb",
        smoke=bool(getattr(cfg, "smoke", False)),
    )


def wb_mpas_level(yml) -> int:
    """The deck's ``mpas_level`` (icosahedral subdivision level of the MPAS
    Voronoi mesh, nCells = 10*4**L + 2) for the MPAS core; required, an
    int >= 1 (voted 3-0)."""
    n = yml.get("mpas_level")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("training_core 'mpas' needs the deck key mpas_level "
                         f"(icosahedral subdivision level, int >= 1); got {n!r}")
    return n


def _gridpoint_argv(cfg, yml):
    """run_amip grid flags for the grid-point training cores: lat-lon C-grid
    (``n_lat``) or the MPAS mesh (``mpas_level``)."""
    core = getattr(cfg, "training_core", "latlon")
    if core == "latlon":
        return ["--grid-type", "latlon", "--discretization", "latlon_cgrid",
                "--resolution", str(int(yml["n_lat"]))]
    if core == "mpas":
        return ["--grid-type", "mpas", "--discretization", "mpas",
                "--resolution", str(wb_mpas_level(yml))]
    raise ValueError(f"no grid-point config for training_core {core!r}")


def build_latlon_config(cfg, yml):
    """ExperimentConfig for a grid-point PE run (lat-lon C-grid or MPAS, per
    ``cfg.training_core``), via run_amip's parser."""
    # Convection (user decisions 2026-11-06): MPAS runs Zhang-McFarlane, so a
    # deck naming none resolves to it, logged and written back into the deck
    # (the run's resolved config).  The lat-lon PhysicsPipeline
    # lane refuses ZM (it discards ZM's momentum transport) and the scheme
    # shapes the carry in every mode, so a deck there must name one.
    if getattr(cfg, "training_core", "latlon") == "mpas":
        from legoesm.training.aimip_params import resolve_convection
        resolve_convection(yml, "convection")
    elif not str(yml.get("convection") or "").strip():
        raise ValueError(
            "the grid-point (lat-lon) lane needs a named "
            "convection scheme (top-level 'convection'); there is no default "
            "here: zhang_mcfarlane, the default elsewhere, is refused on this "
            "lane.")
    ra = _load_run_amip()
    # The pure-dycore WB mode (neural_gcm) replaces the physics pipeline with
    # a neural net -- their rollout runs NO boundary-layer scheme, so the
    # turbulence field feeds ONLY _create_friction (fric_decay), nothing else
    # (dt/grid/sigma/dycore are turbulence-independent; physics_pipeline is
    # unused for these modes).  Declare turbulence="none" for them so the #931
    # double-count gate KEEPS the Held-Suarez Rayleigh drag ON -- that
    # fric_decay is their SOLE #797 adjoint dissipation of the otherwise
    # undamped dycore (the epoch-0 zero-init rollout is the bare dycore).  A
    # "louis" label would gate it to a no-op and reintroduce the NaN-gradient
    # blow-up (#797 bug 11).  Verified byte-identical to the pre-#931 always-on
    # drag: turbulence="none" reproduces the exact HS Rayleigh fric_decay while
    # leaving dt/grid/sigma unchanged.  Physics mode genuinely runs louis and
    # keeps it (louis owns BOTH the surface stress and the adjoint damping).
    _mode = getattr(cfg, "mode", None)
    _turbulence = ("none" if _mode == "neural_gcm"
                   else yml.get("turbulence", "louis"))
    argv = [
        *_gridpoint_argv(cfg, yml),
        "--nlev", str(int(yml["nlev"])),
        "--vertical-coord", "sigma",
        "--dt", str(float(yml["dt"])),
        # WB is a campaign: rrtmgp, unless this is a --smoke wiring check. The
        # lat-lon path forwarded the raw key, so a production WB config could
        # still run gray while the spectral path was pinned (codex).
        "--radiation", _validated_wb_radiation(cfg, yml),
        "--convection", str(yml["convection"]),
        "--turbulence", str(_turbulence),
        "--microphysics", str(yml.get("microphysics", "kessler")),
        "--gravity-wave-drag", str(yml.get("gravity_wave_drag", "hines")),
        # run_amip's --rad-update-steps defaults to None (its main() auto-sets
        # None -> floor(3600/dt) inside _postprocess_args, which we deliberately
        # skip here — it enforces AMIP forcing-path args the WB/ERA5 path lacks).
        # Pass an explicit value so cfg.rad_update_steps is a valid int (the
        # driver's _prepare_run_context reads it bare): radiation every step (1)
        # unless the YAML overrides.
        "--rad-update-steps", str(int(yml.get("rad_update_steps", 1))),
    ]
    # Prognostic sea-ice skin (#2106): auto unless the deck sets true/false.
    _skin = yml.get("ice_skin_prognostic", "auto")
    if _skin is True:
        argv.append("--ice-skin-prognostic")
    elif _skin is False:
        argv.append("--no-ice-skin-prognostic")
    elif _skin != "auto":
        raise ValueError(
            f"ice_skin_prognostic must be true, false or auto; got {_skin!r}")
    # Pressure-surface A_h T diffusion (run_amip's flag; default off adds
    # nothing to argv).  The spectral key is refused on this core.
    from legoesm.training.campaign_driver import pressure_surface_flags
    if pressure_surface_flags(yml, "latlon", where="WB campaign YAML")[
            "latlon_ah_pressure_surfaces"]:
        argv.append("--latlon-ah-pressure-surfaces")
    parsed = ra.build_arg_parser().parse_args(argv)
    return resolve_training_ice_skin(ra.build_config_from_args(parsed))


def resolve_training_ice_skin(config):
    """Resolve the ice-skin "auto" once for a trainer, as ModelDriver.setup
    would for a single-process run, so the ERA5 carries, the physics pipeline
    and the driver context all see the same explicit value."""
    from legoesm.driver.config import (
        resolve_ice_skin_prognostic, resolve_sea_ice_albedo_scheme)
    on, why = resolve_ice_skin_prognostic(config)
    config = config._replace(ice_skin_prognostic=on)
    config = config._replace(
        sea_ice_albedo_scheme=resolve_sea_ice_albedo_scheme(config))
    logger.info("  Sea-ice albedo scheme: %s (ice skin %s: %s)",
                config.sea_ice_albedo_scheme, "ON" if on else "OFF", why)
    return config


# --- campaign-YAML key validation (2026-08-24) ------------------------------
# Every top-level key this training path actually reads.  A key outside this
# set is a HARD ERROR: the lr/optimizer keys sat inert in the decks for a
# whole campaign (v2 trained at 3e-4 while its deck said 1.5e-3), and a typo
# like ``learning_rate`` would silently reintroduce exactly that.
_WB_CONSUMED_TOP_KEYS = frozenset({
    "batch_windows", "classical", "convection", "n_val_windows", "dt",
    "mpas_level", "ema_decay", "era5_cadence_hours",
    "cache_dir", "era5_cloud_condensate", "era5_cloud_zarr", "era5_flux_zarr",
    "era5_flux_climatology", "era5_soil_moisture", "era5_surface_fluxes",
    "era5_drag_map", "interactive_sea_fluxes",
    "era5_sea_ice_climatology",
    "era5_zarr", "eval_years", "learned_position_embedding",
    "near_surface_head",
    "grad_accum", "grad_clip_norm", "grad_clip_per_part", "gravity_wave_drag",
    "ice_skin_prognostic", "loss", "lr",
    "microphysics", "n_epochs", "n_lat", "n_lon", "n_training_days",
    "neural_gcm", "nlev", "optimizer", "rad_update_steps", "radiation",
    "sfno_full",
    "shuffle_seed", "smoke_radiation", "spectral", "state_cache_dir",
    "train_windows",
    "train_years", "turbulence", "validation", "warmup_steps", "weight_decay",
    # pressure-surface T damping, one per core (campaign_driver.
    # pressure_surface_flags; refused on the other core)
    "latlon_ah_pressure_surfaces", "spectral_t_damping_pressure_surfaces",
})
# Deck metadata this trainer never reads but the decks legitimately carry
# (documentation / other tooling).  Kept OUT of the consumed set so the
# distinction stays visible; anything here is tolerated, not honoured.
# ``n_val_windows`` moved to the consumed set: the trainer reads it itself
# (it used to be honoured only via run_weatherbench_campaign.py's
# --val-windows, so a direct launch trained unscored).
_WB_METADATA_TOP_KEYS = frozenset({"grid"})
# Exactly the keys _spectral_pe_config + the dt / segment_remat lookups read
# from the ``spectral`` block.  ``si_substep`` (typo) silently reverting a deck to the
# unstable full step is the same defect class as the inert lr.
_WB_SPECTRAL_KEYS = frozenset({
    "n_max", "dt", "hyperdiff_coeff", "hyperdiff_order", "time_integrator",
    "semi_implicit", "si_T_ref", "si_alpha", "si_substeps", "sponge_sigma",
    "sponge_tau", "spectral_filter_order", "spectral_filter_strength",
    "fix_mass", "anchor_mass_to_initial", "vertical_advection_scheme",
    "frictional_heating", "segment_remat", "dycore", "speedy_match_smoothing_step_s",
    "speedy_time_filter", "speedy_tracer_cell_width", "speedy_tracer_substeps",
})
# Exactly the keys the classical / neural_gcm builders read from their
# nested blocks (#1663 review: these were unvalidated, so a nested typo like
# ``nn_hiden`` silently fell back to the default -- the inert-key defect class).
_WB_CLASSICAL_KEYS = frozenset({
    "cld_macmic_num_steps",
    "cloud", "clubb_liquid_partition", "clubb_top_press_hpa", "convection", "gwd", "microphysics",
    "convective_rain_to_surface", "orbital_insolation",
    "param_fixed", "param_init",
    "rad_update_interval_steps", "rrtmgp_column_chunk_size",
    "aerosol_ccn_file", "aerosol_climatology_years", "aerosol_file",
    "aerosol_reference_aod",
    "rrtmgp_compute_fp32", "rrtmgp_gpoint_batch_size", "rrtmgp_overhead_layer",
    "volcanic_aerosol_file", "volcanic_aerosol_lw",
    "spatial_init_std",
    "spatial_seed", "spatial_surface", "surface_bulk", "trainable_schemes",
    "turbulence",
})
# The ``sfno_full`` block (mode sfno_full): the smooth humidity clip's width,
# the emulator's one step [h], whether its filter also smooths ln(p_s), and
# whether the network predicts the next state or the change.
_WB_SFNO_FULL_KEYS = frozenset({"clip_q_width_kg_kg", "step_hours", "filter_lnps",
                                "predicts"})
# The only ``spectral`` keys mode sfno_full reads (no dycore runs).
_WB_SFNO_FULL_SPECTRAL_KEYS = frozenset({
    "n_max", "spectral_filter_strength", "spectral_filter_order"})
# sfno_full's step range [h] (user 2026-12-04: 6 h to one day).
WB_SFNO_FULL_STEP_HOURS_RANGE = (6, 24)
_WB_NEURAL_KEYS = frozenset({
    "surface_drag", "surface_drag_scheme", "surface_drag_confounded",
    "nn_hidden", "nn_layers", "spatial_embedding", "land_inputs",
    "prune_unused_weights",
    "scales",                # read by the trainer (training/column_units.py)
    "flow_inputs", "nn_blocks", "top_layers_without_output", "input_limit",
})


def wb_prune_unused_weights(ov: dict) -> bool:
    """The learned-arm block's ``prune_unused_weights`` (user 2026-11-06):
    weights the configured loss cannot reach are not created (the column
    network's kept outputs are derived from the loss config).  Must be a
    bool; absent = False (the layout of every run before it)."""
    v = ov.get("prune_unused_weights", False)
    if not isinstance(v, bool):
        raise ValueError(f"prune_unused_weights must be true or false, got {v!r}")
    return v


def wb_neural_network_options(ov: dict, core: str) -> dict:
    """The learned-arm block's ``flow_inputs`` (vorticity, divergence and
    horizontal gradients as inputs; absent = False), ``nn_blocks`` (residual
    blocks in place of ``nn_layers``; absent = 0), ``top_layers_without_output``
    (absent = 0) and ``input_limit`` (no input farther than this many standard
    deviations of ``scales.inputs`` from its mean; absent = no limit), as options
    of the network.  Spectral core only."""
    flow, blocks = ov.get("flow_inputs", False), ov.get("nn_blocks", 0)
    top, limit = ov.get("top_layers_without_output", 0), ov.get("input_limit")
    if not isinstance(flow, bool):
        raise ValueError(f"flow_inputs must be true or false, got {flow!r}")
    for name, n in (("nn_blocks", blocks), ("top_layers_without_output", top)):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"{name} must be an integer >= 0, got {n!r}")
    if blocks and "nn_layers" in ov:
        raise ValueError("nn_blocks replaces nn_layers: state only one of them")
    if core != "spectral" and (flow or blocks or top or limit is not None):
        raise ValueError("flow_inputs, nn_blocks, top_layers_without_output and "
                         f"input_limit run on the spectral core only, not on {core!r}")
    held = None
    if limit is not None:
        from legoesm.atmosphere.physics.neural_physics import input_scales
        if (isinstance(limit, bool) or not isinstance(limit, (int, float))
                or not 1.0 <= limit < float("inf")):
            raise ValueError(f"input_limit must be a number >= 1, got {limit!r}")
        if "scales" not in ov:
            raise ValueError("input_limit needs neural_gcm.scales (mean and "
                             "standard deviation of every input)")
        given = ov["scales"]["inputs"]
        held = (*input_scales(given, len(given["T"]["mean"]), flow), limit)
    return dict(flow_inputs=flow, n_blocks=blocks, top_layers_without_output=top,
                input_range=held)


def wb_ema_decay(yml: dict) -> float:
    """The deck's ``ema_decay`` (v9 vote 2026-11-06): when > 0 the trainer
    keeps an exponential moving average of the trained weights
    (training/ema.py), saves it beside every checkpoint and validates it.
    A number in [0, 1); absent = 0 = no EMA (every run before it)."""
    v = yml.get("ema_decay", 0.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v < 1.0:
        raise ValueError(f"ema_decay must be a number in [0, 1), got {v!r}")
    return float(v)


def _pinned_morrison_config(active: set, param_fixed: dict) -> dict | None:
    """``{scheme_key: MorrisonConfig}`` as the run builds it from the deck
    pins, when Morrison is active; None otherwise."""
    key = "atm.micro.MorrisonConfig"
    if key not in active:
        return None
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.core.param_overrides import apply_param_overrides
    return {key: apply_param_overrides(MorrisonConfig(),
                                       dict(param_fixed.get(key, {})))}


def _pinned_trainable_names(param_fixed: dict) -> set:
    """Deck-pinned fields that are ALSO registered trainable parameters.

    Most pins are structural (an overlap choice, a sub-column count, a switch)
    and have no leaf to exclude. The few that overlap must be excluded from the
    trainable bundle: the pin is spliced after the trained value, so such a
    leaf would be optimized, never reach the model, and still show up as
    "trained" in the run's parameter report.
    """
    from legoesm.training.param_collector import build_registry
    known = {m.qualified_name for m in build_registry()}
    return {f"{key}.{field}" for key, fields in param_fixed.items()
            for field in fields} & known


def wb_learned_position_embedding(yml: dict) -> bool:
    """The deck's top-level ``learned_position_embedding``: whether every
    learned part (the arm's network with ``spatial_embedding``, the
    near-surface head) carries a learned per-location embedding.  Required
    wherever one could exist, so no run picks it up from a default."""
    v = yml.get("learned_position_embedding")
    if not isinstance(v, bool):
        raise ValueError("learned_position_embedding must be stated in the "
                         f"deck as true or false (the ablation), got {v!r}")
    return v


def wb_needs_land_frac(mode: str, yml: dict) -> bool:
    """Whether the WB sample loader must carry an ERA5 land fraction.

    True for the classical ``physics`` arm (convection's land branch),
    when the top-level ``era5_surface_fluxes`` flag is on (the flux planes
    ship with the mask) or when the selected learned arm's block enables
    ``spatial_embedding`` (the land fraction is one of its static inputs),
    or when the ERA5 sea-ice climatology is selected (it is zeroed on land).
    """
    if (mode == "physics" or bool(yml.get("era5_surface_fluxes", False))
            or yml.get("near_surface_head") is not None
            or yml.get("era5_sea_ice_climatology") is True):
        return True
    if mode == "neural_gcm":
        ov = yml.get(mode, {}) or {}
        return bool(ov.get("spatial_embedding", False)
                    or ov.get("land_inputs", False))
    return False


# Loss-block keys the WB TRAINER reads itself (not LossConfig fields).
_WB_TRAINER_LOSS_KEYS = frozenset({"train_leads_hours", "train_curriculum_hours",
                                   "lead_weighting"})


def validate_wb_campaign_yaml(yml: dict) -> None:
    """Refuse a campaign YAML carrying keys this training path does not read.

    Unknown keys raise with a nearest-match hint.  Covers the top level and
    the ``spectral``, ``loss``, ``classical`` and ``neural_gcm``
    blocks (#1663: the last two were unchecked, so a nested typo silently
    defaulted).
    """
    import difflib

    # Common synonyms difflib's ratio cannot reach (``learning_rate`` vs
    # ``lr`` share two characters).
    aliases = {"learning_rate": "lr", "epochs": "n_epochs",
               "weight-decay": "weight_decay", "grad_clip": "grad_clip_norm"}

    def _reject(unknown, known, where):
        # Suggestions draw ONLY from consumed keys — pointing a typo at a
        # tolerated-metadata key would "fix" it into a knob that does nothing
        # (GLM review). Advisory only: nothing is auto-translated.
        hints = []
        lower_map = {kk.lower(): kk for kk in known}
        for k in sorted(unknown):
            if k in aliases and aliases[k] in known:
                close = [aliases[k]]
            else:
                # match case-insensitively so ``w_t`` suggests ``w_T``
                close = [lower_map[m] for m in difflib.get_close_matches(
                    k.lower(), list(lower_map), n=1)]
            hints.append(f"{k!r}" + (f" (did you mean {close[0]!r}?)"
                                     if close else ""))
        raise SystemExit(
            f"unknown {where} key(s) in campaign YAML: {', '.join(hints)}. "
            "Keys this trainer does not read are a hard error: inert deck "
            "keys are how the wb_classical_v2 campaign trained at the wrong "
            "learning rate.")

    top_known = _WB_CONSUMED_TOP_KEYS | _WB_METADATA_TOP_KEYS
    unknown = set(yml) - top_known
    if unknown:
        _reject(unknown, sorted(_WB_CONSUMED_TOP_KEYS), "top-level")
    spec = yml.get("spectral") or {}
    unknown = set(spec) - _WB_SPECTRAL_KEYS
    if unknown:
        _reject(unknown, sorted(_WB_SPECTRAL_KEYS), "spectral-block")
    # Loss block: make_loss_config silently DROPS keys outside
    # LossConfig._fields ("if k in valid"), so a ``w_t`` typo would fall back
    # to the default weight — the same inert-key failure mode (codex + GLM).
    loss = yml.get("loss") or {}
    if loss:
        from legoesm.training.losses import LossConfig

        _loss_known = set(LossConfig._fields) | _WB_TRAINER_LOSS_KEYS
        unknown = set(loss) - _loss_known
        if unknown:
            _reject(unknown, sorted(_loss_known), "loss-block")
    # Nested per-scheme blocks (#1663): typo'd keys here silently defaulted.
    for _blk, _known in (("classical", _WB_CLASSICAL_KEYS),
                         ("neural_gcm", _WB_NEURAL_KEYS),
                         ("sfno_full", _WB_SFNO_FULL_KEYS)):
        _b = yml.get(_blk) or {}
        _u = set(_b) - _known
        if _u:
            _reject(_u, sorted(_known), f"{_blk}-block")


def make_loss_config(cfg, yml):
    from legoesm.training.losses import LossConfig, check_q_resid_scale_lev_floor
    lb = dict(yml.get("loss", {}))
    valid = set(LossConfig()._fields)
    kwargs = {k: (tuple(v) if isinstance(v, list) else v)
              for k, v in lb.items() if k in valid}
    lc = LossConfig(**kwargs)
    check_q_resid_scale_lev_floor(lc)     # a bad deck fails here, not at step 1
    # The WB objective (combined_loss on one deterministic rollout) has no
    # persistence-normalised or ensemble branch; refuse rather than ignore.
    unsupported = [name for name, on in (
        ("persistence_normalize", lc.persistence_normalize),
        ("ensemble_size > 1", lc.ensemble_size > 1),
        ("w_afcrps > 0", lc.w_afcrps > 0.0),
    ) if on]
    if unsupported:
        raise ValueError(
            f"WeatherBench training does not implement {unsupported}; these "
            "loss settings would be silently ignored. Remove them from the deck.")
    # A negative scale flips the sign of the |error| (CRPS) terms, which divide
    # by the scale itself rather than its square, so the loss would reward error.
    negative = [f for f in ("T_scale", "wind_scale", "q_scale", "ps_scale",
                            "T_resid_scale", "wind_resid_scale",
                            "q_resid_scale", "ps_resid_scale")
                if getattr(lc, f) < 0.0]
    if negative:
        raise ValueError(f"WeatherBench loss scales must be >= 0, got negative {negative}.")
    return lc


def _spectral_pe_config(yml):
    """SpectralPEConfig for the WB spectral training core, from ``yml["spectral"]``.

    Defaults mirror the AIMIP spectral trainer's proven values
    (``NeuralGCMSpectralConfig``: hyperdiff 2.5e15 order-2, exponential filter
    0.01/8) with ONE deliberate difference: ``semi_implicit`` defaults **True**
    — the whole point of the spectral core is the Hoskins–Simmons SI step whose
    implicit gravity-wave treatment keeps the training ADJOINT bounded (#817
    blocker 1; the explicit lat-lon core's adjoint grows ~x1.3/step).  Set
    ``spectral: {semi_implicit: false}`` to opt back into the explicit
    integrator (then use an explicit-CFL-safe ``spectral.dt``).

    Conservation knobs are forwarded so the WB lane can run the SAME
    conserved-quantity constraints as the AMIP/AIMIP lane
    (``run_aimip._build_spectral_config`` forwards the identical four keys):
    the dry-mass anchor (``fix_mass`` + ``anchor_mass_to_initial``, both
    honoured by ``spectral_rollout``, which recomputes the target mass from
    each rollout's own initial state) and the energy numerics
    (``vertical_advection_scheme``, ``frictional_heating``).  Defaults are
    ``SpectralPEConfig``'s own, so every existing WB run is byte-identical:
    the anchor stays OFF unless a YAML asks for it, and the energy-conserving
    Simmons-Burridge transport + frictional heating stay ON (the code default
    since the -0.48 K/day upwind T leak was measured).
    """
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import SpectralPEConfig
    from legoesm.training.campaign_driver import pressure_surface_flags
    from legoesm.atmosphere.physics.microphysics.config import (
        condensate_mass_species)

    _PE_DEFAULTS = SpectralPEConfig()
    spec = dict(yml.get("spectral", {}))
    return SpectralPEConfig(
        # Trained-model dynamics: the Orszag 2/3 cut of the existing WB
        # checkpoints, pinned (vote 2026-11-27) against the library default
        # flip to 1.0 (CAM-EUL full band).
        dealiasing_fraction=0.667,
        hyperdiff_coeff=float(spec.get("hyperdiff_coeff", 2.5e15)),
        hyperdiff_order=int(spec.get("hyperdiff_order", 2)),
        time_integrator=str(spec.get("time_integrator", "ssp_rk3")),
        semi_implicit=bool(spec.get("semi_implicit", True)),
        si_T_ref=float(spec.get("si_T_ref", 300.0)),
        si_alpha=float(spec.get("si_alpha", 0.5)),
        si_substeps=int(spec.get("si_substeps", 1)),
        sponge_sigma=float(spec.get("sponge_sigma", 0.1)),
        sponge_tau=float(spec.get("sponge_tau", 0.0)),
        spectral_filter_order=int(spec.get("spectral_filter_order", 8)),
        spectral_filter_strength=float(spec.get("spectral_filter_strength", 0.01)),
        fix_mass=bool(spec.get("fix_mass", _PE_DEFAULTS.fix_mass)),
        anchor_mass_to_initial=bool(spec.get(
            "anchor_mass_to_initial", _PE_DEFAULTS.anchor_mass_to_initial)),
        vertical_advection_scheme=str(spec.get(
            "vertical_advection_scheme",
            _PE_DEFAULTS.vertical_advection_scheme)),
        frictional_heating=bool(spec.get(
            "frictional_heating", _PE_DEFAULTS.frictional_heating)),
        # Top-level deck key (DycoreConfig / run_amip name); default off.
        T_damping_pressure_surfaces=pressure_surface_flags(
            yml, "spectral", where="WB campaign YAML")[
                "spectral_t_damping_pressure_surfaces"],
        # the classical physics' condensate-mass declaration (P3: rime
        # slots are not mass); same key and default as the scheme build
        condensate_species=condensate_mass_species(str(
            yml.get("classical", {}).get("microphysics", "sundqvist"))),
    )


def _build_mode_components_spectral(cfg, yml, column_mesh=None):
    """Spectral (Gaussian + semi-implicit) training-core components (#817).

    Same 7-tuple contract as the lat-lon path, with the rollout routed through
    the differentiable spectral PE core (``spectral_rollout`` +
    ``_make_spectral_integrator``, #829): the SI step treats the fast
    gravity-wave terms implicitly, so the training adjoint stays bounded where
    the explicit lat-lon core's grows ~x1.3/step (#817 blocker 1) — and the
    Gaussian grid has no pole-cell CFL clamp, so ``dt`` stays at the configured
    value (1800 s default under SI) instead of collapsing to seconds, which is
    what turned a 6 h lead into thousands of BPTT steps (blocker 2's
    amplifier).

    The returned ``make_run_seg(trainable).raw(ic, n_steps, forcing)`` maps a
    Gaussian-grid SegmentCarry through carry->spectral -> SI rollout ->
    spectral->carry, so the trainer's ``combined_loss(pred, target)`` and the
    data-parallel loop are unchanged.  ``model`` is None (the functional
    spectral rollout has no model object; only the WB2 pointer hook received
    it).
    """
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.training.model_registry import build_variant
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        compute_sponge_factor, compute_spectral_filter,
    )
    from legoesm.training.neural_gcm_spectral import (
        carry_to_spectral_state,
        spectral_state_to_carry,
        spectral_rollout,
        make_column_mlp_spectral_physics,
        make_physics_params_spectral_physics,
    )

    spec = dict(yml.get("spectral", {}))
    dycore = spec.get("dycore", "spectral_pe")
    if dycore not in ("spectral_pe", "speedy"):
        raise ValueError(f"unknown WB spectral dycore {dycore!r}")
    if dycore == "speedy" and cfg.mode not in ("physics", "neural_gcm"):
        raise ValueError("WB SPEEDY is implemented for the classical physics and "
                         "the column network (neural_gcm) only")
    # Step [s] of the spectral PE run whose smoothing (this deck's filter and
    # hyperdiffusion) SPEEDY applies as a rate; absent = SPEEDY's own.
    match_step = spec.get("speedy_match_smoothing_step_s")
    if match_step is not None and dycore != "speedy":
        raise ValueError("spectral.speedy_match_smoothing_step_s needs dycore: speedy")
    # Robert-Asselin coefficient of the SPEEDY arm, required so that the deck
    # and the run fingerprint name it (CAM's spectral core: 0.06, eul_tfilt_eps).
    # SPEEDY's second coefficient is not offered: with wil < 1 its in-place form
    # slows the dynamics, 4.4 % at rob 0.2, wil 0.53 (docs/speedy_dycore.md).
    time_filter = spec.get("speedy_time_filter")
    if (time_filter is not None) != (dycore == "speedy"):
        raise ValueError("spectral.speedy_time_filter is required with dycore: "
                         "speedy and has no meaning without it")
    # Tracer transport of the SPEEDY arm: narrowest cell near the poles in
    # meridional spacings (absent = no merging) and sub-steps per time step.
    tracers = {k: spec[f"speedy_{k}"] for k in ("tracer_cell_width", "tracer_substeps")
               if f"speedy_{k}" in spec}
    if tracers and dycore != "speedy":
        raise ValueError(f"spectral.speedy_{next(iter(tracers))} needs dycore: speedy")
    n_max = int(spec.get("n_max", max(21, int(yml["n_lat"]) // 3)))
    nlev = int(yml["nlev"])
    grid = create_gaussian_grid(n_max)
    sigma = create_sigma_coordinate(nlev)
    pe_config = _spectral_pe_config(yml)
    speedy_context = None
    if dycore == "speedy":
        from legoesm import constants
        from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
        if not 0.0 <= time_filter < 0.5:
            raise ValueError(f"spectral.speedy_time_filter out of range: {time_filter!r}")
        speedy_cfg = sp.SpeedyDycoreConfig(
            rgas=constants.R_d, akap=constants.kappa, grav=constants.g,
            condensate_species=pe_config.condensate_species,
            # isothermal 300 K semi-implicit reference (max(1, sigma) = 1; gamma
            # still sets the orographic diffusion correction): with SPEEDY's own
            # profile and filter 900 s runs with CAM6 physics blew up
            tref_surface=300.0, tref_sigma_floor=1.0,
            rob=float(time_filter), wil=1.0,
            pe_smoothing=None if match_step is None else (
                float(match_step), pe_config.hyperdiff_coeff, pe_config.hyperdiff_order,
                pe_config.spectral_filter_strength, pe_config.spectral_filter_order),
            **tracers)
        speedy_context = (sp.speedy_operators(grid, sigma, speedy_cfg), speedy_cfg)
    # Nested recomputation over the multi-lead forecast (owner 2026-11-04:
    # recompute, never truncate): each segment keeps only its entering state
    # and is re-run in the backward pass.  Same gradient, less memory.
    _seg_remat = spec.get("segment_remat", False)
    if not isinstance(_seg_remat, bool):
        raise ValueError(f"spectral.segment_remat must be true or false, got {_seg_remat!r}")
    if _seg_remat and dycore == "speedy" and cfg.mode == "neural_gcm":
        raise ValueError("spectral.segment_remat scans the segments from a plain "
                         "state; SPEEDY's column network hands on two time levels.")
    # No pole-cell clamp on the Gaussian grid.  The SI step is NOT stable at
    # arbitrary dt: only the linear gravity-wave subsystem is implicit, and
    # the explicit RK3 advection has a spectral CFL bound
    # (u * n_max * dt_sub / a < sqrt(3), dt_sub = dt / si_substeps).  Measured
    # 2026-08-23 at T63: dt=1800 with si_substeps=1 blows up exponentially
    # within 12 steps (any level count); dt<=900, or dt=1800 with
    # si_substeps>=3, is stable.  Campaign YAMLs must satisfy the bound —
    # gated by tests/unit/test_wb_campaign_dt_stability.py.
    dt = float(spec.get("dt", 1800.0 if pe_config.semi_implicit else 600.0))

    sponge_factor = None
    if pe_config.sponge_tau > 0:
        sponge_factor = compute_sponge_factor(
            sigma.sigma_full, pe_config.sponge_sigma, pe_config.sponge_tau, dt)
    spectral_filter = None
    if pe_config.spectral_filter_strength > 0:
        spectral_filter = compute_spectral_filter(
            grid.ls, grid.n_max,
            order=pe_config.spectral_filter_order,
            cutoff_fraction=pe_config.spectral_filter_strength)

    loss_config = make_loss_config(cfg, yml)

    # Mode -> (params pytree, physics_fn factory, does the fn take forcing?).
    # The learned fns (column MLP / SFNO) accept the traced ``forcing`` dict
    # (prescribed-SST pathway); the classical stack does NOT — its signature is
    # (state, grid, sigma), same as in the AIMIP trainer, so the WB classical
    # rollout is unforced exactly as the AIMIP classical one is. The
    # prescribed-SST AMIP path is a different entry point in both campaigns.
    if cfg.mode == "physics":
        # WB classical IS AIMIP classical since 2026-08-12: the same
        # six-family scheme-parameter model, built by the same factory. It used
        # to be a 6-knob, 2-family, gray-radiation model — a different
        # experiment wearing the same name, and not a baseline for this one.
        from legoesm.training.aimip_params import (
            make_aimip_classical_spectral_physics,
            resolve_convection,
        )
        _radiation = _validated_wb_radiation(cfg, yml)
        # Resolved on the deck's OWN mapping so a defaulted scheme is written
        # back into the run's resolved config (and its fingerprint).
        if yml.get("classical") is None:
            yml["classical"] = {}
        resolve_convection(yml["classical"], "convection")
        _cl = dict(yml["classical"])
        # Every family named explicitly in the YAML: a classical model carries
        # one of each, and defaulting them silently is how a campaign ends up
        # comparing models that differ in more than the variable under test.
        _schemes = dict(
            convection_scheme=str(_cl["convection"]),
            turbulence_scheme=str(_cl.get("turbulence", "louis")),
            gwd_scheme=str(_cl.get("gwd", "mcfarlane")),
            microphysics_scheme=str(_cl.get("microphysics", "sundqvist")),
            cloud_scheme=str(_cl.get("cloud", "xu_randall")),
            surface_bulk_scheme=str(_cl.get("surface_bulk", "constant")),
        )
        # NO INERT PARAMETERS, structurally (owner 2026-10-15: a fixed
        # parameter must have no gradient at all, not a zero one): only the
        # knobs the selected schemes read are arrays, as in run_aimip; the
        # rest are plain floats outside the differentiated tree.  With ERA5
        # surface fluxes prescribed the classical surface knobs are fixed by
        # policy (inert_params.PRESCRIBED_SURFACE_LEAF_MARKERS) and leave the
        # tree here too, instead of being probed and frozen afterwards.
        from legoesm.training.aimip_params import (
            aimip_classical_trainable_names,
        )
        from legoesm.training.inert_params import (
            PRESCRIBED_SURFACE_LEAF_MARKERS,
        )
        _trainable = aimip_classical_trainable_names(
            convection=_schemes["convection_scheme"],
            turbulence=_schemes["turbulence_scheme"],
            gwd=_schemes["gwd_scheme"],
            microphysics=_schemes["microphysics_scheme"],
            cloud=_schemes["cloud_scheme"],
            radiation=_radiation,
            surface_bulk_scheme=_schemes["surface_bulk_scheme"])
        # The spatial surface fields are read only with a land mask
        # (make_aimip_classical_spectral_physics), and this lane passes none,
        # so every one of them would be a fixed parameter in the trained tree.
        # Asking to train them is refused (owner decision 5, 2026-10-15).
        if bool(_cl.get("spatial_surface", False)):
            raise ValueError(
                "classical.spatial_surface: true asks to train the spatial "
                "surface fields, but the WB classical physics is built without "
                "a land mask, so none of them is ever read: each would be a "
                "fixed parameter with no gradient. Set it to false.")
        if bool(yml.get("era5_surface_fluxes", False)):
            _trainable = frozenset(
                n for n in _trainable
                if not any(m in n for m in PRESCRIBED_SURFACE_LEAF_MARKERS))
        params = build_variant(
            "classical", nlev=nlev,
            overrides={
                "spatial_surface": bool(_cl.get("spatial_surface", False)),
                "spatial_init_std": float(_cl.get("spatial_init_std", 0.0)),
                "spatial_seed": int(_cl.get("spatial_seed", 0)),
                "trainable": _trainable,
            })
        reject_no_surface_flux_with_era5_fluxes(yml)
        _rad_interval = int(_cl.get("rad_update_interval_steps", 6))

        # Any scheme in any family may be swapped, and the TRAINABLE
        # PARAMETERS follow the swap: the hand-written knob set only covers
        # one scheme per family, so an arm that selects e.g. bechtold or clubb
        # would otherwise run it at fixed defaults with no gradient. This is
        # the same spec-driven bundle run_aimip exposes as
        # ``aimip_trainable_schemes``; WB reads it from ``classical.trainable_
        # schemes`` and defaults to the same tier so the two campaigns train
        # the same thing for the same selection.
        _param_init = dict(_cl.get("param_init", {}) or {})
        # Static scheme-config values the deck pins: {scheme_key: {field: v}}.
        # For settings that are NOT trainable parameters -- a cloud-overlap
        # choice, a sub-column count, a switch -- so a training arm can run the
        # same configuration a production run does.
        _param_fixed = {k: dict(v) for k, v in
                        (_cl.get("param_fixed", {}) or {}).items()}
        _tier = _cl.get("trainable_schemes", "extended")
        if _param_init and not _tier:
            raise ValueError(
                "classical.param_init needs classical.trainable_schemes: with "
                "no spec-driven bundle there is no leaf to seed, so every "
                "starting value would be silently ignored.")
        if _tier:
            from legoesm.training.aimip_params import (
                AIMIPTrainableBundle,
                aimip_inactive_fields,
                aimip_legacy_owned_fields,
                aimip_scheme_keys_for,
            )
            from legoesm.training.param_collector import build_trainable_params

            _active = aimip_scheme_keys_for(
                convection=_schemes["convection_scheme"],
                turbulence=_schemes["turbulence_scheme"],
                gwd=_schemes["gwd_scheme"],
                microphysics=_schemes["microphysics_scheme"],
                radiation=_radiation,
                cloud=_schemes["cloud_scheme"],
            )
            _scheme_params = build_trainable_params(
                active_scheme_keys=_active,
                tier=(_tier if isinstance(_tier, str) else "extended"),
                # Deck-supplied starting values ("scheme_key.field": value),
                # e.g. an arm that begins from the tuned AMIP configuration
                # rather than from library defaults. Seeded rather than
                # overridden, so the parameter still trains; a name that
                # reaches no selected parameter raises.
                init_values=_param_init,
                # Only what the hand-written route cannot reach: the splice
                # runs after it, so a doubly-covered field would silently zero
                # the legacy leaf's gradient. A field the deck PINS is excluded
                # for the same reason one step later: the pin is applied after
                # the trained value, so training it would optimize a leaf that
                # never reaches the model, and the trained-parameter report
                # would show it moving.
                exclude=tuple(sorted(
                    set(aimip_legacy_owned_fields(
                        cloud_scheme=_schemes["cloud_scheme"]))
                    | aimip_inactive_fields(
                        cloud_scheme=_schemes["cloud_scheme"],
                        microphysics=_schemes["microphysics_scheme"],
                        gwd=_schemes["gwd_scheme"],
                        turbulence=_schemes["turbulence_scheme"],
                        subgrid_orography=getattr(
                            grid, "subgrid_topo_stddev", None) is not None,
                        param_fixed=_param_fixed)
                    | _pinned_trainable_names(_param_fixed))),
                # the run's Morrison config (deck pins, e.g. a flavour) so an
                # unset-able field (DCS) seeds where the run resolves it
                scheme_configs=_pinned_morrison_config(
                    _active, _param_fixed),
            )
            params = AIMIPTrainableBundle(
                classical=params, schemes=_scheme_params)

        # SPLIT radiation, as the AIMIP arm runs it: RRTMGP once every
        # `rad_update_interval_steps` scan steps instead of on every RK stage.
        # Without this the interval key is INERT and the SI SSP-RK3 step calls
        # RRTMGP three times per step — ~18x the intended rate at interval 6,
        # and the combined wrapper also freezes radiation's solar time (codex).
        # CAM trop_cloud_top_press for CLUBB [hPa in the YAML, Pa inside]:
        # None/absent -> CLUBBConfig's default 0.0 = feature off. The
        # 32-level arm sets 50 hPa — the diagnostic scheme's measured
        # stratospheric excursion lives 16-50 hPa there. A non-finite or
        # non-positive value is a config error, not a silent off-switch.
        # CAM macro/micro sub-cycle count (CAM6 namelist cld_macmic_num_steps,
        # 3 with mg2+clubb_sgs). 1 = the parallel accumulate, unchanged.
        # Passed through RAW: make_physics refuses a bool, a non-integer and
        # < 1, and an int() here would turn 3.9 into 3 and true into 1.
        _macmic = _cl.get("cld_macmic_num_steps", 1)
        _liq_part = _cl.get("clubb_liquid_partition", False)
        if not isinstance(_liq_part, bool):
            raise ValueError(
                "classical.clubb_liquid_partition must be true or false, got "
                f"{_liq_part!r}")
        _clubb_top_hpa = _cl.get("clubb_top_press_hpa")
        if _clubb_top_hpa is None:
            _clubb_top = None
        else:
            _clubb_top = float(_clubb_top_hpa) * 100.0
            if not math.isfinite(_clubb_top) or _clubb_top <= 0.0:
                raise ValueError(
                    "classical.clubb_top_press_hpa must be a finite "
                    f"positive pressure in hPa, got {_clubb_top_hpa!r}; "
                    "omit the key to leave the CAM trop-cloud-top taper "
                    "off.")

        # Radiation g-point block size: the documented compile/memory
        # tradeoff (see make_aimip_classical_spectral_physics).  The
        # value-and-grad step needs ~50.5 GiB of scratch at T63/L32 with the
        # default 16, which is at the limit of an 80 GB card; halving the
        # block halves the radiation activations the backward pass holds, at
        # the cost of more blocks to walk.  Exposed here so a run can be made
        # to fit without editing code.
        # Radiation COLUMN block size: the solve is split into blocks of this
        # many columns and each block is checkpointed, so the backward pass
        # holds one block's activations instead of every column's.  Needed
        # when max-random overlap expands the solver's column axis by the
        # sub-column count (8 sub-columns at T63/L32 asks for 490 GiB
        # otherwise).  0 = off, and the value must divide the solver's column
        # count (n_sub * ncol when sub-columns are on).
        _col_chunk = int(_cl.get("rrtmgp_column_chunk_size", 0))
        if _col_chunk < 0:
            raise ValueError(
                "classical.rrtmgp_column_chunk_size must be >= 0, got "
                f"{_col_chunk}; 0 disables column chunking.")
        _gpt_batch = int(_cl.get("rrtmgp_gpoint_batch_size", 16))
        if _gpt_batch < 1:
            raise ValueError(
                "classical.rrtmgp_gpoint_batch_size must be >= 1, got "
                f"{_gpt_batch}; use the scan path by setting it to 1 rather "
                "than 0 or a negative value.")

        # A quoted "false" would be truthy under bool(); refuse non-bools.
        _rad_flags = {k: _cl.get(k, False) for k in (
            "rrtmgp_overhead_layer", "rrtmgp_compute_fp32")}
        for _k, _v in _rad_flags.items():
            if not isinstance(_v, bool):
                raise ValueError(
                    f"classical.{_k} must be a YAML boolean, got {_v!r}")

        def make_physics_fn(p):
            return make_aimip_classical_spectral_physics(
                p, grid, dt, radiation=_radiation, split_rad=True,
                rad_update_interval_steps=_rad_interval,
                rrtmgp_gpoint_batch_size=_gpt_batch,
                rrtmgp_column_chunk_size=_col_chunk,
                rrtmgp_overhead_layer=_rad_flags["rrtmgp_overhead_layer"],
                rrtmgp_compute_fp32=_rad_flags["rrtmgp_compute_fp32"],
                param_overrides=(_param_fixed or None),
                orbital_insolation=bool(
                    _cl.get("orbital_insolation", False)),
                convective_rain_to_surface=bool(
                    _cl.get("convective_rain_to_surface", False)),
                clubb_top_press=_clubb_top,
                clubb_liquid_partition=_liq_part,
                cld_macmic_num_steps=_macmic, column_mesh=column_mesh,
                **_schemes)
        # The sample's forcing carries ERA5 skin temperature and the scene's
        # real calendar.  It used to be dropped here: the surface then sat at
        # the lowest model level's own air temperature (zero sensible heat
        # flux by construction) and radiation ran every scene on a
        # spring-equinox noon sun.  The rollout now anchors the bulk-flux
        # surface temperature to the prescribed field and advances the real
        # calendar through the window.
        uses_forcing = True
        split_rad_interval = _rad_interval

    elif cfg.mode == "neural_gcm":
        ov = yml.get("neural_gcm", {})
        # ``nn_hidden``/``nn_layers`` are this lane's historical key names; the
        # registry's vocabulary is AIMIP's. The WB-suite adapter retires the
        # aliases; until then map them here rather than teach the registry two
        # spellings.
        _cn = {}
        if "nn_hidden" in ov:
            _cn["nn_hidden_dim"] = int(ov["nn_hidden"])
        if "nn_layers" in ov:
            _cn["n_layers"] = int(ov["nn_layers"])
        _cn.update(wb_neural_network_options(ov, "spectral"))
        # NeuralGCM-style spatial embedding (mode block) + the six ERA5
        # surface-flux input planes (top-level campaign flag).
        _cn["spatial_embedding"] = bool(ov.get("spatial_embedding", False))
        _cn["era5_surface_fluxes"] = bool(yml.get("era5_surface_fluxes", False))
        if _cn["spatial_embedding"]:
            _cn["learned_position_embedding"] = wb_learned_position_embedding(yml)
        if wb_prune_unused_weights(ov):
            # The output groups the configured loss can reach, nothing more.
            from legoesm.training.losses import (
                STATE_TENDENCY_OUTPUTS, column_outputs_the_loss_reads)
            # The spectral column adapter (neural_physics.make_column_physics_fn)
            # returns state tendencies only; the network's flux outputs never
            # reach the carry the flux loss reads.
            # It also advances only T, q_v and the winds (no condensate).
            _cn["kept_outputs"] = column_outputs_the_loss_reads(
                make_loss_config(cfg, yml), lane_writes_fluxes=False,
                lane_prognostics=STATE_TENDENCY_OUTPUTS)
        params = build_variant("column_nn", nlev=nlev, grid=grid, overrides=_cn)

        # #1464: the learned arm's only momentum physics is its own wind head,
        # so without this it runs with NO surface turbulent drag while the `physics` arm it is scored
        # against inherits TurbulenceConfig.scheme="smagorinsky". Opt-in so no
        # existing campaign changes silently; `neural_gcm.surface_drag: true`
        # in the campaign YAML makes the two arms differ in thermodynamics
        # only. Built ONCE here, not per make_physics_fn call, so the closure
        # is a compile-time constant.
        _drag_fn = None
        if bool(ov.get("surface_drag", False)):
            from legoesm.training.neural_gcm_spectral import (
                make_turbulence_only_spectral_physics,
            )
            _drag_fn = make_turbulence_only_spectral_physics(
                dt, turbulence_scheme=str(ov.get("surface_drag_scheme",
                                                 "smagorinsky")))

        def make_physics_fn(p):
            return make_column_mlp_spectral_physics(
                p, grid, momentum_physics_fn=_drag_fn)
        uses_forcing = True
        split_rad_interval = None

    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")

    class _SpectralRunSeg:
        """`.raw(ic, n_steps, forcing)` contract of build_segment_fn, on the
        spectral core.  ``raw`` = non-donating, non-jit — safe inside
        eqx.filter_value_and_grad (buffer-donation doctrine)."""

        def __init__(self, physics_fn):
            self.dycore_name = dycore
            self.dycore_config = (pe_config if dycore == "spectral_pe"
                                  else speedy_context[1])
            # The classical factory returns (non_rad_fn, rad_fn) under
            # split_rad; every other mode returns one callable.
            if split_rad_interval is not None:
                self._physics_fn, self._rad_fn = physics_fn
            else:
                self._physics_fn, self._rad_fn = physics_fn, None

        def raw(self, ic_carry, n_steps, forcing, adjoint_steps=0):
            final = self._roll(carry_to_spectral_state(ic_carry, grid),
                               n_steps, forcing, adjoint_steps=adjoint_steps)
            return spectral_state_to_carry(
                final.curr if dycore == "speedy" else final, grid, sigma)

        def raw_multi(self, ic_carry, seg_steps, n_segs, forcing,
                      adjoint_steps=0):
            """One forecast of ``n_segs * seg_steps`` steps, returning the
            carry after EVERY segment (one per supervised lead). The segments
            are chained exactly: the stateful branch hands on the physics
            state, cached radiation and step clock; the stateless branch
            continues the forcing clock, so the result equals one ``raw``
            rollout of the full length. ``adjoint_steps`` applies per
            segment."""
            if getattr(pe_config, "fix_mass", False) and getattr(
                    pe_config, "anchor_mass_to_initial", False):
                raise ValueError(
                    "raw_multi: the dry-mass anchor would re-anchor to each "
                    "segment start, not the forecast start.")
            if self._rad_fn is None and hasattr(self._physics_fn,
                                                "with_phys_state"):
                raise ValueError(
                    "raw_multi: a stateful physics without split radiation "
                    "cannot be chained (its physics state would restart).")
            import jax
            import jax.numpy as jnp

            state = carry_to_spectral_state(ic_carry, grid)
            if _seg_remat and self._rad_fn is None:
                # One compiled segment body reused by every segment (a scan
                # over segments, each recomputed in the backward pass), so
                # the backward of segment k reuses segment k+1's buffers
                # instead of XLA keeping a separate working set per segment.
                def body(st, k):
                    st = self._roll(st, seg_steps, forcing,
                                    adjoint_steps=adjoint_steps,
                                    sim_time_offset_seconds=(
                                        k * (int(seg_steps) * dt)))
                    return st, spectral_state_to_carry(st, grid, sigma)
                _, stacked = jax.lax.scan(
                    jax.checkpoint(body, prevent_cse=True), state,
                    jnp.arange(int(n_segs), dtype=jnp.float64))
                return tuple(jax.tree.map(lambda x, i=i: x[i], stacked)
                             for i in range(int(n_segs)))
            ps = rad = None
            out = []
            for k in range(int(n_segs)):
                kw = {"adjoint_steps": adjoint_steps}
                if self._rad_fn is not None:
                    kw.update(return_phys_state=True, return_rad_tendency=True)
                    if k:
                        kw.update(step_offset=k * int(seg_steps))

                    def seg(st, f, ps_, rad_, kw=kw, k=k):
                        if k:
                            kw = {**kw, "phys_state_in": ps_, "rad_tendency_in": rad_}
                        return self._roll(st, seg_steps, f, **kw)
                    if _seg_remat:
                        seg = jax.checkpoint(seg, prevent_cse=True)
                    state, ps, rad = seg(state, forcing, ps, rad)
                else:
                    if k:
                        kw["sim_time_offset_seconds"] = k * int(seg_steps) * dt

                    def seg(st, f, kw=kw):
                        return self._roll(st, seg_steps, f, **kw)
                    if _seg_remat:
                        seg = jax.checkpoint(seg, prevent_cse=True)
                    state = seg(state, forcing)
                out.append(spectral_state_to_carry(
                    state.curr if dycore == "speedy" else state, grid, sigma))
            return tuple(out)

        def raw_two_leg(self, suffix_seg, ic_carry, n_steps, forcing,
                        suffix_steps):
            """One forecast whose last ``suffix_steps`` run ``suffix_seg``'s
            parameters, handed the full carry (state, physics state, cached
            radiation, step clock). With ``suffix_seg is self`` it is the same
            forecast as ``raw``; its derivative in the suffix parameters is
            what ``raw(..., adjoint_steps=suffix_steps)`` differentiates."""
            import jax

            k0 = int(n_steps) - int(suffix_steps)
            if not 0 < k0 < int(n_steps):
                raise ValueError(f"suffix_steps must be in 1..{int(n_steps) - 1}, "
                                 f"got {suffix_steps}")
            mid, ps, rad = self._roll(
                carry_to_spectral_state(ic_carry, grid), k0, forcing,
                return_phys_state=True, return_rad_tendency=True)
            mid, ps, rad = jax.lax.stop_gradient((mid, ps, rad))
            final = suffix_seg._roll(
                mid, int(suffix_steps), forcing, phys_state_in=ps,
                rad_tendency_in=rad, step_offset=k0)
            return spectral_state_to_carry(
                final.curr if dycore == "speedy" else final, grid, sigma)

        def _roll(self, state0, n_steps, forcing, **kw):
            forcing_base = forcing if uses_forcing else None
            # Classical convection reads the grid's mask, not PhysicsState.
            # Keep the per-sample plane traced and the shared grid immutable.
            physics_grid = grid
            if cfg.mode == "physics":
                if forcing is None or forcing.get("land_frac") is None:
                    raise ValueError(
                        "physics mode requires land_frac from "
                        "_load_era5_samples_spectral (via build_spectral_forcing)")
                physics_grid = grid._replace(land_frac=forcing["land_frac"])
            # Spectral radiation does not read land_frac; surface BCs come from forcing.
            gated = ({} if self._rad_fn is None else
                     {"rad_physics_fn": self._rad_fn,
                      "rad_update_interval": split_rad_interval})
            return spectral_rollout(
                state0, self._physics_fn, physics_grid, sigma, pe_config,
                dt, int(n_steps),
                sponge_factor, spectral_filter,
                forcing_base=forcing_base,
                dycore=dycore, speedy_context=speedy_context,
                **gated, **kw,
            )

    from legoesm.training.near_surface_head import (
        WithHead,
        build_near_surface_head,
    )
    _head = build_near_surface_head(yml, grid)
    if _head is not None:
        params = WithHead(params, _head)
    if ("learned_position_embedding" in yml and _head is None and not (
            cfg.mode == "neural_gcm"
            and (yml.get(cfg.mode) or {}).get("spatial_embedding", False))):
        raise ValueError("learned_position_embedding is set but nothing in "
                         "this run reads it (no near_surface_head, no "
                         "spatial_embedding): an inert deck key.")

    def make_run_seg(trainable):
        if isinstance(trainable, WithHead):
            trainable = trainable.core
        return _SpectralRunSeg(make_physics_fn(trainable))

    return None, grid, sigma, params, make_run_seg, loss_config, dt


def wb_sfno_full_flux_inputs(yml) -> bool:
    """Whether mode sfno_full takes the seven ERA5 climatology fluxes as
    input channels: exactly when the deck sets BOTH ``era5_surface_fluxes``
    and ``era5_flux_climatology`` (decided 2026-11-09).  The first alone would
    hold the sample's initial-time planes for the whole forecast: refused."""
    fx = bool(yml.get("era5_surface_fluxes", False))
    cl = bool(yml.get("era5_flux_climatology", False))
    if fx and not cl:
        raise ValueError("mode sfno_full reads ERA5 fluxes only from the "
                         "climatology: set era5_flux_climatology: true with "
                         "era5_surface_fluxes: true, or neither.")
    if cl and not fx:
        raise ValueError("era5_flux_climatology needs era5_surface_fluxes: true.")
    return fx and cl


def wb_sfno_full_step_hours(yml) -> int:
    """The sfno_full step [h]: the deck's REQUIRED ``sfno_full.step_hours``,
    a multiple of ``era5_cadence_hours`` within ``WB_SFNO_FULL_STEP_HOURS_RANGE``
    (votes 2026-12-04, 3/3)."""
    blk = yml.get("sfno_full") or {}
    if "step_hours" not in blk:
        raise ValueError("mode sfno_full needs sfno_full.step_hours in the deck "
                         "(the emulator's step [h]).")
    h = blk["step_hours"]
    cad = int(yml.get("era5_cadence_hours", 6))
    lo, hi = WB_SFNO_FULL_STEP_HOURS_RANGE
    if isinstance(h, bool) or not isinstance(h, int) or not lo <= h <= hi \
            or h % cad:
        raise ValueError(f"sfno_full.step_hours must be an integer multiple of "
                         f"era5_cadence_hours ({cad}) in [{lo}, {hi}], "
                         f"got {h!r}")
    return h


def check_leads_on_model_step(leads_hours, dt_s) -> None:
    """Refuse a supervised lead that is not a positive whole number of model
    steps: ``int(lead * 3600 / dt)`` would silently truncate it (vote
    2026-12-04, 3/3)."""
    for h in leads_hours:
        n = float(h) * 3600.0 / float(dt_s)
        if not (n >= 1.0 and n == int(n)):
            raise ValueError(f"lead {h} h is not a whole number of "
                             f"{float(dt_s) / 3600.0:g} h model steps.")


def sfno_full_flux_channels(frames, step, hours_per_step, n_lat, n_lon):
    """The seven scaled flux input channels of sfno_full step ``step``.

    ``frames`` (at least n_hours + 1, 7, n_lat * n_lon): the sample's climatology
    frames (``with_flux_climatology``); frame ``k`` is the ERA5 mean over the
    hour ENDING at ``t0 + k h``.  Step ``j`` covers ``[t0 + j h_s, t0 +
    (j + 1) h_s)``, so it averages frames ``j h_s + 1 .. (j + 1) h_s``.
    Divided by the column network's fixed input scales (stresses by
    ``NORM_SFC_STRESS_PA``, energy fluxes by ``NORM_SFC_FLUX_W_M2``), in
    ``wb_flux_climatology.FLUX_KEYS`` order.  Returns (n_lat, n_lon, 7).
    ``step`` may be traced; the caller checks the frames cover the forecast
    (``dynamic_slice`` would clamp silently).
    """
    import jax
    import jax.numpy as jnp

    from legoesm.atmosphere.physics.neural_physics import (
        NORM_SFC_FLUX_W_M2, NORM_SFC_STRESS_PA)
    from legoesm.training.wb_flux_climatology import FLUX_KEYS

    h = int(hours_per_step)
    win = jax.lax.dynamic_slice_in_dim(frames, 1 + step * h, h, axis=0)
    mean = jnp.mean(win, axis=0)                          # (7, ncol)
    scale = jnp.asarray([NORM_SFC_STRESS_PA if k in ("sfc_tau_x", "sfc_tau_y")
                         else NORM_SFC_FLUX_W_M2 for k in FLUX_KEYS],
                        dtype=mean.dtype)
    return jnp.moveaxis((mean / scale[:, None]).reshape(
        len(FLUX_KEYS), int(n_lat), int(n_lon)), 0, -1)


def sfno_full_toa_sw_channel(day_of_year, seconds_of_day, step, hours_per_step,
                             lat, lon):
    """The TOA incoming-SW input channel of sfno_full step ``step``.

    Mean over the step window of ``neural_physics.toa_incoming_sw`` (the
    classical lane's computation) at the hourly midpoints ``t0 + (step h_s +
    k + 1/2) h``, ``k < h_s`` -- the window the flux channels average.  The
    calendar advances as ``spectral_rollout``'s forcing does (fractional
    day of year wrapped to [1, 366), wrapped seconds of day).  Divided by
    ``NORM_SOLAR_W_M2``, the column network's solar input scale.  ``lat`` /
    ``lon`` [rad] are the Gaussian grid's 1-D axes; ``step`` may be traced.
    Returns (n_lat, n_lon, 1).
    """
    import jax
    import jax.numpy as jnp

    from legoesm.atmosphere.physics.neural_physics import (
        NORM_SOLAR_W_M2, toa_incoming_sw)

    h = int(hours_per_step)
    t = (jnp.asarray(seconds_of_day, jnp.float64)
         + (step * h + jnp.arange(h) + 0.5) * 3600.0)
    doy = jnp.mod(jnp.asarray(day_of_year, jnp.float64) + t / 86400.0 - 1.0,
                  365.0) + 1.0
    lat2 = jnp.broadcast_to(jnp.asarray(lat)[:, None], (len(lat), len(lon)))
    lon2 = jnp.broadcast_to(jnp.asarray(lon)[None, :], (len(lat), len(lon)))
    sw = jax.vmap(lambda d, sod: toa_incoming_sw(lat2, lon2, d, sod))(
        doy, jnp.mod(t, 86400.0))
    return (jnp.mean(sw, axis=0) / NORM_SOLAR_W_M2)[..., None]


def norm_stats_crc32(out_dir) -> int:
    """crc32 of a run's ``norm_stats.npz``, as its manifests record it."""
    import zlib

    return zlib.crc32((Path(out_dir) / "norm_stats.npz").read_bytes())


def _check_norm_stats(checkpoint) -> None:
    """Refuse weights whose manifest (of the epoch or of the mid-epoch save)
    names another ``norm_stats.npz`` than the one beside them."""
    import logging

    ckpt = Path(checkpoint)
    side = ckpt.with_name(
        "partial.json" if ckpt.name.startswith("partial.") else
        ckpt.name.removesuffix(".eqx").removesuffix("_ema") + ".frozen.json")
    rec = json.loads(side.read_text()) if side.exists() else None
    saved = rec.get("norm_stats_crc32") if isinstance(rec, dict) else None
    if saved is None:
        logging.getLogger(__name__).warning(
            "%s: no record of its norm_stats.npz (saved before 2026-12-28?); "
            "the file beside it is used unverified", ckpt)
    elif saved != norm_stats_crc32(ckpt.parent):
        raise RuntimeError(
            f"{ckpt}: the norm_stats.npz beside it is not the one these "
            f"weights were trained with (crc32 {saved} in {side.name})")


def wb_sfno_full_norm_stats(samples, grid, sigma, out_dir, *, checkpoint,
                            rank, nproc, init_from=None, change_scale=None):
    """Per-channel z-score stats of the sfno_full state channels, from the
    training initial states of ALL ranks (``compute_sfno_full_norm_stats``
    with an MPI allgather of each rank's count / mean / M2), saved as
    ``<out_dir>/norm_stats.npz`` by rank 0.  With restored weights
    (``checkpoint``, a file in ``out_dir``; None = a fresh run) the saved file
    is reused, and refused when missing or not the one of these weights: the
    stats are part of the trained model's input mapping.  A fresh run from
    another run's weights (``init_from``) copies the file beside those.

    ``change_scale`` (``make_run_seg.change_scale``): what one unit of the
    network's output means, saved in the same file; weights of the other form
    or of other sizes are refused."""
    from legoesm.core.normalization import (
        load_normalization_stats, save_normalization_stats, saved_change_scale)
    from legoesm.training.neural_gcm_spectral import (
        carry_to_spectral_state, compute_sfno_full_norm_stats)

    def load(file, weights):
        _check_norm_stats(weights)
        saved = saved_change_scale(file)
        if saved != change_scale:
            def form(c):
                return ("the whole next state (predicts: state)" if c is None
                        else "the change (predicts: change)")
            raise RuntimeError(
                f"{weights}: these weights output {form(saved)}, this deck reads "
                f"{form(change_scale)}" + (
                    "" if None in (saved, change_scale) else
                    " in other units (the loss's *_resid_scale differ)"))
        return load_normalization_stats(file)

    path = Path(out_dir) / "norm_stats.npz"
    if checkpoint is not None:
        if not path.exists():
            raise RuntimeError(
                f"resume: {path} is missing; the restored sfno_full weights "
                "were trained on its normalisation. Start a fresh run.")
        return load(path, checkpoint)
    if init_from is not None:
        source = Path(init_from).with_name("norm_stats.npz")
        if not source.exists():
            raise RuntimeError(f"--init-from: {source} is missing; those "
                               "sfno_full weights were trained on its "
                               "normalisation.")
        stats = load(source, init_from)
        if rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
        return stats

    class _ICs:      # re-iterable: the stats take two passes, one IC resident
        def __iter__(self):
            return (carry_to_spectral_state(s[0], grid) for s in samples)

    gather = None
    if nproc > 1:
        from legoesm.parallel.reductions import allgather_mpi as gather
    stats = compute_sfno_full_norm_stats(_ICs(), grid, sigma, allgather=gather)
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_normalization_stats(stats, path, change_scale)
    return stats


def _sfno_full_change_scale(yml, nlev) -> tuple:
    """Size of the change per output channel (u, v, T, q_v by layer, ln p_s):
    the 6 h changes by which the deck's loss divides its errors."""
    from legoesm import constants

    loss = yml.get("loss") or {}
    keys = [f"{v}_resid_scale_lev" for v in ("u", "v", "T", "q")]
    missing = [k for k in (*keys, "q_resid_scale_lev_floor", "ps_resid_scale")
               if loss.get(k) is None]
    if missing or not loss.get("residual_normalize"):
        raise ValueError(f"sfno_full.predicts: change takes the size of the "
                         f"change from the loss block (residual_normalize: true); "
                         f"missing {missing}")
    if any(len(loss[k]) != nlev for k in keys):
        raise ValueError(f"loss {keys} need {nlev} values each")
    floor = float(loss["q_resid_scale_lev_floor"])
    out = [float(x) for k in keys[:3] for x in loss[k]]
    out += [max(float(x), floor) for x in loss[keys[3]]]
    return (*out, float(loss["ps_resid_scale"]) / constants.p_ref)


def _build_mode_components_sfno_full(cfg, yml):
    """Mode ``sfno_full`` (user-approved 2026-11-09): an SFNO replaces the
    WHOLE atmosphere (no dycore, no physics), one 6 h state -> state step.

    The network and its emulator wrapper are AIMIP's (``build_variant``
    ``sfno_full`` + ``SFNOPrimitiveEquationModel`` mode ``state_update``),
    with AIMIP's post-step order: spectral filter (the deck's ``spectral``
    block), dry-mass correction, smooth humidity clip (``sfno_full.
    clip_q_width_kg_kg``).  Inputs: the packed state, z-scored with stats the
    trainer sets via ``make_run_seg.set_norm_stats`` (``wb_sfno_full_norm_stats``),
    plus the seven climatology fluxes and the TOA incoming SW when
    ``wb_sfno_full_flux_inputs``.  Same 7-tuple contract as the other
    builders; ``dt`` = ``wb_sfno_full_step_hours`` x 3600 s.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from legoesm.atmosphere.dynamics.neural.sfno_pe import (
        SFNOPrimitiveEquationConfig, SFNOPrimitiveEquationModel)
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.training.model_registry import build_variant, sfno_arch_config
    from legoesm.training.near_surface_head import (
        WithHead, build_near_surface_head)
    from legoesm.training.neural_gcm_spectral import (
        carry_to_spectral_state, spectral_state_to_carry)
    from legoesm.training.wb_flux_climatology import FLUX_KEYS

    spec = dict(yml.get("spectral", {}))
    inert = sorted(set(spec) - _WB_SFNO_FULL_SPECTRAL_KEYS)
    if "dt" in yml:
        # The lat-lon core's step: sfno_full's step is fixed at 21600 s.
        inert = ["dt (top level)"] + inert
    if inert:
        raise ValueError(f"spectral keys {inert} configure the dynamical core, "
                         "which mode sfno_full does not run: inert deck keys.")
    blk = yml.get("sfno_full") or {}
    if "clip_q_width_kg_kg" not in blk:
        raise ValueError("mode sfno_full needs sfno_full.clip_q_width_kg_kg "
                         "in the deck (the humidity clip's width; 0 = hard).")
    width = blk["clip_q_width_kg_kg"]
    if isinstance(width, bool) or not isinstance(width, (int, float)) \
            or not width >= 0.0:
        raise ValueError(f"sfno_full.clip_q_width_kg_kg must be a number >= 0, "
                         f"got {width!r}")
    n_max = int(spec.get("n_max", max(21, int(yml["n_lat"]) // 3)))
    nlev = int(yml["nlev"])
    grid = create_gaussian_grid(n_max)
    sigma = create_sigma_coordinate(nlev)
    pe_config = _spectral_pe_config(yml)       # its filter fields only
    if (pe_config.spectral_filter_strength > 0.0
            and not isinstance(blk.get("filter_lnps"), bool)):
        raise ValueError(
            "mode sfno_full needs sfno_full.filter_lnps in the deck: false, or "
            "true for weights trained with ln(p_s) filtered (every deck written "
            f"before this key); got {blk.get('filter_lnps')!r}")
    if pe_config.T_damping_pressure_surfaces:
        raise ValueError(
            "spectral_t_damping_pressure_surfaces is set but mode sfno_full "
            "replaces the spectral PE dycore with the SFNO (no T damping to "
            "correct); it would be silently inert. Remove the key for sfno_full.")
    hours_per_step = wb_sfno_full_step_hours(yml)
    dt = float(hours_per_step * 3600)
    if blk.get("predicts") not in ("state", "change"):
        raise ValueError(
            "mode sfno_full needs sfno_full.predicts in the deck: change (the "
            "network's output is the change over one step), or state (the whole "
            "next state) for weights trained that way (every deck written "
            f"before this key); got {blk.get('predicts')!r}")
    flux_on = wb_sfno_full_flux_inputs(yml)
    # With prescribed fluxes the emulator also sees the TOA incoming SW
    # (user 2026-12-04): seven flux channels + one sunlight channel.
    n_force = len(FLUX_KEYS) + 1 if flux_on else 0
    # No phis output: the emulator never reads it, so its decoder row could
    # never train (gradient-access gate; vote 2026-11-09).
    over = {"learned_position_embedding": wb_learned_position_embedding(yml),
            "sfno_forcing_channels": n_force, "sfno_predict_phis": False}
    params = build_variant("sfno_full", nlev=nlev, grid=grid, overrides=over)
    change_scale = (_sfno_full_change_scale(yml, nlev)
                    if blk["predicts"] == "change" else None)
    emu_cfg = SFNOPrimitiveEquationConfig(
        sfno_config=sfno_arch_config("sfno_full", nlev=nlev, overrides=over),
        mode="state_update", dt_sfno=dt, history_steps=0,
        n_forcing_channels=n_force,
        correct_mass=True, correct_moisture_budget=False,
        clip_q=True, clip_q_width_kg_kg=float(width),
        conserve_water_clip=True,
        spectral_filter_strength=pe_config.spectral_filter_strength,
        spectral_filter_order=pe_config.spectral_filter_order,
        filter_lnps=blk.get("filter_lnps"),
        change_scale=change_scale,
        use_normalization=True)
    loss_config = make_loss_config(cfg, yml)
    norm = {"stats": None}

    class _SFNOFullRunSeg:
        """``raw`` / ``raw_multi`` of the spectral segment contract; non-jit,
        non-donating.  Each step is recomputed in the backward pass
        (``jax.checkpoint``, nothing saved), as in the AIMIP loop."""

        def __init__(self, sfno):
            self._sfno = sfno

        def _model(self):
            if norm["stats"] is None:
                raise RuntimeError(
                    "sfno_full: normalisation stats were never set "
                    "(make_run_seg.set_norm_stats); a standalone evaluation "
                    "must load the run's norm_stats.npz.")
            return SFNOPrimitiveEquationModel(
                grid, sigma, emu_cfg, sfno_model=self._sfno,
                norm_stats=norm["stats"])

        def _roll(self, state0, n_steps, forcing, step0):
            model = self._model()
            frames = None
            if flux_on:
                if forcing is None or forcing.get("sfc_flux_frames") is None:
                    raise ValueError("this sfno_full run takes the ERA5 flux "
                                     "climatology as input: forcing has no "
                                     "sfc_flux_frames.")
                frames = jnp.asarray(forcing["sfc_flux_frames"])
                if "day_of_year" not in forcing or "seconds_of_day" not in forcing:
                    raise ValueError("this sfno_full run takes the TOA incoming "
                                     "SW as input: forcing needs day_of_year "
                                     "and seconds_of_day.")
                need = (int(step0) + int(n_steps)) * hours_per_step
                if frames.ndim != 3 or frames.shape[0] - 1 < need:
                    raise ValueError(
                        f"sfc_flux_frames {frames.shape} do not cover "
                        f"{need} h of forecast.")
            elif forcing is not None and forcing.get("sfc_flux_frames") is not None:
                raise ValueError("sfc_flux_frames given but this sfno_full "
                                 "run takes no flux input.")

            def body(s, j):
                fc = None
                if frames is not None:
                    fc = jnp.concatenate([
                        sfno_full_flux_channels(
                            frames, j, hours_per_step, grid.n_lat, grid.n_lon),
                        sfno_full_toa_sw_channel(
                            forcing["day_of_year"], forcing["seconds_of_day"],
                            j, hours_per_step, grid.lat, grid.lon)], axis=-1)
                return model.step(s, dt, forcing_channels=fc), None

            body = jax.checkpoint(
                body, prevent_cse=True,
                policy=jax.checkpoint_policies.nothing_saveable)
            final, _ = jax.lax.scan(
                body, state0, int(step0) + jnp.arange(int(n_steps)))
            return final

        @staticmethod
        def _no_adjoint(adjoint_steps):
            if adjoint_steps:
                raise ValueError(
                    "mode sfno_full does not support the truncated adjoint "
                    "(--adjoint-steps > 0); use the default full backprop, "
                    "which already recomputes every step (checkpointed).")

        def raw(self, ic_carry, n_steps, forcing, adjoint_steps=0):
            self._no_adjoint(adjoint_steps)
            final = self._roll(carry_to_spectral_state(ic_carry, grid),
                               n_steps, forcing, 0)
            return spectral_state_to_carry(final, grid, sigma)

        def raw_multi(self, ic_carry, seg_steps, n_segs, forcing,
                      adjoint_steps=0):
            self._no_adjoint(adjoint_steps)
            state = carry_to_spectral_state(ic_carry, grid)
            out = []
            for k in range(int(n_segs)):
                state = self._roll(state, seg_steps, forcing,
                                   k * int(seg_steps))
                out.append(spectral_state_to_carry(state, grid, sigma))
            return tuple(out)

        def raw_two_leg(self, *a, **k):
            self._no_adjoint(1)

    head = build_near_surface_head(yml, grid)
    if head is not None:
        params = WithHead(params, head)

    def make_run_seg(trainable):
        if isinstance(trainable, WithHead):
            trainable = trainable.core
        return _SFNOFullRunSeg(trainable)

    def set_norm_stats(stats):
        norm["stats"] = stats

    def gate_excluded(arr):
        """The gradient-access gate's ``excluded`` masks for the trainable
        array tree ``arr``: the imaginary spectral weights at m = 0, zero by
        construction (``sfno_block.m0_imag_mask``); nothing else."""
        import numpy as np

        from legoesm.ml.sfno_block import m0_imag_mask
        mask = jax.tree.map(lambda x: np.zeros(np.shape(x), bool), arr)

        def imag(t):
            net = t.core if isinstance(t, WithHead) else t
            return [b.spectral_conv.weight_imag for b in net.blocks]
        m0 = np.asarray(m0_imag_mask(grid))
        return eqx.tree_at(imag, mask, [np.broadcast_to(m0, w.shape).copy()
                                        for w in imag(mask)])

    make_run_seg.set_norm_stats = set_norm_stats
    make_run_seg.change_scale = change_scale
    make_run_seg.gate_excluded = gate_excluded
    return None, grid, sigma, params, make_run_seg, loss_config, dt


def check_surface_drag_confound(yml, mode, training_core):
    """Refuse — or name — a run whose learned arm has no surface stress.

    Returns ``None`` when the two arms are equalised, or a one-line note when
    the campaign has DECLARED that they cannot be, so a caller can record the
    confound beside the numbers it produced.  Raises ``SystemExit`` for the one
    declaration that is simply false on the selected core.

    Two declarations exist, and they are not the same kind of thing:

    ``core_does_not_read_the_key``
        The learned column cannot be given the classical arm's surface stress
        because the core it runs never reads the key.  True of the lat-lon
        core, FALSE of the spectral one.  Selecting the spectral core with such
        a config scores a learned arm carrying no surface stress against a
        classical arm that has one -- the #1464 confound, back with a label on
        it.  Refused.

    ``builder_refuses_classical_scheme``
        The classical arm runs a PROGNOSTIC turbulence scheme that the drag
        builder cannot reproduce, so no choice of ``surface_drag_scheme``
        equalises the arms.  The declaration is checked against the builder's
        real refusal set by ``tests/unit/test_neural_momentum_sink.py``.  This
        one is legitimate, but the run still produces a table whose two arms
        differ by a momentum sink, so it is NAMED rather than refused.

    Lives here, not in a driver, because this is the module every entry point
    that builds a learned spectral arm already goes through -- guarding one
    driver left the evaluation driver free to write a confounded scorecard.
    """
    neural = yml.get("neural_gcm") or {}
    if not isinstance(neural, dict):
        return None
    if mode != "neural_gcm" or neural.get("surface_drag") is True:
        return None
    declared = neural.get("surface_drag_confounded")
    if declared == "core_does_not_read_the_key" and training_core == "spectral":
        raise SystemExit(
            "this config declares surface_drag_confounded: "
            "'core_does_not_read_the_key', which is only true on the lat-lon "
            "core -- the spectral core DOES read neural_gcm.surface_drag, so "
            "this run would give the learned arm no surface stress while the "
            "classical arm it is compared against has one (#1464). Either run "
            "--training-core latlon, or set neural_gcm.surface_drag: true with "
            "surface_drag_scheme equal to classical.turbulence.")
    if declared == "builder_refuses_classical_scheme":
        classical = yml.get("classical")
        scheme = classical.get("turbulence") if isinstance(classical, dict) else None
        return (
            f"learned arm has NO surface stress: the classical arm runs "
            f"{scheme!r}, a prognostic scheme the drag builder cannot "
            f"reproduce (declared surface_drag_confounded="
            f"'builder_refuses_classical_scheme'). The two arms differ by a "
            f"momentum sink as well as by the model -- this is not an "
            f"equalised comparison (#1464).")
    return None

def build_mode_components(cfg, yml, column_mesh=None):
    """Return (model, grid, sigma, params, make_run_seg, loss_config, dt) for cfg.mode.

    ``column_mesh`` shards the radiation solve across devices; spectral
    classical mode only.
    """
    import jax

    from legoesm.driver.model_driver import ModelDriver
    from legoesm.driver.physics_pipeline import build_physics_pipeline
    from legoesm.training.training_driver import build_training_segment

    core = getattr(cfg, "training_core", "latlon")
    if getattr(cfg, "mode", None) == "sfno_full":
        if core != "spectral":
            raise ValueError("mode 'sfno_full' is built only on the spectral "
                             f"training core (Gaussian grid); got {core!r}.")
        if column_mesh is not None:
            raise ValueError("column sharding is not wired for sfno_full.")
        return _build_mode_components_sfno_full(cfg, yml)
    # Every entry point that builds a learned arm comes through here -- train
    # and eval alike -- so the #1464 surface-stress guard belongs here and not
    # in one driver, where the other one simply walked past it.
    note = check_surface_drag_confound(yml, getattr(cfg, "mode", None), core)
    if note:
        import logging
        logging.getLogger("scale_build").warning("CONFOUNDED RUN: %s", note)
    if column_mesh is not None and (
            core != "spectral" or getattr(cfg, "mode", None) != "physics"):
        raise ValueError(
            "column sharding is wired only for training_core='spectral', "
            f"mode='physics'; got core={core!r} mode={getattr(cfg, 'mode', None)!r}")
    if core == "spectral":
        return _build_mode_components_spectral(cfg, yml, column_mesh)
    _spectral_only = [k for k in ("near_surface_head", "learned_position_embedding")
                      if k in yml]
    _spectral_only += [k for k in (   # read by the spectral loader alone
        "era5_flux_climatology", "era5_drag_map", "interactive_sea_fluxes")
        if yml.get(k)]
    if _spectral_only:
        raise ValueError(f"{_spectral_only} are built only on the spectral "
                         f"training core; this run uses {core!r}.")
    if core == "mpas":
        return _build_mode_components_mpas(cfg, yml)
    if core != "latlon":
        raise ValueError(
            f"unknown training_core {core!r}; choose 'latlon' (explicit "
            f"C-grid production core), 'mpas' "
            f"(Voronoi) or 'spectral' (Gaussian semi-implicit training core, "
            f"#817)")
    config = build_latlon_config(cfg, yml)
    driver = ModelDriver(config)
    driver.setup()
    grid, sigma, model = driver.grid, driver.sigma, driver.model
    # The driver's setup applies BOTH stability clamps (the factory's
    # pole-cell advective clamp AND the gravity-wave CFL reduction) and
    # stores the final safe value in config.dycore.dt — use it verbatim.
    # Re-deriving it here is how the old _cfl_dt handed the training
    # segment dt=81.8 s (pole-cell CFL 1.47) at the C32 smoke size: it
    # used the meridional spacing only, and the pure-dycore modes
    # (zero-init neural_gcm) blew up to loss=nan (#797).
    dt = float(driver.config.dycore.dt)
    # The driver's BL Rayleigh-friction profile: the training rollout needs
    # the same dissipation as production — the adjoint through an undamped
    # dycore returns NaN gradients (#797 bug 11; bites the pure-dycore
    # epoch-0 neural_gcm mode hardest).
    fric_decay = driver.fric_decay
    physics_pipeline = build_physics_pipeline(grid, sigma, config)
    loss_config = make_loss_config(cfg, yml)

    if cfg.mode == "physics":
        from legoesm.training.trainable_params import TrainablePhysicsParams
        params = TrainablePhysicsParams.from_defaults()
        step_unified = physics_pipeline.build_step_unified()

        # The configured physics, exactly as the production compiled segment
        # passes it; the builder's defaults (no microphysics -> an extra
        # saturation adjustment, no fixers, radiation every step) would tune a
        # different model from the configured one.
        _configured = dict(
            microphysics=config.microphysics,
            fix_moisture=config.fix_moisture,
            fix_mass=config.dycore.fix_mass,
            rad_update_steps=int(config.rad_update_steps),
        )

        def make_run_seg(trainable):
            return build_training_segment(
                model, step_unified, grid, sigma, dt, fric_decay=fric_decay,
                start_day_from_forcing=True,
                **{**_configured, **trainable.to_segment_kwargs()})

    elif cfg.mode == "neural_gcm":
        from legoesm.atmosphere.physics.neural_physics import (
            NeuralPhysics, make_neural_step_unified,
        )
        from legoesm.core.grid_adapters import make_adapter
        ov = yml.get("neural_gcm", {})
        adapter = make_adapter(grid)
        # Prescribed-input options: spatial_embedding is a per-model-block
        # key, era5_surface_fluxes is deck-global (the same key the loader
        # reads); the pos-embed table needs the column count.
        spatial_embedding = bool(ov.get("spatial_embedding", False))
        wb_neural_network_options(ov, cfg.training_core)
        kept = None
        if wb_prune_unused_weights(ov):
            from legoesm.atmosphere.physics.neural_physics import (
                COLUMN_OUTPUT_GROUPS)
            from legoesm.driver.compiled_segments import SegmentCarry
            from legoesm.training.losses import column_outputs_the_loss_reads
            # This lane writes the network's fluxes into the carry's held_*
            # fields (make_neural_step_unified) and advances every column-
            # output prognostic the SegmentCarry holds (incl. q_c, q_r).
            kept = column_outputs_the_loss_reads(
                make_loss_config(cfg, yml), lane_writes_fluxes=True,
                lane_prognostics=tuple(f for f in SegmentCarry._fields
                                       if f in COLUMN_OUTPUT_GROUPS))
        params = NeuralPhysics(
            nlev=int(yml["nlev"]), hidden_dim=int(ov.get("nn_hidden", 256)),
            n_layers=int(ov.get("nn_layers", 4)), key=jax.random.PRNGKey(0),
            spatial_embedding=spatial_embedding,
            era5_surface_fluxes=bool(yml.get("era5_surface_fluxes", False)),
            n_columns=adapter.ncol if spatial_embedding else None,
            kept_outputs=kept)

        def make_run_seg(nn_phys):
            return build_training_segment(
                model, make_neural_step_unified(nn_phys, adapter), grid, sigma,
                dt, fric_decay=fric_decay, start_day_from_forcing=True)

    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")

    return model, grid, sigma, params, make_run_seg, loss_config, dt


def _build_mode_components_mpas(cfg, yml):
    """``build_mode_components`` on the MPAS Voronoi core: the production MPAS
    step exported from a serial ModelDriver (``export_mpas_step``) with the
    column network as its physics (``make_neural_mpas_physics_fn``).
    neural_gcm only (voted 3-0): the physics arm's trainables are
    compiled-segment kwargs and sfno couples lat-lon <-> Gaussian."""
    import jax

    from legoesm.atmosphere.physics.neural_physics import (
        COLUMN_OUTPUT_GROUPS, NeuralPhysics, make_neural_mpas_physics_fn)
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.training.losses import column_outputs_the_loss_reads
    from legoesm.training.training_driver import build_mpas_training_segment

    if cfg.mode != "neural_gcm":
        raise ValueError(f"mode {cfg.mode!r} is not built on 'mpas'; the MPAS "
                         "core trains mode 'neural_gcm' only.")
    lb = yml.get("loss") or {}
    if float(lb.get("spectral_weight", 0.0)) > 0.0 or any(
            float(v or 0.0) != 0.0 for k, v in lb.items()
            if k.startswith(("w_flux_", "w_bias_flux_"))):
        raise ValueError("on 'mpas' the loss scores the state only (the MPAS "
                         "carry holds no radiation fluxes, the mesh has no "
                         "spherical harmonics): w_flux_* / w_bias_flux_* and "
                         "spectral_weight must be 0.")
    if yml.get("era5_cloud_condensate"):
        raise ValueError("era5_cloud_condensate: the ERA5 -> MPAS converter "
                         "builds no condensate; not on 'mpas'.")
    if yml.get("era5_surface_fluxes"):
        raise ValueError("era5_surface_fluxes: the flux planes are built on "
                         "structured grids only (the stress pair would need "
                         "rotating); not on 'mpas'.")
    config = build_latlon_config(cfg, yml)
    if config.grid.vertical_coord == "sigma":
        # Main's Arakawa-Suarez form requires hybrid pressure interfaces.
        import logging
        logging.getLogger(__name__).warning(
            "training core 'mpas' on sigma levels: vertical form 'sb81_theta', "
            "not the library default %r", config.dycore.vertical_form)
        config = config._replace(dycore=config.dycore._replace(vertical_form="sb81_theta"))
    driver = ModelDriver(config)
    driver.setup()
    exp = driver.export_mpas_step()
    grid, sigma, model = driver.grid, driver.sigma, driver.model
    loss_config = make_loss_config(cfg, yml)
    ov = yml.get("neural_gcm", {})
    spatial_embedding = bool(ov.get("spatial_embedding", False))
    wb_neural_network_options(ov, cfg.training_core)
    kept = None
    if wb_prune_unused_weights(ov):
        # Derived from the exported MPAS state: its edge-normal u carries both
        # horizontal components; its tracers are the other prognostics.
        lane = ("T", "u", "v") + tuple(
            k for k in (exp["state"].tracers or {}) if k in COLUMN_OUTPUT_GROUPS)
        kept = column_outputs_the_loss_reads(loss_config,
                                             lane_writes_fluxes=False,
                                             lane_prognostics=lane)
    params = NeuralPhysics(
        nlev=int(yml["nlev"]), hidden_dim=int(ov.get("nn_hidden", 256)),
        n_layers=int(ov.get("nn_layers", 4)), key=jax.random.PRNGKey(0),
        spatial_embedding=spatial_embedding,
        era5_surface_fluxes=bool(yml.get("era5_surface_fluxes", False)),
        n_columns=int(grid.nCells) if spatial_embedding else None,
        kept_outputs=kept)

    def make_run_seg(nn_phys):
        return build_mpas_training_segment(
            exp, make_neural_mpas_physics_fn(nn_phys, grid))

    return model, grid, sigma, params, make_run_seg, loss_config, float(exp["dt"])


def rollout_hours(cfg, yml):
    hrs = cfg.multi_step_hours or tuple(yml.get("loss", {}).get("multi_step_hours", ()) or ())
    return float(hrs[0]) if hrs else 6.0     # first lead = the base rollout horizon


def wb_lead_strides(cfg, yml, cadence_hours) -> tuple:
    """``(leads, stride, lead_offsets)`` in ERA5 snapshots: the sample's full
    horizon and each supervised lead's offset from the initial time."""
    leads = supervised_leads(yml, getattr(cfg, "training_core", "spectral"))
    if leads and leads[0] % int(cadence_hours):
        raise ValueError(f"train_leads_hours {list(leads)} are not on the "
                         f"{cadence_hours} h ERA5 cadence.")
    roll_h = leads[-1] if leads else rollout_hours(cfg, yml)
    stride = int(roll_h) // int(cadence_hours)
    return leads, stride, (tuple(h // int(cadence_hours) for h in leads)
                           if leads else (stride,))


def supervised_leads(yml, training_core="spectral") -> tuple:
    """Every lead [h] the forecast is scored at, or () for the single-target path.

    ``loss.train_leads_hours`` when given; else, on the spectral core, the
    deck's legacy ``multi_step_hours`` when it lists more than one lead (owner
    2026-11-01: every listed lead trains -- it used to train the first only),
    scored with the same equal-weight mean, so non-uniform
    ``multi_step_weights`` are refused.  The lat-lon core keeps the first lead.

    Leads must be increasing multiples of the first, e.g. ``(6, 12, 24, 72)``
    (owner 2026-11-02): the forecast is one chained rollout of first-lead
    segments, scored after the segments that end on a lead."""
    lb = yml.get("loss", {}) or {}
    raw = list(lb.get("train_leads_hours") or ())
    if any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in raw):
        raise ValueError(f"loss.train_leads_hours {raw} must be positive "
                         "integer hours.")
    hrs = tuple(raw)
    legacy = [int(h) for h in (lb.get("multi_step_hours") or ())]
    if not hrs and training_core == "spectral" and len(legacy) > 1:
        w = [float(x) for x in (lb.get("multi_step_weights") or ())]
        if w and len(set(w)) != 1:
            raise ValueError(f"multi_step_weights {w}: every lead is weighted "
                             "equally (1/N); remove or equalise them.")
        hrs = tuple(legacy)
    if not hrs:
        if lb.get("train_curriculum_hours"):
            raise ValueError("loss.train_curriculum_hours needs "
                             "loss.train_leads_hours (it selects among them).")
        return ()
    if (any(h % hrs[0] for h in hrs)
            or list(hrs) != sorted(set(hrs))):
        raise ValueError(
            f"loss.train_leads_hours {list(hrs)} must be increasing multiples "
            "of the first lead (e.g. [6, 12, 24, 72]): the rollout is chained "
            "first-lead segments.")
    return hrs


def curriculum_n_segs(yml, leads, n_epochs) -> tuple:
    """Number of leads scored in each curriculum stage, from
    ``loss.train_curriculum_hours``.

    ``[6, 12, 24]`` = three stages of EQUAL length (the run's epochs split in
    thirds), stage k scoring every lead up to its horizon.  Absent = one stage
    on all leads.  The epochs must split evenly: a stage boundary inside an
    epoch would change the objective mid-pass over the data."""
    hrs = list((yml.get("loss", {}) or {}).get(
        "train_curriculum_hours") or [leads[-1]])
    if any(isinstance(h, bool) or not isinstance(h, int) for h in hrs):
        raise ValueError(f"loss.train_curriculum_hours {hrs} must be integer hours.")
    if hrs[-1] != leads[-1]:
        raise ValueError(f"loss.train_curriculum_hours {hrs} must end at the "
                         f"last lead {leads[-1]} h, or later leads never train.")
    if any(h not in leads for h in hrs) or hrs != sorted(set(hrs)):
        raise ValueError(f"loss.train_curriculum_hours {hrs} must be increasing "
                         f"leads out of train_leads_hours {list(leads)}.")
    if int(n_epochs) % len(hrs):
        raise ValueError(f"{n_epochs} epochs do not split into {len(hrs)} "
                         "equal curriculum stages.")
    return tuple(leads.index(h) + 1 for h in hrs)


def wb_lead_weights(yml, leads) -> tuple:
    """Per-lead loss weights from ``loss.lead_weighting`` (votes 2026-12-04).

    ``"equal"`` (absent = this) weights every scored lead 1.  ``"neuralgcm"``
    is Kochkov et al. (2024) eq. G11: errors at lead tau [h] rescaled by
    ``(1 + tau/24)^-1/2``, i.e. squared-error weight ``(1 + tau/24)^-1``."""
    mode = (yml.get("loss", {}) or {}).get("lead_weighting", "equal")
    if mode == "equal":
        return tuple(1.0 for _ in leads)
    if mode == "neuralgcm":
        return tuple(1.0 / (1.0 + float(h) / 24.0) for h in leads)
    raise ValueError(f"loss.lead_weighting {mode!r}: choose 'equal' or "
                     "'neuralgcm'.")


def multi_lead_loss(run_seg, ic, targets, forcing, *, n_segs, seg_steps,
                    sigma_full, grid, sigma, loss_config, diagnose_fn,
                    lead_segs, adjoint_steps=0, terms=False, lead_weights=None):
    """Weighted mean over the first ``n_segs`` supervised leads of the per-lead
    loss: ``sum_k w_k L_k / sum_k w_k`` with ``lead_weights`` (one per target;
    None = equal, the plain mean).

    ``lead_segs[k]`` = segments of ``seg_steps`` up to lead k (required, so
    a sparse lead list cannot be scored against the wrong segments); the
    rollout runs to the last scored lead's segment.

    One chained forecast (``run_seg.raw_multi``) is scored after every
    segment against ``targets[k] = (carry, near-surface fields)``: the carry
    loss plus, when the fields are given, the near-surface loss on the fields
    ``diagnose_fn(state, grid, sigma, lead_seg)`` (the WB2 eval's diagnosis,
    injected because ``evaluations`` depends on this package, not the
    reverse; ``lead_seg`` = segments to the lead, which dates the valid time
    for the near-surface head) derives from the predicted state the way the
    eval does.  Returns the loss, or ``(loss, terms)`` with
    each term averaged over the leads the same way."""
    from legoesm.training.losses import combined_loss_terms, surface_field_terms
    from legoesm.training.neural_gcm_spectral import carry_to_spectral_state

    n = int(n_segs)
    if not 1 <= n <= len(targets):
        raise ValueError(f"n_segs={n} outside 1..{len(targets)} loaded leads")
    segs = tuple(lead_segs)
    if len(segs) != len(targets) or list(segs) != sorted(set(segs)) or segs[0] < 1:
        raise ValueError(f"lead_segs {segs} must be increasing, one per target")
    rolled = run_seg.raw_multi(ic, seg_steps, segs[n - 1], forcing,
                               adjoint_steps=adjoint_steps)
    preds = [rolled[k - 1] for k in segs[:n]]
    w = (1.0,) * len(targets) if lead_weights is None else tuple(lead_weights)
    if len(w) != len(targets) or any(not x > 0.0 for x in w):
        raise ValueError(f"lead_weights {w} must be positive, one per target")
    w_sum = sum(w[:n])
    total, acc = 0.0, {}
    for w_k, k_seg, pred, (tgt, sfc) in zip(w, segs, preds, targets[:n]):
        loss, t = combined_loss_terms(pred, tgt, sigma_full, grid=grid,
                                      config=loss_config)
        if sfc:
            diag = diagnose_fn(carry_to_spectral_state(pred, grid), grid, sigma,
                               k_seg)
            ls, ts = surface_field_terms(diag.fields, sfc, diag.valid,
                                         grid.weights, loss_config)
            loss = loss + ls
            t = {**t, **ts}
        total = total + w_k * loss
        for k_, v_ in t.items():
            acc[k_] = acc.get(k_, 0.0) + w_k * v_ / w_sum
    total = total / w_sum
    return (total, acc) if terms else total


def lead_diagnose_fn(diagnose, trainable, forcing, seg_seconds):
    """``multi_lead_loss``'s ``diagnose_fn``: the eval diagnosis, with the
    trainable's near-surface head (a ``WithHead``) read at each lead's own
    valid time (``forcing``'s seconds of day + segments x ``seg_seconds``)
    and the sample's land fraction; the plain diagnosis without a head."""
    head = getattr(trainable, "head", None)

    def fn(state, grid, sigma, k_seg):
        if head is None:
            return diagnose(state, grid, sigma)
        return diagnose(state, grid, sigma, head=head,
                        land_frac=forcing["land_frac"],
                        seconds_utc=forcing["seconds_of_day"]
                        + k_seg * seg_seconds)
    return fn


def era5_time_to_forcing_calendar(time_ns, year):
    """(day_of_year 1-based INTEGER, seconds_of_day) for spectral_rollout.

    Calendar convention of ``spectral_rollout._forcing_at`` (codex #817
    adversarial finding): the rollout advances
    ``doy_eff = day_of_year + (t + seconds_of_day)/86400``, so the base
    ``day_of_year`` must be the integer 1-based day and the intra-day fraction
    must ride ``seconds_of_day`` alone — a 0-based/fractional doy is wrapped a
    full year off (Jan 1 00Z -> day 365), and a fractional doy would
    double-count the hours (which also rules out ``day_to_calendar``'s
    fractional doy here).
    """
    elapsed_s = float((time_ns - np.datetime64(f"{year}-01-01"))
                      / np.timedelta64(1, "s"))
    doy_1based = float(np.floor(elapsed_s / 86400.0)) + 1.0
    sod = float(elapsed_s % 86400.0)
    return doy_1based, sod


def validate_carry_holds_scheme(carry, microphysics: str, *, context: str,
                                scheme_config=None) -> int:
    """Refuse a scheme whose species the BUILT carry cannot hold.

    Mirrors the production driver, which counts the leading non-None slots of
    its live tracer state and validates that count.  Counting instead the
    registry the scheme itself selected would be tautological — the two can
    only ever agree, so such a check could never catch the failure it claims to
    (codex).  Counting the carry catches a seeding path that silently produced
    fewer slots than the scheme writes, which is exactly how the WeatherBench
    classical arm trained to a NaN: nine-species microphysics on a
    three-species state, six tendencies discarded per evaluation.

    Deliberately NOT placed in the shared microphysics bridge: several dycore
    tests build partial tracer states on purpose and rely on its tolerance, so
    turning that into a hard error is a separate policy decision.
    """
    from legoesm.core.tracers import make_full_moisture_registry
    from legoesm.driver.physics_pipeline import validate_microphysics_tracer_slots

    have = 0
    for name in make_full_moisture_registry(snow_number=True).names:
        if getattr(carry, name, None) is None:
            break
        have += 1
    return validate_microphysics_tracer_slots(
        microphysics, have, context=context, scheme_config=scheme_config)


def wb_ic_microphysics(mode, yml):
    """The microphysics scheme the WB initial state is seeded for: the deck's
    ``classical.microphysics`` on the physics arm, ``"none"`` otherwise."""
    cl = dict(yml.get("classical", {})) if mode == "physics" else {}
    return str(cl.get("microphysics", "none"))


def wb_ic_microphysics_config(mode, yml):
    """The run's config of that scheme when it changes what the state must
    carry: the deck-pinned ``MorrisonConfig`` (its CAM6 MG2 mode adds the snow
    number, the driver registry's rule), else ``None``."""
    if wb_ic_microphysics(mode, yml) != "morrison":
        return None
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.core.param_overrides import apply_param_overrides
    pins = (yml["classical"].get("param_fixed") or {}).get(
        "atm.micro.MorrisonConfig", {})
    return apply_param_overrides(MorrisonConfig(), dict(pins))


def wb_needs_surface_targets(yml) -> bool:
    """True iff the deck's loss scores any near-surface WB2 field."""
    from legoesm.training.losses import SURFACE_LOSS_KEYS
    lb = yml.get("loss", {}) or {}
    return any(float(lb.get(f"{pre}{k}", 0.0) or 0.0) > 0.0
               for k in SURFACE_LOSS_KEYS for pre in ("w_", "w_bias_", "w_crps_"))


def wb_era5_config(cfg, yml):
    """The ERA5 store config for a training run.

    ``era5_cloud_condensate: true`` in the campaign YAML pulls cloud liquid and
    cloud ice into the initial condition from ``era5_cloud_zarr`` (ARCO-ERA5 by
    default).  It is OFF unless asked for: the WeatherBench2 store carries no
    condensate at all, so every sample would otherwise start cloud-free and the
    microphysics parameters could not influence a six-hour forecast.
    """
    from legoesm.training.era5_to_state import TrainingERA5Config

    c = TrainingERA5Config(dt_hours=int(yml.get("era5_cadence_hours", 6)))
    c = c._replace(zarr_store=yml["era5_zarr"],
                   load_cloud_condensate=bool(yml.get("era5_cloud_condensate",
                                                      False)))
    if yml.get("era5_cloud_zarr"):
        c = c._replace(cloud_zarr=str(yml["era5_cloud_zarr"]))
    c = c._replace(
        load_surface_fluxes=bool(yml.get("era5_surface_fluxes", False)),
        load_land_frac=wb_needs_land_frac(getattr(cfg, "mode", None), yml),
        load_surface_targets=wb_needs_surface_targets(yml),
        load_soil_moisture=bool(yml.get("era5_soil_moisture", False)))
    if "era5_flux_zarr" in yml:
        # An explicit "" selects the STATE store as the flux store (the
        # loader's documented option), so the key's presence decides.
        c = c._replace(flux_zarr=str(yml["era5_flux_zarr"] or ""))
    return c


def reject_no_surface_flux_with_era5_fluxes(yml) -> None:
    """``classical.surface_bulk: none`` and ``era5_surface_fluxes: true`` are
    two contradicting surface choices: the ERA5 planes are folded into the
    turbulence lower boundary condition from the physics state and would
    silently replace the zero fluxes "none" prescribes."""
    if (str((yml.get("classical") or {}).get("surface_bulk", "constant"))
            == "none" and bool(yml.get("era5_surface_fluxes", False))):
        raise ValueError(
            "classical.surface_bulk='none' (no surface fluxes) contradicts "
            "era5_surface_fluxes=true (ERA5 surface fluxes prescribed); "
            "choose one.")


def prescribed_surface_planes(sl, grid):
    """Regridded prescribed surface planes the slice carries -> dict.

    ONE plane builder shared by the spectral forcing dict and the lat-lon
    ``pack_forcing`` loader, so a model is fed exactly the same planes
    whenever the slice carries them (i.e. whenever its
    ``TrainingERA5Config`` asked for them).  Keys are the SPECTRAL forcing
    names; signs are already the model's (``era5_to_state`` did the ERA5
    flips).  Planes stay grid-shaped (n_lat, n_lon) — the spectral caller
    flattens them to columns.
    """
    import jax.numpy as jnp

    from legoesm.training.era5_to_state import regrid_2d_to_grid

    planes = {}
    if sl.sfc_shf is not None:
        if np.asarray(grid.grid_lat).ndim != 2:
            # The stress pair is in the geographic frame; a cube panel needs
            # it rotated, which this scalar regrid does not do.
            raise ValueError("ERA5 surface-flux planes are built only on "
                             "structured (lat-lon / Gaussian) grids.")
        for _key in ("sfc_shf", "sfc_lhf", "sfc_tau_x", "sfc_tau_y",
                     "sfc_sw_up", "sfc_sw_down", "sfc_lw_up"):
            planes[_key] = jnp.asarray(regrid_2d_to_grid(
                getattr(sl, _key), sl.lat, sl.lon, grid))
    if sl.soil_moisture is not None:
        planes["soil_moisture"] = jnp.asarray(regrid_2d_to_grid(
            sl.soil_moisture, sl.lat, sl.lon, grid))
    if sl.land_frac is not None:
        # Static 0..1 mask; interpolation can overshoot, clip back.
        planes["land_frac"] = jnp.asarray(np.clip(regrid_2d_to_grid(
            sl.land_frac, sl.lat, sl.lon, grid), 0.0, 1.0))
    return planes


_NOLEAP_MONTH_START = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)


def wb_aerosol_spec(yml):
    """(AerosolConfig, years, lw_active) from the deck's classical block, or
    None when it names no ``aerosol_file`` (every older deck: no aerosol).

    The AMIP production aerosol, as its driver builds it, but on a
    calendar-month CLIMATOLOGY over ``aerosol_climatology_years`` [first,
    last]: the files end 2014 and the WB windows are 2015-2020 (owner
    decision 2026-10-16)."""
    cl = dict(yml.get("classical", {}) or {})
    if not cl.get("aerosol_file"):
        return None
    from legoesm.forcing.external import AerosolConfig

    years = cl.get("aerosol_climatology_years")
    lw = cl.get("volcanic_aerosol_lw", False)
    if (not isinstance(years, list) or len(years) != 2
            or not all(isinstance(y, int) for y in years)
            or years[0] > years[1]):
        raise ValueError("classical.aerosol_climatology_years must be "
                         f"[first, last] integer years, got {years!r}")
    if not isinstance(lw, bool):
        raise ValueError(
            f"classical.volcanic_aerosol_lw must be a YAML boolean, got {lw!r}")
    volc = str(cl.get("volcanic_aerosol_file", "") or "")
    acfg = AerosolConfig(
        enabled=True, source="climatology", path=str(cl["aerosol_file"]),
        ccn_path=str(cl.get("aerosol_ccn_file", "") or ""),
        use_reference_if_missing=True,
        reference_aod_550=float(cl.get("aerosol_reference_aod", 0.03)),
        volcanic_enabled=bool(volc), volcanic_path=volc,
        volcanic_lw_enabled=(lw and bool(volc)),
        hold_outside_file_years=False)
    return acfg, tuple(range(years[0], years[1] + 1)), (lw and bool(volc))


def wb_aerosol_forcing(spec, grid, sigma, carry, time_ns):
    """``aerosol_od`` / ``aerosol_ccn_aod`` / ``aerosol_lw_od`` for one sample:
    the AMIP driver's fields (``aerosol_layer_fields``) at the sample's
    calendar date in each climatology year, averaged.  Columns are the
    initial state's (p_s, T) -- the stratospheric placement uses its
    tropopause, as the driver's daily refresh does -- and the fields are held
    over the forecast window.  The date is put on the readers' noleap clock;
    29 February reads 28 February."""
    import jax.numpy as jnp

    from legoesm.forcing.surface_utils import (
        aerosol_layer_fields,
        stratospheric_layer_weight,
    )

    acfg, years, lw_active = spec
    t = np.datetime64(time_ns, "s").astype(object)
    day = min(t.day, 28) if t.month == 2 else t.day
    sim_day = (_NOLEAP_MONTH_START[t.month - 1] + day - 1
               + (t.hour * 3600 + t.minute * 60 + t.second) / 86400.0)
    p_s = jnp.asarray(carry.p_s).reshape(-1)
    p_half = jnp.asarray(sigma.pressure_at_half(p_s))
    p_full = jnp.asarray(sigma.pressure_at_full(p_s))
    lat_col = jnp.repeat(jnp.asarray(grid.lat), int(grid.n_lon))
    temp = jnp.asarray(carry.T).reshape(p_full.shape)
    w_strat = stratospheric_layer_weight(p_half, lat_col, p_full, temp)
    per_year = [aerosol_layer_fields(
        acfg._replace(start_year=y), sim_day, lat_col, p_half, w_strat,
        active=True, lw_active=lw_active, dtype=p_s.dtype) for y in years]
    od, ccn, lw = (jnp.mean(jnp.stack(f), axis=0)
                   for f in list(zip(*per_year))[:3])
    out = {"aerosol_od": od, "aerosol_ccn_aod": ccn, "aerosol_lw_od": lw}
    volc = [f[3] for f in per_year]
    if volc[0] is not None:
        out["aerosol_sw_volc"] = jnp.mean(jnp.stack(volc), axis=0)
    return out


def build_spectral_forcing(sl, grid, time_ns, year, *, aerosol=None,
                           sigma=None, ic_carry=None):
    """The traced per-sample forcing dict of the spectral core, from a slice.

    ONE builder for the training loader and the WB2 forecast eval, so a model
    is scored with exactly the forcing it was trained with: the prescribed
    surface-flux planes and the land fraction ride along whenever the slice
    carries them (i.e. whenever its ``TrainingERA5Config`` asked for them),
    regridded and flattened exactly like ``T_sfc``.  Signs are already the
    model's: ``era5_to_state`` did the ERA5 flips.
    """
    import jax.numpy as jnp

    from legoesm.training.era5_to_state import regrid_2d_to_gaussian

    def _plane(field):
        return jnp.asarray(regrid_2d_to_gaussian(
            field, sl.lat, sl.lon, grid)).reshape(-1)

    sst = _plane(sl.sst)
    doy_1based, sod = era5_time_to_forcing_calendar(time_ns, year)
    forcing = {
        "T_sfc": sst,
        "sic": jnp.zeros_like(sst),
        "day_of_year": jnp.asarray(doy_1based),
        "seconds_of_day": jnp.asarray(sod),
    }
    # Shared plane builder (grid-shaped there), flattened to columns here so
    # the output dict is identical to the pre-helper version.
    for _key, _plane_2d in prescribed_surface_planes(sl, grid).items():
        forcing[_key] = _plane_2d.reshape(-1)
    if aerosol is not None:
        forcing.update(wb_aerosol_forcing(aerosol, grid, sigma, ic_carry,
                                          time_ns))
    return forcing


def _lead_target(sl, carry, grid):
    """``(carry, {t2m, u10, v10, mslp})`` for one supervised lead; the dict is
    empty unless the slice carries the WB2 near-surface targets."""
    import jax.numpy as jnp

    from legoesm.training.era5_to_state import regrid_2d_to_gaussian

    if sl.t2m is None:
        return carry, {}
    return carry, {k: jnp.asarray(regrid_2d_to_gaussian(f, sl.lat, sl.lon, grid))
                   for k, f in (("t2m", sl.t2m), ("u10", sl.u10),
                                ("v10", sl.v10), ("mslp", sl.msl))}


_ERA5_FLUX_PLANE_KEYS = ("sfc_shf", "sfc_lhf", "sfc_tau_x", "sfc_tau_y",
                         "sfc_sw_up", "sfc_sw_down", "sfc_lw_up")


def wb_flux_climatology(cfg, yml, grid):
    """The CAM6 arm's ERA5 flux climatology (``era5_flux_climatology: true``,
    owner 2026-11-03), stored next to the state cache; None when unselected.

    The CAM6 arm's deck must say how its surface stress acts: ``era5_drag_map:
    true`` (it follows the model's wind) or ``false`` (the climatology's vector
    as it is; the runs before 2026-12-27).  ``interactive_sea_fluxes: true``: over
    open sea the heat and water fluxes follow the model's air."""
    drag = yml.get("era5_drag_map")
    sea = yml.get("interactive_sea_fluxes", False)
    if not isinstance(sea, bool):
        raise ValueError(f"interactive_sea_fluxes must be true or false, got {sea!r}")
    if sea and (getattr(cfg, "mode", None) != "physics"
                or not yml.get("era5_flux_climatology", False)):
        raise ValueError("interactive_sea_fluxes replaces the sea part of the CAM6 "
                         "(physics) arm's ERA5 flux climatology; it needs "
                         "era5_flux_climatology: true in that mode.")
    if not yml.get("era5_flux_climatology", False):
        if drag is not None:
            raise ValueError("era5_drag_map replaces the stress of the ERA5 flux "
                             "climatology; it needs era5_flux_climatology: true.")
        return None
    if getattr(cfg, "mode", None) not in ("physics", "sfno_full"):
        raise ValueError("era5_flux_climatology is the CAM6 (physics) arm's "
                         "lower boundary and the sfno_full arm's flux input; "
                         "the neural_gcm arm does not read it.")
    if not yml.get("era5_surface_fluxes", False):
        raise ValueError("era5_flux_climatology selects WHICH prescribed ERA5 "
                         "fluxes; it needs era5_surface_fluxes: true.")
    root = wb_state_cache_root(yml)
    if root is None:
        raise ValueError("era5_flux_climatology needs state_cache_dir (the "
                         "climatology is stored next to the state cache).")
    if cfg.mode == "physics" and not isinstance(drag, bool):
        raise ValueError(
            "the CAM6 arm needs era5_drag_map: true (the surface stress follows "
            "the model's own wind) or false (the climatology's fixed stress, "
            "which gives the model's own weather no friction; only to repeat "
            f"runs from before 2026-12-27), got {drag!r}.")
    if cfg.mode != "physics" and drag is not None:
        raise ValueError("era5_drag_map is the CAM6 (physics) arm's surface "
                         f"stress; mode {cfg.mode} does not read it.")
    from legoesm.training import wb_flux_climatology as wfc
    drag_cd = None
    if drag:
        from legoesm.grids.vertical import create_sigma_coordinate
        sigma_low = float(create_sigma_coordinate(int(yml["nlev"])).sigma_full[-1])
        drag_cd = wfc.read_drag_map(wfc.drag_map_path(root, grid, sigma_low),
                                    int(grid.n_lat) * int(grid.n_lon))
    return wfc.FluxClimatology(wfc.store_path(root, grid),
                               wb_state_cache_configs(cfg, yml)[1].flux_zarr,
                               drag_cd, sea)


def wb_sea_ice_climatology(cfg, yml, grid):
    """The learned arms' ERA5 sea-ice climatology (``era5_sea_ice_climatology:
    true``, user 2026-11-06), stored next to the state cache; None when the
    deck does not select it.  Without it the WB forcing's sea-ice plane is
    zero everywhere."""
    v = yml.get("era5_sea_ice_climatology", False)
    if not isinstance(v, bool):
        raise ValueError(f"era5_sea_ice_climatology must be true or false, got {v!r}")
    if not v:
        return None
    if getattr(cfg, "mode", None) != "neural_gcm":
        raise ValueError("era5_sea_ice_climatology is the learned arm's input; "
                         "the CAM6 arm's sea ice is a separate decision.")
    root = wb_state_cache_root(yml)
    if root is None:
        raise ValueError("era5_sea_ice_climatology needs state_cache_dir (the "
                         "climatology is stored next to the state cache).")
    from legoesm.training import wb_flux_climatology as wfc
    return wfc.SeaIceClimatology(wfc.sic_store_path(root, grid, yml["era5_zarr"]))


def with_sea_ice_climatology(forcing, clim, t0):
    """``forcing`` with its sea-ice plane replaced by the climatology's plane
    for the noleap day of ``t0`` (the sample's initial time), zero on land
    columns (land fraction >= 0.5) as the AIMIP sea-ice forcing is: the
    regridder fills land from the nearest ocean value."""
    import jax.numpy as jnp

    if hasattr(forcing, "_replace"):
        # grid-point SegmentForcing: grid-shaped planes, the store is flat
        sic = forcing.sic
        plane = jnp.reshape(jnp.asarray(clim.plane(t0), dtype=sic.dtype),
                            sic.shape)
        if forcing.land_frac is None:
            raise ValueError("the sea-ice climatology needs the land fraction "
                             "(its plane is zero on land columns)")
        ocean = jnp.asarray(forcing.land_frac) < 0.5
        return forcing._replace(sic=jnp.where(ocean, plane, 0.0).astype(sic.dtype))
    sic = forcing["sic"]
    plane = jnp.asarray(clim.plane(t0), dtype=jnp.asarray(sic).dtype)
    if plane.shape != jnp.shape(sic):
        raise ValueError(f"sea-ice climatology plane {plane.shape} does not "
                         f"match the forcing's sic {jnp.shape(sic)}")
    ocean = jnp.reshape(jnp.asarray(forcing["land_frac"]), plane.shape) < 0.5
    return {**forcing, "sic": jnp.where(ocean, plane, 0.0).astype(plane.dtype)}


def with_flux_climatology(forcing, clim, t0, n_hours):
    """``forcing`` with the sample's own ERA5 flux planes removed and the
    climatology's hourly frames from ``t0`` over ``n_hours`` added (and the hour
    after: the flux at a time lies between two hourly means), plus the
    drag map when the climatology carries one and the open-sea columns when
    their heat and water fluxes follow the model's air."""
    import jax.numpy as jnp

    out = {k: v for k, v in forcing.items() if k not in _ERA5_FLUX_PLANE_KEYS}
    out["sfc_flux_frames"] = jnp.asarray(clim.frames(t0, int(n_hours) + 1))
    if clim.drag_cd is not None:
        out["sfc_drag_coeff"] = jnp.asarray(clim.drag_cd)
    if clim.interactive_sea:
        from legoesm.training.wb_flux_climatology import open_sea_mask
        out["sfc_open_sea"] = open_sea_mask(out["T_sfc"], out["land_frac"])
    return out


def wb_state_cache_root(yml):
    """The deck's ``state_cache_dir`` (model-grid states), resolved like
    ``cache_dir``, or None."""
    root = yml.get("state_cache_dir")
    if not root:
        return None
    p = Path(root)
    return p if p.is_absolute() else _REPO / p


def wb_state_cache_configs(cfg, yml):
    """``(state slice config, forcing slice config, microphysics)`` a state
    record is built with -- the same split as the sample loader."""
    sst_cfg = wb_era5_config(cfg, yml)._replace(load_cloud_condensate=False)
    era5_cfg = wb_era5_config(cfg, yml)._replace(
        load_surface_fluxes=False, load_land_frac=False,
        load_soil_moisture=False)
    return era5_cfg, sst_cfg, wb_ic_microphysics(cfg.mode, yml)


def wb_state_cache_path(cfg, yml, grid, sigma, template):
    """The state-cache store this configuration reads and writes.
    ``template`` = one ``(carry, sfc, forcing)`` record built the normal way:
    its layout (the text the store's structure guard compares) is part of the
    name, so code with a different record layout gets its own store instead of
    refusing a shared one (3-way vote 2026-11-06)."""
    from legoesm.training import wb_state_cache as wsc

    era5_cfg, sst_cfg, micro = wb_state_cache_configs(cfg, yml)
    tag = wsc.cache_tag([wsc.STORE_FORMAT, era5_cfg._asdict(), sst_cfg._asdict(),
                         micro, int(grid.n_max), int(grid.n_lat), int(grid.n_lon),
                         np.asarray(sigma.sigma_full).tolist(),
                         np.asarray(sigma.sigma_half).tolist(),
                         wsc.record_arrays(*template)[1]])
    return wsc.store_path(wb_state_cache_root(yml), tag)


def wb_state_record(i, era5_cfg, sst_cfg, ds, cloud_ds, flux_ds, grid, sigma,
                    micro, times, micro_config=None):
    """``(carry, near-surface fields, forcing)`` of ONE ERA5 analysis on the
    model grid, host numpy leaves: what the sample builder makes of index ``i``
    as an initial condition or as a target (the terrain is the store's static
    surface geopotential, so it is the same either way).  The forcing omits
    the aerosol, which is computed from the sample's initial carry."""
    import jax

    from legoesm.training.era5_to_state import (
        era5_terrain_product,
        era5_to_spectral_carry,
        load_era5_slice,
    )

    s = load_era5_slice(era5_cfg, i, ds=ds, cloud_ds=cloud_ds)
    f = load_era5_slice(sst_cfg, i, ds=ds, flux_ds=flux_ds)
    tp = era5_terrain_product(s, grid)
    carry = era5_to_spectral_carry(s, grid, sigma, target_phis=tp,
                                   microphysics=micro,
                                   microphysics_config=micro_config)
    sfc = _lead_target(s, carry, grid)[1]
    year = int(str(np.datetime64(times[i], "Y")))
    forcing = build_spectral_forcing(f, grid, times[i], year)
    return jax.device_get((carry, sfc, forcing))


class _CachedSamples:
    """Lazy sample list: each ``(ic, target, forcing)`` is assembled from the
    state cache when indexed, so the full record never sits in host memory."""

    def __init__(self, idx, make):
        self._idx, self._make = list(idx), make

    def __len__(self):
        return len(self._idx)

    def __getitem__(self, k):
        if isinstance(k, slice):
            return [self[j] for j in range(*k.indices(len(self)))]
        return self._make(*self._idx[k])

    def __iter__(self):
        return (self[k] for k in range(len(self)))


def _load_era5_samples_spectral(cfg, yml, grid, sigma, *,
                                rank=0, nproc=1, host_resident=False):
    """(ic, target, forcing) samples on the Gaussian grid for the spectral core.

    ``ic``/``target`` are SegmentCarry on the Gaussian grid
    (``era5_to_spectral_carry``); ``forcing`` is the traced dict the spectral
    rollout's prescribed-SST pathway consumes (``forcing_base``: flat
    ``T_sfc``/``sic`` (ncol,) + calendar scalars — SegmentForcing doctrine, all
    traced so per-sample values never retrace).  Consumed only inside the
    spectral ``make_run_seg(...).raw`` (opaque to the trainer loop).

    #1286: with ``nproc > 1`` this builds ONLY ``rank``'s contiguous shard (fix
    B — no global materialization); with ``host_resident`` each built sample is
    moved off-device to host numpy (fix A — the loop ``device_put``s per batch).
    """
    from legoesm.training.era5_to_state import (
        era5_to_spectral_carry,
        open_era5_zarr,
    era5_terrain_product,
)

    # ic/target slices need the state only; the sample-start slice (2-D
    # fields only: asking it for condensate would re-read the cloud store per
    # sample for data it throws away) is the one that carries the prescribed
    # surface planes.
    era5_cfg, sst_cfg, _ = wb_state_cache_configs(cfg, yml)
    surface_fluxes = sst_cfg.load_surface_fluxes
    flux_ds = None
    global _WARNED_ERA5_FLUX_HOLD_FIXED
    ds = open_era5_zarr(era5_cfg.zarr_store)
    if surface_fluxes:
        # Opened once for the whole sharded loop; the loader honours flux_ds.
        # A land fraction alone is NOT a reason to open it: the state store
        # (WB2) carries the mask and the loader falls back lazily otherwise.
        # flux_zarr == "" means "read the fluxes from the state store".
        flux_ds = open_era5_zarr(sst_cfg.flux_zarr) if sst_cfg.flux_zarr else ds
    if surface_fluxes and not _WARNED_ERA5_FLUX_HOLD_FIXED:
        _WARNED_ERA5_FLUX_HOLD_FIXED = True
        logger.warning(
            "era5_surface_fluxes: hourly interpolation of the ERA5 surface "
            "fluxes is not implemented — every flux plane is HELD FIXED at "
            "its sample-start value for the whole training window "
            "(owner decision 2026-09-15).")
    times = np.asarray(ds.time.values, dtype="datetime64[ns]")
    snaps_per_day = 24 // era5_cfg.dt_hours
    leads, stride, lead_offsets = wb_lead_strides(cfg, yml, era5_cfg.dt_hours)
    # The condensate store is opened ONCE and threaded through every slice --
    # re-opening a remote zarr per sample would dominate the load.
    cloud_ds = (open_era5_zarr(era5_cfg.cloud_zarr)
                if era5_cfg.load_cloud_condensate else None)
    # Which water species the state must carry follows the scheme the arm
    # selects, and the carry builder already knows how to seed them — it was
    # simply never told which scheme was running here, so every state was built
    # for the three warm-rain slots.  A nine-species microphysics then had its
    # ice / snow / graupel / number tendencies silently dropped downstream.
    # The learned arms run no microphysics or turbulence scheme at all, so they
    # keep the three-slot carry and are byte-unchanged.
    #
    # Microphysics only. A stateful turbulence scheme (CLUBB, MYNN, EDMF) would
    # also seed a prognostic energy carry, but the spectral rollout threads no
    # turbulence state between steps and the spectral->carry conversion has
    # nowhere to put one, so seeding it would make the forecast carry
    # structurally different from the initial condition it is scored against.
    # Carrying turbulence energy across steps on this path is separate work.
    _micro = wb_ic_microphysics(cfg.mode, yml)
    _micro_cfg = wb_ic_microphysics_config(cfg.mode, yml)
    _aerosol = wb_aerosol_spec(yml) if cfg.mode == "physics" else None
    _clim = wb_flux_climatology(cfg, yml, grid)
    _sic_clim = wb_sea_ice_climatology(cfg, yml, grid)


    def build(year, i_ic, i_tg, ds, cloud_ds, flux_ds, at):
        s_ic, s_tg, sst_src = _sample_inputs(
            era5_cfg, sst_cfg, i_ic, i_tg, ds, cloud_ds, flux_ds, at,
            lead_offsets=lead_offsets if leads else None)
        s_leads = s_tg if leads else None
        if leads:
            s_tg = s_leads[-1]
        # ERA5-derived terrain (no elevation file on the training lane)
        tp = era5_terrain_product(s_ic, grid)
        ic = era5_to_spectral_carry(s_ic, grid, sigma, target_phis=tp,
                                    microphysics=_micro, microphysics_config=_micro_cfg)
        target = era5_to_spectral_carry(s_tg, grid, sigma, target_phis=tp,
                                        microphysics=_micro, microphysics_config=_micro_cfg)
        if leads:
            # One (carry, near-surface fields) target per lead, on the SAME
            # ERA5 -> Gaussian regrid as the state targets.
            target = tuple(
                _lead_target(sl, target if sl is s_tg else era5_to_spectral_carry(
                    sl, grid, sigma, target_phis=tp, microphysics=_micro,
                    microphysics_config=_micro_cfg), grid)
                for sl in s_leads)
        # times stays the REMOTE calendar: i_ic is always a remote index
        forcing = build_spectral_forcing(sst_src, grid, times[i_ic], year,
                                         aerosol=_aerosol, sigma=sigma,
                                         ic_carry=ic)
        if _clim is not None:
            forcing = with_flux_climatology(forcing, _clim, times[i_ic],
                                            stride * era5_cfg.dt_hours)
        if _sic_clim is not None:
            forcing = with_sea_ice_climatology(forcing, _sic_clim, times[i_ic])
        return (ic, target, forcing)

    mine = list(_sharded_indices(
        cfg, yml, times, snaps_per_day, stride, rank, nproc))
    if wb_state_cache_root(yml) is not None:
        return _state_cached_samples(
            cfg, yml, grid, sigma, mine, leads, lead_offsets, times, ds,
            cloud_ds, flux_ds, _micro, _aerosol, clim=_clim,
            sic_clim=_sic_clim)
    src = (ds, cloud_ds, flux_ds, int)
    local = _wb_local_stores(cfg, yml, era5_cfg, sst_cfg, times,
                             snaps_per_day, stride, rank, nproc,
                             lead_offsets=lead_offsets)
    if local is not None and mine:
        _, i0, t0 = mine[0]
        _ls = lead_offsets if leads else None
        _assert_same_sample(
            _sample_inputs(era5_cfg, sst_cfg, i0, t0, *src, lead_offsets=_ls),
            _sample_inputs(era5_cfg, sst_cfg, i0, t0, *local, lead_offsets=_ls))
        src = local
    samples = []
    for year, i_ic, i_tg in mine:
        sample = build(year, i_ic, i_tg, *src)
        if not samples:
            validate_carry_holds_scheme(
                sample[0], _micro, context=f"WB {cfg.mode} arm initial condition",
                scheme_config=_micro_cfg)
        samples.append(_sample_to_host(sample) if host_resident else sample)
    return samples


def _state_cached_samples(cfg, yml, grid, sigma, mine, leads, lead_offsets,
                          times, ds, cloud_ds, flux_ds, micro, aerosol, clim=None,
                          sic_clim=None):
    """The spectral samples, read lazily from the model-grid state cache.

    Gate: every ERA5 time of the FIRST sample is rebuilt from the raw store
    and must equal its cached record exactly (float32), and the cache must
    hold every time this shard needs, before any training happens."""
    from legoesm.training import wb_state_cache as wsc

    era5_cfg, sst_cfg, _ = wb_state_cache_configs(cfg, yml)
    if not mine:
        return _CachedSamples([], None)

    def times_of(i_ic, i_tg):
        offs = lead_offsets if leads else (i_tg - i_ic,)
        return [i_ic, *(i_ic + o for o in offs)]

    _, i0, t0 = mine[0]
    fresh = {i: wb_state_record(i, era5_cfg, sst_cfg, ds, cloud_ds, flux_ds,
                                grid, sigma, micro, times,
                                wb_ic_microphysics_config(cfg.mode, yml))
             for i in times_of(i0, t0)}
    cache = wsc.StateCache(wb_state_cache_path(cfg, yml, grid, sigma,
                                               fresh[i0]), fresh[i0])
    need = sorted({i for _, a, b in mine for i in times_of(a, b)})
    missing = cache.missing(need)
    if missing:
        raise RuntimeError(
            f"state cache {cache.path} lacks {len(missing)} of the {len(need)} "
            f"ERA5 times this run needs (first {missing[:3]}); build it with "
            "scripts/data/build_wb_state_cache.py.")
    for i, rec in fresh.items():
        wsc.assert_cache_matches(rec, cache.read(i))
    logger.info("state cache gate passed: %d times of the first sample equal "
                "a fresh ERA5 build (float32).", len(fresh))

    def make(year, i_ic, i_tg):
        ic, _, forcing = cache.read(i_ic)
        if aerosol is not None:
            forcing = {**forcing, **wb_aerosol_forcing(aerosol, grid, sigma, ic,
                                                       times[i_ic])}
        if clim is not None:
            hours = int((times[i_tg] - times[i_ic]) / np.timedelta64(1, "h"))
            forcing = with_flux_climatology(forcing, clim, times[i_ic], hours)
        if sic_clim is not None:
            forcing = with_sea_ice_climatology(forcing, sic_clim, times[i_ic])
        if leads:
            target = tuple(cache.read(i)[:2] for i in times_of(i_ic, i_tg)[1:])
        else:
            target = cache.read(i_tg)[0]
        return (ic, target, forcing)

    samples = _CachedSamples(mine, make)
    # The records are immutable once written (the first sample is gate-checked
    # against a fresh ERA5 build above), so the store path (which carries its
    # build tag) and the ordered index tuples identify the content exactly;
    # the trainer fingerprints this instead of reading every record.
    samples.content_key = (str(cache.path), tuple(tuple(int(x) for x in m)
                                                  for m in mine),
                           None if sic_clim is None else str(sic_clim.path))
    validate_carry_holds_scheme(samples[0][0], micro,
                                context=f"WB {cfg.mode} arm initial condition",
                                scheme_config=wb_ic_microphysics_config(
                                    cfg.mode, yml))
    return samples


def load_era5_samples(cfg, yml, grid, sigma, *,
                      rank=0, nproc=1, host_resident=False):
    """(ic, target, forcing) samples over the train windows, on the lat-lon grid.

    #1286: ``nproc > 1`` builds ONLY ``rank``'s contiguous shard (fix B);
    ``host_resident`` keeps the samples on host numpy (fix A).  Defaults
    (``rank=0, nproc=1, host_resident=False``) reproduce the previous
    global-eager behaviour byte-for-byte for existing callers.
    """
    import jax.numpy as jnp

    from legoesm.training.era5_to_state import (
        era5_to_latlon_carry,
        era5_to_mpas_carry,
        open_era5_zarr,
        regrid_2d_to_grid,
    era5_terrain_product,
)
    from legoesm.driver.compiled_segments import pack_forcing

    if getattr(cfg, "training_core", "latlon") == "spectral":
        return _load_era5_samples_spectral(
            cfg, yml, grid, sigma,
            rank=rank, nproc=nproc, host_resident=host_resident)
    if (supervised_leads(yml, "latlon") or wb_needs_surface_targets(yml)
            or yml.get("era5_soil_moisture")):
        raise ValueError("loss.train_leads_hours, the near-surface loss and "
                         "era5_soil_moisture are implemented on the spectral "
                         "training core only.")

    global _WARNED_ERA5_FLUX_HOLD_FIXED

    era5_cfg = wb_era5_config(cfg, yml)
    ds = open_era5_zarr(era5_cfg.zarr_store)
    times = np.asarray(ds.time.values, dtype="datetime64[ns]")
    snaps_per_day = 24 // era5_cfg.dt_hours
    roll_h = rollout_hours(cfg, yml)
    stride = int(roll_h) // era5_cfg.dt_hours

    # Opened once, like the state store — a per-sample remote zarr open would
    # dominate the load (see the spectral loader).
    cloud_ds = (open_era5_zarr(era5_cfg.cloud_zarr)
                if era5_cfg.load_cloud_condensate else None)
    # 2-D only, but keeps load_surface_fluxes / load_land_frac so the
    # sample-start slice carries the prescribed planes.
    sst_cfg = era5_cfg._replace(load_cloud_condensate=False)
    # Flux store opened once, only when fluxes are prescribed ("" = the
    # state store); a land fraction alone comes from the state store.
    flux_ds = None
    if sst_cfg.load_surface_fluxes:
        flux_ds = open_era5_zarr(sst_cfg.flux_zarr) if sst_cfg.flux_zarr else ds
    _micro = wb_ic_microphysics(cfg.mode, yml)

    config = build_latlon_config(cfg, yml)
    driver = _driver_for_ctx(config)
    ctx = driver._prepare_run_context(0, config.start_day, restore_carry=False)
    _sic_clim = wb_sea_ice_climatology(cfg, yml, grid)
    # The core's own ERA5 converter (same kwargs on both grid-point cores;
    # the MPAS converter builds no condensate / ice skin / convection carry).
    _core = getattr(cfg, "training_core", "latlon")
    _to_carry = era5_to_latlon_carry
    if _core == "mpas":
        def _to_carry(s, grid, sigma, *, target_phis, **_unused):
            return era5_to_mpas_carry(s, grid, sigma, target_phis=target_phis)

    # Spectral forcing-dict name -> driver-path (pack_forcing) name for the
    # planes the two lanes name differently; the radiative planes and the
    # land fraction already share their names.
    _spec_to_driver = {
        "sfc_shf": "sfc_shflx_override",
        "sfc_lhf": "sfc_lhflx_override",
        "sfc_tau_x": "sfc_taux_override",
        "sfc_tau_y": "sfc_tauy_override",
    }

    def build(year, i_ic, i_tg, ds, cloud_ds, flux_ds, at):
        global _WARNED_ERA5_FLUX_HOLD_FIXED
        s_ic, s_tg, sst_src = _sample_inputs(
            era5_cfg, sst_cfg, i_ic, i_tg, ds, cloud_ds, flux_ds, at)
        tp = era5_terrain_product(s_ic, grid)
        _skin = bool(config.ice_skin_prognostic)
        ic = _to_carry(s_ic, grid, sigma, target_phis=tp,
                       microphysics=_micro, ice_skin_prognostic=_skin,
                       convection=config.convection)
        target = _to_carry(s_tg, grid, sigma, target_phis=tp,
                           microphysics=_micro, ice_skin_prognostic=_skin,
                           convection=config.convection)
        sst = regrid_2d_to_grid(sst_src.sst, sst_src.lat, sst_src.lon, grid)
        # Prescribed surface planes the slice carries (spectral names),
        # regridded exactly like sst, then renamed to the driver-path
        # override names for pack_forcing.
        planes = prescribed_surface_planes(sst_src, grid)
        if "sfc_shf" in planes and not _WARNED_ERA5_FLUX_HOLD_FIXED:
            _WARNED_ERA5_FLUX_HOLD_FIXED = True
            logger.warning(
                "era5_surface_fluxes: hourly interpolation of the ERA5 surface "
                "fluxes is not implemented — every flux plane is HELD FIXED at "
                "its sample-start value for the whole training window "
                "(owner decision 2026-09-15).")
        plane_kwargs = {
            _spec_to_driver.get(_key, _key): _plane
            for _key, _plane in planes.items()}
        # The sample's own date and time, packed as the spectral loader
        # packs it (1-based day + seconds); the segments start their sun
        # there (start_day_from_forcing, user decision Q3).
        doy, sod = era5_time_to_forcing_calendar(times[i_ic], year)
        forcing = pack_forcing(
            sst=sst, sic=jnp.zeros_like(sst),
            day_of_year=jnp.asarray(doy), seconds_of_day=jnp.asarray(sod),
            solar_weights=ctx["solar_weights"], s_0=ctx["current_s_0"],
            o3_vmr=ctx["o3_vmr"], aerosol_od=ctx["aerosol_od"],
            o3_top_vmr=getattr(driver, "_o3_top_vmr", None),
            aerosol_sw_volc=getattr(driver, "_aerosol_sw_volc", None),
            **plane_kwargs)
        if _sic_clim is not None:
            forcing = with_sea_ice_climatology(forcing, _sic_clim, times[i_ic])
        return (ic, target, forcing)

    mine = list(_sharded_indices(
        cfg, yml, times, snaps_per_day, stride, rank, nproc))
    src = (ds, cloud_ds, flux_ds, int)
    local = _wb_local_stores(cfg, yml, era5_cfg, sst_cfg, times,
                             snaps_per_day, stride, rank, nproc)
    if local is not None and mine:
        _, i0, t0 = mine[0]
        _assert_same_sample(
            _sample_inputs(era5_cfg, sst_cfg, i0, t0, *src),
            _sample_inputs(era5_cfg, sst_cfg, i0, t0, *local))
        src = local
    samples = []
    for year, i_ic, i_tg in mine:
        sample = build(year, i_ic, i_tg, *src)
        samples.append(_sample_to_host(sample) if host_resident else sample)
    return samples


def _driver_for_ctx(config):
    from legoesm.driver.model_driver import ModelDriver
    driver = ModelDriver(config)
    driver.setup()
    return driver


def evaluate_wb2(cfg, yml, model, params, make_run_seg, grid, sigma):
    """Pointer to the standalone WB2 checkpoint eval driver (issue #919).

    The scorecard is produced by ``scripts/validate/run_weatherbench_eval.py``,
    which reuses :func:`build_mode_components` + ``make_run_seg`` + the
    ``evaluations.wb_orchestrator`` scorer against the ``epoch_NNNN.eqx``
    checkpoint this run wrote. The driver is NOT imported here on purpose: the
    dependency direction is ``evaluations -> legoesm`` only (importing
    ``evaluations`` from this package would invert it), and the PBS job's
    ``PYTHONPATH`` (``scripts/cluster/wb_forecast/env.sh``) does not put the repo
    root on the path, so an import here would fail inside the job. Rank-0 logs
    the ready-to-run command; run it as a separate login-node/eval step.
    """
    import logging
    log = logging.getLogger("wb_scale")
    core = getattr(cfg, "training_core", "latlon")
    # v1 of the WB2 driver is spectral-only; flag a non-spectral core so a
    # default-core (latlon) run doesn't copy-paste a command the CLI rejects.
    # A run that keeps an EMA is scored on it (vote 2026-11-06), as the
    # campaign's prefer_ema evaluation does.
    ckpt = "epoch_NNNN_ema.eqx" if wb_ema_decay(yml) > 0.0 else "epoch_NNNN.eqx"
    note = ("" if core == "spectral" else
            f"\n  NOTE: --training-core {core!r} checkpoints are NOT WB2-evaluable "
            "in v1 (the driver is spectral-only); retrain/score with a spectral core.")
    log.info(
        "WB2 eval is a separate driver (issue #919); this run's checkpoints are "
        "under %s. Score them with:\n"
        "  python scripts/validate/run_weatherbench_eval.py --config %s --mode %s "
        "--training-core %s --checkpoint %s/%s --eval-year %s "
        "--out %s/wb2_scorecard.json%s",
        cfg.out_dir, cfg.config_path, cfg.mode, core, cfg.out_dir, ckpt,
        yml["eval_years"][0], cfg.out_dir, note)
    return None
