"""Enhanced restart system with reproducibility checks.

Wraps the existing checkpoint I/O in ``legoesm.forcing.amip_config`` with
SHA-256 integrity digests, platform/JAX metadata, and cross-restart
reproducibility comparison.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import logging

import jax
import numpy as np

from legoesm.forcing.amip_config import save_checkpoint

# Pure state-digest helpers live in the legoesm-core substrate (io.state_digest)
# so io.state_checkpoint can share them without importing this driver-level
# module (federation carve, Step 3).  Re-exported here for back-compat callers
# of ``legoesm.driver.restart.{compute_state_digest,pytree_state_digest}``.
from legoesm.io.git_provenance import (
    check_cwd_import_consistency,
    git_provenance,
)
from legoesm.io.state_digest import compute_state_digest, pytree_state_digest

# Lazy imports to avoid circular dependency:
#   io.restart → driver.config → driver.__init__ → model_driver → io.restart
# We import ExperimentConfig and its serializer at function level instead.
logger = logging.getLogger(__name__)

_ExperimentConfig = None
_experiment_config_to_dict = None


def _get_experiment_config_type():
    global _ExperimentConfig, _experiment_config_to_dict
    if _ExperimentConfig is None:
        from legoesm.driver.config import (
            ExperimentConfig as _EC,
            experiment_config_to_dict as _ectd,
        )
        _ExperimentConfig = _EC
        _experiment_config_to_dict = _ectd
    return _ExperimentConfig, _experiment_config_to_dict


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class RestartMetadata(NamedTuple):
    """Metadata written alongside every restart file."""

    model_version: str
    creation_time: str          # ISO 8601
    platform: str               # e.g. "darwin-arm64"
    jax_version: str
    jax_x64_enabled: bool
    numpy_version: str
    config_hash: str            # SHA-256 of JSON-serialized config
    state_digest: str           # SHA-256 of concatenated state array bytes
    resolution: int
    nlev: int
    step: int
    day: float
    git_hash: str               # empty string if not in a git repo
    # Storage dtype the digest was computed at (e.g. "float32").  Empty for
    # legacy checkpoints written before this field existed; the validator then
    # falls back to probing the active policy dtype and its fp32/fp64 sibling
    # (a cross-precision restart re-hashes losslessly at the SAVED dtype).
    storage_dtype: str = ""


class ReproducibilityReport(NamedTuple):
    """Result of comparing two restart files."""

    identical: bool
    differences: list           # list[str] — human-readable difference descriptions
    state_digest_match: bool
    config_match: bool


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

# compute_state_digest / pytree_state_digest now live in io.state_digest
# (imported above) — single source in the legoesm-core substrate.


def _config_to_dict_any(config) -> dict:
    """Convert any config type to a dict for serialization.

    Accepts ``ExperimentConfig`` (canonical) or ``AMIPExperimentConfig``
    (legacy).  Returns a flat dict in both cases.
    """
    EC, ectd = _get_experiment_config_type()
    if isinstance(config, EC):
        return ectd(config)
    # Legacy AMIPExperimentConfig or anything with _asdict. Deferred driver.config
    # import (canonical codec) — restart routes through the cycle-prone driver
    # package, so a top-level import is unsafe.
    from legoesm.driver.config import config_to_dict
    return config_to_dict(config)


# ---------------------------------------------------------------------------
# Config-kind dispatch (atmosphere ExperimentConfig vs ocean runtime configs).
# The ocean runtime configs are arbitrarily-nested NamedTuples with no bespoke
# (grid/dycore/output) codec, so they use the recursive tagged codec in
# ``legoesm.ocean.config``.  ``config_kind`` is recorded in the manifest so a
# reader rebuilds with the matching deserializer; it defaults to "atmosphere"
# for manifests written before this field existed (back-compat).
# ---------------------------------------------------------------------------

def detect_config_kind(config) -> str:
    """Classify *config* as ``"ocean"`` or ``"atmosphere"`` for codec dispatch.

    Module-name based (no import side effects): every ocean runtime config
    NamedTuple (``LatLonCGridOceanConfig`` / ``OceanConfig`` /
    ``SpectralOceanConfig`` / ``MPASOceanConfig``) lives under ``legoesm.ocean``,
    while ``ExperimentConfig`` / ``AMIPExperimentConfig`` do not — so an
    atmosphere manifest never triggers an ocean import.
    """
    module = type(config).__module__ or ""
    if module == "legoesm.ocean" or module.startswith("legoesm.ocean."):
        return "ocean"
    return "atmosphere"


# Kinds serialized with the recursive tagged NamedTuple codec (it lives in
# ``legoesm.ocean.config`` but is component-agnostic).  "land" and "coupled"
# records are plain dicts of a runner's resolved config + run controls.
_TAGGED_CONFIG_KINDS = ("ocean", "land", "coupled")


def _check_config_kind(kind: str) -> None:
    if kind != "atmosphere" and kind not in _TAGGED_CONFIG_KINDS:
        raise ValueError(
            f"unknown run-manifest config_kind {kind!r}; expected 'atmosphere' "
            f"or one of {_TAGGED_CONFIG_KINDS}")


def _serialize_config(config, kind: str) -> dict:
    _check_config_kind(kind)
    if kind in _TAGGED_CONFIG_KINDS:
        from legoesm.ocean.config import ocean_config_to_dict
        return ocean_config_to_dict(config)
    return _config_to_dict_any(config)


def _deserialize_config(resolved: dict, kind: str):
    _check_config_kind(kind)
    if kind in _TAGGED_CONFIG_KINDS:
        from legoesm.ocean.config import ocean_config_from_dict
        return ocean_config_from_dict(resolved)
    from legoesm.driver.config import experiment_config_from_dict
    return experiment_config_from_dict(resolved)


def compute_config_hash(config, kind: str | None = None) -> str:
    """SHA-256 of the JSON-serialized *config* (kind-aware).

    Atmosphere configs keep the exact pre-existing serialization
    (``_config_to_dict_any``) so previously-recorded hashes are unchanged.
    """
    kind = kind or detect_config_kind(config)
    text = json.dumps(_serialize_config(config, kind), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_hash_matches(stored_hash: str, stored_resolved: dict, config,
                        kind: str | None = None) -> bool:
    """True when *config* is provenance-identical to a stored manifest entry.

    Exact hash match, or the SCHEMA-GROWTH case: a field added to the config
    schema AFTER the manifest was written (a key absent from
    ``stored_resolved``, AT ANY DEPTH -- top level or inside a nested block
    such as ``dycore``) is ignored PROVIDED it holds its default in *config*.
    Without this, every added ExperimentConfig field bricked every older run
    directory at the next chain link ("manifest written for a DIFFERENT
    config") even though the run is semantically identical — reproduced by
    codex on the 2026-07-27 morrison-field additions.  A NEW field at a
    NON-default value is a real config difference and still refuses, so
    provenance mixing stays impossible; tampering with any key the manifest
    DOES store still changes the restricted hash.
    """
    kind = kind or detect_config_kind(config)
    if compute_config_hash(config, kind) == stored_hash:
        return True
    # Growth tolerance is ATMOSPHERE-shaped: ocean records (required
    # constructor args) cannot build a defaults instance to prove their new
    # fields ARE defaults, so the except below returns False for them -- ocean
    # keeps the pre-change STRICT behaviour, never an exception (codex
    # 2026-07-27 round 2).  Depth: NESTED growth counts too since #1028 --
    # a field added inside ``dycore`` changed that block's value without
    # adding a top-level key, so the flat version saw no new keys, returned
    # False, and bricked every older run directory even with the new flag at
    # its default (codex round 2 on that PR, reproduced).
    try:
        # a manifest written before a key rename spells it the old way
        current = _stored_spelling(_serialize_config(config, kind),
                                   stored_resolved)
        if hashlib.sha256(json.dumps(current, sort_keys=True).encode(
                "utf-8")).hexdigest() == stored_hash:
            return True
        defaults = _stored_spelling(_serialize_config(type(config)(), kind),
                                    stored_resolved)
        accepted: list[str] = []
        restricted = _restrict_to_stored_shape(current, stored_resolved,
                                               defaults, accepted)
        if restricted is _REFUSE:
            return False          # a NEW field sits at a NON-default value
        if restricted == current:
            return False          # nothing grew; the hash mismatch is real
        text = json.dumps(restricted, sort_keys=True)
        ok = hashlib.sha256(text.encode("utf-8")).hexdigest() == stored_hash
        if ok:
            # A new field at today's default is NOT proof it matches the old
            # behaviour (a fix whose default changes the physics passes this
            # test) -- so name every field accepted this way.
            logger.warning(
                "config_hash_matches: accepted stored manifest by schema-growth "
                "tolerance; fields absent from the manifest and taken at "
                "today's defaults: %s", ", ".join(sorted(accepted)))
        return ok
    except Exception:
        return False  # cannot prove schema growth: fail closed (strict)


# Option blocks of ExperimentConfig that no record carries while unset (the
# coupled record's codec, ocean.config._encode_config, names the same three).
_UNSET_BLOCKS = ("icon_koe", "thompson", "thompson_aerosol")


# Refusal signal for :func:`_restrict_to_stored_shape`.  It cannot be ``None``:
# this config schema is full of ``None`` defaults (``A_h``, ``barotropic_solver``,
# every optional override), so a ``None`` return would be indistinguishable from
# a legitimately-``None`` field value and would refuse every manifest.  Measured:
# with ``None`` as the signal, three manifest tests went red, including two that
# predate this change.
_REFUSE = object()


def _stored_spelling(cur, stored):
    """*cur* with every renamed key (config.RENAMED_CONFIG_KEYS) spelled the
    old way where *stored* (at the same depth) spells it so."""
    if not (isinstance(cur, dict) and isinstance(stored, dict)):
        return cur
    from legoesm.driver.config import RENAMED_CONFIG_KEYS
    old_of = {new: old for old, new in RENAMED_CONFIG_KEYS.items()}
    out = {}
    for k, v in cur.items():
        # a manifest spelling the key both ways (equal values) hashes both
        names = [n for n in (k, old_of.get(k)) if n in stored] or [k]
        for n in names:
            out[n] = _stored_spelling(v, stored.get(n))
    # Recreate the archived spelling for hashing, without replacing an
    # explicit override or dropping any other provenance field.
    if cur.get("__type__") == "legoesm.driver.config:ExperimentConfig":
        for name in _UNSET_BLOCKS:
            if name not in cur and stored.get(name, _MISSING) is None:
                out[name] = None
    return out


def _restrict_to_stored_shape(current, stored, defaults, accepted=None,
                              _path=""):
    """Project *current* onto the key shape *stored* has, AT ANY DEPTH.

    Returns the projection, or :data:`_REFUSE` when a key present in *current*
    but absent from *stored* does NOT hold its schema default -- that is a real
    configuration difference, not schema growth, and the caller must refuse.

    Keys the manifest DOES store are copied verbatim, so tampering with any of
    them still changes the restricted hash; only genuinely-new keys are
    dropped, and only after they have been shown to be defaults.
    """
    if not isinstance(current, dict) or not isinstance(stored, dict):
        return current
    if not isinstance(defaults, dict):
        defaults = {}
    out = {}
    for k, v in current.items():
        if k in stored:
            sub = _restrict_to_stored_shape(v, stored[k], defaults.get(k),
                                            accepted, f"{_path}{k}.")
            if sub is _REFUSE:
                return _REFUSE
            out[k] = sub
            continue
        # A key the manifest never stored: tolerated ONLY as a schema default.
        if k not in defaults or v != defaults[k]:
            return _REFUSE
        if accepted is not None:
            accepted.append(f"{_path}{k}")
    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_jax_version() -> str:
    try:
        import jax
        return jax.__version__
    except Exception:
        return "unknown"


def _get_jax_x64() -> bool:
    try:
        import jax
        return jax.config.x64_enabled  # type: ignore[attr-defined]
    except Exception:
        return False


def _get_platform_tag() -> str:
    return f"{platform.system().lower()}-{platform.machine()}"


def file_sha256(path) -> str | None:
    """SHA-256 of the file at *path* (relative paths against the current
    directory), or ``None`` when it is not a readable file."""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except (OSError, TypeError, ValueError):
        return None


def _package_anchor() -> Path:
    """File of the IMPORTED module doing the stamping (this one).

    Provenance is derived from the repository containing this file — the code
    that actually runs — never from the CWD (2026-08-10: a run launched from a
    pinned worktree stamped the pin while executing the editable install).
    Reads the module global ``__file__`` at call time so tests can monkeypatch
    it to point provenance at a synthetic repository.
    """
    return Path(__file__)


def _get_git_hash() -> str:
    """HEAD SHA of the imported legoesm package's repo ("" if not a repo)."""
    return git_provenance(_package_anchor()).commit


def _state_arrays_from_checkpoint_args(state, q_v, q_c=None, q_r=None,
                                       carry_aux=None) -> dict[str, np.ndarray]:
    """Build a dict of numpy arrays mirroring save_checkpoint layout.

    Pulls every device array in a single ``jax.device_get`` so the
    runtime can pipeline the device→host transfers in parallel.
    The previous per-leaf ``np.asarray`` chain forced N serial
    transfers, blocking the GPU at every restart write.
    """
    names = ["T", "u", "v", "p_s", "phis", "q_v"]
    values = [
        state.T.data, state.u.data, state.v.data,
        state.p_s.data, state.phis.data, q_v,
    ]
    if q_c is not None:
        names.append("q_c"); values.append(q_c)
    if q_r is not None:
        names.append("q_r"); values.append(q_r)
    if carry_aux:
        for k, v in carry_aux.items():
            names.append(f"carry_{k}"); values.append(v)
    host = jax.device_get(values)
    return {n: np.asarray(v) for n, v in zip(names, host)}


def _meta_path(checkpoint_path: Path) -> Path:
    """Return the companion metadata path for a checkpoint file."""
    p = Path(checkpoint_path)
    # Strip .npz (and handle the case where numpy appends .npz automatically)
    stem = p.stem if p.suffix == ".npz" else p.name
    return p.with_name(stem + ".meta.json")


# ---------------------------------------------------------------------------
# Run manifest (Stage A1 reproducibility spine)
# ---------------------------------------------------------------------------
# A run manifest is written ONCE at the start of a run (driver setup / cmd_run),
# capturing everything needed to reconstruct it — independent of any checkpoint.
# It is the legoESM half of the unified provenance document (master plan §8.2);
# the section layout and field names align with the legoESM-ocean-runners
# ``experiment.tag`` so that tag is a valid [legoESM]+[reproducibility] subset:
#
#   [legoESM]          ref, commit                         (env layer)
#   [reproducibility]  runner_tag, python_version, jax_version, patches
#   [config]           resolved_config (full dict)         (config layer)
#   [result]           state_digest, rng_seeds, dataset_provenance,
#                      model_weights_provenance            (in-/post-run layer)
#
# ``legoesm reproduce`` (a follow-up) reads either a bare tag (env-only) or a
# full manifest (env + config + bit-digest ``--check``).
#
# Bit-identical replay holds per platform/precision/backend; the caveats (GPU
# reduction order, JIT cache, fp32 vs x64) are catalogued in
# docs/architecture/portability_gpu_mpi_precision.md ("Nondeterminism sources").

# Version policy: bump ONLY on a breaking shape change (removed/renamed field,
# changed meaning). validate_run_manifest requires the EXACT version, so a bump
# invalidates resume-into-existing-dir for every older manifest — populating an
# already-present optional field (e.g. dataset_provenance) is NOT a bump.
RUN_MANIFEST_SCHEMA_VERSION = 1

#: Environment variable that lets a driver continue a restart chain on code that
#: may differ from the code that wrote it.  Values "1"/"true"/"yes" enable.
ALLOW_VERSION_DRIFT_ENV = "LEGOESM_ALLOW_VERSION_DRIFT"


def version_drift_allowed(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get(ALLOW_VERSION_DRIFT_ENV, "")).strip().lower() in (
        "1", "true", "yes")


def version_drift(recorded_commit: str, recorded_dirty: bool = False,
                  recorded_patches=()) -> list[str]:
    """Reasons the IMPORTED code may differ from the code that wrote a record.

    Empty list = no drift.  Until the uncommitted diff itself is recorded, a
    dirty tree or an applied patch on EITHER side counts as drift: the commit
    alone cannot prove the code matched.  An unknown commit on either side
    also counts (fail closed).
    """
    cur = git_provenance(_package_anchor())
    reasons = []
    if not recorded_commit:
        reasons.append("the recorded legoESM commit is unknown")
    if not cur.commit:
        reasons.append("the imported legoESM is not a git checkout "
                       "(commit unknown)")
    if recorded_commit and cur.commit and recorded_commit != cur.commit:
        reasons.append(f"recorded commit {recorded_commit[:12]} != imported "
                       f"commit {cur.commit[:12]}")
    if recorded_dirty:
        reasons.append("the recorded run had uncommitted changes")
    if cur.dirty:
        reasons.append(f"the imported tree {cur.root} has uncommitted changes")
    if recorded_patches:
        reasons.append(f"the recorded run applied patches "
                       f"{list(recorded_patches)}")
    return reasons


def refuse_version_drift(reasons: list[str], what: str) -> None:
    """Raise ``RuntimeError`` when *reasons* is non-empty, unless
    ``LEGOESM_ALLOW_VERSION_DRIFT`` is set (then only warn)."""
    if not reasons:
        return
    detail = "; ".join(reasons)
    if version_drift_allowed():
        # ponytail: logged only -- the override is not written into the new
        # manifest; record it there once the environment block (P1) lands.
        logger.warning(f"Continuing from {what} despite version drift "
                       f"({ALLOW_VERSION_DRIFT_ENV} set): {detail}")
        return
    raise RuntimeError(
        f"Refusing to continue from {what}: the code may differ from the code "
        f"that wrote it ({detail}). Commit and use the same commit, or set "
        f"{ALLOW_VERSION_DRIFT_ENV}=1 to continue anyway (see "
        f"docs/architecture/reproducibility.md).")


def manifest_file_version_drift(path) -> list[str]:
    """:func:`manifest_version_drift` for a manifest FILE; an unreadable or
    schema-invalid manifest proves nothing about the code, so it is drift."""
    try:
        manifest = read_run_manifest(path)
        validate_run_manifest(manifest)
    except Exception as exc:  # noqa: BLE001 — becomes a refusal reason
        return [f"{path} is not a valid run manifest ({exc})"]
    return manifest_version_drift(manifest)


def collective_version_drift_gate(reasons_fn, what: str) -> None:
    """:func:`collective_root_gate` on the version-drift refusal."""
    collective_root_gate(
        lambda: refuse_version_drift(reasons_fn(), what), f"version drift: {what}")


def _mpi_world():
    """mpi4py COMM_WORLD when this run already uses MPI with >1 rank, else None."""
    mpi = sys.modules.get("mpi4py.MPI")  # only if this run already uses MPI
    if (mpi is not None and mpi.Is_initialized()
            and mpi.COMM_WORLD.Get_size() > 1):
        return mpi.COMM_WORLD
    return None


def world_size() -> int:
    """Processes in this run: JAX multi-controller or mpi4py, whichever is larger."""
    comm = _mpi_world()
    return max(int(jax.process_count()), comm.Get_size() if comm is not None else 1)


def restart_version_drift(path, manifest_dirs) -> list[str]:
    """Version-drift reasons for continuing from the restart file *path*.

    The run that wrote it left its ``run_manifest.json`` in one of
    *manifest_dirs* (the first one holding a manifest is used).  No manifest
    there means the writing code is unknown, which counts as drift.  A missing
    restart is left to the loader to report.
    """
    path = Path(path)
    if not path.exists():
        return []
    dirs = [Path(d) for d in manifest_dirs]
    for d in dirs:
        if (d / RUN_MANIFEST_FILENAME).is_file():
            return manifest_file_version_drift(d / RUN_MANIFEST_FILENAME)
    where = ("beside the checkpoint" if dirs == [path.parent]
             else f"in {', '.join(str(d) for d in dirs)}")
    return [f"no {RUN_MANIFEST_FILENAME} {where}, so the code that wrote it "
            f"is unknown ({path}; copy the writing run's "
            f"{RUN_MANIFEST_FILENAME} there)"]


def collective_root_gate(fn, what: str) -> None:
    """Call on EVERY process at the same point, before rank-local work.

    Process 0 runs ``fn()``; whether it raised is broadcast (JAX
    multi-controller or mpi4py, whichever this run uses) so a refusal or
    failure raises on every process instead of stranding the others in a
    collective.
    """
    comm = None
    if jax.process_count() > 1:
        root = jax.process_index() == 0
    else:
        comm = _mpi_world()
        root = comm is None or comm.Get_rank() == 0
    error = None
    if root:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 — re-raised after the vote
            error = exc
    failed = error is not None
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils
        failed = bool(int(np.asarray(multihost_utils.broadcast_one_to_all(
            np.asarray(int(failed), dtype=np.int32), is_source=root))))
    elif comm is not None:
        failed = comm.bcast(failed, root=0)
    if error is not None:
        raise error
    if failed:
        raise RuntimeError(f"refused on process 0 ({what})")


def resolved_config_record(config, kind: str | None = None) -> dict:
    """*config* exactly as a manifest's ``config.resolved_config`` stores it."""
    return _json_safe(_serialize_config(config, kind or detect_config_kind(config)))


def manifest_version_drift(manifest: dict) -> list[str]:
    """:func:`version_drift` against a run manifest's recorded provenance."""
    repro = manifest.get("reproducibility") or {}
    dirty, patches = repro.get("git_dirty"), repro.get("patches")
    reasons = []
    if not isinstance(dirty, bool):
        reasons.append(f"the manifest does not record 'git_dirty' ({dirty!r})")
    if not isinstance(patches, list):
        reasons.append(f"the manifest does not record 'patches' ({patches!r})")
    return reasons + version_drift(
        (manifest.get("legoESM") or {}).get("commit", ""),
        dirty is True, patches or [])
_MISSING = "<absent>"


def _atmosphere_snapshot(record):
    """Compare archived explicit nulls as unset without mutating stored data."""
    return {k: v for k, v in record.items() if not (k in _UNSET_BLOCKS and v is None)}


def config_drift_rows(stored: dict, rebuilt: dict, prefix: str = "") -> list:
    """(dotted_field, stored, rebuilt) for every field that differs;
    ``<absent>`` marks a field present on one side only."""
    if prefix in ("", "atmosphere."):
        stored = _atmosphere_snapshot(stored)
        rebuilt = _atmosphere_snapshot(rebuilt)
    rows = []
    for k in sorted(set(stored) | set(rebuilt)):
        a, b = stored.get(k, _MISSING), rebuilt.get(k, _MISSING)
        if isinstance(a, dict) and isinstance(b, dict):
            rows += config_drift_rows(a, b, f"{prefix}{k}.")
        elif json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            rows.append((f"{prefix}{k}", a, b))   # JSON text: NaN equals NaN
    return rows


# Entries every lane writes into ``config.resolved_physics``.
RESOLVED_PHYSICS_KEYS = ("convection", "microphysics", "turbulence",
                         "gravity_wave_drag", "radiation", "cloud", "land",
                         "land_albedo", "solar", "ozone", "aerosol", "ghg",
                         "rollout", "turbulence_override",
                         "gravity_wave_drag_override")


def resolved_physics_record(configs: dict) -> dict:
    """``{name: scheme *Config}`` as a manifest's ``config.resolved_physics``
    stores it: every NamedTuple level tagged with its type, so a scheme swap
    or a renamed field shows up, not only a changed value."""
    from legoesm.ocean.config import ocean_config_to_dict
    return _json_safe({k: ocean_config_to_dict(v) for k, v in configs.items()})


def physics_config_from_record(obj):
    """Rebuild a scheme config from its :func:`resolved_physics_record` entry,
    strictly: a missing or extra field, a non-``legoesm`` type, or an array
    stored only as a summary is an error, never filled or dropped."""
    if isinstance(obj, dict) and "__array_summary__" in obj:
        raise ValueError("an array-valued config leaf is recorded only as a "
                         "summary and cannot be replayed")
    if isinstance(obj, dict) and "__type__" in obj:
        import importlib
        from legoesm.ocean.config import current_config_tag
        module, _, qualname = current_config_tag(obj["__type__"]).partition(":")
        if not module.startswith("legoesm."):
            raise ValueError(f"refusing to rebuild non-legoesm type {obj['__type__']!r}")
        cls = importlib.import_module(module)
        for part in qualname.split("."):
            cls = getattr(cls, part)
        if not (isinstance(cls, type) and issubclass(cls, tuple)
                and hasattr(cls, "_fields")
                and cls.__module__.startswith("legoesm.")):
            raise ValueError(f"{obj['__type__']!r} is not a legoesm config type")
        fields = {k: v for k, v in obj.items() if k != "__type__"}
        if set(fields) != set(cls._fields):
            raise ValueError(
                f"{obj['__type__']}: recorded fields differ from today's code "
                f"(missing {sorted(set(cls._fields) - set(fields))}, "
                f"extra {sorted(set(fields) - set(cls._fields))})")
        return cls(**{k: physics_config_from_record(v) for k, v in fields.items()})
    if isinstance(obj, dict):
        return {k: physics_config_from_record(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [physics_config_from_record(v) for v in obj]
    return obj


def physics_closure_rows(recorded: dict, current: dict) -> list:
    """Rows where *current* resolved physics differs from *recorded*; empty
    when equal.  Equality is on canonical JSON text, so a NaN leaf compares
    equal to itself."""
    if json.dumps(recorded, sort_keys=True) == json.dumps(current, sort_keys=True):
        return []
    return config_drift_rows(recorded, current) or [("resolved_physics", recorded, current)]


def format_drift_rows(rows: list) -> str:
    return "\n".join(f"  {k}: recorded={a!r} -> now={b!r}" for k, a, b in rows)


# ---------------------------------------------------------------------------
# Replay of component-runner manifests (ocean / land / DINO / coupled).
# A runner builds its configuration through script code (forcing, IC, grids),
# so ``legoesm reproduce`` reruns the recording script with its recorded
# command line and VERIFIES that the rerun resolves to the same record; it never
# injects values (docs/architecture/reproducibility.md).
# ---------------------------------------------------------------------------

#: Set by ``legoesm reproduce`` in the rerun's environment: the reference
#: run manifest the rerun must resolve to, and the rerun's output root.
REPRODUCE_REFERENCE_ENV = "LEGOESM_REPRODUCE_REFERENCE"
REPRODUCE_OUTPUT_ENV = "LEGOESM_REPRODUCE_OUTPUT"


class RunnerReplaySpec(NamedTuple):
    """How ``legoesm reproduce`` reruns one component runner.

    ``output_flags``: spellings of the runner's output-directory flag (the
    first is appended when the recorded command line has none).
    ``manifest_depth``: directory levels from the run's output root down to
    the directory holding its manifest.
    ``rewritten_keys``: dotted ``resolved_config`` keys that reproduce rewrites
    (the first is the output directory), ignored when comparing a rerun with
    its reference.
    ``continuation_keys``: dotted ``resolved_config`` keys a continuation into
    the same directory may change (resume/restart flags, run length, output
    and checkpoint frequency, wallclock budget, output path); any other
    difference is refused.
    ``restart_input_ids``: ``dataset_provenance`` ids of restart inputs, which
    a continuation legitimately changes.
    ``extra_rewrites``: ``(flags, resolved_config key)`` pairs reproduce also
    rewrites, to the recorded value of that key (``run_omip --grid all``
    writes one manifest per grid; its replay runs that grid only).  Their
    ``cli_args`` keys belong in ``rewritten_keys``.
    ``no_digest_keys``: dotted ``resolved_config`` keys that, when true, mean
    the run records no final digest, so ``--check`` is refused up front.
    ``relocated_outputs``: ``(flags, resolved_config key)`` pairs of further
    output-file flags; when recorded, replay points them at the same file
    name inside the rerun's output directory (their keys belong in
    ``rewritten_keys``).
    ``refuse_argv_flags``: command-line flags whose run cannot be replayed into
    a fresh directory (``run_coupled --resume`` continues from the output
    directory's own checkpoint).
    ``refuse_true_keys``: dotted ``resolved_config`` keys that, when true,
    refuse the same way (the option set from a config file).
    ``companion_manifests``: ``(path under the run's output root, resolved
    config key)`` pairs of further manifests whose final digests ``--check``
    also compares; the key names the companion's configuration in this
    record, which identifies it.
    """
    script: str
    output_flags: tuple
    manifest_depth: int
    rewritten_keys: tuple
    continuation_keys: tuple
    restart_input_ids: tuple = ()
    extra_rewrites: tuple = ()
    no_digest_keys: tuple = ()
    relocated_outputs: tuple = ()
    refuse_argv_flags: tuple = ()
    refuse_true_keys: tuple = ()
    companion_manifests: tuple = ()


RUNNER_REPLAY_SPECS = {
    "run_lmip": RunnerReplaySpec(
        script="run_lmip.py",
        output_flags=("--output",),
        manifest_depth=0,
        rewritten_keys=("cli_args.output",),
        continuation_keys=(
            "cli_args.output", "cli_args.days", "cli_args.restart_from",
            "cli_args.checkpoint_days", "cli_args.diag_interval",
            "cli_args.max_wallclock_seconds", "cli_args.restart_buffer_seconds",
            "run_config.max_wallclock_seconds",
            "run_config.restart_buffer_seconds"),
        restart_input_ids=("restart_from",)),
    "run_omip": RunnerReplaySpec(
        script="run_omip.py",
        output_flags=("--output",),
        manifest_depth=2,                       # <output>/<grid>/<resolution>
        rewritten_keys=("cli_args.output", "cli_args.grid"),
        # Not continuation controls: --diag-every (it also sets the JRA55
        # forcing block size) and --quick (it changes other defaults too).
        continuation_keys=(
            "cli_args.output", "cli_args.days", "days", "cli_args.restart",
            "cli_args.checkpoint_days", "cli_args.no_final_snapshot",
            "cli_args.max_wallclock_seconds",
            "cli_args.restart_buffer_seconds",
            "run_config.max_wallclock_seconds",
            "run_config.restart_buffer_seconds"),
        extra_rewrites=((("--grid",), "grid_type"),)),
    "run_dino": RunnerReplaySpec(
        script="run_dino.py",
        output_flags=("--output-dir",),
        manifest_depth=0,
        rewritten_keys=("cli_args.output_dir", "cli_args.timing_jsonl"),
        continuation_keys=(
            "cli_args.output_dir", "cli_args.days", "cli_args.allow_multiyear",
            "cli_args.restart_from", "cli_args.snapshot_every_days",
            "cli_args.timing_jsonl"),
        restart_input_ids=("restart_from",),
        no_digest_keys=("cli_args.multicontroller",),
        relocated_outputs=((("--timing-jsonl",), "cli_args.timing_jsonl"),)),
    "run_coupled": RunnerReplaySpec(
        script="run_coupled.py",
        output_flags=("--output", "-o"),
        manifest_depth=1,                       # <output>/coupled/
        rewritten_keys=("cli_args.output",),
        # diag_days is the atmosphere-ocean coupling interval here: science.
        continuation_keys=(
            "cli_args.output", "cli_args.days", "cli_args.resume",
            "cli_args.checkpoint_days", "cli_args.max_wallclock_hours",
            "atmosphere.days", "atmosphere.output.checkpoint_days",
            "atmosphere.output.max_wallclock_seconds"),
        refuse_argv_flags=("--resume",),
        refuse_true_keys=("cli_args.resume",),
        companion_manifests=(("run_manifest.json", "atmosphere"),)),
}


def rewrite_flag_argv(argv, flags, value) -> list:
    """*argv* with every occurrence of the flag *flags* (``--flag v`` or
    ``--flag=v``) set to *value*; the first spelling is appended when absent.
    Raises ``ValueError`` on a form it cannot rewrite safely (a flag without a
    value, an abbreviated long flag, an attached short-flag value, ``-o=v``)."""
    out, found, i = [], False, 0
    longs = [f for f in flags if f.startswith("--")]
    shorts = [f for f in flags if not f.startswith("--")]
    rest: list = []
    while i < len(argv):
        tok = str(argv[i])
        if tok == "--":                       # positionals only from here on
            rest = [str(a) for a in argv[i:]]
            break
        name, eq, _ = tok.partition("=")
        if name in flags:
            if eq and name in shorts:   # argparse keeps the "=" for -o=v
                raise ValueError(f"short flag with '=' {tok!r} in the recorded "
                                 f"command line; cannot rewrite {flags[0]} "
                                 f"safely")
            if eq:
                out.append(f"{name}={value}")
            elif i + 1 < len(argv):
                out += [tok, str(value)]
                i += 1
            else:
                raise ValueError(f"{tok} has no value in the recorded command line")
            found = True
        elif name.startswith("--") and len(name) > 2 and any(
                f.startswith(name) for f in longs):
            raise ValueError(f"abbreviated flag {tok!r} in the recorded command "
                             f"line; cannot rewrite {flags[0]} safely")
        elif any(tok.startswith(f) and tok != f for f in shorts):
            raise ValueError(f"attached short flag {tok!r} in the recorded "
                             f"command line; cannot rewrite {flags[0]} safely")
        else:
            out.append(tok)
        i += 1
    if not found:
        out += [flags[0], str(value)]
    return out + rest


def matching_argv_flags(argv, flags) -> list:
    """The tokens of *argv* that set one of *flags*, in any spelling argparse
    accepts: exact, ``--flag=v``, or an abbreviated long flag.  Any prefix
    counts, so this assumes no other option of the runner shares it (an
    ambiguous prefix would have failed the recorded run's own parsing)."""
    found = []
    for tok in map(str, argv):
        if tok == "--":
            break
        name = tok.split("=", 1)[0]
        if any(name == f or (name.startswith("--") and len(name) > 2
                             and f.startswith(name)) for f in flags):
            found.append(tok)
    return found


def unreplayable_reasons(manifest: dict, spec: "RunnerReplaySpec") -> list:
    """Why *manifest*'s run cannot be replayed into a fresh directory: the
    ``spec.refuse_argv_flags`` its command line sets, and the
    ``spec.refuse_true_keys`` its resolved config holds true (the same
    options set from a config file rather than the command line)."""
    why = matching_argv_flags(((manifest.get("run") or {}).get("argv")
                               or [])[1:], spec.refuse_argv_flags)
    if why:
        return why          # the resolved keys would repeat the same fact
    resolved = (manifest.get("config") or {}).get("resolved_config") or {}
    for key in spec.refuse_true_keys:
        node = resolved
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if node:
            why.append(f"{key}={node!r}")
    return why


def runner_script_path(script: str) -> Path:
    """``scripts/run/<script>`` of the IMPORTED legoESM checkout."""
    for parent in _package_anchor().resolve().parents:
        cand = parent / "scripts" / "run" / script
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"scripts/run/{script} not found above "
                            f"{_package_anchor()}")


def _without_keys(tree, dotted_keys) -> dict:
    """Deep copy of the dict *tree* with each dotted key removed (if present)."""
    out = json.loads(json.dumps(tree))
    for key in dotted_keys:
        node, parts = out, key.split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return out


def manifest_closure_rows(recorded: dict, current: dict, *, ignore_keys=(),
                          ignore_dataset_ids=()) -> list:
    """Rows where manifest *current* differs from *recorded* in what defines
    the run: the resolved configuration (minus *ignore_keys*), the applied
    ``--params`` values, the resolved physics record, and each input's path
    and size.  Empty when they agree."""
    def view(m):
        cfg, res = m.get("config") or {}, m.get("result") or {}
        resolved = _without_keys(cfg.get("resolved_config") or {}, ignore_keys)
        if cfg.get("config_kind", "atmosphere") == "atmosphere":
            resolved = _atmosphere_snapshot(resolved)
        if isinstance(resolved.get("atmosphere"), dict):
            resolved["atmosphere"] = _atmosphere_snapshot(resolved["atmosphere"])
        return {
            "resolved_config": resolved,
            "params_applied": cfg.get("params_applied") or {},
            "resolved_physics": cfg.get("resolved_physics"),
            "inputs": inputs(res.get("dataset_provenance") or []),
        }

    def inputs(entries):
        out: dict = {}
        for d in entries:
            if d.get("id") not in ignore_dataset_ids:
                out.setdefault(str(d.get("id")), []).append(
                    {"path": d.get("path"), "size_bytes": d.get("size_bytes")})
        return {k: v[0] if len(v) == 1 else
                sorted(v, key=lambda e: json.dumps(e, sort_keys=True))
                for k, v in out.items()}
    return physics_closure_rows(_json_safe(view(recorded)), _json_safe(view(current)))


def _runner_tag(manifest: dict) -> str:
    return (manifest.get("reproducibility") or {}).get("runner_tag", "")


def _check_reproduce_reference(manifest: dict, directory: Path) -> None:
    """Under ``legoesm reproduce`` (env set): refuse unless *manifest* -- built,
    not yet written -- resolves to the reference run's record, including its
    runner and config kind."""
    ref_path = os.environ.get(REPRODUCE_REFERENCE_ENV)
    out_root = os.environ.get(REPRODUCE_OUTPUT_ENV)
    if not ref_path and not out_root:
        return
    if not (ref_path and out_root):
        raise RuntimeError(f"reproduce: set both {REPRODUCE_REFERENCE_ENV} and "
                           f"{REPRODUCE_OUTPUT_ENV}, or neither; refusing")
    root, here = Path(out_root).resolve(), Path(directory).resolve()
    if here != root and root not in here.parents:
        raise RuntimeError(
            f"reproduce: this rerun writes into {here}, outside the rerun "
            f"output {root}; the output flag was not rewritten, refusing")
    try:
        reference = read_run_manifest(ref_path)
        validate_run_manifest(reference)
    except Exception as exc:  # noqa: BLE001 — fail closed
        raise RuntimeError(f"reproduce: reference manifest {ref_path} is "
                           f"unreadable or invalid ({exc}); refusing") from exc
    for what, a, b in (
            ("runner", _runner_tag(reference), _runner_tag(manifest)),
            ("config kind", reference["config"].get("config_kind"),
             manifest["config"].get("config_kind"))):
        if a != b:
            raise RuntimeError(f"reproduce: the reference {ref_path} is a "
                               f"{a!r} {what}, this run is {b!r}; refusing")
    refuse_version_drift(manifest_version_drift(reference),
                         f"the reference manifest {ref_path}")
    spec = RUNNER_REPLAY_SPECS.get(_runner_tag(manifest))
    why = unreplayable_reasons(reference, spec) if spec else []
    if why:
        raise RuntimeError(f"reproduce: the reference run was launched with "
                           f"{', '.join(why)}, which cannot be replayed into a "
                           f"fresh directory; refusing")
    rows = manifest_closure_rows(
        reference, manifest,
        ignore_keys=spec.rewritten_keys if spec else ())
    if rows:
        raise RuntimeError(
            f"reproduce: this rerun does not resolve to the reference run's "
            f"record {ref_path} ({len(rows)} fields); refusing to run:\n"
            + format_drift_rows(rows))


def reproduce_reference_root() -> tuple | None:
    """Under ``legoesm reproduce``: ``(reference manifest, reference output
    root)``; ``None`` otherwise.  An unreadable reference or one without a
    replay spec is refused."""
    ref_path = os.environ.get(REPRODUCE_REFERENCE_ENV)
    if not ref_path:
        return None
    try:
        reference = read_run_manifest(ref_path)
        validate_run_manifest(reference)
    except Exception as exc:  # noqa: BLE001 — fail closed
        raise RuntimeError(f"reproduce: reference manifest {ref_path} is "
                           f"unreadable or invalid ({exc}); refusing") from exc
    spec = RUNNER_REPLAY_SPECS.get(_runner_tag(reference))
    if spec is None:
        raise RuntimeError(f"reproduce: reference {ref_path} has no replay "
                           f"spec; refusing")
    root = Path(ref_path).resolve().parent
    for _ in range(spec.manifest_depth):
        root = root.parent
    return reference, root


def read_companion_manifest(ref_path, manifest: dict, spec, name: str,
                            key: str) -> tuple:
    """``(path, manifest)`` of reference *manifest*'s companion *name* (read
    from *ref_path*): under the output directory the run recorded, else under
    the output root the record's location implies (a copy of the whole run);
    in each, the live record and then its archived predecessors.
    A candidate counts only when it was written by the same code (commit) and
    its resolved configuration is the record's ``resolved_config[key]``, and
    it belongs to the record's runner: tagged with it, or untagged with a
    record of that runner beside it (written before the tag existed).  Among
    those, the one carrying the digest the record paired wins.
    ``ValueError`` when no candidate counts."""
    def recorded(tree, dotted):
        for part in dotted.split("."):
            tree = tree.get(part) if isinstance(tree, dict) else None
        return tree

    resolved = (manifest.get("config") or {}).get("resolved_config") or {}
    root = Path(ref_path).resolve().parent
    for _ in range(spec.manifest_depth):
        root = root.parent
    roots = []
    out = (recorded(resolved, spec.rewritten_keys[0])
           if spec.rewritten_keys else None)
    cwd = (manifest.get("run") or {}).get("cwd")
    if isinstance(out, str) and out and isinstance(cwd, str):
        roots.append((Path(cwd) / out).resolve())
    roots.append(root)
    commit = (manifest.get("legoESM") or {}).get("commit")
    tag = _runner_tag(manifest)
    # The record's own place under its output root (coupled/ for run_coupled):
    # an untagged companion counts only with such a record beside it (a run
    # written before companions were tagged).
    rel_dir = Path(ref_path).resolve().parent.relative_to(root)
    expected = recorded(resolved, key)
    reasons = []
    # Under each root the live record, then its archived predecessors (a
    # continuation archives the record it replaces), newest first.
    stem = Path(name).stem
    candidates = []
    for r in dict.fromkeys(roots):
        candidates.append(r / name)
        candidates += sorted((r / name).parent.glob(f"{stem}.prev-*.json"),
                             reverse=True)
    # The atmosphere record whose digest this record paired is the one;
    # without a pair (or a match), the first identical candidate.
    paired = ((manifest.get("result") or {}).get("companion_state_digests")
              or {}).get(name)
    found = []
    for path in candidates:
        try:
            m = read_run_manifest(path)
            validate_run_manifest(m)
        except Exception as exc:  # noqa: BLE001 — try the next candidate
            reasons.append(f"{path}: {exc}")
            continue
        if (m.get("legoESM") or {}).get("commit") != commit:
            reasons.append(f"{path}: written by other code")
            continue
        m_tag = _runner_tag(m)
        if m_tag != tag and not (
                not m_tag and (path.parent / rel_dir / name).exists()):
            reasons.append(f"{path}: not written for a {tag} run")
            continue
        # A nested record carries type tags the top-level one does not
        # (type-only differences are left to the same-commit check above).
        rows = [r for r in config_drift_rows(
                    expected if isinstance(expected, dict) else {},
                    m["config"].get("resolved_config") or {})
                if r[0].rsplit(".", 1)[-1] != "__type__"]
        if rows:
            reasons.append(f"{path}: records another configuration than this "
                           f"run's {key} ({len(rows)} fields)")
            continue
        if paired and (m.get("result") or {}).get("state_digest") == paired:
            return path, m
        found.append((path, m))
    if found:
        return found[0]
    raise ValueError("; ".join(reasons))


def _check_continuation(old: dict, manifest: dict, old_path: Path) -> None:
    """A run into a directory that already holds a run's manifest continues
    THAT run: refuse when anything but the continuation controls differs.
    Execution facts outside the configuration (process and device count,
    host) are not compared: a continuation may run on other hardware.
    Manifests written before command lines were recorded (no ``run.argv``)
    get only the version-drift gate; so does a directory where neither run's
    continuation controls are classified in :data:`RUNNER_REPLAY_SPECS`.  A
    classified run on either side refuses a change of runner or config kind."""
    if not isinstance((old.get("run") or {}).get("argv"), list):
        return
    spec = RUNNER_REPLAY_SPECS.get(_runner_tag(manifest))
    if spec is None and _runner_tag(old) not in RUNNER_REPLAY_SPECS:
        return
    for what, a, b in (
            ("runner", _runner_tag(old), _runner_tag(manifest)),
            ("config kind", (old.get("config") or {}).get("config_kind"),
             manifest["config"].get("config_kind"))):
        if a != b:
            raise RuntimeError(f"{old_path} records a {a!r} {what}, this run "
                               f"is {b!r}; one output directory holds one run")
    if spec is None:
        return
    rows = manifest_closure_rows(
        old, manifest, ignore_keys=spec.continuation_keys,
        ignore_dataset_ids=spec.restart_input_ids)
    if rows:
        raise RuntimeError(
            f"{old_path} records a different run than this one ({len(rows)} "
            f"fields); one output directory holds one run. Use a new output "
            f"directory:\n" + format_drift_rows(rows))


RUN_MANIFEST_FILENAME = "run_manifest.json"


def _json_safe(obj):
    """Recursively coerce a manifest value tree to JSON-native types.

    Preserves ``str``/``bool``/``int``/``float``/``None``; maps NumPy scalars to
    Python scalars, ``Path`` to ``str``, and arrays to lists; recurses through
    dicts/lists/tuples.  Raises ``TypeError`` on anything else so a *lossy*
    manifest is never written silently — the caller (best-effort CLI wrapper)
    warns instead.  This keeps the dict returned by :func:`build_run_manifest`
    byte-for-byte consistent with what :func:`write_run_manifest` serialises
    (no hidden ``default=str`` stringification that would make read-back differ,
    e.g. an integer seed silently becoming a string).
    """
    # NumPy scalar checks first: np.float64 is a subclass of float, so it would
    # otherwise pass the python-scalar check and reach json.dump unconverted.
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        # Non-NumPy array-like (a JAX ArrayImpl config leaf): summarise as
        # shape/dtype/range + content digest instead of raising -- a raw device
        # array crashed the whole provenance write (ocean runoff map).  NumPy
        # ndarrays above keep their existing full-list encoding.  The ocean
        # codec already summarises its own arrays; this covers other config
        # kinds reaching _json_safe directly.
        import hashlib as _hashlib
        arr = np.asarray(obj)
        if arr.ndim == 0:
            return _json_safe(arr.item())
        _c = np.ascontiguousarray(arr)
        return {"__array_summary__": {
            "shape": list(arr.shape), "dtype": str(arr.dtype),
            "min": float(arr.min()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
            "sha256": _hashlib.sha256(
                str(arr.shape).encode() + str(arr.dtype).encode()
                + _c.tobytes()).hexdigest(),
        }}
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        # Require string keys rather than coercing with str(k): coercion would
        # silently rewrite an unsupported key (e.g. an object) and could collapse
        # distinct keys (1 and "1") into one — exactly the lossy behaviour this
        # normaliser exists to prevent.  JSON keys are strings anyway.
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(
                    f"run-manifest dict key must be str, got "
                    f"{type(k).__name__!r} ({k!r})"
                )
            out[k] = _json_safe(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    raise TypeError(
        f"run-manifest value of type {type(obj).__name__!r} is not "
        f"JSON-serializable (value: {obj!r})"
    )


def dataset_provenance_entry(
    path,
    *,
    dataset_id: str | None = None,
    sha256: str | None = None,
    compute_sha256: bool = False,
) -> dict:
    """One ``[result].dataset_provenance`` entry for an input dataset.

    Records identity plus cheap integrity facts for the resolved path:
    ``{id, path, exists, size_bytes, mtime_utc, sha256}``. A checksum is
    recorded only when already known (pass it through from
    ``config/data_catalog.yaml``) or on explicit ``compute_sha256=True`` —
    hashing is opt-in because forcing files are routinely multi-GB and a run
    start must not stall on them. For a directory store (Zarr) size/sha256
    stay ``None``; resolved path + mtime still pin identity. Pure-Python,
    ``_json_safe``-clean, never raises on a missing path (``exists=False`` is
    itself provenance worth recording).
    """
    p = Path(path).expanduser()
    exists = p.exists()
    size_bytes = None
    mtime_utc = None
    if exists:
        try:
            stat = p.stat()
            mtime_utc = datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat()
            if p.is_file():
                size_bytes = int(stat.st_size)
        except OSError:
            pass  # stat raced a concurrent delete — keep exists, drop details
    digest = sha256
    if digest is None and compute_sha256 and exists and p.is_file():
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        digest = h.hexdigest()
    return {
        "id": dataset_id if dataset_id is not None else p.name,
        "path": str(p.resolve()),
        "exists": bool(exists),
        "size_bytes": size_bytes,
        "mtime_utc": mtime_utc,
        "sha256": digest,
    }


def build_run_manifest(
    config,
    *,
    command_line: str | None = None,
    runner_tag: str = "",
    patches: list | None = None,
    rng_seeds: dict | None = None,
    dataset_provenance: list | None = None,
    model_weights_provenance=None,
    state_digest: str | None = None,
    config_kind: str | None = None,
    params_applied: dict | None = None,
    resolved_physics: dict | None = None,
) -> dict:
    """Assemble the run-manifest dict (no file I/O; reads git provenance).

    Raises ``RuntimeError`` when the CWD is a legoesm checkout whose HEAD
    differs from the imported package's repository (see
    :mod:`legoesm.io.git_provenance`), unless ``LEGOESM_ALLOW_IMPORT_MISMATCH``
    is set — then the mismatch is recorded under ``[legoESM].cwd_repo``.

    Parameters
    ----------
    config
        An ``ExperimentConfig`` (canonical), legacy ``AMIPExperimentConfig``, or
        an ocean runtime config (``LatLonCGridOceanConfig`` / ``OceanConfig`` /
        ``SpectralOceanConfig``) — serialized into ``[config].resolved_config``
        so the run can be rebuilt.
    command_line
        The invoking command; defaults to ``" ".join(sys.argv)``.
    runner_tag, patches
        The entry script's tag (the key into ``RUNNER_REPLAY_SPECS``) and the
        patch chain applied, recorded under ``[reproducibility]``.  When
        ``LEGOESM_RUNNER_PATCHES`` (comma-separated list) is set, its entries
        are appended to the caller's patches (caller first, duplicates and
        blank entries dropped).  ``LEGOESM_RUNNER_TAG`` is recorded separately
        as ``[reproducibility].orchestrator_tag``; ``runner_tag`` is never
        overridden, because replay and the one-run-per-directory check key
        on it.
    state_digest
        Filled after N steps by the reproduce/checkpoint path; ``None`` at start.
    config_kind
        ``"atmosphere"`` or ``"ocean"`` — selects the (de)serializer.  Defaults
        to auto-detection from the config type.
    """
    from legoesm._version import __version__

    kind = config_kind or detect_config_kind(config)

    # Downstream orchestrators (e.g. legoESM-ocean-runners' run.sh) identify
    # themselves via env vars.  Their tag goes in its own field: runner_tag
    # keys the replay specs and the one-run-per-directory check, so it must
    # stay the entry script's tag.
    orchestrator_tag = os.environ.get("LEGOESM_RUNNER_TAG", "")
    # Orchestrator patches are appended to the run's own (run first, deduped);
    # blank entries on either side are ignored, so a blank env var is a no-op.
    env_patches = os.environ.get("LEGOESM_RUNNER_PATCHES", "").split(",")
    patches = list(dict.fromkeys(
        p.strip() for p in [*(patches or []), *env_patches] if p.strip()))

    # Provenance of the IMPORTED package — the code that runs — not the CWD.
    # If the CWD is a legoesm checkout at a different HEAD (launcher cd-ed into
    # a pinned worktree while importing another tree), this RAISES unless
    # LEGOESM_ALLOW_IMPORT_MISMATCH=1, in which case the mismatch is recorded.
    anchor = _package_anchor()
    cwd_mismatch = check_cwd_import_consistency(anchor)
    prov = git_provenance(anchor)
    legoesm_section = {
        "ref": prov.ref,
        "commit": prov.commit,
        # Resolved file the provenance was derived from, so a reader can see
        # WHICH tree actually ran (legoesm is a namespace package; its
        # __file__ is None, so the stamping module's file is recorded).
        "package_path": prov.anchor,
    }
    if cwd_mismatch is not None:
        # Explicitly-allowed mismatch: record the launch directory's repo too,
        # so the manifest tells the whole story instead of certifying a lie.
        legoesm_section["cwd_repo"] = {
            "root": cwd_mismatch["cwd_root"],
            "commit": cwd_mismatch["cwd_commit"],
            "import_mismatch_allowed": True,
        }

    raw = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "legoESM": legoesm_section,
        "reproducibility": {
            "runner_tag": runner_tag,
            "orchestrator_tag": orchestrator_tag,
            "python_version": platform.python_version(),
            "jax_version": _get_jax_version(),
            "jax_x64_enabled": _get_jax_x64(),
            "numpy_version": np.__version__,
            "legoesm_version": __version__,
            "platform": _get_platform_tag(),
            "git_dirty": prov.dirty,  # imported package's repo, not the CWD
            "patches": list(patches) if patches else [],
            "n_processes": world_size(),
        },
        "config": {
            "config_kind": kind,
            "resolved_config": _serialize_config(config, kind),
            "config_hash": compute_config_hash(config, kind),
            # #1509: --params values routed by the CLASS ROUTER land on nested
            # scheme configs that resolved_config does not reach, so without
            # this a reader could not tell which parameter values produced the
            # run -- only which FILE was passed, whose contents may since have
            # changed. Empty dict when no --params were given.
            "params_applied": dict(params_applied) if params_applied else {},
            # Scheme configs resolved by the driver itself (coupled: the
            # ocean/land/tile/... configs built in setup), when the caller
            # has them at write time; the atmosphere records its own later.
            **({"resolved_physics": resolved_physics_record(resolved_physics)}
               if resolved_physics is not None else {}),
        },
        "result": {
            "state_digest": state_digest,
            "rng_seeds": dict(rng_seeds) if rng_seeds else {},
            "dataset_provenance": list(dataset_provenance) if dataset_provenance else [],
            "model_weights_provenance": model_weights_provenance,
        },
        "run": {
            "command_line": (
                command_line if command_line is not None else " ".join(sys.argv)
            ),
            # The exact command line and launch directory, so `legoesm
            # reproduce` can rerun a component runner (relative paths in argv
            # resolve against cwd).
            "argv": list(sys.argv),
            "cwd": os.getcwd(),
            # The launched script's content, so a replay can prove it reruns
            # the same script (None when argv[0] is not a file).
            "script_sha256": file_sha256(sys.argv[0]),
            "creation_time": datetime.now(timezone.utc).isoformat(),
        },
    }
    # Normalise to JSON-native types up front so the returned dict matches the
    # serialised file exactly (and unsupported provenance values fail loudly).
    return _json_safe(raw)


def write_run_manifest(directory, config, *, exclusive: bool = False,
                       manifest: dict | None = None, **kwargs) -> Path:
    """Write ``run_manifest.json`` into *directory* and return its path.

    Call this at every run start (driver ``setup()`` / ``cmd_run``), not only at
    checkpoint time, so an interrupted or crashed run is still reconstructible.
    Extra keyword arguments are forwarded to :func:`build_run_manifest`;
    *manifest* writes an already-built manifest instead (*config* is then
    unused).

    The content is always written atomically (temp file then link/rename), so a
    reader never observes a half-written manifest.  With ``exclusive=True`` the
    create is also *atomic-exclusive* (``os.link``): it raises ``FileExistsError``
    if the manifest already exists, which closes the check-then-create race when
    two processes start into the same output directory — only one wins the
    create, the other takes the read-and-validate path.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if manifest is not None and kwargs:
        raise TypeError(f"write_run_manifest: manifest= given, so "
                        f"{sorted(kwargs)} would be ignored")
    if manifest is None:
        manifest = build_run_manifest(config, **kwargs)  # already JSON-normalised
    path = directory / RUN_MANIFEST_FILENAME
    # PID-unique temp so concurrent writers never clobber each other's scratch.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    try:
        if exclusive:
            os.link(tmp, path)   # atomic; raises FileExistsError if path exists
        else:
            os.replace(tmp, path)  # atomic overwrite
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def write_run_manifest_on_root(directory, config, **kwargs) -> Path | None:
    """Write the manifest from process 0; raise on EVERY process if it failed.

    Call on every process at the same point (with mpi4py imported on all of
    them or on none), before any rank-local work that
    can raise.  Single-process runs reduce to :func:`write_run_manifest`.  Under
    multi-process JAX or mpi4py the outcome is broadcast
    (:func:`collective_root_gate`) so a failed write or a refusal aborts all
    processes instead of leaving the others to hang in the next collective.

    Before writing, under ``legoesm reproduce`` the built manifest must resolve
    to the reference run's record (:func:`_check_reproduce_reference`).
    An existing manifest (a resume or rerun into the same directory) must come
    from the same code (version-drift rule) and record the same run apart from
    its continuation controls (:func:`_check_continuation`); it is then
    archived by a hard link to ``run_manifest.prev-<UTC time>-<pid>.json``
    while it stays live, and the new manifest replaces it atomically.  A fresh
    directory's manifest is created atomic-exclusively, so of two concurrent
    starts one creates it and the other checks it.  This is not a run lock:
    two starts that both pass the check of one record may both proceed, and
    the second's record can replace the first's unarchived (both are legal
    continuations of the checked record); two runs *active at once* in one
    directory still collide on
    every output, including the final digest (see ModelDriver's manifest
    docstring; an active-run lease is a separate, driver-wide feature).
    Returns the path on process 0, ``None`` elsewhere.
    """
    written: list[Path] = []
    manifest: dict = {}

    def _refuse_unless_continuation(checked: bytes, old: Path) -> None:
        """Version-drift rule (as ModelDriver's resume) and continuation rule
        for the existing record *checked* (its bytes)."""
        try:
            old_m = json.loads(checked)
            validate_run_manifest(old_m)
        except Exception as exc:  # noqa: BLE001 — becomes a refusal reason
            refuse_version_drift(
                [f"{old} is not a valid run manifest ({exc})"],
                f"the run manifest at {old}")
            return
        refuse_version_drift(manifest_version_drift(old_m),
                             f"the run manifest at {old}")
        _check_continuation(old_m, manifest, old)

    def root_work():
        nonlocal manifest
        try:
            manifest = build_run_manifest(config, **kwargs)
            try:
                _check_reproduce_reference(manifest, Path(directory))
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{exc}\n(this run is checked as a `legoesm reproduce` "
                    f"rerun because {REPRODUCE_REFERENCE_ENV} / "
                    f"{REPRODUCE_OUTPUT_ENV} are set; unset them if it is "
                    f"not one)") from exc
            old = Path(directory) / RUN_MANIFEST_FILENAME
            stem = old.name.removesuffix(".json")
            for _attempt in range(100):
                if written:
                    break
                try:
                    written.append(write_run_manifest(
                        directory, config, exclusive=True, manifest=manifest))
                    break
                except FileExistsError:
                    pass
                # A resume or rerun into a directory that already holds a
                # run's record: check it in place, archive it by a hard link
                # (the record stays live, so the slot is never empty and a
                # concurrent start always meets a record to check), confirm
                # the archived bytes are the checked ones, then replace the
                # record atomically.  A record that changed since the check
                # is checked again on the next pass.  Not a run lock: two
                # starts that each pass the check may both proceed (each is a
                # legal continuation of the same record).
                try:
                    checked = old.read_bytes()
                except FileNotFoundError:
                    continue  # gone meanwhile; retry the exclusive create
                _refuse_unless_continuation(checked, old)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                prev = old.with_name(f"{stem}.prev-{stamp}-{os.getpid()}.json")
                try:
                    os.link(old, prev)
                except FileNotFoundError:
                    continue
                try:
                    if prev.read_bytes() != checked:
                        prev.unlink()     # changed since the check: recheck
                        continue
                    written.append(write_run_manifest(
                        directory, config, manifest=manifest))
                except BaseException:
                    prev.unlink(missing_ok=True)   # the record is still live
                    raise
            if not written:
                raise RuntimeError(f"{old} kept reappearing; gave up after "
                                   f"100 attempts")
        except Exception as exc:  # noqa: BLE001 — re-raised on every process
            raise RuntimeError(
                f"run manifest not written to {directory}: {exc}") from exc

    collective_root_gate(root_work,
                         f"run manifest write failed on process 0 for {directory}")
    return written[0] if written else None


def read_run_manifest(path) -> dict:
    """Load a run manifest written by :func:`write_run_manifest`."""
    path = Path(path)
    if path.is_dir():
        path = path / RUN_MANIFEST_FILENAME
    with open(path) as f:
        return json.load(f)


_REQUIRED_MANIFEST_SECTIONS = ("legoESM", "reproducibility", "config", "result", "run")


def validate_run_manifest(manifest: dict) -> None:
    """Raise ``ValueError`` unless *manifest* is complete and reconstructable.

    Checks the exact schema version, the presence of every provenance section,
    and — the part that actually matters — that ``config.resolved_config``
    rebuilds an ``ExperimentConfig`` whose hash equals the recorded
    ``config.config_hash``.  That last check means a manifest cannot merely
    *look* well-formed (right keys) while carrying a config that can't be
    reconstructed or whose hash was tampered/corrupted.  Shared by the driver's
    write-once guard and by ``reproduce`` (a follow-up).
    """
    if not isinstance(manifest, dict):
        raise ValueError("run manifest is not a JSON object")
    if manifest.get("schema_version") != RUN_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported run-manifest schema_version "
            f"{manifest.get('schema_version')!r} "
            f"(expected {RUN_MANIFEST_SCHEMA_VERSION})"
        )
    # Every provenance section must be present AND a real object (a ``null`` or
    # missing section would leave the run unreconstructable while passing a mere
    # name-presence check).
    for section in _REQUIRED_MANIFEST_SECTIONS:
        if not isinstance(manifest.get(section), dict):
            raise ValueError(f"run manifest section [{section}] missing or not an object")
    # Required keys within sections.  Values may be empty strings for legitimate
    # reasons (e.g. commit/ref == "" outside a git repo), so check presence, not
    # truthiness.
    for key in ("ref", "commit"):
        if key not in manifest["legoESM"]:
            raise ValueError(f"run manifest [legoESM] missing {key!r}")
    for key in ("python_version", "jax_version"):
        if key not in manifest["reproducibility"]:
            raise ValueError(f"run manifest [reproducibility] missing {key!r}")
    for key in ("command_line", "creation_time"):
        if key not in manifest["run"]:
            raise ValueError(f"run manifest [run] missing {key!r}")
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise ValueError("run manifest [config] is not an object")
    config_hash = config.get("config_hash")
    if not isinstance(config_hash, str) or not config_hash:
        raise ValueError("run manifest [config].config_hash missing or empty")
    resolved = config.get("resolved_config")
    if not isinstance(resolved, dict) or not resolved:
        raise ValueError("run manifest [config].resolved_config missing or empty")
    # Reconstructability + integrity: the resolved config must rebuild and its
    # hash must match what was recorded.  ``config_kind`` selects the codec;
    # it defaults to "atmosphere" so manifests written before the field existed
    # still validate (back-compat).
    kind = config.get("config_kind", "atmosphere")
    rebuilt = _deserialize_config(resolved, kind)
    if not config_hash_matches(config_hash, resolved, rebuilt, kind):
        raise ValueError(
            "run manifest config_hash does not match its resolved_config "
            "(corrupt or tampered provenance)"
        )


def record_state_digest(manifest_path, state_digest: str, *,
                        corner_fill_traced: list[str] | None = None,
                        companion_digests: dict | None = None,
                        ice_state_digest: str | None = None) -> Path:
    """Record the post-run final ``state_digest`` into an existing manifest.

    The run-start manifest is otherwise immutable; this is the single sanctioned
    post-run update.  It fills ``result.state_digest`` (``None`` at run start) so
    that ``legoesm reproduce --check`` has a reference to compare a rerun's final
    state against.  The manifest is validated, then rewritten atomically with the
    digest set — provenance (config/env) is never touched, only the result.
    ``corner_fill_traced`` records the cube-vertex fill modes the run's halo
    fills traced with (the mode is a process global read at trace time).
    ``companion_digests`` records the final digests of the run's companion
    manifests at this moment (``result.companion_state_digests``), so the
    pair stays together when either record is later archived or updated.
    ``ice_state_digest`` records a separate digest of a prognostic sea-ice
    state the run carries outside the digested ocean state
    (``result.ice_state_digest``); ``state_digest`` itself is unchanged.
    """
    manifest_path = Path(manifest_path)
    if manifest_path.is_dir():
        manifest_path = manifest_path / RUN_MANIFEST_FILENAME
    manifest = read_run_manifest(manifest_path)
    validate_run_manifest(manifest)
    manifest["result"]["state_digest"] = state_digest
    if corner_fill_traced is not None:
        manifest["result"]["corner_fill_traced"] = list(corner_fill_traced)
    if companion_digests is not None:
        manifest["result"]["companion_state_digests"] = dict(companion_digests)
    if ice_state_digest is not None:
        manifest["result"]["ice_state_digest"] = ice_state_digest
    tmp = manifest_path.with_name(f"{manifest_path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(_json_safe(manifest), f, indent=2, sort_keys=True)
    tmp.replace(manifest_path)
    return manifest_path


def scheme_entry_resolution(configs: dict) -> dict:
    """Values a scheme replaces at entry, which ``config.resolved_physics``
    (the configs handed to the kernels) therefore does not show: today the
    Morrison flavour set (``resolve_morrison_flavor``).  ``{dotted field:
    {"recorded": v, "runs": v}}`` for every field the resolution changes;
    empty when the scheme is not selected or changes nothing."""
    micro = configs.get("microphysics")
    if micro is None or getattr(micro, "scheme", None) != "morrison":
        return {}
    from legoesm.atmosphere.physics.microphysics.morrison import resolve_morrison_flavor
    given, runs = micro.morrison, resolve_morrison_flavor(micro.morrison)
    return _json_safe({
        f"microphysics.morrison.{k}": {"recorded": getattr(given, k), "runs": getattr(runs, k)}
        for k in given._fields if getattr(given, k) != getattr(runs, k)})


def record_resolved_physics(manifest_path, record: dict,
                            entry_resolution: dict | None = None) -> Path:
    """Store ``config.resolved_physics`` in an existing manifest, and beside it
    ``config.scheme_entry_resolution`` (*entry_resolution*, when not empty):
    the values a scheme replaces at entry.  That second entry is a derived
    note: no closure check reads it.

    A manifest that already holds a DIFFERENT record (a resume whose physics
    resolved differently from the run that wrote it) is refused: one output
    directory holds one run.  An equal record is left untouched.
    """
    manifest_path = Path(manifest_path)
    if manifest_path.is_dir():
        manifest_path = manifest_path / RUN_MANIFEST_FILENAME
    manifest = read_run_manifest(manifest_path)
    validate_run_manifest(manifest)
    existing = manifest["config"].get("resolved_physics")
    if existing is not None:
        rows = physics_closure_rows(existing, record)
        if rows:
            raise RuntimeError(
                f"{manifest_path} records different resolved physics than this "
                f"run resolved ({len(rows)} fields); refusing to mix two runs' "
                f"physics in one directory:\n" + format_drift_rows(rows))
        return manifest_path
    manifest["config"]["resolved_physics"] = record
    if entry_resolution:
        manifest["config"]["scheme_entry_resolution"] = entry_resolution
    tmp = manifest_path.with_name(f"{manifest_path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(_json_safe(manifest), f, indent=2, sort_keys=True)
    tmp.replace(manifest_path)
    return manifest_path


def record_final_state_digest(manifest_path, *trees,
                              companion_digests: dict | None = None
                              ) -> str | None:
    """Best-effort: digest the final state *trees* into an existing manifest.

    The run has already finished, so a digest failure (e.g. a non-addressable
    sharded leaf) is reported, not raised; ``reproduce --check`` then reports
    the missing reference honestly.
    """
    try:
        digest = pytree_state_digest(*trees)
        record_state_digest(manifest_path, digest,
                            companion_digests=companion_digests)
    except Exception as exc:  # noqa: BLE001 — provenance after a completed run
        print(f"[warn] state_digest not recorded: {type(exc).__name__}: {exc}")
        return None
    print(f"[done] recorded state_digest {digest[:16]}... in {manifest_path}")
    return digest


def recorded_state_digest(manifest: dict) -> str:
    """Return the recorded final ``state_digest``, or raise if the run never set it.

    A missing digest means the *original* run did not complete (or predates digest
    recording), so there is nothing to reproduce against — a clear error beats a
    false ``reproduce --check`` pass.
    """
    digest = manifest.get("result", {}).get("state_digest")
    if not digest:
        raise ValueError(
            "run manifest has no recorded result.state_digest to check against; "
            "the original run may not have completed."
        )
    return digest


# ---------------------------------------------------------------------------
# Save / Load
# ---------------------------------------------------------------------------

def save_restart(
    path,
    state,
    q_v,
    step: int,
    day: float,
    config,
    *,
    diag_accumulators=None,
    q_c=None,
    q_r=None,
    carry_aux=None,
    model_version: str | None = None,
    backend: str = "npz",
) -> None:
    """Save a restart checkpoint together with reproducibility metadata.

    Accepts either ``ExperimentConfig`` (canonical) or
    ``AMIPExperimentConfig`` (legacy).  ExperimentConfig is serialized
    directly using its native JSON format.  Legacy AMIPExperimentConfig
    is still accepted for backward compatibility.

    Delegates array persistence to :func:`save_checkpoint` (npz) or
    :func:`save_checkpoint_zarr` (zarr) and writes a companion
    ``.meta.json`` alongside the checkpoint.

    Parameters
    ----------
    backend : str
        ``"npz"`` (default) or ``"zarr"``.
    model_version : str, optional
        Version string recorded in metadata.  When ``None`` (default) the
        installed package version is used (single-sourced from pyproject).
    """
    path = Path(path)
    if model_version is None:
        from legoesm._version import __version__ as model_version

    # 1. Delegate to appropriate backend
    if backend == "zarr":
        from legoesm.driver.checkpoint import save_checkpoint_zarr

        save_checkpoint_zarr(
            path,
            state,
            q_v,
            step,
            day,
            config,
            q_c=q_c,
            q_r=q_r,
            diag_accumulators=diag_accumulators,
        )
    elif backend == "npz":
        save_checkpoint(
            path,
            state,
            q_v,
            step,
            day,
            config,
            diag_accumulators=diag_accumulators,
            q_c=q_c,
            q_r=q_r,
            carry_aux=carry_aux,
        )
    else:
        raise ValueError(
            f"Unknown checkpoint backend {backend!r}; expected 'npz' or 'zarr'."
        )

    # 2. Compute integrity hashes.
    # Cast to storage_dtype before hashing so the digest matches what
    # load_checkpoint produces (it casts every array to storage_dtype on
    # reload, so a mixed-precision state would otherwise produce a
    # different hash on save vs load).
    from legoesm.core.precision import get_policy
    _sd = get_policy().storage
    state_arrays = {
        k: np.asarray(v, dtype=_sd)
        for k, v in _state_arrays_from_checkpoint_args(state, q_v, q_c, q_r).items()
    }
    digest = compute_state_digest(state_arrays)
    cfg_hash = compute_config_hash(config)

    # 3. Infer resolution / nlev from state
    # state.T.data has shape (6, n, n, nlev) for cubed-sphere
    t_shape = np.asarray(state.T.data).shape
    resolution = t_shape[1] if len(t_shape) >= 3 else 0
    nlev = t_shape[-1] if len(t_shape) >= 2 else 0

    # 4. Assemble metadata
    meta = RestartMetadata(
        model_version=model_version,
        creation_time=datetime.now(timezone.utc).isoformat(),
        platform=_get_platform_tag(),
        jax_version=_get_jax_version(),
        jax_x64_enabled=_get_jax_x64(),
        numpy_version=np.__version__,
        config_hash=cfg_hash,
        state_digest=digest,
        resolution=resolution,
        nlev=nlev,
        step=step,
        day=day,
        git_hash=_get_git_hash(),
        storage_dtype=np.dtype(_sd).name,
    )

    # 5. Write companion JSON
    meta_file = _meta_path(path)
    with open(meta_file, "w") as f:
        json.dump(meta._asdict(), f, indent=2)


def load_restart(
    path,
    grid,
    sigma,
    *,
    config=None,
    strict: bool = True,
):
    """Load a restart checkpoint and validate metadata.

    Parameters
    ----------
    path : Path-like
        Path to the ``.npz`` checkpoint file.
    grid : CubedSphereGrid
        Grid object (must match checkpoint resolution).
    sigma : SigmaCoordinate or HybridSigmaPressureCoordinate
        Vertical coordinate (must match checkpoint nlev).
    config : ExperimentConfig or AMIPExperimentConfig, optional
        If provided and *strict* is True the saved config hash is compared
        against this config.  Accepts either type.
    strict : bool
        When True (default) several validation checks are applied; failures
        raise :class:`ValueError` (for hard mismatches) or emit warnings.

    Returns
    -------
    tuple
        ``(state, q_v, step, day, loaded_config, diag_accumulators, q_c, q_r,
        metadata, carry_aux)`` where *metadata* is a :class:`RestartMetadata` (or ``None`` if the
        companion ``.meta.json`` is absent).
    """
    path = Path(path)

    # 0. Spectral checkpoint (iter 92): a discretization='spectral' run's
    #    ``ModelDriver.save_checkpoint`` writes the five ``*_hat`` coefficient arrays
    #    + a ``spectral_layout`` marker via ``np.savez`` — NOT the grid layout
    #    ``load_checkpoint_auto`` reads.  Reconstruct the ``SpectralHydrostaticState``
    #    directly (the SAME canonical helper the in-driver restart uses, template=None
    #    ⇒ plain Field coefficients) so an offline caller (the one-shot compare CLI,
    #    which then synthesizes grid winds via ``grid_winds_from_spectral``) can load
    #    it.  The spectral save carries no config / diag / q_c/q_r / carry_aux and no
    #    companion ``.meta.json`` → those are ``None``; q_v is the grid-space tracer.
    if path.is_file() and path.suffix == ".npz":
        with np.load(path) as d:
            if "spectral_layout" in d.files:
                from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
                    reconstruct_spectral_state_from_npz,
                )
                # strict (default): validate the coefficient shapes against the
                # configured grid (n_sh = grid.lap) + sigma (nlev) BEFORE
                # reconstructing — the template=None path can't, and the downstream
                # spectral→grid synthesis would otherwise fail with a less clear
                # error.  Skipped only when grid/sigma are absent (unit harness); a
                # SUPPLIED non-spectral grid (no .lap) is a config error → raise
                # rather than silently skip (Codex iter 92).
                if strict and grid is not None and sigma is not None:
                    lap = getattr(grid, "lap", None)
                    if lap is None:
                        raise ValueError(
                            f"spectral checkpoint loaded with a non-spectral grid "
                            f"({type(grid).__name__} has no .lap) — --grid-type must "
                            "be spectral/gaussian for a spectral restart."
                        )
                    n_sh = int(np.asarray(lap).shape[0])
                    nlev = int(np.asarray(sigma.sigma_full).shape[0])
                    expected = {
                        "vor_hat": (n_sh, nlev), "div_hat": (n_sh, nlev),
                        "T_hat": (n_sh, nlev), "lnps_hat": (n_sh,),
                        "phis_hat": (n_sh,),
                    }
                    for nm, sh in expected.items():
                        got = tuple(np.asarray(d[nm]).shape)
                        if got != sh:
                            raise ValueError(
                                f"spectral restart {nm} shape {got} != expected {sh} "
                                f"for the configured grid (n_sh={n_sh}) + sigma "
                                f"(nlev={nlev}); --grid-type/--resolution/--nlev must "
                                "match the run."
                            )
                state, step, day = reconstruct_spectral_state_from_npz(d)
                q_v = (
                    state.tracers["q_v"].data
                    if state.tracers is not None and "q_v" in state.tracers
                    else None
                )
                return state, q_v, step, day, None, None, None, None, None, None

    # 1. Delegate to auto-detecting loader (handles both .npz and .zarr).
    #    load_checkpoint_auto returns ExperimentConfig regardless of
    #    whether the checkpoint used the legacy AMIP or new format.
    from legoesm.driver.checkpoint import load_checkpoint_auto

    state, q_v, step, day, loaded_config, diag_accumulators, q_c, q_r, carry_aux = (
        load_checkpoint_auto(path, grid, sigma)
    )

    # 2. Try to read companion metadata
    meta_file = _meta_path(path)
    metadata: RestartMetadata | None = None

    if meta_file.exists():
        with open(meta_file) as f:
            raw = json.load(f)
        metadata = RestartMetadata(**raw)

        if strict:
            _validate_metadata(metadata, state, q_v, q_c, q_r, config)
    else:
        if strict:
            warnings.warn(
                f"No companion metadata file found at {meta_file}; "
                "skipping reproducibility checks.",
                stacklevel=2,
            )

    return state, q_v, step, day, loaded_config, diag_accumulators, q_c, q_r, metadata, carry_aux


def _validate_metadata(
    metadata: RestartMetadata,
    state,
    q_v,
    q_c,
    q_r,
    config,
) -> None:
    """Run strict validation checks on loaded restart metadata."""
    # JAX x64 mode
    if _get_jax_x64() != metadata.jax_x64_enabled:
        warnings.warn(
            f"JAX x64 mode mismatch: restart was saved with "
            f"x64={'enabled' if metadata.jax_x64_enabled else 'disabled'}, "
            f"but current session has "
            f"x64={'enabled' if _get_jax_x64() else 'disabled'}. "
            f"Loaded arrays have been cast to the active storage dtype.",
            stacklevel=3,
        )

    # Config hash comparison (only when caller provides a config)
    if config is not None:
        current_hash = compute_config_hash(config)
        if current_hash != metadata.config_hash:
            warnings.warn(
                "Config hash mismatch: the provided config differs from "
                "the config used when this restart was saved.",
                stacklevel=3,
            )

    # Resolution / nlev hard checks
    t_shape = np.asarray(state.T.data).shape
    loaded_res = t_shape[1] if len(t_shape) >= 3 else 0
    loaded_nlev = t_shape[-1] if len(t_shape) >= 2 else 0

    if loaded_res != metadata.resolution:
        raise ValueError(
            f"Resolution mismatch: restart metadata says resolution="
            f"{metadata.resolution} but loaded state has n={loaded_res}."
        )
    if loaded_nlev != metadata.nlev:
        raise ValueError(
            f"Vertical level mismatch: restart metadata says nlev="
            f"{metadata.nlev} but loaded state has nlev={loaded_nlev}."
        )

    # State digest verification (cross-precision aware).
    from legoesm.core.precision import get_policy
    raw_arrays = _state_arrays_from_checkpoint_args(state, q_v, q_c, q_r)
    _verify_state_digest(raw_arrays, metadata, np.dtype(get_policy().storage))


def _verify_state_digest(raw_arrays, metadata, active_dtype) -> None:
    """Verify ``metadata.state_digest`` against ``raw_arrays``.

    The digest was computed at SAVE time at the then-active storage dtype.
    Loading under a different precision policy up-casts the arrays, so hashing
    at the ACTIVE dtype spuriously failed every cross-precision restart (e.g.
    an fp32-written checkpoint resumed under ``--precision fp64``).  Re-casting
    the loaded arrays back to the SAVED dtype is lossless for an up-cast, so
    the digest can still be verified exactly.

    - ``metadata.storage_dtype`` recorded (new checkpoints): hash at that dtype.
    - Legacy metadata (field empty): try the active dtype, then its
      fp32/fp64 sibling; a sibling match is a verified cross-precision restart
      (warn, accept).
    - A LOSSY path (saved wider than loaded, e.g. fp64 checkpoint under fp32)
      cannot be verified — the load itself discarded bits; warn, don't raise.
    - No candidate matches at the saved/candidate dtypes: corruption -> raise.
    """
    def _digest_at(dt) -> str:
        return compute_state_digest(
            {k: np.asarray(v, dtype=dt) for k, v in raw_arrays.items()})

    active_dtype = np.dtype(active_dtype)
    if metadata.storage_dtype:
        saved_dtype = np.dtype(metadata.storage_dtype)
        if saved_dtype.itemsize > active_dtype.itemsize:
            warnings.warn(
                f"Cross-precision restart: checkpoint saved at "
                f"{saved_dtype.name} but loaded under {active_dtype.name}; the "
                "load discarded precision, so the state digest cannot be "
                "verified.",
                stacklevel=4,
            )
            return
        if _digest_at(saved_dtype) == metadata.state_digest:
            if saved_dtype != active_dtype:
                warnings.warn(
                    f"Cross-precision restart: digest verified at the saved "
                    f"dtype {saved_dtype.name}; arrays were up-cast to "
                    f"{active_dtype.name}.",
                    stacklevel=4,
                )
            return
    else:
        # Legacy metadata: dtype unknown.  Probe the active dtype, then its
        # fp32/fp64 sibling (the only storage dtypes the policy system uses).
        if _digest_at(active_dtype) == metadata.state_digest:
            return
        sibling = np.dtype(
            np.float64 if active_dtype == np.float32 else np.float32)
        if sibling.itemsize <= active_dtype.itemsize and \
                _digest_at(sibling) == metadata.state_digest:
            warnings.warn(
                f"Cross-precision restart (legacy metadata): digest verified "
                f"at {sibling.name}; arrays were up-cast to "
                f"{active_dtype.name}.",
                stacklevel=4,
            )
            return
    raise ValueError(
        "State digest mismatch: the loaded arrays do not match the "
        "SHA-256 digest recorded at save time. The checkpoint may be "
        "corrupted or was modified after saving."
    )


# ---------------------------------------------------------------------------
# Reproducibility comparison
# ---------------------------------------------------------------------------

def verify_reproducibility(path_a, path_b) -> ReproducibilityReport:
    """Compare the metadata of two restart files.

    This does **not** load the full checkpoint arrays — it only reads the
    companion ``.meta.json`` files and compares their digests and platform
    information.

    Parameters
    ----------
    path_a, path_b : Path-like
        Paths to two ``.npz`` checkpoint files.

    Returns
    -------
    ReproducibilityReport
    """
    meta_a = _load_meta(path_a)
    meta_b = _load_meta(path_b)

    differences: list[str] = []

    # State digest
    state_match = meta_a.state_digest == meta_b.state_digest
    if not state_match:
        differences.append(
            f"state_digest differs: {meta_a.state_digest[:16]}... vs "
            f"{meta_b.state_digest[:16]}..."
        )

    # Config hash
    config_match = meta_a.config_hash == meta_b.config_hash
    if not config_match:
        differences.append(
            f"config_hash differs: {meta_a.config_hash[:16]}... vs "
            f"{meta_b.config_hash[:16]}..."
        )

    # Platform
    if meta_a.platform != meta_b.platform:
        differences.append(
            f"platform differs: {meta_a.platform} vs {meta_b.platform}"
        )

    # JAX version
    if meta_a.jax_version != meta_b.jax_version:
        differences.append(
            f"jax_version differs: {meta_a.jax_version} vs {meta_b.jax_version}"
        )

    # x64 mode
    if meta_a.jax_x64_enabled != meta_b.jax_x64_enabled:
        differences.append(
            f"jax_x64_enabled differs: {meta_a.jax_x64_enabled} vs "
            f"{meta_b.jax_x64_enabled}"
        )

    # Resolution / nlev
    if meta_a.resolution != meta_b.resolution:
        differences.append(
            f"resolution differs: {meta_a.resolution} vs {meta_b.resolution}"
        )
    if meta_a.nlev != meta_b.nlev:
        differences.append(
            f"nlev differs: {meta_a.nlev} vs {meta_b.nlev}"
        )

    identical = len(differences) == 0

    return ReproducibilityReport(
        identical=identical,
        differences=differences,
        state_digest_match=state_match,
        config_match=config_match,
    )


def _load_meta(checkpoint_path) -> RestartMetadata:
    """Load the companion metadata for a checkpoint."""
    meta_file = _meta_path(Path(checkpoint_path))
    if not meta_file.exists():
        raise FileNotFoundError(
            f"No companion metadata file found at {meta_file}. "
            "Cannot perform reproducibility comparison."
        )
    with open(meta_file) as f:
        raw = json.load(f)
    return RestartMetadata(**raw)
