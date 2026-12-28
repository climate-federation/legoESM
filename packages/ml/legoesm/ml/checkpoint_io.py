"""Checkpoint loading that fails with an actionable message.

`equinox.tree_deserialise_leaves` streams leaves positionally (each written
with `np.save`; there is no name or count header). A checkpoint whose pytree
no longer matches the current skeleton therefore surfaces as a bare
``RuntimeError`` from equinox's internal ``_assert_same_impl``, raised inside a
``tree_map_with_path`` — a traceback that says a leaf "changed shape" and
nothing about which model or what to do.

That is what a 2026-08-11 checkpoint now hits: the gray-radiation knobs left
``AIMIPClassicalParams`` on 2026-08-12, so its parameter set went from 59
entries to 50. Those checkpoints are abandoned by decision of the model owner —
retrain, no migration shim — and this module makes the failure say so.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


# Deliberate, owner-approved layout changes; their checkpoints are not
# migrated, by design.
_KNOWN_LAYOUT_BREAKS = (
    "Most likely the checkpoint predates one of these deliberate layout "
    "changes:\n"
    "  - 2026-08-12: gray-radiation knobs removed (AIMIPClassicalParams went "
    "from 59 trainable entries to 50);\n"
    "  - 2026-10-15: AIMIP spatial surface fields the selected schemes never "
    "read (e.g. z0 under the constant bulk law) are no longer built, so a "
    "checkpoint that still holds them has extra leaves;\n"
    "  - 2026-12-24: CLUBBConfig.mf_alphturb (default 0 = off) is no longer "
    "selected by tier; a run trains it only by naming it with a start value. "
    "Its transform changed too, so give that value in physical units.\n"
    "  - 2026-10-30: the NeuralPhysics column network gained a u/v wind "
    "output (final layer 4*nlev+6 -> 6*nlev+6 outputs).\n"
    "Those checkpoints are not migrated by design — retrain from scratch "
    "with the current code.")


class CheckpointStructureError(RuntimeError):
    """A checkpoint's pytree does not match the current model skeleton."""


# Sidecar record of a checkpoint's AIMIP knobs (user 2026-10-28, R1): which
# knobs were frozen and the range each was trained with.
KNOB_RECORD_FORMAT = "legoesm-aimip-knobs"
KNOB_RECORD_VERSION = 1


def knob_record_path(path) -> Path:
    """``epoch_0003.eqx`` -> ``epoch_0003.knobs.json``."""
    return checkpoint_path(path).with_suffix(".knobs.json")


def knob_record(model) -> dict | None:
    """The knob record of the AIMIP parameter module(s) in ``model`` and the
    ranges of its spec-collected scheme parameters, or None when it has neither.
    Optimizer-moment copies (None / masked slots at frozen knobs) are skipped;
    two different records in one tree raise."""
    import jax.tree_util as jtu

    has = lambda x: hasattr(x, "knob_record")  # noqa: E731
    recs = []
    jtu.tree_map(lambda x: recs.append(x.knob_record()) if has(x) else None,
                 model, is_leaf=has)
    recs = [r for r in recs if r is not None]
    schemes = _scheme_ranges(model)
    if not recs and not schemes:
        return None
    if any(r != recs[0] for r in recs[1:]):
        raise ValueError("checkpoint holds AIMIP parameter modules with "
                         "different frozen sets or ranges; no single record")
    rec = {"format": KNOB_RECORD_FORMAT, "version": KNOB_RECORD_VERSION,
           **(recs[0] if recs else {"frozen": [], "ranges": {}})}
    return rec | {"scheme_ranges": schemes} if schemes else rec


def _scheme_ranges(model) -> dict:
    """``{name: [transform, lo, hi]}`` of every spec-collected parameter in ``model``
    (``TrainablePhysicsParams.range_record``), as JSON holds it."""
    import json

    import jax.tree_util as jtu
    import numpy as np

    has = lambda x: hasattr(x, "range_record")  # noqa: E731
    recs, out = [x.range_record() for x in jtu.tree_leaves(model, is_leaf=has)
                 if has(x)], {}
    for rec in json.loads(json.dumps(recs, default=lambda x: np.asarray(x).tolist())):
        for name, how in rec.items():
            if out.setdefault(name, how) != how:
                raise ValueError(f"scheme parameter {name!r} has two ranges in one "
                                 f"model: {out[name]} and {how}")
    return out


def _check_scheme_ranges(record, skeleton, path) -> None:
    """Refuse a checkpoint whose scheme parameters had other names or ranges, or whose
    record names none (written before 2026-12-28): a raw value decodes through TODAY'S
    range, so a moved range changes the physics unsaid (ice_nuc_radius, December 2026)."""
    now, saved = _scheme_ranges(skeleton), (record or {}).get("scheme_ranges") or {}
    if now and not saved:
        raise ValueError(
            f"no record names the ranges of the {len(now)} scheme parameters this "
            f"checkpoint was trained with, so its raw values cannot be read. If the "
            f"ranges are known, add them to {knob_record_path(path)} as "
            f'"scheme_ranges": {{name: ["sigmoid", lo, hi] or [transform]}}')
    other = {k: (saved.get(k), now.get(k)) for k in sorted(saved.keys() | now.keys())
             if saved.get(k) != now.get(k)}
    if other:
        raise ValueError(
            f"checkpoint trained with other scheme parameters or ranges (then, now): "
            f"{other}; convert its raw values through the physical ones first")


def write_knob_record(model, path) -> None:
    """Write ``model``'s knob record beside checkpoint ``path`` (atomic), or
    remove a stale one when the model has nothing to record."""
    import json
    import os

    rec, side = knob_record(model), knob_record_path(path)
    if rec is None:
        side.unlink(missing_ok=True)
        return
    tmp = side.with_name(f"{side.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(rec, sort_keys=True))
    os.replace(tmp, side)


def read_knob_record(path) -> dict | None:
    """The record beside ``path``; None for a checkpoint written without one
    (legacy).  An unknown format or version raises."""
    import json

    side = knob_record_path(path)
    if not side.exists():
        return None
    rec = json.loads(side.read_text())
    if (rec.get("format") != KNOB_RECORD_FORMAT
            or rec.get("version") != KNOB_RECORD_VERSION):
        raise CheckpointStructureError(
            f"{side}: unknown knob record format/version "
            f"{rec.get('format')!r}/{rec.get('version')!r}")
    return rec


# Sidecar record of the dycore options a checkpoint was trained with
# (pressure-surface T damping, DycoreConfig names; user 2026-11-24).  A
# checkpoint without one predates the options: both are off.
# ponytail: CONCURRENCY CONTRACT (same as the knob record and the WB
# fingerprint; vote author/codex for, inkling abstained) -- no locks.  One
# writer per checkpoint path (the trainers save from rank 0 only), and no
# reader of a path while it is being written.  Within that contract every
# interrupted save is refused (uncommitted or stamp-mismatched record), never
# read as all off.
DYCORE_RECORD_FORMAT = "legoesm-dycore-options"
DYCORE_RECORD_VERSION = 1
DYCORE_OPTION_KEYS = ("latlon_ah_pressure_surfaces",
                      "spectral_t_damping_pressure_surfaces")


class CheckpointDycoreMismatch(ValueError):
    """A checkpoint was trained with different dycore options than this run."""


def dycore_record_path(path) -> Path:
    """``epoch_0003.eqx`` -> ``epoch_0003.eqx.dycore.json`` (full file name:
    ``params.eqx`` and ``params.bin`` never share a record)."""
    p = checkpoint_path(path)
    return p.with_name(p.name + ".dycore.json")


def _resolved_record(path):
    """(real payload file, its sidecar): suffix rule once, then symlinks."""
    p = checkpoint_path(path).resolve()
    return p, p.with_name(p.name + ".dycore.json")


def validate_dycore_options(options) -> dict:
    """``options`` as the canonical ``{key: bool}`` dict; anything else
    (missing/extra keys, non-bool values) raises."""
    if (not isinstance(options, dict) or set(options) != set(DYCORE_OPTION_KEYS)
            or not all(isinstance(options[k], bool) for k in DYCORE_OPTION_KEYS)):
        raise ValueError(
            f"dycore options must be exactly {DYCORE_OPTION_KEYS} as bools, "
            f"got {options!r}")
    return {k: options[k] for k in DYCORE_OPTION_KEYS}


def _payload_stamp(path) -> dict:
    """crc32 + size of a checkpoint payload file, streamed."""
    import zlib

    crc, size = 0, 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            crc, size = zlib.crc32(chunk, crc), size + len(chunk)
    return {"payload_crc32": crc, "payload_size": size}


def write_dycore_record(path, options, *, payload=None,
                        committed: bool = True, stamp=None) -> dict:
    """Write the dycore-options record beside checkpoint ``path`` (atomic).

    The record carries the crc32/size of the payload it describes:
    ``payload`` (default ``path`` itself).  Two-phase save protocol: publish
    an UNCOMMITTED record stamped from the temp payload, rename the payload,
    then rewrite the record as committed.  A save interrupted anywhere in
    between leaves an uncommitted record, which :func:`read_dycore_record`
    refuses -- never a payload that silently reads as all off, nor an old
    payload relabelled by the new record.  Returns the payload stamp; the
    commit passes phase 1's back as ``stamp`` (the renamed payload is the same
    file under the single-writer contract) instead of re-reading it."""
    import json
    import os

    if payload is not None and Path(path).is_symlink():
        raise ValueError(f"a recorded save cannot replace a symlink: {path}")
    if payload is None:   # record-only write / commit: the real file
        real, side = _resolved_record(path)
    else:   # phase 1: beside the literal entry the rename replaces (for a
        # suffix-less payload, the name readers find after resolving a link)
        real, side = payload, Path(path).with_name(Path(path).name + ".dycore.json")
    if stamp is None:
        stamp = _payload_stamp(real)
    rec = {"format": DYCORE_RECORD_FORMAT, "version": DYCORE_RECORD_VERSION,
           "committed": bool(committed),
           **validate_dycore_options(options), **stamp}
    tmp = side.with_name(f"{side.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(rec, sort_keys=True))
    os.replace(tmp, side)
    return stamp


def fence_dycore_record(path) -> Path:
    """Publish an uncommitted (refused) marker beside the literal entry
    ``path`` while a record-less save replaces it; the caller removes it once
    the save is complete.  Returns the marker's path."""
    import json
    import os

    side = Path(path).with_name(Path(path).name + ".dycore.json")
    tmp = side.with_name(f"{side.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps({"format": DYCORE_RECORD_FORMAT,
                               "version": DYCORE_RECORD_VERSION,
                               "committed": False}))
    os.replace(tmp, side)
    return side


def read_dycore_record(path) -> dict:
    """The dycore options ``path`` was trained with; all off for a checkpoint
    written without a record (legacy).  An unknown format/version, or a
    record whose payload stamp does not match the file (interrupted save),
    raises.  A symlinked path is resolved first (the record sits beside the
    real file).  ponytail: a COPY of a checkpoint must be copied with its
    ``*.dycore.json``; a copy without it reads as legacy (all off)."""
    import json

    path, side = _resolved_record(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint {path} does not exist")
    if not side.exists():
        if side.is_symlink():   # dangling: a record exists but is unreadable
            raise CheckpointStructureError(f"{side}: dangling dycore record")
        return {k: False for k in DYCORE_OPTION_KEYS}
    try:
        rec = json.loads(side.read_text())
    except ValueError as exc:
        raise CheckpointStructureError(f"{side}: not a dycore record ({exc})")
    if (not isinstance(rec, dict) or rec.get("format") != DYCORE_RECORD_FORMAT
            or type(rec.get("version")) is not int
            or rec.get("version") != DYCORE_RECORD_VERSION):
        raise CheckpointStructureError(
            f"{side}: not a dycore record of format/version "
            f"{DYCORE_RECORD_FORMAT!r}/{DYCORE_RECORD_VERSION}")
    if rec.get("committed") is not True:
        raise CheckpointStructureError(
            f"{side} is an uncommitted record: the save of "
            f"{path} was interrupted (an interrupted save). "
            "Its dycore options cannot be trusted; use another checkpoint.")
    stamp = _payload_stamp(path)
    if any(rec.get(k) != v for k, v in stamp.items()):
        raise CheckpointStructureError(
            f"{side} does not describe {path} (payload "
            f"crc/size differ: an interrupted save?). Its dycore options "
            "cannot be trusted; use another checkpoint.")
    try:
        return validate_dycore_options({k: rec.get(k) for k in DYCORE_OPTION_KEYS})
    except ValueError as exc:
        raise CheckpointStructureError(f"{side}: not a dycore record ({exc})")


def load_checked(path, options, load, *, what: str = ""):
    """:func:`check_dycore_record`, then ``load()`` (one check: the
    single-writer contract above)."""
    check_dycore_record(path, options, what=what)
    return load()


def check_dycore_record(path, options, *, what: str = "") -> None:
    """Refuse to load ``path`` into a run whose dycore options differ from
    the ones it was trained with (a legacy checkpoint counts as all off)."""
    want = validate_dycore_options(options)
    have = read_dycore_record(path)
    diff = [k for k in DYCORE_OPTION_KEYS if have[k] != want[k]]
    if diff:
        rows = ", ".join(f"{k}: checkpoint {have[k]}, this run {want[k]}"
                         for k in diff)
        raise CheckpointDycoreMismatch(
            f"{checkpoint_path(path)}{f' ({what})' if what else ''} was trained "
            f"with different dycore options than this run ({rows}). Set the "
            "same option for this run (deck/suite key or CLI flag of that "
            "name), or retrain.")


def knob_filter_spec(path, skeleton):
    """The equinox filter spec for loading ``path`` into ``skeleton``: each
    AIMIP module's ``checkpoint_load_spec`` (fed the record beside ``path``,
    or None), equinox's default for every other leaf."""
    import equinox as eqx
    import jax.tree_util as jtu

    record = read_knob_record(path)
    _check_scheme_ranges(record, skeleton, path)
    has = lambda x: hasattr(x, "checkpoint_load_spec")  # noqa: E731
    return jtu.tree_map(
        lambda x: (x.checkpoint_load_spec(record) if has(x)
                   else eqx.default_deserialise_filter_spec),
        skeleton, is_leaf=has)


def deserialise_knob_aware(path, skeleton, *, record_path=None):
    """For loaders that call equinox directly (trainer mid-epoch and EMA
    resume, WB resume and FD check): ``eqx.tree_deserialise_leaves`` with the
    same knob spec as :func:`load_checkpoint_or_fail`, so the dtype and range
    rules match it (non-AIMIP leaves, e.g. optimizer moments, keep equinox's
    exact-dtype check, as there).  ``record_path``: read the knob record
    beside that file instead (a file saved without its own record, e.g. the
    WB EMA, beside the params checkpoint of the same save).  Errors propagate
    unwrapped; no trailing-bytes check."""
    import equinox as eqx

    return eqx.tree_deserialise_leaves(
        str(checkpoint_path(path)), skeleton,
        knob_filter_spec(record_path or path, skeleton))


def checkpoint_path(path) -> Path:
    """The file :func:`load_checkpoint_or_fail` opens for ``path``.

    equinox resolves a suffix-less path to ``.eqx`` (_serialisation._with_suffix).
    """
    path = Path(path)
    return path.with_suffix(".eqx") if path.suffix == "" else path


def load_checkpoint_or_fail(path, skeleton: Any, *, what: str = "") -> Any:
    """Deserialise ``path`` into ``skeleton``, or raise a message a human can act on.

    Parameters
    ----------
    path : str or pathlib.Path
        Checkpoint file (``epoch_NNNN.eqx`` / ``params.eqx``).
    skeleton : Any
        The untrained pytree the checkpoint must match leaf for leaf.
    what : str, optional
        What is being loaded (e.g. ``"classical params"``), quoted back in the
        error so the reader knows which of several checkpoints failed.

    Returns
    -------
    Any
        The deserialised pytree.

    Raises
    ------
    CheckpointStructureError
        The checkpoint does not match ``skeleton``. Never a partial load: the
        exception replaces the result, it does not accompany one.
    FileNotFoundError
        Propagated unchanged — a missing file is not a structure mismatch.

    Notes
    -----
    Only the structure-mismatch failures equinox raises (``RuntimeError`` from
    its leaf-by-leaf type/shape/dtype assertions, plus the truncation errors of
    a short file) are converted. Anything else — OOM, a device error, a bug in
    a custom filter spec — propagates untouched, so this wrapper cannot hide an
    unrelated fault.
    """
    import equinox as eqx
    import jax.tree_util as jtu

    # Opening the handle ourselves would otherwise break equinox's suffix rule (codex).
    path = checkpoint_path(path)
    try:
        # Deserialise from an OPEN HANDLE, not the path, so the trailing bytes
        # can be checked below. equinox reads leaves POSITIONALLY and stops at
        # the skeleton's last one: a checkpoint with extra leaves whose shapes
        # happen to line up loads SILENTLY and wrong, which is exactly what a
        # 59-knob file does against the 50-knob skeleton when the dropped
        # entries sit at the end.
        spec = knob_filter_spec(path, skeleton)
        with open(path, "rb") as handle:
            loaded = eqx.tree_deserialise_leaves(handle, skeleton, spec)
            leftover = handle.read(1)
        if leftover:
            n_expected = len(jtu.tree_leaves(skeleton))
            label = f" for {what}" if what else ""
            raise CheckpointStructureError(
                f"checkpoint {path} has MORE data than the current parameter "
                f"set{label} consumes: the skeleton took {n_expected} array "
                f"leaves and the file still has bytes left, so the load would "
                f"have silently used a prefix of a stale checkpoint.\n"
                + _KNOWN_LAYOUT_BREAKS
            )
        return loaded
    except CheckpointStructureError:
        raise
    except (RuntimeError, EOFError, ValueError) as exc:
        n_expected = len(jtu.tree_leaves(skeleton))
        label = f" for {what}" if what else ""
        root = exc   # equinox re-raises a filter-spec error as a bare leaf path
        while root.__cause__ is not None or root.__context__ is not None:
            root = root.__cause__ or root.__context__
        cause = "" if root is exc else f" ({type(root).__name__}: {root})"
        raise CheckpointStructureError(
            f"checkpoint {path} does not match the current parameter set"
            f"{label}: the skeleton has {n_expected} array leaves, and equinox "
            f"rejected the file with: {exc}{cause}\n"
            + _KNOWN_LAYOUT_BREAKS
        ) from exc
