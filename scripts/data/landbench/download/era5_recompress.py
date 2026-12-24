"""Lossless recompression of the finished ERA5 hourly land store (user 2026-12-14: keep hourly int16, values unchanged).

Votes (author + codex; GLM rate-limited, absent), 2026-12-14: same zarr v3 layout and dims (time, cell); data arrays
re-chunked to (744 h, 4096 cells) with blosc zstd level 9 byte-shuffle (measured 0.68x the current size); every block
compared bitwise with the source before the source may be deleted; built in `<src>.rc`, then swapped.

  era5_recompress.py init   --src S            create <S>.rc: root attrs, coordinate/status arrays copied verbatim
  era5_recompress.py copy   --src S --var V    copy one data variable in 744 h blocks, each block read back and compared
  era5_recompress.py verify --src S            compare every array (data, coords, status) and all attrs; writes
                                               <S>.rc.verified.json only if everything is identical
  era5_recompress.py swap   --src S            needs that record: rename S -> S.old, S.rc -> S, record -> S.recompressed.json (S.old kept)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import uuid

import numpy as np
import zarr
from zarr.codecs import BloscCodec

from _common import git_sha, utcnow, write_atomic

T_CHUNK, C_CHUNK = 744, 4096
CODEC = BloscCodec(cname="zstd", clevel=9, shuffle="shuffle")


def rc_path(src) -> pathlib.Path:
    src = pathlib.Path(src).resolve()
    return src.with_name(src.name + ".rc")


STAGING_ID = ".staging_id"


def _sid(store) -> str | None:
    f = pathlib.Path(store) / STAGING_ID
    return f.read_text() if f.exists() else None


def _fingerprint(store) -> str:
    """sha256 over (relative path, size, mtime_ns) of every file: any write to the source after verify changes it."""
    root, h = pathlib.Path(store), hashlib.sha256()
    for d, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            st = os.stat(os.path.join(d, f))
            h.update(f"{os.path.relpath(os.path.join(d, f), root)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def marker_path(src) -> pathlib.Path:
    """Verification record beside (not inside) the new store; kept after swap as <src>.recompressed.json."""
    rc = rc_path(src)
    return rc.with_name(rc.name + ".verified.json")


def _layout(a) -> str:
    """Serialised chunk grid + full codec pipeline (sharding, typesize and all codec settings included)."""
    m = a.metadata.to_dict()
    return json.dumps([m["chunk_grid"], m["codecs"]], sort_keys=True, default=str)


def data_vars(g) -> list[str]:
    return list(g.attrs["variables"])


def init(src) -> pathlib.Path:
    s, dst = zarr.open_group(src, mode="r"), rc_path(src)
    if pathlib.Path(src).resolve().with_name(pathlib.Path(src).resolve().name + ".old").exists():
        raise RuntimeError(f"{src}.old exists: a swap is in progress or done; finish or clear it first")
    marker_path(src).unlink(missing_ok=True)  # a record from an earlier staging store never covers this one
    d = zarr.open_group(dst, mode="w-")
    (dst / STAGING_ID).write_text(uuid.uuid4().hex)  # travels with the store through the rename
    d.attrs.update(s.attrs.asdict())
    for name in s.array_keys():
        a = s[name]
        kw = dict(shape=a.shape, dtype=a.dtype, fill_value=a.fill_value, attributes=a.attrs.asdict(),
                  dimension_names=a.metadata.dimension_names)
        if name in data_vars(s):
            d.create_array(name, chunks=(T_CHUNK, C_CHUNK), compressors=[CODEC], **kw)
        else:  # coords and hour_status: same chunks and codecs as the source, values copied
            d.create_array(name, chunks=a.chunks, compressors=a.compressors, **kw)[...] = a[...]
    return dst


def _meta(a) -> str:
    """Array metadata as serialised JSON (type-sensitive; NaN fill compares equal), minus chunking and codecs."""
    m = {k: v for k, v in a.metadata.to_dict().items() if k not in ("chunk_grid", "codecs")}
    return json.dumps(m, sort_keys=True, default=str)


def _bits(x: np.ndarray) -> np.ndarray:
    return x.view(f"u{x.dtype.itemsize}") if x.dtype.kind == "f" else x  # bitwise for floats (-0.0, NaN payloads)


def copy(src, var, t0=0) -> int:
    """Copy `var` block by block (744 h), each block read back from the new store and compared bitwise. Returns blocks."""
    s, d = zarr.open_group(src, mode="r")[var], zarr.open_group(rc_path(src), mode="r+")[var]
    marker_path(src).unlink(missing_ok=True)  # staging is being written: any earlier record no longer covers it
    os.sync()
    n = 0
    for lo in range(t0, s.shape[0], T_CHUNK):
        hi = min(lo + T_CHUNK, s.shape[0])
        a = s[lo:hi]
        d[lo:hi] = a
        if not np.array_equal(d[lo:hi], a):
            raise RuntimeError(f"{var} hours {lo}:{hi}: read-back differs from source")
        n += 1
        print(f"{var} {lo}:{hi} ok", flush=True)
    return n


_INTENDED = {}  # dtype -> in-memory array created with the intended layout (reference for verify)


def _intended(dtype):
    if dtype.str not in _INTENDED:
        _INTENDED[dtype.str] = zarr.create_array(zarr.storage.MemoryStore(), shape=(1, 1), chunks=(T_CHUNK, C_CHUNK),
                                                 dtype=dtype, compressors=[CODEC], fill_value=0)
    return _INTENDED[dtype.str]


def verify(src) -> dict:
    """Every array and every attribute of the new store equal to the source; writes verified.json if so."""
    marker, sid = marker_path(src), _sid(rc_path(src))
    if not pathlib.Path(src).exists() or not sid:  # e.g. mid-swap: keep the record swap needs to resume
        raise RuntimeError(f"{src} or staging {rc_path(src)} (with {STAGING_ID}) missing; nothing to verify")
    marker.unlink(missing_ok=True)  # a failed re-verification must not leave an old pass behind
    fp = _fingerprint(src)
    s, d = zarr.open_group(src, mode="r"), zarr.open_group(rc_path(src), mode="r")
    if set(s.array_keys()) != set(d.array_keys()):
        raise RuntimeError(f"arrays differ: {sorted(set(s.array_keys()) ^ set(d.array_keys()))}")
    if json.dumps(s.attrs.asdict(), sort_keys=True) != json.dumps(d.attrs.asdict(), sort_keys=True):
        raise RuntimeError("root attrs differ")
    for name in s.array_keys():
        a, b = s[name], d[name]
        _intended(a.dtype)
        if _meta(a) != _meta(b):
            raise RuntimeError(f"{name}: metadata differs")
        want = _layout(_INTENDED[a.dtype.str]) if name in data_vars(s) else _layout(a)
        if _layout(b) != want:
            raise RuntimeError(f"{name}: chunks/codecs {b.chunks} {b.compressors} not the intended layout")
        step = T_CHUNK if a.ndim == 2 else a.shape[0]
        for lo in range(0, a.shape[0], step):
            if not np.array_equal(_bits(a[lo:lo + step]), _bits(b[lo:lo + step])):
                raise RuntimeError(f"{name} rows {lo}:{lo + step} differ")
        print(f"verified {name}", flush=True)
    rec = {"verified_utc": utcnow(), "git_sha": git_sha(), "src": str(pathlib.Path(src).resolve()), "staging_id": sid, "arrays": sorted(s.array_keys())}
    if _sid(rc_path(src)) != sid:
        raise RuntimeError(f"{rc_path(src)} replaced during verification")
    if _fingerprint(src) != fp:
        raise RuntimeError(f"{src} changed during verification")
    rec["source_fingerprint"] = fp
    os.sync()  # staging bytes on disk before the record that certifies them
    write_atomic(marker, json.dumps(rec))
    os.sync()
    return rec


def swap(src) -> None:
    src, rc = pathlib.Path(src).resolve(), rc_path(src)
    old = src.with_name(src.name + ".old")
    f = marker_path(src)
    rec = json.loads(f.read_text() or "{}") if f.exists() else {}
    if rec.get("src") != str(src) or not rec.get("staging_id"):
        raise RuntimeError(f"{rc} has no valid verified.json for {src}; run verify first")
    done = src.with_name(src.name + ".recompressed.json")
    if src.exists() and old.exists() and not rc.exists():  # killed after both store renames: finish the record
        if _sid(src) != rec["staging_id"]:
            raise RuntimeError(f"{src} is not the store this record verified")
        os.rename(f, done)
        return
    if not rc.exists():
        raise RuntimeError(f"{rc} missing")
    if _sid(rc) != rec["staging_id"]:
        raise RuntimeError(f"{rc} is not the store this record verified")
    if src.exists() and _fingerprint(src) != rec.get("source_fingerprint"):
        raise RuntimeError(f"{src} changed since verification; run verify again")
    if not src.exists() and old.exists():  # resume a swap killed between renames
        if _fingerprint(old) != rec.get("source_fingerprint"):
            raise RuntimeError(f"{old} changed since verification; run verify again")
        os.rename(rc, src)
        os.rename(f, done)
        print(f"swap resumed: {src} is the recompressed store; source kept at {old}", flush=True)
        return
    if old.exists():
        raise RuntimeError(f"{old} exists")
    os.rename(src, old)
    os.rename(rc, src)
    os.rename(f, done)
    print(f"swapped: {src} is the recompressed store; source kept at {old}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["init", "copy", "verify", "swap"])
    p.add_argument("--src", required=True)
    p.add_argument("--var")
    a = p.parse_args(argv)
    if a.cmd == "init":
        print(init(a.src))
    elif a.cmd == "copy":
        if not a.var:
            sys.exit("--var required")
        print(f"{a.var}: {copy(a.src, a.var)} blocks", flush=True)
    elif a.cmd == "verify":
        print(json.dumps(verify(a.src)))
    else:
        swap(a.src)


if __name__ == "__main__":
    main()
