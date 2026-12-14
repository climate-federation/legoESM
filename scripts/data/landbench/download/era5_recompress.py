"""Lossless recompression of the finished ERA5 hourly land store (user 2026-12-14: keep hourly int16, values unchanged).

Votes (author + codex; GLM rate-limited, absent), 2026-12-14: same zarr v3 layout and dims (time, cell); data arrays
re-chunked to (744 h, 4096 cells) with blosc zstd level 9 byte-shuffle (measured 0.68x the current size); every block
compared bitwise with the source before the source may be deleted; built in `<src>.rc`, then swapped.

  era5_recompress.py init   --src S            create <S>.rc: root attrs, coordinate/status arrays copied verbatim
  era5_recompress.py copy   --src S --var V    copy one data variable in 744 h blocks, each block read back and compared
  era5_recompress.py verify --src S            compare every array (data, coords, status) and all attrs; writes
                                               <S>.rc/verified.json only if everything is identical
  era5_recompress.py swap   --src S            needs verified.json: rename S -> S.old and S.rc -> S (S.old kept)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np
import zarr
from zarr.codecs import BloscCodec

from _common import git_sha, utcnow

T_CHUNK, C_CHUNK = 744, 4096
CODEC = BloscCodec(cname="zstd", clevel=9, shuffle="shuffle")


def rc_path(src) -> pathlib.Path:
    src = pathlib.Path(src)
    return src.with_name(src.name + ".rc")


def data_vars(g) -> list[str]:
    return list(g.attrs["variables"])


def init(src) -> pathlib.Path:
    s, dst = zarr.open_group(src, mode="r"), rc_path(src)
    d = zarr.open_group(dst, mode="w-")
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


def copy(src, var, t0=0) -> int:
    """Copy `var` block by block (744 h), each block read back from the new store and compared bitwise. Returns blocks."""
    s, d = zarr.open_group(src, mode="r")[var], zarr.open_group(rc_path(src))[var]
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


def verify(src) -> dict:
    """Every array and every attribute of the new store equal to the source; writes verified.json if so."""
    s, d = zarr.open_group(src, mode="r"), zarr.open_group(rc_path(src), mode="r")
    if set(s.array_keys()) != set(d.array_keys()):
        raise RuntimeError(f"arrays differ: {sorted(set(s.array_keys()) ^ set(d.array_keys()))}")
    if s.attrs.asdict() != d.attrs.asdict():
        raise RuntimeError("root attrs differ")
    for name in s.array_keys():
        a, b = s[name], d[name]
        if (a.shape, a.dtype, a.fill_value, a.attrs.asdict(), a.metadata.dimension_names) != \
                (b.shape, b.dtype, b.fill_value, b.attrs.asdict(), b.metadata.dimension_names):
            raise RuntimeError(f"{name}: metadata differs")
        step = T_CHUNK if a.ndim == 2 else a.shape[0]
        for lo in range(0, a.shape[0], step):
            if not np.array_equal(a[lo:lo + step], b[lo:lo + step]):
                raise RuntimeError(f"{name} rows {lo}:{lo + step} differ")
        print(f"verified {name}", flush=True)
    rec = {"verified_utc": utcnow(), "git_sha": git_sha(), "src": str(src), "arrays": sorted(s.array_keys())}
    (rc_path(src) / "verified.json").write_text(json.dumps(rec))
    return rec


def swap(src) -> None:
    src, rc = pathlib.Path(src), rc_path(src)
    if not (rc / "verified.json").exists():
        raise RuntimeError(f"{rc} has no verified.json; run verify first")
    old = src.with_name(src.name + ".old")
    if old.exists():
        raise RuntimeError(f"{old} exists")
    os.rename(src, old)
    os.rename(rc, src)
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
