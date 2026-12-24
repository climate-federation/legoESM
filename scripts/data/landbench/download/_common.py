"""Shared helpers for the open (no-account) LandBench downloaders: resumable atomic `fetch`, JSON GET with
retry, manifest writer. Imported by the sibling scripts (this directory is on sys.path when they run)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import re
import subprocess
import time

import requests

CHUNK = 1 << 20
TIMEOUT_S = 60
RETRIES = 5
BACKOFF_CAP_S = 60
MAX_CONN_PER_HOST = 4
USER_AGENT = "LandBench-downloader (research; contact via repo)"


class FetchError(Exception):
    pass


def _backoff(k: int) -> float:
    return min(2 ** k, BACKOFF_CAP_S)


def _digest(path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file(path) -> str:
    return _digest(path, "sha256")


def _verify(path, expect_bytes, sha256, md5) -> None:
    if expect_bytes is not None and path.stat().st_size != expect_bytes:
        raise FetchError(f"{path}: size {path.stat().st_size} != expected {expect_bytes}")
    for algo, want in (("sha256", sha256), ("md5", md5)):
        if want is not None and _digest(path, algo) != want.lower():
            raise FetchError(f"{path}: {algo} mismatch")


def _is_html(chunk: bytes) -> bool:
    return chunk.lstrip()[:15].lower().startswith((b"<!doctype html", b"<html"))


def fetch(url, dest, expect_bytes=None, sha256=None, *, md5=None, validate=None, session=None, retries=RETRIES,
          sleep=None) -> pathlib.Path:
    """Download url -> dest atomically; dest exists only when complete (dest.part is renamed after all checks).
    An existing dest is verified (size/checksums/validate) and kept; if it fails `validate` it is deleted and
    refetched. HTML served with HTTP 200 (content-type or body sniff) is refused unless dest is .html.
    expect_bytes None (size unknown): never resumes. Each attempt starts at byte 0, requires Content-Length, the
      final size must equal it; any failure deletes the .part and retries from 0.
    expect_bytes given: an interrupted .part resumes with a Range request. A 206 must start at the bytes on disk
      and carry a numeric total == expect_bytes (its end may be short of the total: request again for the rest);
      a 200 restarts from 0 and its Content-Length must equal expect_bytes. Size > expect_bytes fails the size check (part deleted, raises).
    Then sha256/md5 and `validate(path)` (raises on bad content) are checked; failure deletes the .part."""
    sleep = sleep or time.sleep
    dest = pathlib.Path(dest)
    if dest.exists():
        _verify(dest, expect_bytes, sha256, md5)
        if validate is None or _valid(validate, dest):
            return dest
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    session = session or requests.Session()
    html_ok = dest.suffix.lower() in (".html", ".htm")
    resume = expect_bytes is not None
    err = "no attempt"
    k, progress = -1, False
    while k + 1 < retries:  # a capped 206 that made progress does not use up an attempt
        k += 1
        if k and not progress:
            sleep(_backoff(k - 1))
        progress = False
        have = part.stat().st_size if part.exists() else 0
        if have > (expect_bytes if resume else 0):
            part.unlink()
            have = 0
        have0 = have
        if not (resume and have == expect_bytes):
            headers = {"Accept-Encoding": "identity", "User-Agent": USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            try:
                r = session.get(url, headers=headers, stream=True, timeout=TIMEOUT_S)
            except requests.RequestException as e:
                err = f"request failed: {e}"
                continue
            try:
                sc = r.status_code
                if sc == 429 or sc >= 500 or sc == 416:
                    part.unlink(missing_ok=True) if sc == 416 else None
                    err = f"HTTP {sc}"
                    continue
                if sc >= 400:
                    raise FetchError(f"{url}: HTTP {sc}")
                if not html_ok and "html" in r.headers.get("content-type", "").lower():
                    raise FetchError(f"{url}: HTML content-type with HTTP {sc}")
                clen = r.headers.get("content-length")
                clen = int(clen) if clen is not None else None
                if sc == 206:
                    start, _end, total = _content_range(r.headers.get("content-range"))
                    if not resume or have == 0 or start != have or total != expect_bytes:
                        part.unlink(missing_ok=True)
                        err = f"bad 206 Content-Range {r.headers.get('content-range')!r} (have {have})"
                        continue
                else:
                    have = 0
                    if clen is None or (resume and clen != expect_bytes):
                        part.unlink(missing_ok=True)
                        err = f"200 Content-Length {clen} (expected {expect_bytes}, required)"
                        continue
                first = have == 0
                try:
                    with open(part, "wb" if have == 0 else "ab") as f:
                        for c in r.iter_content(CHUNK):
                            if first and not html_ok and _is_html(c):
                                f.close()
                                part.unlink(missing_ok=True)
                                raise FetchError(f"{url}: HTML body with HTTP {sc}")
                            first = False
                            f.write(c)
                except (requests.RequestException, OSError) as e:
                    if not resume:
                        part.unlink(missing_ok=True)
                    err = f"stream broke: {e}"
                    continue
            finally:
                r.close()
            size = part.stat().st_size
            if resume and size < expect_bytes:
                err = f"{size} of {expect_bytes} bytes"
                if size > have0:
                    k, progress = k - 1, True
                continue
            if not resume and size != clen:
                part.unlink(missing_ok=True)
                err = f"{size} bytes != Content-Length {clen}"
                continue
        try:
            _verify(part, expect_bytes, sha256, md5)
        except FetchError:
            part.unlink(missing_ok=True)
            raise
        if validate is not None and not _valid(validate, part):
            part.unlink(missing_ok=True)
            err = "downloaded content failed validation"
            continue
        part.replace(dest)
        return dest
    raise FetchError(f"{url}: gave up after {retries} attempts: {err}")


def _valid(validate, path) -> bool:
    try:
        validate(path)
        return True
    except Exception:
        return False


def _content_range(h):
    """'bytes 100-199/1000' -> (100, 199, 1000); unparsable/absent -> (None, None, None); '/*' total -> None."""
    m = re.fullmatch(r"\s*bytes\s+(\d+)-(\d+)/(\d+|\*)\s*", h or "")
    return (int(m[1]), int(m[2]), None if m[3] == "*" else int(m[3])) if m else (None, None, None)


def get_json(url, params=None, session=None, retries=RETRIES, sleep=time.sleep, as_text=False, headers_out=None, headers=None):
    """GET + json() (or the body text if as_text) with retry on network errors / 429 / 5xx; other 4xx and HTML bodies raise FetchError.
    headers (dict) are sent with the request; headers_out (dict) receives the response headers of the successful attempt."""
    session = session or requests.Session()
    for k in range(retries):
        try:
            r = session.get(url, params=params, timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT, **(headers or {})})
        except requests.RequestException:
            sleep(_backoff(k))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            sleep(_backoff(k))
            continue
        if r.status_code >= 400:
            raise FetchError(f"{url}: HTTP {r.status_code}")
        if headers_out is not None:
            headers_out.update(r.headers)
        if as_text:
            return r.text
        try:
            return r.json()
        except ValueError as e:
            raise FetchError(f"{url}: HTTP {r.status_code} body is not JSON") from e
    raise FetchError(f"{url}: gave up after {retries} attempts")


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pathlib.Path(__file__).parent,
                                       text=True).strip()
    except Exception:
        return "unknown"


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_entry(path, url, previous=None, **extra) -> dict:
    """Manifest row for one file. Always rehashes. If the previous row has the same sha256 the ORIGINAL
    retrieved_utc and git_sha are kept; `verified_utc` is this run's time."""
    path = pathlib.Path(path)
    sha = sha256_file(path)
    same = bool(previous) and previous.get("sha256") == sha
    now = utcnow()
    return {"file": path.name, "url": url, "bytes": path.stat().st_size, "sha256": sha,
            "retrieved_utc": previous["retrieved_utc"] if same else now,
            "git_sha": previous["git_sha"] if same else git_sha(), "verified_utc": now, **extra}


def write_atomic(path, text: str) -> None:
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    tmp.replace(path)


def batch_current(path, params: dict):
    """Sidecar `<path>.request.json` of a finished batch file if it exists and records exactly `params`, else None."""
    path = pathlib.Path(path)
    side = path.with_name(path.name + ".request.json")
    if not (path.exists() and side.exists()):
        return None
    rec = json.loads(side.read_text())
    ok = rec.get("params") == json.loads(json.dumps(params)) and rec.get("sha256") == sha256_file(path)
    return rec if ok else None


def write_batch(path, text: str, params: dict, **info) -> dict:
    """Write batch file atomically, then its sidecar (file without sidecar is never reused)."""
    path = pathlib.Path(path)
    side = path.with_name(path.name + ".request.json")
    side.unlink(missing_ok=True)
    write_atomic(path, text)
    rec = {"params": json.loads(json.dumps(params)), "sha256": sha256_file(path), **info}
    write_atomic(side, json.dumps(rec))
    return rec


def write_manifest(out_dir, source: str, version: str, files: list[dict], **extra) -> pathlib.Path:
    """<out_dir>/manifest.json, written atomically. Previous rows (by file name) are returned by read_manifest."""
    out_dir = pathlib.Path(out_dir)
    p = out_dir / "manifest.json"
    tmp = p.with_name("manifest.json.part")
    tmp.write_text(json.dumps({"source": source, "version": version, "written_utc": utcnow(),
                               "git_sha": git_sha(), **extra, "files": files}, indent=1))
    tmp.replace(p)
    return p


def read_manifest_rows(out_dir) -> dict[str, dict]:
    p = pathlib.Path(out_dir) / "manifest.json"
    return {r["file"]: r for r in json.loads(p.read_text())["files"]} if p.exists() else {}
