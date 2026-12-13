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
          sleep=time.sleep) -> pathlib.Path:
    """Download url -> dest atomically. `dest` exists only when complete (written to dest.part, renamed after
    size/checksum checks); an existing dest is verified and kept, never re-downloaded. An interrupted .part
    resumes with a Range request. A 200 response that is an HTML page (content-type or body sniff) is refused
    unless dest is .html. Mismatching size/checksum deletes the .part and raises FetchError.
    A 206 must carry Content-Range starting at the bytes already on disk (and a total that agrees with earlier
    attempts / expect_bytes), else the .part is discarded and the download restarts from 0.
    `validate(path)` (raises on bad content) is the integrity check when the server gives no checksum: an
    existing dest failing it is deleted and refetched; a fresh download failing it raises FetchError."""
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
    total_seen = expect_bytes
    for k in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if expect_bytes is not None and have > expect_bytes:
            part.unlink()
            have = 0
        if expect_bytes is not None and have == expect_bytes:
            break
        headers = {"Accept-Encoding": "identity", "User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            r = session.get(url, headers=headers, stream=True, timeout=TIMEOUT_S)
        except requests.RequestException:
            sleep(_backoff(k))
            continue
        try:
            sc = r.status_code
            if sc == 416:
                part.unlink(missing_ok=True)
                continue
            if sc == 429 or sc >= 500:
                sleep(_backoff(k))
                continue
            if sc >= 400:
                raise FetchError(f"{url}: HTTP {sc}")
            if not html_ok and "html" in r.headers.get("content-type", "").lower():
                raise FetchError(f"{url}: HTML content-type with HTTP {sc}")
            clen = r.headers.get("content-length")
            clen = int(clen) if clen is not None else None
            if sc == 206:
                start, end, total = _content_range(r.headers.get("content-range"))
                if (start != have or (total_seen is not None and total is not None and total != total_seen)
                        or (total is not None and end != total - 1)):
                    part.unlink(missing_ok=True)  # wrong offset / inconsistent total: restart from 0
                    continue
                total_seen = total if total is not None else total_seen
            else:
                have = 0  # server ignored Range (or fresh start): rewrite from byte 0
                if clen is not None and expect_bytes is None:
                    total_seen = clen
            got, first = 0, have == 0
            try:
                with open(part, "wb" if have == 0 else "ab") as f:
                    for c in r.iter_content(CHUNK):
                        if first and not html_ok and _is_html(c):
                            f.close()
                            part.unlink(missing_ok=True)
                            raise FetchError(f"{url}: HTML body with HTTP {sc}")
                        first = False
                        f.write(c)
                        got += len(c)
            except (requests.RequestException, OSError):
                sleep(_backoff(k))
                continue
            size = part.stat().st_size
            if (clen is not None and got < clen) or (total_seen is not None and size < total_seen):
                sleep(_backoff(k))  # truncated stream: keep .part, resume
                continue
            if total_seen is not None and size > total_seen:
                part.unlink(missing_ok=True)
                raise FetchError(f"{url}: {size} bytes on disk > advertised total {total_seen}")
            break
        finally:
            r.close()
    else:
        raise FetchError(f"{url}: gave up after {retries} attempts (partial kept at {part})")
    try:
        _verify(part, expect_bytes, sha256, md5)
        if validate is not None and not _valid(validate, part):
            raise FetchError(f"{url}: downloaded content failed validation")
    except FetchError:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)
    return dest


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


def get_json(url, params=None, session=None, retries=RETRIES, sleep=time.sleep):
    """GET + json() with retry on network errors / 429 / 5xx; other 4xx and HTML bodies raise FetchError."""
    session = session or requests.Session()
    for k in range(retries):
        try:
            r = session.get(url, params=params, timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT})
        except requests.RequestException:
            sleep(_backoff(k))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            sleep(_backoff(k))
            continue
        if r.status_code >= 400:
            raise FetchError(f"{url}: HTTP {r.status_code}")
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
