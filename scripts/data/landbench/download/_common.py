"""Shared helpers for the open (no-account) LandBench downloaders: resumable atomic `fetch`, JSON GET with
retry, manifest writer. Imported by the sibling scripts (this directory is on sys.path when they run)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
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


def fetch(url, dest, expect_bytes=None, sha256=None, *, md5=None, session=None, retries=RETRIES,
          sleep=time.sleep) -> pathlib.Path:
    """Download url -> dest atomically. `dest` exists only when complete (written to dest.part, renamed after
    size/checksum checks); an existing dest is verified and kept, never re-downloaded. An interrupted .part
    resumes with a Range request. A 200 response that is an HTML page (content-type or body sniff) is refused
    unless dest is .html. Mismatching size/checksum deletes the .part and raises FetchError."""
    dest = pathlib.Path(dest)
    if dest.exists():
        _verify(dest, expect_bytes, sha256, md5)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    session = session or requests.Session()
    html_ok = dest.suffix.lower() in (".html", ".htm")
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
            if sc == 200:
                have = 0  # server ignored Range (or fresh start): rewrite from byte 0
            clen = r.headers.get("content-length")
            clen = int(clen) if clen is not None else None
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
            if clen is not None and got < clen:  # truncated stream: keep .part, resume
                sleep(_backoff(k))
                continue
            break
        finally:
            r.close()
    else:
        raise FetchError(f"{url}: gave up after {retries} attempts (partial kept at {part})")
    try:
        _verify(part, expect_bytes, sha256, md5)
    except FetchError:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)
    return dest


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
    """Manifest row for one file; reuses the previous row's sha256 when the size is unchanged."""
    path = pathlib.Path(path)
    size = path.stat().st_size
    if previous and previous.get("bytes") == size and previous.get("sha256"):
        sha = previous["sha256"]
    else:
        sha = sha256_file(path)
    return {"file": path.name, "url": url, "bytes": size, "sha256": sha, "retrieved_utc": utcnow(),
            "git_sha": git_sha(), **extra}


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
