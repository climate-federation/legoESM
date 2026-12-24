"""Unit tests for scripts/data/landbench/download/era5_recompress.py (small synthetic zarr v3 store)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest
import zarr

_REPO = pathlib.Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def m():
    p = _REPO / "scripts/data/landbench/download/era5_recompress.py"
    if str(p.parent) not in sys.path:  # the script imports its sibling _common
        sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location("era5_recompress", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _src(path, nt=1500, nc=5000):
    """Store shaped like the ERA5 store: 2 int16 data vars (24 h, all cells), coords, hour_status, root attrs."""
    rng = np.random.default_rng(0)
    g = zarr.open_group(path, mode="w-")
    g.attrs.update({"variables": ["2m_temperature", "total_precipitation"], "source": "synthetic"})
    for v in g.attrs["variables"]:
        a = g.create_array(v, shape=(nt, nc), chunks=(24, nc), dtype="i2", fill_value=-32768,
                           compressors=[zarr.codecs.ZstdCodec(level=0)], dimension_names=("time", "cell"),
                           attributes={"scale_factor": 0.01, "units": "K"})
        x = rng.integers(-32767, 32767, (nt, nc), dtype=np.int16)
        x[5, 7] = -32768  # a FILL value inside the data
        a[...] = x
    g.create_array("time", shape=(nt,), chunks=(nt,), dtype="i8", fill_value=0, dimension_names=("time",),
                   attributes={"units": "hours since 2000-01-01"})[...] = np.arange(nt)
    g.create_array("cell_index", shape=(nc,), chunks=(nc,), dtype="i8", fill_value=0,
                   dimension_names=("cell",))[...] = np.arange(nc) * 3
    lat = g.create_array("lat", shape=(nc,), chunks=(nc,), dtype="f8", fill_value=np.nan, dimension_names=("cell",))
    lat[...] = np.linspace(-90, 90, nc)
    lat[0] = -0.0
    g.create_array("hour_status", shape=(nt,), chunks=(24,), dtype="u1", fill_value=0,
                   dimension_names=("time",))[...] = np.ones(nt, np.uint8)
    return g


def _run_all(m, src):
    m.init(src)
    for v in zarr.open_group(src, mode="r").attrs["variables"]:
        m.copy(src, v)


def test_roundtrip_identical_new_chunks_and_codec(m, tmp_path):
    src = tmp_path / "e.zarr"
    s = _src(src)
    _run_all(m, src)
    d = zarr.open_group(m.rc_path(src), mode="r")
    for v in s.attrs["variables"]:
        assert d[v].chunks == (m.T_CHUNK, m.C_CHUNK)
        assert type(d[v].compressors[0]).__name__ == "BloscCodec"
        assert np.array_equal(d[v][...], s[v][...])
        assert d[v].attrs.asdict() == s[v].attrs.asdict() and d[v].fill_value == s[v].fill_value
        assert d[v].metadata.dimension_names == ("time", "cell")
    for n in ("time", "cell_index", "hour_status"):
        assert np.array_equal(d[n][...], s[n][...]) and d[n].chunks == s[n].chunks
    assert d.attrs.asdict() == s.attrs.asdict()
    rec = m.verify(src)
    assert m.marker_path(src).exists() and "2m_temperature" in rec["arrays"]


def test_verify_catches_one_changed_value_and_writes_nothing(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    zarr.open_group(m.rc_path(src))["total_precipitation"][1499, 4999] += 1  # last partial block, last cell
    with pytest.raises(RuntimeError, match="total_precipitation rows 1488"):
        m.verify(src)
    assert not m.marker_path(src).exists()


def test_verify_catches_attr_and_status_differences(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    d = zarr.open_group(m.rc_path(src))
    d["hour_status"][3] = 2
    with pytest.raises(RuntimeError, match="hour_status"):
        m.verify(src)
    d["hour_status"][3] = 1
    d["2m_temperature"].attrs["units"] = "C"
    with pytest.raises(RuntimeError, match="2m_temperature: metadata"):
        m.verify(src)


def test_copy_detects_bad_readback(m, tmp_path, monkeypatch):
    src = tmp_path / "e.zarr"
    _src(src)
    m.init(src)
    monkeypatch.setattr(m, "np", type("NP", (), {"array_equal": staticmethod(lambda a, b: False)}))  # module-local only
    with pytest.raises(RuntimeError, match="read-back differs"):
        m.copy(src, "2m_temperature")


def test_swap_requires_verified_and_keeps_old(m, tmp_path):
    src = tmp_path / "e.zarr"
    s = _src(src)
    ref = s["2m_temperature"][...]
    _run_all(m, src)
    with pytest.raises(RuntimeError, match="no valid verified.json"):
        m.swap(src)
    m.verify(src)
    m.swap(src)
    assert np.array_equal(zarr.open_group(src, mode="r")["2m_temperature"][...], ref)
    assert zarr.open_group(src, mode="r")["2m_temperature"].chunks == (m.T_CHUNK, m.C_CHUNK)
    assert (tmp_path / "e.zarr.old").exists() and not m.rc_path(src).exists()


def test_init_refuses_existing_rc(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    m.init(src)
    with pytest.raises(Exception):
        m.init(src)


def test_verify_nan_fill_ok_but_signed_zero_and_attr_type_caught(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)  # NaN fill on lat must compare equal
    d = zarr.open_group(m.rc_path(src))
    d["lat"][0] = 0.0  # +0.0 vs -0.0
    with pytest.raises(RuntimeError, match="lat rows"):
        m.verify(src)
    assert not m.marker_path(src).exists()  # earlier pass removed
    d["lat"][0] = -0.0
    d["2m_temperature"].attrs["scale_factor"] = True  # type change, == 0.01? no; and 1 == True in Python
    d["total_precipitation"].attrs["scale_factor"] = 0.01
    with pytest.raises(RuntimeError, match="2m_temperature: metadata"):
        m.verify(src)


def test_verify_rejects_unrecompressed_clone(m, tmp_path):
    src = tmp_path / "e.zarr"
    s = _src(src)
    d = zarr.open_group(m.rc_path(src), mode="w-")
    d.attrs.update(s.attrs.asdict())
    for n in s.array_keys():
        a = s[n]
        d.create_array(n, shape=a.shape, chunks=a.chunks, dtype=a.dtype, fill_value=a.fill_value, compressors=a.compressors,
                       attributes=a.attrs.asdict(), dimension_names=a.metadata.dimension_names)[...] = a[...]
    (m.rc_path(src) / m.STAGING_ID).write_text("x")
    with pytest.raises(RuntimeError, match="not the intended layout"):
        m.verify(src)


def test_swap_resumes_after_kill_between_renames(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    (tmp_path / "e.zarr").rename(tmp_path / "e.zarr.old")  # first rename done, then killed
    m.swap(src)
    assert zarr.open_group(src, mode="r")["2m_temperature"].chunks == (m.T_CHUNK, m.C_CHUNK)
    assert (tmp_path / "e.zarr.old").exists()


def test_copy_does_not_create_missing_rc(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    with pytest.raises(Exception):
        m.copy(src, "2m_temperature")
    assert not m.rc_path(src).exists()


def test_swap_resume_refuses_bad_marker(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.marker_path(src).write_text("")  # empty marker, never verified
    (tmp_path / "e.zarr").rename(tmp_path / "e.zarr.old")
    with pytest.raises(RuntimeError, match="no valid verified.json"):
        m.swap(src)
    assert m.rc_path(src).exists()


def test_relative_path_verify_then_swap(m, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _src(tmp_path / "e.zarr")
    _run_all(m, "./e.zarr")
    m.verify("./e.zarr")
    m.swap("e.zarr")
    assert zarr.open_group(tmp_path / "e.zarr", mode="r")["2m_temperature"].chunks == (m.T_CHUNK, m.C_CHUNK)


def test_reinit_drops_stale_record_and_swap_needs_staging(m, tmp_path):
    import shutil
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    shutil.rmtree(m.rc_path(src))
    with pytest.raises(RuntimeError, match="missing"):
        m.swap(src)
    assert src.exists() and not (tmp_path / "e.zarr.old").exists()
    m.init(src)  # empty staging store
    with pytest.raises(RuntimeError, match="no valid verified.json"):
        m.swap(src)


def test_swap_finishes_record_after_kill_before_record_rename(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    src.rename(tmp_path / "e.zarr.old")
    m.rc_path(src).rename(src)  # both store renames done, record not yet moved
    m.swap(src)
    assert (tmp_path / "e.zarr.recompressed.json").exists() and not m.marker_path(src).exists()


def test_record_bound_to_staging_store(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    keep = m.marker_path(src).read_text()
    import shutil
    shutil.rmtree(m.rc_path(src))
    m.init(src)
    m.marker_path(src).write_text(keep)  # old record restored next to a different staging store
    with pytest.raises(RuntimeError, match="not the store this record verified"):
        m.swap(src)
    assert src.exists() and not (tmp_path / "e.zarr.old").exists()


def test_verify_mid_swap_keeps_record(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    src.rename(tmp_path / "e.zarr.old")
    with pytest.raises(RuntimeError, match="nothing to verify"):
        m.verify(src)
    assert m.marker_path(src).exists()
    m.swap(src)


def test_swap_refuses_after_source_written(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    zarr.open_group(src)["2m_temperature"][0, 0] = 1  # repair after verify
    with pytest.raises(RuntimeError, match="changed since verification"):
        m.swap(src)
    assert src.exists() and not (tmp_path / "e.zarr.old").exists()


def test_copy_after_verify_drops_record(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    m.copy(src, "2m_temperature")
    assert not m.marker_path(src).exists()


def test_swap_resume_refuses_if_old_changed(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    src.rename(tmp_path / "e.zarr.old")
    zarr.open_group(tmp_path / "e.zarr.old")["2m_temperature"][0, 0] = 1
    with pytest.raises(RuntimeError, match="changed since verification"):
        m.swap(src)


def test_init_refuses_mid_swap(m, tmp_path):
    src = tmp_path / "e.zarr"
    _src(src)
    _run_all(m, src)
    m.verify(src)
    m.swap(src)
    import shutil
    shutil.copytree(src, tmp_path / "x.zarr")
    with pytest.raises(RuntimeError, match="swap is in progress or done"):
        m.init(src)
