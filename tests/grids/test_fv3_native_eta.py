"""set_eta, km in {5, 10} analytic branch (fv_eta.F90:334-344).

The npz=5 case is the vertical coordinate of the 3-D duo reference run, so
these values are not arbitrary: they set delp at initialisation, and delp is
a prognostic of every acoustic unit.
"""
from __future__ import annotations

import numpy as np
import pytest
import json
from pathlib import Path

from legoesm.core.fv3_native_eta import (
    interface_pressure,
    layer_thickness,
    set_eta_analytic,
)


def test_km5_matches_the_oracle_branch_exactly():
    """fv_eta.F90:339-344 for km=5, in the ORACLE'S EVALUATION ORDER.

    ak(5) IS NOT 10000.0. bk = 0.8 is not representable, so 1-0.8 gives
    0.19999999999999996 and ptop*(1-bk) gives 9999.999999999998. The Fortran
    evaluates the identical expression in the identical f64
    (-fdefault-real-8), so the ORACLE CARRIES THAT VALUE TOO -- reproducing it
    bit-for-bit is what parity means here.

    An earlier version of this test asserted the hand-written integers
    [50000, 40000, 30000, 20000, 10000, 0] and failed. Had the CODE been
    "fixed" to produce exact integers instead, the port would have silently
    diverged from the oracle by 2e-12 Pa in ak(5) at the very foundation of
    the vertical coordinate. The test was wrong, not the code.
    """
    ak, bk, ptop, ks = set_eta_analytic(5)

    assert ptop == 50000.0
    assert ks == 0
    assert ak.shape == bk.shape == (6,)

    # the formula, evaluated exactly as fv_eta.F90:342-343 writes it
    want_bk = np.array([np.float64(k) / np.float64(5) for k in range(6)])
    want_ak = np.array([50000.0 * (1.0 - b) for b in want_bk])
    np.testing.assert_array_equal(bk, want_bk)
    np.testing.assert_array_equal(ak, want_ak)

    # and the value that is NOT the idealised integer, pinned explicitly so a
    # future "cleanup" to exact arithmetic fails loudly here
    assert ak[4] == 9999.999999999998
    assert ak[4] != 10000.0

    # everything else IS exact in binary
    np.testing.assert_array_equal(
        ak[[0, 1, 2, 3, 5]], [50000.0, 40000.0, 30000.0, 20000.0, 0.0])


def test_km5_gives_the_reference_run_pressures():
    """ps = 1e5 Pa (DCMIP16_BC sets ps = p0 everywhere, flat topography).

    pe must be 50000..100000 in 10000 Pa steps, i.e. delp = 10000 Pa in every
    layer. That is the number to compare against the oracle restart, whose
    delp is 9999.6-10000.4 -- a wave perturbation about exactly this.
    """
    ak, bk, _, _ = set_eta_analytic(5)
    pe = interface_pressure(ak, bk, 1.0e5)
    np.testing.assert_array_equal(
        pe, np.array([50000.0, 60000.0, 70000.0, 80000.0, 90000.0, 100000.0]))

    delp = layer_thickness(ak, bk, 1.0e5)
    np.testing.assert_array_equal(delp, np.full(5, 10000.0))
    # every layer equal is a real property of this coordinate at uniform ps,
    # not a coincidence: ak is linear in bk and bk is linear in k.
    assert len(set(delp.tolist())) == 1


def test_ptop_is_the_top_interface_when_ps_is_uniform():
    ak, bk, ptop, _ = set_eta_analytic(5)
    pe = interface_pressure(ak, bk, 1.0e5)
    assert pe[0] == ptop
    assert pe[-1] == 1.0e5           # bk(km+1) = 1 => pe = ps exactly


def test_km10_is_the_same_branch():
    ak, bk, ptop, ks = set_eta_analytic(10)
    assert (ptop, ks) == (50000.0, 0)
    np.testing.assert_array_equal(bk, np.arange(11) / 10.0)
    np.testing.assert_allclose(ak, 50000.0 * (1.0 - np.arange(11) / 10.0),
                               rtol=0, atol=0)


def test_ps_may_be_an_array_and_the_level_axis_goes_last():
    ak, bk, _, _ = set_eta_analytic(5)
    ps = np.full((3, 4), 1.0e5)
    pe = interface_pressure(ak, bk, ps)
    assert pe.shape == (3, 4, 6)
    np.testing.assert_array_equal(pe[0, 0], interface_pressure(ak, bk, 1.0e5))
    assert layer_thickness(ak, bk, ps).shape == (3, 4, 5)


def test_a_non_uniform_ps_still_closes_on_ps():
    """bk(km+1) = 1 exactly, so the bottom interface must equal ps for ANY ps.

    Catches an ak/bk transposition, which a uniform-ps test cannot see.
    """
    ak, bk, _, _ = set_eta_analytic(5)
    ps = np.array([[9.0e4, 1.0e5], [1.1e5, 1.05e5]])
    pe = interface_pressure(ak, bk, ps)
    np.testing.assert_array_equal(pe[..., -1], ps)
    assert np.all(layer_thickness(ak, bk, ps) > 0.0)


@pytest.mark.parametrize("km", [1, 3, 4, 24, 32, 64])
def test_other_km_are_refused_rather_than_extrapolated(km):
    """The other fv_eta cases are HAND-TABULATED. Silently extrapolating this
    analytic branch to km=24 would produce a plausible, wrong coordinate."""
    with pytest.raises(ValueError, match="analytic"):
        set_eta_analytic(km)


def test_ak_and_bk_shape_mismatch_is_refused():
    ak, bk, _, _ = set_eta_analytic(5)
    with pytest.raises(ValueError, match="must match"):
        interface_pressure(ak, bk[:-1], 1.0e5)


def test_fv3_l40_matches_source_data_and_closes_column_mass():
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, duo_eta_table)
    from legoesm.core.fv3_native_eta import FV3_L40_KS
    source = json.loads((Path(__file__).parent / "fixtures/fv3_l40_oracle.json").read_text())
    ak, bk, ptop = duo_eta_table("fv3_l40", 40)
    # Complete coefficients, not a summary norm; tiny ak[-2] must survive.
    assert ak.dtype == bk.dtype == np.float64
    assert ak.tobytes() == np.asarray(source["ak"], dtype=np.float64).tobytes()
    assert bk.tobytes() == np.asarray(source["bk"], dtype=np.float64).tobytes()
    assert ptop == source["ptop"] and FV3_L40_KS == source["ks"]
    assert ak.shape == bk.shape == (41,)
    assert (bk[:FV3_L40_KS + 1] == 0).all()
    ps = np.array([9.0e4, 1.0e5, 1.1e5, 1.05e5])
    pe = interface_pressure(ak, bk, ps)
    dp = layer_thickness(ak, bk, ps)
    assert (dp > 0).all()
    np.testing.assert_array_equal(pe[:, -1], ps)
    np.testing.assert_array_equal(dp.sum(axis=-1), ps - ptop)
    assert FV3DuoConfig().eta == "analytic" and FV3DuoConfig().km == 5
    for km in (5, 10, 32, 39, 41):
        with pytest.raises(ValueError, match="40-level"):
            duo_eta_table("fv3_l40", km)
    with pytest.raises(ValueError, match="expected"):
        duo_eta_table("unknown", 40)


def test_l40_probe_reads_unmodified_source(tmp_path):
    """Direct test of the generator, independent of stored production data."""
    import importlib.util
    import os
    import shutil
    root = Path(__file__).resolve().parents[2]
    source = Path("/scratch/b/b381103/fv3_zenodo_8327578/src/atmos_cubed_sphere-symmetryclean")
    archive = source.parents[1] / "code.zip"
    if not (os.environ.get("SLURM_JOB_ID") and source.is_dir() and archive.is_file()
            and shutil.which("gfortran")):
        pytest.skip("source regeneration requires the pinned archive on a SLURM node")
    spec = importlib.util.spec_from_file_location(
        "gen_eta_l40_oracle", root / "scripts/validate/fv3_native/gen_eta_l40_oracle.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    actual = probe.generate(source, archive)
    recorded = json.loads((Path(__file__).parent / "fixtures/fv3_l40_oracle.json").read_text())
    for key in ("ak", "bk", "ptop", "ks", "archive_md5", "source_sha256"):
        assert actual[key] == recorded[key], key
    bad_archive = tmp_path / "bad.zip"
    bad_archive.write_bytes(b"planted non-archive checksum violation")
    with pytest.raises(ValueError, match="archive md5 mismatch"):
        probe.generate(source, bad_archive)
    altered = tmp_path / "source"
    for name in recorded["source_sha256"]:
        dest = altered / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)
    with (altered / "tools/fv_eta.F90").open("a") as stream:
        stream.write("\n! planted source provenance violation\n")
    with pytest.raises(ValueError, match="source differs from pinned archive"):
        probe.generate(altered, source.parents[1] / "code.zip")


def _l64_gfs_header_columns():
    """a64gfs/b64gfs as printed in the pinned header, independent of the fixture."""
    import re
    header = Path("/scratch/b/b381103/fv3_zenodo_8327578/src/"
                  "atmos_cubed_sphere-symmetryclean/tools/fv_eta.h")
    if not header.is_file():
        pytest.skip("pinned FV3 source not on this machine")
    text = header.read_text()
    out = []
    for name in ("a64gfs", "b64gfs"):
        body = re.search(rf"data {name}/(.*?)/", text, re.S).group(1)
        out.append(np.array([float(tok) for tok in re.findall(
            r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", body)]))
    return out


def test_fv3_l64_gfs_matches_source_data_and_closes_column_mass():
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, duo_eta_table)
    from legoesm.core.fv3_native_eta import FV3_L64_GFS_KS
    source = json.loads(
        (Path(__file__).parent / "fixtures/fv3_l64_gfs_oracle.json").read_text())
    assert source["km"] == 64 and source["npz_type"] == "gfs"
    ak, bk, ptop = duo_eta_table("fv3_l64_gfs", 64)
    assert ak.dtype == bk.dtype == np.float64
    assert ak.tobytes() == np.asarray(source["ak"], dtype=np.float64).tobytes()
    assert bk.tobytes() == np.asarray(source["bk"], dtype=np.float64).tobytes()
    assert ptop == source["ptop"] == 20.0 and FV3_L64_GFS_KS == source["ks"] == 23
    assert ak.shape == bk.shape == (65,)
    # pure pressure above the hybrid region, then strictly increasing sigma part
    assert (bk[:FV3_L64_GFS_KS + 1] == 0).all()
    assert (np.diff(bk[FV3_L64_GFS_KS:]) > 0).all()
    assert bk[-1] == 1.0 and ak[-1] == 0.0
    assert (np.diff(ak[:FV3_L64_GFS_KS + 1]) > 0).all()
    ps = np.array([5.0e4, 9.0e4, 1.0e5, 1.1e5, 1.05e5])
    pe = interface_pressure(ak, bk, ps)
    dp = layer_thickness(ak, bk, ps)
    assert (dp > 0).all()
    np.testing.assert_array_equal(pe[:, -1], ps)
    np.testing.assert_allclose(dp.sum(axis=-1), ps - ptop, rtol=1e-15, atol=0.0)
    # the purpose of the table: ERA5's top pressure level (1 hPa) is inside
    # the model, below the top layer
    assert pe[0, 1] < 100.0 < pe[0, 2]
    assert FV3DuoConfig().eta == "analytic" and FV3DuoConfig().km == 5
    for km in (40, 63, 65, 127):
        with pytest.raises(ValueError, match="64-level"):
            duo_eta_table("fv3_l64_gfs", km)
    with pytest.raises(ValueError, match="fv3_l64_gfs"):
        duo_eta_table("fv3_l64", 64)


def test_fv3_l64_gfs_equals_the_printed_header_table():
    """Independent of the generator: the header's own decimals, exactly."""
    from legoesm.core.fv3_native_eta import FV3_L64_GFS_AK, FV3_L64_GFS_BK
    a_hdr, b_hdr = _l64_gfs_header_columns()
    np.testing.assert_array_equal(np.asarray(FV3_L64_GFS_AK), a_hdr)
    np.testing.assert_array_equal(np.asarray(FV3_L64_GFS_BK), b_hdr)


def test_l64_gfs_probe_reads_unmodified_source():
    import importlib.util
    import os
    import shutil
    root = Path(__file__).resolve().parents[2]
    source = Path("/scratch/b/b381103/fv3_zenodo_8327578/src/atmos_cubed_sphere-symmetryclean")
    archive = source.parents[1] / "code.zip"
    if not (os.environ.get("SLURM_JOB_ID") and source.is_dir() and archive.is_file()
            and shutil.which("gfortran")):
        pytest.skip("source regeneration requires the pinned archive on a SLURM node")
    spec = importlib.util.spec_from_file_location(
        "gen_eta_l40_oracle", root / "scripts/validate/fv3_native/gen_eta_l40_oracle.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    actual = probe.generate(source, archive, 64, "gfs")
    recorded = json.loads(
        (Path(__file__).parent / "fixtures/fv3_l64_gfs_oracle.json").read_text())
    for key in ("ak", "bk", "ptop", "ks", "km", "npz_type", "archive_md5", "source_sha256"):
        assert actual[key] == recorded[key], key
    for km, npz_type in ((0, ""), (64, "gfs'; stop"), (64, "x" * 25)):
        with pytest.raises(ValueError, match="bad set_eta selection"):
            probe.generate(source, archive, km, npz_type)
