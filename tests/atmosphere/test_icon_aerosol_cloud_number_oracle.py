"""ICON NWP aerosol / cloud-droplet-number port (mo_cpl_aerosol_microphys) vs the compiled oracle.

Fixtures: ``.physics-validator/icon_oracle/nwp_aerosol_cloud_number_coupling/banked/fixtures``
(inputs before / outputs after each oracle call; gfortran 10.2 -O0, ICON's literal kinds; coverage
and the UNCOVERED lines in RULES.md there).  The bitwise run is a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and glibc exp / log
hooks, at the hard limit (every RULE 5 width 0).  The smooth default is tested in
test_icon_aerosol_cloud_number_smooth.py.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aerosol_cloud_number as acn  # noqa: E402

PV = (Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle"
      / "nwp_aerosol_cloud_number_coupling")
FIX = PV / "banked" / "fixtures"
META = json.loads((FIX / "meta.json").read_text())
NOT_PORTED = sorted(n for n, m in META.items() if m["entry"] == "inas_dust")
ENV = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
           JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")


def _compare(*extra):
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm", *extra],
                          capture_output=True, text=True, env=ENV, timeout=1800)


def _verdicts(stdout):
    """{fixture: verdict text} of the per-fixture RESULT lines."""
    out = {}
    for ln in stdout.splitlines():
        if ln.startswith("RESULT ") and not ln.startswith("RESULT port-vs-oracle"):
            name, _, verdict = ln[len("RESULT "):].partition(": ")
            out[name] = verdict
    return out


def test_icon_aerosol_cloud_number_oracle_bitwise():
    """Every banked fixture of a ported routine, every output array incl. the cells ICON leaves
    unwritten, bitwise; the two fixtures of the routine that is not ported are named, not counted."""
    r = _compare("--literal-sweep")
    tail = r.stdout[-4000:] + r.stderr[-4000:]
    assert NOT_PORTED == ["inas_dust_full", "inas_dust_sub"]
    assert r.returncode == 0, tail
    assert (f"{len(META) - 2} fixtures compared, 102 output arrays, 2 fixtures not ported {NOT_PORTED}: "
            "ALL BITWISE") in r.stdout, tail
    v = _verdicts(r.stdout)
    assert set(v) == set(META) | {"literal-sweep", "literal-sweep not discriminated by the fixtures"}
    assert all(v[n] == "BITWISE" for n in META if n not in NOT_PORTED), tail
    assert all(v[n].startswith("NOT PORTED") for n in NOT_PORTED), tail
    # ICON's 46 single-precision literals, each moved by one float32 ulp: 37 change a banked output;
    # the 9 that do not are the CAMS mode radii outside the table range (clipped to 0.02 / 0.04 um)
    clipped = [f"cams_r2({j})" for j in (1, 2, 3, 4, 5, 6, 8, 9, 10)]
    assert "37 change a banked output, 9 do not" in v["literal-sweep"], tail
    assert v["literal-sweep not discriminated by the fixtures"] == str(clipped), tail


@pytest.mark.parametrize("mutant, differ, same", [
    # the Tegen pi as a double: only what passes through the Tegen profile may move
    ("pi64", {"ncn_tegen_full", "ncn_tegen_lowest", "ncn_tegen_sub", "update_cloud_num_full"},
     {"tables", "interp4d_random", "specccn_cams_full", "cdnc_default", "dust"}),
    # no reset: results on the 1e-8 floor of the table come back as 9.99e-9, not 0
    ("reset0", {"tables", "interp4d_nodes", "interp2d_grid"}, {"ncn_tegen_full", "cdnc_default", "cooper"}),
    # numpy's float32 log10 of 2.24 is 1 float32 ulp off: organic matter (CAMS species 7) moves
    ("log10f", {"specccn_cams_single", "specccn_cams_full"}, {"tables", "ncn_tegen_full", "interp4d_random"}),
])
def test_mutant_is_caught(mutant, differ, same):
    """Control: the comparison must fail, with numbers, when one operation of the port changes."""
    r = _compare("--mutant", mutant)
    tail = r.stdout[-4000:] + r.stderr[-4000:]
    assert r.returncode == 4 and "NOT ALL BITWISE" in r.stdout, tail
    v = _verdicts(r.stdout)
    assert all(v[n].startswith("DIFF") for n in differ), tail
    assert all(v[n] == "BITWISE" for n in same), tail


def test_comparison_rejects_a_wrong_dtype(monkeypatch):
    """Control of the comparison itself: 200e6 survives float32 exactly, the verdict must not."""
    spec = importlib.util.spec_from_file_location("aerosol_compare_port", PV / "port" / "compare_port.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    c = acn.icon_aerosol_cloud_number_constants()
    tabs = acn.icon_lookupcreate_segalkhain(c)
    rec = cp.compare_fixture(FIX, "init_g0_c0", META["init_g0_c0"], c, tabs)
    assert all(r["n_not_bitwise"] == 0 for r in rec.values())
    run = cp.RUNNERS["init_cloud_num_cdnc"]
    monkeypatch.setitem(cp.RUNNERS, "init_cloud_num_cdnc", lambda *a: {
        k: np.asarray(v, np.float32) if k == "cloud_num" else v for k, v in run(*a).items()})
    with pytest.raises(AssertionError, match="float32"):
        cp.compare_fixture(FIX, "init_g0_c0", META["init_g0_c0"], c, tabs)


def test_cells_icon_does_not_write_keep_the_callers_values():
    """Vote B3 as a property of the port: with a pre-call buffer of distinct values (the banked ones
    are uniform), cells outside the column / level range come back bit-identical and cells inside
    hold the value of the full-range call."""
    c = acn.icon_aerosol_cloud_number_constants()
    tab4, tab2 = acn.icon_lookupcreate_segalkhain(c)
    z, t, d = (np.load(FIX / f"{n}.npz") for n in ("specccn_cams_full", "ncn_tegen_full", "cdnc_sc7"))
    ncol, nlev = z["in_rho"].shape
    rng = np.random.default_rng(5)
    buf1, buf2 = rng.uniform(1.0, 2.0, ncol), rng.uniform(1.0, 2.0, (ncol, nlev))
    aer = [t[f"in_{k}"] for k in ("aer_ss", "aer_so4", "aer_org", "aer_dust")]
    cols, levs = dict(iv_start=3, iv_end=11), dict(k_start=2, k_end=9)
    cases = {
        "tegen": (lambda b, **r: acn.icon_ncn_from_tau_aerosol_speccnconst(c, t["in_hhl"], *aer, b, **r),
                  buf2, dict(cols, **levs)),
        "simple": (lambda b, **r: acn.icon_specccn_segalkhain_simple(c, tab2, t["out_ncn"][:, -1], b, **r),
                   buf1, cols),
        "cams": (lambda b, **r: acn.icon_specccn_segalkhain_cams(c, tab4, z["in_ncn"], z["in_w"], z["in_rho"],
                                                                 b, **r)[1], buf1, cols),
        "cdnc": (lambda b, **r: acn.icon_calc_cdnc_from_cloud_num(
            c, d["in_pres_sfc"], d["in_pres"], b, d["in_cloud_num"], d["in_kc_inv"] - 1, d["in_eis"], 7.0, **r),
            buf2, cols),
        "update": (lambda b, **r: acn.icon_update_cloud_num(c, tab2, t["in_hhl"], *aer, b, **r), buf1, cols),
    }
    for name, (fn, buf, rng_kw) in cases.items():
        part, full = np.asarray(fn(buf, **rng_kw)), np.asarray(fn(buf))
        inside = np.zeros(buf.shape, bool)
        inside[(slice(3, 11), slice(2, 9))[:1 + ("k_start" in rng_kw)]] = True
        assert part[~inside].tobytes() == buf[~inside].tobytes(), name
        np.testing.assert_allclose(part[inside], full[inside], rtol=1e-12, err_msg=name)
        assert not np.any(full == buf), name          # the full-range call writes every cell


def test_fixtures_reach_every_ported_routine():
    assert {m["entry"] for m in META.values()} == {
        "lookupcreate", "create2d", "interp4d", "interp2d", "specccn_simple", "specccn_cams", "ncn_tegen",
        "cdnc", "init_cloud_num_cdnc", "update_cloud_num", "calc_cloud_num_cdnc", "cooper", "demott", "dust",
        "inas_dust"}


def test_tables_and_lookup_on_a_node():
    """Direct use of the module: table shapes, the 2-D cut, and a lookup on a table node."""
    c = acn.icon_aerosol_cloud_number_constants()
    tab4, tab2 = acn.icon_lookupcreate_segalkhain(c)
    assert tab4.ltable.shape == (3, 5, 8, 11) and tab2.ltable.shape == (8, 11)
    # ICON's last table row (:647-648): r2 = 0.04, lsigs = 0.5, w = 5 m/s
    np.testing.assert_array_equal(tab4.ltable[2, 4, :, 10], [5.0e7, 1.0e8, 1.8162e8, 3.1940e8, 5.6170e8,
                                                             9.5390e8, 1.4939e9, 2.4647e9])
    assert not np.any(np.asarray(tab4.ltable[:, :, :, 0]))          # no activation without updraft
    node = acn.icon_interpol_nccn_segalkhain_4d(c, tab4, 0.04, 0.5, 6.4e9, 5.0)
    np.testing.assert_allclose(node, 2.4647e9, rtol=1e-12)
    np.testing.assert_allclose(tab2.ltable, np.minimum(np.asarray(tab4.ltable[1, 2]),
                                                       np.exp(np.asarray(tab4.x3))[:, None]), rtol=1e-12)
    # never more than the aerosol number, and reset to exactly 0 below 2e-8
    assert 0.0 < float(acn.icon_interpol_nccn_segalkhain_2d(c, tab2, 1.0e3, 9.0)) <= 1.0e3
    assert float(acn.icon_interpol_nccn_segalkhain_2d(c, tab2, 0.0, 1.0)) == 0.0


def test_dispatch_arms_and_unknown_options():
    """ICON's documented option values that match no arm return the buffers unchanged; values ICON
    does not document raise (vote B9); the constant arm is ICON's 200e6 in every column."""
    c = acn.icon_aerosol_cloud_number_constants()
    tabs = acn.icon_lookupcreate_segalkhain(c)
    z = np.load(FIX / "init_g3_c1.npz")
    a = {k[3:]: jnp.asarray(z[k]) for k in z.files if k.startswith("in_") and z[k].ndim}
    args = (a["w"], a["rho"], a["hhl"], a["cdnc"], a["cloud_num"])
    cdnc, cloud_num = acn.icon_init_cloud_num_cdnc(c, tabs, 3, 1, *args)
    assert cdnc is a["cdnc"] and cloud_num is a["cloud_num"]
    _, const = acn.icon_init_cloud_num_cdnc(c, tabs, 0, 0, *args)
    np.testing.assert_array_equal(const, np.full(a["cloud_num"].shape, 200.0e6))
    for gscp, conv in ((4, 0), (-1, 1), (1, 2)):
        with pytest.raises(ValueError, match="icpl_aero_"):
            acn.icon_init_cloud_num_cdnc(c, tabs, gscp, conv, *args)
    with pytest.raises(ValueError, match="icpl_aero_gscp"):
        acn.icon_calc_cloud_num_cdnc(c, tabs, 5, None, None, a["w"], a["rho"], None, None, 1000.0,
                                     a["cdnc"], a["cloud_num"])
