"""CAM6 CMIP6 classical-nucleation droplet freezing, ``MorrisonConfig.cirrus_mixed_phase_standin="cam6_hetfrz"``
(use_hetfrz_classnuc = .true.): the rates of ``cam6_hetfrz_classnuc`` and MG2's use of them.

Oracle: the cesm-jax translation of CAM ``hetfrz_classnuc_cam_calc`` / ``get_aer_num`` / ``hetfrz_classnuc_calc``
with legoESM's constants (``scripts/validate/oracle/cam6_hetfrz_classnuc/make_fixture.py``), rtol 1e-12 at the hard
limits.  RULE 5: per-case gaps at the arm deck's widths on every fixture point (random + targeted at each switch),
and gradients through the switches.  RULE 0: the whole call closes water and frozen moist static energy, and the
freezing moves cloud water to cloud ice with its heat of fusion.  x64.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm import constants as C  # noqa: E402
from legoesm.atmosphere.physics.microphysics import cam6_cirrus_aerosol as CA  # noqa: E402
from legoesm.atmosphere.physics.microphysics import cam6_hetfrz_classnuc as H  # noqa: E402
from legoesm.atmosphere.physics.microphysics import _warm_rain as W  # noqa: E402
from legoesm.atmosphere.physics.microphysics import morrison as M  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402

from tests.atmosphere.microphysics.unit import test_morrison_prognostic_nc_act as A  # noqa: E402
from tests.atmosphere.microphysics.unit import test_morrison_prognostic_nc_ice as I  # noqa: E402
from tests.atmosphere.microphysics.unit.test_morrison_prognostic_nc import _cfg  # noqa: E402

J = jnp.asarray
F = np.load(Path(__file__).resolve().parents[1] / "oracle_fixtures" / "cam6_hetfrz_classnuc.npz")
META = json.loads(str(F["meta"]))
PROPS = H.HetfrzProps(**META["props"])
DECK_T_W, DECK_REL_W = META["deck_widths"]
RATES = ("frzimm", "frzcnt", "frzdep")
# RULE 5: recorded per-group counts of differing points (imm, cnt, dep), measured 2026-12-14 with the fixture's
# deck_* rates (zero-core points excluded).  Zeros: the switch moves no rate there (rates < 1e-30 at the warm edges,
# cloud-borne immersion does not read lcldm or the qcic cap, the BC emission size equals its default radius).
GAP_COUNTS = {"random": (100, 3, 0), "tlo": (6, 0, 0), "thi": (0, 0, 0), "timm": (0, 0, 0), "mincld": (0, 0, 0),
              "qccap": (0, 0, 0), "ncpos": (0, 0, 0), "ncfloor": (2, 0, 0), "r3min": (1, 0, 0), "dst1n": (2, 0, 0),
              "bcn": (0, 0, 0)}


def _col(x):
    return J(x)[:, None]


def _rates(T_w, rel_w, **over):
    a = {k: _col(F[k]) for k in ("T", "p", "q_c", "n_c", "ast")}
    a.update(over)
    aer = {k: _col(F[f"aer_{k}"]) for k in H.HETFRZ_FIELDS}
    out = H.cam6_hetfrz_rates(a["T"], a["p"], a["q_c"], a["n_c"], a["ast"], aer, META["ratio"], PROPS, META["dt"],
                              0, T_w, rel_w)
    return [np.asarray(x)[:, 0] for x in out]


# Zero coating cores: the Fortran's coated fraction is 0/0 = NaN there (and so its contact and deposition rates);
# legoESM sets it to 1 (vote 22 B17), rate 0 from that class.  Those points are checked apart (vote 23 B26).
ZERO_CORE = np.isnan(F["num_dstcoat"]).any(-1)


def test_hard_limit_matches_cesm_jax():
    got = _rates(0.0, 0.0)
    ok = ~ZERO_CORE
    for k, g in zip(RATES, got):
        want = F[k]
        assert np.isfinite(g).all() and (g >= 0).all(), k
        np.testing.assert_array_equal((g == 0.0)[ok], (want == 0.0)[ok], err_msg=k)
        np.testing.assert_allclose(g[ok], want[ok], rtol=1e-12, atol=0.0, err_msg=k)
    assert all((F[k] > 0).sum() > 800 for k in RATES)
    for k in ("frzcnt", "frzdep"):   # NaN in the window, 0 outside it
        z = F[k][ZERO_CORE]
        assert (np.isnan(z) | (z == 0.0)).all() and np.isnan(z).sum() > 10 and np.isfinite(F[k][ok]).all()
    np.testing.assert_allclose(got[0], F["frzimm"], rtol=1e-12, atol=0.0)   # immersion reads no coating


def test_get_aer_num_matches_cesm_jax():
    rho = F["p"] / (C.R_d * F["T"])
    vol = {k: J(F[f"aer_{k}"] * rho) for k in H.HETFRZ_FIELDS}
    got = H.get_aer_num(vol, {k: META["ratio"] * v for k, v in vol.items()}, J(rho), PROPS)
    for k, v in got.items():
        v, want = np.asarray(v), F[f"num_{k}"]
        nan = np.isnan(want)
        np.testing.assert_allclose(v[~nan], want[~nan], rtol=1e-12, atol=0.0, err_msg=k)
        if k == "dstcoat":
            assert (v[nan] == 1.0).all()
            cores = np.stack([F["aer_bc_a4"], F["aer_dst_a1"], F["aer_dst_a3"]], -1)
            assert (cores[nan] == 0.0).all() and ZERO_CORE.sum() > 0
        elif k == "uncoated_aer_num":    # the NaN coated fraction propagates; legoESM's uncoated number there is 0
            np.testing.assert_array_equal(nan, np.isnan(F["num_dstcoat"]))
            assert (v[nan] == 0.0).all()
        else:
            assert not nan.any(), k


def test_single_precision_is_refused_and_the_compute_override_restores_the_rates():
    """The rates underflow in float32 (k T times the germ energy ~ 1e-40): refused there, and run in
    float64 under the microphysics compute-precision override."""
    from legoesm.atmosphere.physics.microphysics.config import MICROPHYSICS_PRECISION_MODULE
    from legoesm.core import precision as P
    i = np.nonzero((F["group"] == -1) & ~ZERO_CORE & (F["frzimm"] > 0))[0][:20]
    single = lambda x: jnp.asarray(x[i], jnp.float32)[:, None]  # noqa: E731
    a = [single(F[k]) for k in ("T", "p", "q_c", "n_c", "ast")]
    aer = {k: single(F[f"aer_{k}"]) for k in H.HETFRZ_FIELDS}
    call = P.with_precision_override(MICROPHYSICS_PRECISION_MODULE)(H.cam6_hetfrz_rates)
    args = (*a, aer, META["ratio"], PROPS, META["dt"], 0, DECK_T_W, DECK_REL_W)
    with pytest.raises(ValueError, match="double-precision"):
        call(*args)
    P.set_module_override(MICROPHYSICS_PRECISION_MODULE, compute="fp64")
    try:
        got = call(*args)
    finally:
        P.set_module_override(MICROPHYSICS_PRECISION_MODULE, compute=None)
    want = H.cam6_hetfrz_rates(*(x.astype(jnp.float64) for x in a), {k: v.astype(jnp.float64) for k, v in aer.items()},
                               *args[6:])
    assert (np.asarray(want[0]) > 0).all()
    for k, g, w in zip(RATES, got, want):
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-6, atol=1e-37, err_msg=k)


# ---------------------------------------------------------------- RULE 5 recorded gaps
def test_deck_widths_reproduce_the_recorded_gap_per_case():
    """Each point's rate at the deck widths equals the one recorded when the gaps were measured (fixture
    ``deck_*``), so a change of the smooth forms or the widths fails here and re-measures them."""
    got = _rates(DECK_T_W, DECK_REL_W)
    for k, g in zip(RATES, got):
        np.testing.assert_allclose(g, F[f"deck_{k}"], rtol=1e-6, atol=1e-12, err_msg=k)


def test_recorded_gap_counts_per_group():
    """Points per targeted group (and the random set) whose deck rate differs from the hard one (rel 1e-6), as
    recorded with the gaps.  Zeros are measurements: at T ~ 269.15 K and ~263.15 K the CNT rates are < 1e-30, and
    at near-zero droplet number contact freezing saturates at un/dt (vote 23 B27)."""
    got = {}
    for gi, name in [(-1, "random")] + list(enumerate(META["groups"])):
        sel = (F["group"] == gi) & ~ZERO_CORE
        got[name] = tuple(int((np.abs(F[f"deck_{k}"][sel] - F[k][sel]) > 1e-6 * np.abs(F[k][sel])).sum())
                          for k in RATES)
    assert got == GAP_COUNTS, got


# ---------------------------------------------------------------- gradients at the deck widths
def _pick(group):
    return np.nonzero(F["group"] == META["groups"].index(group))[0][:4]


@pytest.mark.parametrize("group,var", [("tlo", "T"), ("thi", "T"), ("timm", "T"), ("mincld", "ast"),
                                       ("qccap", "q_c"), ("ncpos", "n_c"), ("ncfloor", "n_c"), ("r3min", "q_c")])
def test_gradients_through_the_smooth_switches(group, var):
    """Finite, non-zero derivative through each switch at the deck widths.  lcldm and the zero-number floor reach
    the rates only through the droplet number seen by contact freezing (in-cloud cloud-borne immersion does not
    read them), so those two cases strip the accumulation/coarse coating to leave uncoated dust."""
    i = _pick(group)
    base = {k: J(F[k][i])[:, None] for k in ("T", "p", "q_c", "n_c", "ast")}
    aer = {k: J(F[f"aer_{k}"][i])[:, None] for k in H.HETFRZ_FIELDS}
    if group in ("mincld", "ncpos"):
        aer.update({k: jnp.zeros_like(aer[k]) for k in ("so4_a1", "pom_a1", "soa_a1", "so4_a3")})
    scale = float(np.abs(base[var]).max())

    def f(x):
        a = dict(base, **{var: x[:, None] * scale})
        out = H.cam6_hetfrz_rates(a["T"], a["p"], a["q_c"], a["n_c"], a["ast"], aer, META["ratio"], PROPS,
                                  META["dt"], 0, DECK_T_W, DECK_REL_W)
        return 1e6 * sum(o[:, 0] for o in out)

    x0 = base[var][:, 0] / scale
    check_grads(f, (x0,), order=1, modes=("rev",), rtol=1e-4, eps=1e-7)
    g = np.asarray(jax.grad(lambda x: f(x).sum())(x0))
    assert np.isfinite(g).all() and (np.abs(g) > 0).any()


def test_frozen_droplet_mass_gap_and_gradient():
    """MG2 mi0l = max(mi0l_min, qcic/max(ncic, 1e6/rho)): exact outside the bands, recorded share inside."""
    rho = J([0.8, 0.8, 0.8])
    mmin = 4.0 / 3.0 * np.pi * C.rho_water * 4.0e-6 ** 3
    nc = J([1e8, 1e8, 1e8])
    qc = mmin * nc * (1.0 + DECK_REL_W * J([-2.0, 0.0, 2.0]))
    hard = np.asarray(H.mg2_frozen_droplet_mass(qc, nc, rho, 0.0))
    deck = np.asarray(H.mg2_frozen_droplet_mass(qc, nc, rho, DECK_REL_W))
    np.testing.assert_allclose(deck / hard, GAP_MI0L, rtol=1e-6)
    check_grads(lambda q: 1e12 * H.mg2_frozen_droplet_mass(q, nc, rho, DECK_REL_W), (qc,), order=1,
                modes=("rev",), rtol=1e-4, eps=1e-15)


GAP_MI0L = [1.0, 1.0025, 1.0]     # qcic/ncic = mi0l_min (1 - 0.02, 1, 1 + 0.02): band only at the join


# ---------------------------------------------------------------- whole call (RULE 0)
def _whole(standin, rate=(2e-3, 1e-4, 1e-5), smooth=False, hetfrz=True, radius=None, mass_edge=False):
    """Cold (258 K) mixed-phase columns of the prognostic-number fixture with given CNT rates [cm-3 s-1]."""
    fx = A._fx()
    c, T, hyd = I._cold(fx)
    g = {k: J(fx[f"col_{k}"]) for k in
         ("q_v", "q_c", "cf", "q_r", "N_r", "p_full", "p_half", "rho", "nc_kg", "relvar", "npccn")}
    if mass_edge:
        # Reuse test_frozen_droplet_mass_gap_and_gradient's mi0l_min join (4 um).
        mmin = 4.0 / 3.0 * np.pi * C.rho_water * 4.0e-6 ** 3
        g["q_c"] = jnp.where(c, mmin * g["nc_kg"], g["q_c"])
    dz = (g["p_half"][:, 1:] - g["p_half"][:, :-1]) / (C.g * g["rho"])
    z = jnp.zeros_like(T)
    kw = dict(q_c=g["q_c"], q_r=g["q_r"], q_i=z, q_s=z, q_g=z, N_c=g["nc_kg"] * g["rho"], N_r=g["N_r"], N_i=z,
              N_s=z)
    kw.update(hyd)
    cfg = _cfg(do_snow_to_graupel=False, cirrus_nucleation="cam6_liu_penner", homogeneous_ice_nucleation=True,
               cirrus_mixed_phase_standin=standin)
    if smooth:
        cfg = cfg._replace(melt_sharpness=40.0, cirrus_T_width_K=0.1, cirrus_rel_width=0.01,
                           hetfrz_T_width_K=DECK_T_W, hetfrz_rel_width=DECK_REL_W)
    else:
        cfg = cfg._replace(hetfrz_T_width_K=0.0, hetfrz_rel_width=0.0)
        assert cfg.mg2_presence_ramp_top <= W.MG2_QSMALL
    if radius is not None:
        cfg = cfg._replace(ice_nuc_radius=radius)
    extra = {"hetfrz": tuple(jnp.where(c, r, 0.0) for r in rate)} if hetfrz else {}
    out = M.morrison_microphysics(
        T, g["q_v"], HydrometeorState(**kw), g["p_full"], g["p_half"], g["rho"], dz, float(fx["dt"]), cfg,
        cloud_fraction=g["cf"], relvar=g["relvar"], npccn=g["npccn"] * g["rho"],
        naai=jnp.where(c, 5e6, 0.0), **extra)
    return out, g


def _colsum(g, x):
    return np.asarray((x * (g["p_half"][:, 1:] - g["p_half"][:, :-1]) / C.g).sum(1))


@pytest.mark.parametrize("smooth", [False, True], ids=["hard", "deck"])
def test_whole_call_conserves_and_freezes_droplets(smooth):
    on, g = _whole("cam6_hetfrz", smooth=smooth)
    off, _ = _whole("none", smooth=smooth, hetfrz=False)
    scale = np.abs(_colsum(g, off.dq_c_dt)).max()
    for o in (on, off):
        water = _colsum(g, o.dq_v_dt + o.dq_c_dt + o.dq_r_dt + o.dq_i_dt + o.dq_s_dt + o.dq_g_dt)
        assert np.abs(water + np.asarray(o.precipitation)).max() <= 1e-12 * scale
        dh = _colsum(g, C.c_pd * o.dT_dt + C.L_v * o.dq_v_dt - C.L_f * (o.dq_i_dt + o.dq_s_dt + o.dq_g_dt))
        assert np.abs(dh - C.L_f * np.asarray(o.precip_frozen)).max() <= 1e-10 * C.L_f * scale
    frz = np.asarray(on.qc_budget["heterogeneous_freezing"])
    assert "heterogeneous_freezing" not in off.qc_budget
    assert (frz <= 0).all() and -frz.min() > 1e-5 * np.abs(np.asarray(off.dq_c_dt)).max()
    d_frozen = (_colsum(g, (on.dq_i_dt + on.dq_s_dt) - (off.dq_i_dt + off.dq_s_dt))
                + np.asarray(on.precip_frozen - off.precip_frozen))
    assert d_frozen.max() > 1e-5 * scale
    nb = on.nc_budget["heterogeneous_freezing"]
    assert (np.asarray(nb) <= 0).all() and float(nb.min()) < 0
    assert float(_colsum(g, on.dN_i_dt - off.dN_i_dt).max()) > 0     # frozen droplets and crystals join ni


@pytest.mark.parametrize("smooth", [False, True], ids=["hard", "deck"])
@pytest.mark.parametrize("radius", [1.0e-6, 1.0e-5], ids=["cam_1um", "default_10um"])
@pytest.mark.parametrize("mass_edge", [False, True], ids=["cold", "mass_edge"])
def test_whole_call_conserves_at_ice_seed_radius(radius, smooth, mass_edge):
    """RULE 0 at the faithful deck's new-crystal radius (1 um) and the code default: column water and
    frozen-water enthalpy close with Liu-Penner + homogeneous nucleation and CNT freezing on."""
    o, g = _whole("cam6_hetfrz", smooth=smooth, radius=radius, mass_edge=mass_edge)
    assert np.asarray(o.qc_budget["heterogeneous_freezing"]).min() < 0.0
    assert _colsum(g, o.dN_i_dt).max() > 0.0
    scale = np.abs(_colsum(g, o.dq_c_dt)).max()
    assert np.isfinite(scale) and scale > 0.0
    water = _colsum(g, o.dq_v_dt + o.dq_c_dt + o.dq_r_dt + o.dq_i_dt + o.dq_s_dt + o.dq_g_dt)
    assert np.abs(water + np.asarray(o.precipitation)).max() <= 1e-12 * scale, "column water closure"
    dh = _colsum(g, C.c_pd * o.dT_dt + C.L_v * o.dq_v_dt - C.L_f * (o.dq_i_dt + o.dq_s_dt + o.dq_g_dt))
    assert np.abs(dh - C.L_f * np.asarray(o.precip_frozen)).max() <= 1e-10 * C.L_f * scale, "column enthalpy closure"


def test_ice_seed_radius_is_live():
    """The 1 um seed changes the nucleated ice (mass mi0 ~ r^3): not inert in the deck's configuration."""
    a, g = _whole("cam6_hetfrz", smooth=True, radius=1.0e-6)
    b, _ = _whole("cam6_hetfrz", smooth=True, radius=1.0e-5)
    d = np.abs(_colsum(g, (a.dq_v_dt - b.dq_v_dt))).max()
    norm = np.abs(_colsum(g, b.dq_v_dt)).max()
    assert np.isfinite(norm) and norm > 0.0, "positive finite liveness normalization"
    assert d >= 5e-3 * norm


@pytest.mark.parametrize("radius", [1.0e-6, 1.0e-5], ids=["cam_1um", "default_10um"])
def test_whole_call_deck_smoothing_is_active(radius):
    """Existing mi0l_min join changes the published freezing source and net ice; rates are supplied."""
    hard, _ = _whole("cam6_hetfrz", radius=radius, mass_edge=True)
    deck, _ = _whole("cam6_hetfrz", smooth=True, radius=radius, mass_edge=True)
    cold_hard, _ = _whole("cam6_hetfrz", radius=radius)
    cold_deck, _ = _whole("cam6_hetfrz", smooth=True, radius=radius)
    field = "heterogeneous_freezing"
    hard_frz, deck_frz = np.asarray(hard.qc_budget[field]), np.asarray(deck.qc_budget[field])
    scale = np.abs(hard_frz).max()
    assert np.isfinite(scale) and scale > 0.0
    cold_gap = np.abs(np.asarray(cold_hard.qc_budget[field] - cold_deck.qc_budget[field])).max()
    assert np.abs(hard_frz - deck_frz).max() >= cold_gap + 1e-6 * scale, "CNT mass smoothing must be active beyond cold fixture"
    assert not np.array_equal(np.asarray(hard.dq_i_dt), np.asarray(deck.dq_i_dt)), "net ice must also differ"


def test_zero_rates_equal_no_freezing():
    on, _ = _whole("cam6_hetfrz", rate=(0.0, 0.0, 0.0))
    off, _ = _whole("none", hetfrz=False)
    for f in ("dT_dt", "dq_v_dt", "dq_c_dt", "dq_i_dt", "dN_i_dt"):
        np.testing.assert_allclose(np.asarray(getattr(on, f)), np.asarray(getattr(off, f)), rtol=1e-12, atol=0.0)


def test_switch_refusals():
    with pytest.raises(ValueError, match="hetfrz"):
        _whole("cam6_hetfrz", hetfrz=False)
    with pytest.raises(ValueError, match="hetfrz"):
        _whole("none")


# ---------------------------------------------------------------- forcing file and reader
def _npz(tmp_path, ncol=5, nlev=3, ratio=1.0, drop=None):
    rng = np.random.default_rng(3)
    z = {k: 10.0 ** rng.uniform(-12, -8, (12, nlev, ncol)) for k in H.HETFRZ_FIELDS}
    z["PS"] = 1.0e5 + rng.normal(size=(12, ncol))
    z.update(hyam=np.array([0.1, 0.05, 0.0]), hybm=np.array([0.0, 0.4, 0.9]), P0=np.array(1.0e5),
             date=np.array([20000116, 20000214, 20000316, 20000415, 20000516, 20000615, 20000716, 20000816,
                            20000915, 20001016, 20001115, 20001216]), cloudborne_ratio=np.array(ratio),
             **{k: np.array(v) for k, v in PROPS._asdict().items()})
    if drop:
        z.pop(drop)
    np.savez(tmp_path / "h.npz", **z)
    return tmp_path / "h.npz", z


def test_linear_reader_and_setup(tmp_path):
    path, z = _npz(tmp_path)
    s = H.load_hetfrz_setup(path, top_lev=1)
    assert s.props == PROPS and s.cloudborne_ratio == 1.0 and s.aerosol.top_lev == 1
    _, f = CA.cirrus_aerosol_forcing(path, s.aerosol, 90.0, fields=H.HETFRZ_FIELDS, suffix="")
    pmid = np.tile([[2.0e4, 5.0e4, 8.5e4]], (5, 1))
    out = CA.cirrus_aerosol_at_model_levels(f, s.aerosol, pmid, log=False)
    assert set(out) == set(H.HETFRZ_FIELDS)
    from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import interpolate_to_model
    w = (104.0 - 90.0) / (104.0 - 74.0)
    want = interpolate_to_model(z["dst_a1"][2].T, z["dst_a1"][3].T, J(z["PS"][2]), J(z["PS"][3]), w,
                                z["hyam"], z["hybm"], 1.0e5, pmid)
    np.testing.assert_allclose(np.asarray(out["dst_a1"]), np.asarray(want), rtol=1e-12)


@pytest.mark.parametrize("bad", ["dst_a3", "cloudborne_ratio", "specdens_bc"])
def test_setup_refuses_incomplete_file(tmp_path, bad):
    path, _ = _npz(tmp_path, drop=bad)
    with pytest.raises(ValueError, match=bad):
        H.load_hetfrz_setup(path, top_lev=0)


def test_setup_refuses_bad_ratio(tmp_path):
    path, _ = _npz(tmp_path, ratio=-1.0)
    with pytest.raises(ValueError, match="cloudborne_ratio"):
        H.load_hetfrz_setup(path, top_lev=0)


# ---------------------------------------------------------------- particles inside droplets from the file
def test_immersed_numbers_per_cloudy_air_give_the_ratio_form():
    """The number per kg of cloudy air that equals ratio x interstitial / cloud fraction gives the same three rates;
    a quarter of it lowers the immersion rate and leaves contact and deposition alone."""
    q = {k: _col(F[k]) for k in ("T", "p", "q_c", "n_c", "ast")}
    aer, on = {k: _col(F[f"aer_{k}"]) for k in H.HETFRZ_FIELDS}, F["ast"] > 0.0
    rho = q["p"] / (C.R_d * q["T"])
    n = H.get_aer_num({k: v * rho for k, v in aer.items()}, {k: META["ratio"] * v * rho for k, v in aer.items()},
                      rho, PROPS)["total_cloudborne_aer_num"]
    per_kg = n * 1.0e6 / jnp.where(q["ast"] > 0.0, q["ast"] * rho, 1.0)[..., None]
    go = lambda f: H.cam6_hetfrz_rates(  # noqa: E731
        *q.values(), {**aer, **{k: f * per_kg[..., i] for i, k in enumerate(H.HETFRZ_IMMERSED_FIELDS)}}, None, PROPS,
        META["dt"], 0, DECK_T_W, DECK_REL_W)
    want = _rates(DECK_T_W, DECK_REL_W)
    for got, w in zip(go(1.0), want):
        np.testing.assert_allclose(np.asarray(got)[on, 0], w[on], rtol=1e-12, atol=1e-300)
    less = [np.asarray(x)[:, 0] for x in go(0.25)]
    live = on & (want[0] > 1e-12)
    assert live.sum() > 20 and (less[0][live] < 0.9 * want[0][live]).all()
    np.testing.assert_array_equal(less[1], np.asarray(go(1.0)[1])[:, 0])


def test_immersed_numbers_gradient_in_cloud_fraction():
    i = int(np.argmax(np.where(F["ast"] > 0.2, _rates(DECK_T_W, DECK_REL_W)[0], 0.0)))
    q = {k: _col(F[k])[i:i + 1] for k in ("T", "p", "q_c", "n_c")}
    aer = {k: _col(F[f"aer_{k}"])[i:i + 1] for k in H.HETFRZ_FIELDS}
    aer |= {k: jnp.full((1, 1), 1.0e5) for k in H.HETFRZ_IMMERSED_FIELDS}
    f = lambda a: H.cam6_hetfrz_rates(*q.values(), jnp.full((1, 1), a), aer, None, PROPS, META["dt"], 0, DECK_T_W,  # noqa: E731
                                      DECK_REL_W)[0].sum() * 1e6
    g = float(jax.grad(f)(0.5))
    assert np.isfinite(g) and g > 0.0
    check_grads(f, (0.5,), order=1, modes=("rev",), rtol=1e-5)


def test_file_carries_one_form_of_particles_inside_droplets(tmp_path):
    path, z = _npz(tmp_path, drop="cloudborne_ratio")
    n = {k: 1.0e5 * z["dst_a1"] / z["dst_a1"].max() for k in H.HETFRZ_IMMERSED_FIELDS}
    np.savez(path, **z, **n)
    s = H.load_hetfrz_setup(path, top_lev=0)
    assert s.cloudborne_ratio is None and s.fields == H.HETFRZ_FIELDS + H.HETFRZ_IMMERSED_FIELDS
    _, f = CA.cirrus_aerosol_forcing(path, s.aerosol, 90.0, fields=s.fields, suffix="")
    assert set(CA.cirrus_aerosol_at_model_levels(f, s.aerosol, np.full((5, 3), 5.0e4), log=False)) == set(s.fields)
    np.savez(path, **z, **n, cloudborne_ratio=np.array(0.1))
    with pytest.raises(ValueError, match="both"):
        H.load_hetfrz_setup(path, top_lev=0)
    for bad in (-n["n_imm_dst3"], n["n_imm_dst3"][:, :-1], np.where(n["n_imm_dst3"] > 0, np.nan, 0.0), None):
        np.savez(path, **z, **{k: v for k, v in {**n, "n_imm_dst3": bad}.items() if v is not None})
        with pytest.raises(ValueError, match="n_imm_dst3"):
            H.load_hetfrz_setup(path, top_lev=0)


def test_builder_reads_a_cam6_history_year(tmp_path):
    from netCDF4 import Dataset
    from scripts.data import build_cam6_hetfrz_aerosol as BLD
    paths = []
    for m in range(12):
        paths.append(str(tmp_path / f"x.cam.h0.1979-{m + 1:02d}.nc"))
        with Dataset(paths[-1], "w") as d:
            for k, n in (("time", 1), ("nbnd", 2), ("lev", 2), ("ilev", 3), ("lat", 2), ("lon", 3)):
                d.createDimension(k, n)
            d.createVariable("time", "f8", ("time",))[:] = 30.4 * (m + 1)
            d["time"].units, d["time"].calendar = "days since 1979-01-01 00:00:00", "noleap"
            d.createVariable("time_bnds", "f8", ("time", "nbnd"))[:] = [[30.4 * m, 30.4 * (m + 1)]]
            for k, v in (("lat", [-45.0, 45.0]), ("lon", [0.0, 120.0, 240.0])):
                d.createVariable(k, "f8", (k,))[:] = v
            d.createVariable("hyam", "f8", ("lev",))[:], d.createVariable("hybm", "f8", ("lev",))[:] = [0.2, 0.0], [0.3, 1.0]
            d.createVariable("hyai", "f8", ("ilev",))[:], d.createVariable("hybi", "f8", ("ilev",))[:] = [0.1, 0.2, 0.0], [0.0, 0.3, 1.0]
            d.createVariable("P0", "f8", ())[...] = 1.0e5
            d.createVariable("PS", "f4", ("time", "lat", "lon"))[:] = 1.0e5
            # no sun in months 6 to 8 at the first latitude; optical depth = month number, moments and longwave 2
            sun = np.array([0.0 if m in (5, 6, 7) else 0.25, 0.5])[None, :, None] * np.ones((1, 2, 3))
            d.createVariable("AERMU", "f8", ("time", "lat", "lon"))[:] = sun
            for k in BLD.OPTICS_FIELDS:
                x = 2.0 if k.startswith("AERL") else sun[:, None] * (m + 1.0 if k.startswith("AERT") else 2.0)
                d.createVariable(k, "f8", ("time", "lev", "lat", "lon"))[:] = x
            inside = tuple(f"num_c{i}_LW" for i in range(1, 5))
            log = tuple(p + k for p in ("EV", "LN") for k in BLD.CIRRUS_FIELDS)
            for k in (BLD.ACTIVATION_FIELDS + tuple(f"{k}_LW" for k in BLD.ACTIVATION_FIELDS) + inside + log
                      + ("T", "CLOUD", "CONCLD", "LWGT", "EVWGT", "LNWGT") + tuple(BLD.IMMERSED_H0.values())):
                d.createVariable(k, "f8", ("time", "lev", "lat", "lon"))[:] = {
                    "T": 250.0, "CLOUD": 0.35, "CONCLD": 0.1, "LWGT": 0.2, "EVWGT": 0.1, "LNWGT": 0.5}.get(
                        k, 0.2 * 3.0 if k.endswith("_LW") else -0.1 * 7.0 if k.startswith("EV") else
                        -0.5 * 5.0 if k.startswith("LN") else m + 1.0)
                d[k].units = "#/cm3"
            d["CLOUD"][0, 1, 0, 0] = 0.1
            for k in ("LWGT", "EVWGT", "LNWGT") + tuple(v for v in d.variables if v.endswith("_LW")) + log:
                d[k][0, 1, 1, 1] = 0.0                                 # neither cloud nor cirrus all month
    f, ps, *_ = BLD.read_cam_history(paths)
    want = (np.arange(12) + 1.0) * 1.0e6 * C.R_d * 250.0 / 5.0e4 / 0.25
    np.testing.assert_allclose(f["n_imm_dst3"][:, 0, 1, 1], want, rtol=1e-12)
    np.testing.assert_allclose(f["n_imm_bc"][:, 1, 0, 0], want * 0.5 * 0.25 / BLD.COVER_MIN, rtol=1e-12)
    assert ps.shape == (12, 2, 3)
    e = BLD.WEIGHT_MIN
    np.testing.assert_allclose(f["num_a1"][3, 0, 0, 0], (0.6 + e * 4.0) / (0.2 + e), rtol=1e-12)    # in cloud: 3
    np.testing.assert_allclose(f["num_c2"][3, 0, 0, 0], 0.6 / (0.2 + e), rtol=1e-12)
    every = (-2.5 + e * np.log(4.0)) / (0.5 + e)
    np.testing.assert_allclose(f["dst_a3_logm"][3, 0, 0, 0], (-0.7 + e * every) / (0.1 + e), rtol=1e-12)     # -7
    assert f["num_a1"][0, 1, 1, 1] == 1.0 and f["num_c2"][0, 1, 1, 1] == 0.0      # no cloud: the plain mean
    np.testing.assert_allclose(f["num_a1_logm"][0, 1, 1, 1], np.log(1.0), atol=1e-15)
    assert set(f) == set(BLD.ACTIVATION_FIELDS + BLD.CLOUDBORNE_NUMBER_FIELDS + H.HETFRZ_IMMERSED_FIELDS
                         + tuple(f"{k}_logm" for k in BLD.CIRRUS_FIELDS)) > set(H.HETFRZ_FIELDS)
    o, ps, *_ = BLD.read_cam_optics(paths)
    dp = np.array([4.0e4, 5.0e4])                                      # [Pa] of the two layers
    assert set(o) == set(BLD.OPTICS_FIELDS) and o["AERT01"].dtype == np.float32 and ps.shape == (12, 2, 3)
    np.testing.assert_allclose(o["AERL16"][3, :, 1, 1], 2.0 / dp, rtol=1e-6)
    np.testing.assert_allclose(o["AERG14"][3, :, 1, 1], 2.0 / dp, rtol=1e-6)            # sunlit mean, not 2 x sun
    np.testing.assert_allclose(o["AERT07"][2, :, 0, 0], 3.0 / dp, rtol=1e-6)            # month 3 between 2 and 4
    np.testing.assert_allclose(o["AERT07"][[5, 7], 0, 0, 0] * dp[0], [5.0, 9.0], rtol=1e-6)      # dark: the lit neighbour
    np.testing.assert_allclose(o["AERT07"][[4, 6], 0, 0, 0] * dp[0], [(5.0 + e * 4.0) / (1.0 + e), 0.0], rtol=1e-6)
    with pytest.raises(ValueError, match="month 2"):
        BLD.read_cam_history(paths[:1] + paths[2:] + paths[1:2])
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics.cam6_bulk_aerosol_optics import aerosol_layer_optics
    w = np.full((1, 300_000), 0.5, np.float32)
    m = {"AERW02": w, "AERG02": w * np.float32(0.7), "AERF02": w * np.float32(0.5)}
    m["AERG02"][0, 0], m["AERF02"][0, 0], m["AERG02"][0, 1] = 0.5004, 0.5, -0.01     # g > 1, f = 1; g < 0 stays
    assert not np.isfinite(aerosol_layer_optics(w + 0.5, *(m[f"AER{k}02"] for k in "WGF"))[2]).all()
    BLD.bound_moments(m)
    assert (np.abs(m["AERG02"]) < w).all() and (m["AERF02"] < w).all() and m["AERG02"][0, 1] == np.float32(-0.01)
    assert np.isfinite(aerosol_layer_optics(w + 0.5, *(m[f"AER{k}02"] for k in "WGF"))).all()
    m["AERF02"][0, :10] = 0.6
    with pytest.raises(ValueError, match="too many"):
        BLD.bound_moments(m)

    def refused(v, change, match):
        with Dataset(paths[5], "a") as d:
            keep = np.array(d[v][:])
            d[v][:] = change(keep)
        with pytest.raises(ValueError, match=match):
            BLD.read_cam_history(paths)
        with Dataset(paths[5], "a") as d:
            d[v][:] = keep
    refused("lon", lambda x: x[::-1], "grid")
    refused("dst_c3_num", lambda x: np.ma.masked_equal(np.arange(x.size).reshape(x.shape), 0), "missing")
    refused("hybm", lambda x: np.ma.masked_equal(x, x[0]), "missing")
    refused("time_bnds", lambda x: x + 365.0, "1979")
    BLD.read_cam_history(paths)
    with Dataset(paths[5], "a") as d:
        d.renameVariable("LWGT", "other")
    with pytest.raises(ValueError, match="cam6_particle_output.patch"):
        BLD.read_cam_history(paths)


# ---------------------------------------------------------------- driver config and CLI
def test_cli_round_trip_and_driver_validation():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import registry_scheme_config
    from scripts.run.run_amip import build_arg_parser, build_config_from_args

    d = build_config_from_args(build_arg_parser().parse_args([]))
    assert d.hetfrz_aerosol_file is None and (d.morrison_hetfrz_T_width_K, d.morrison_hetfrz_rel_width) == (0.1, 0.01)
    cfg = build_config_from_args(build_arg_parser().parse_args([
        "--microphysics", "morrison", "--morrison-cirrus-nucleation", "cam6_liu_penner",
        "--morrison-cirrus-mixed-phase-standin", "cam6_hetfrz", "--hetfrz-aerosol-file", "h.npz",
        "--morrison-hetfrz-T-width-K", "0.2", "--morrison-hetfrz-rel-width", "0.03"]))
    assert (cfg.morrison_cirrus_mixed_phase_standin, cfg.hetfrz_aerosol_file) == ("cam6_hetfrz", "h.npz")
    leaf = registry_scheme_config(cfg)
    assert (leaf.cirrus_mixed_phase_standin, leaf.hetfrz_T_width_K, leaf.hetfrz_rel_width) == ("cam6_hetfrz", 0.2,
                                                                                               0.03)
    base = ExperimentConfig()._replace(microphysics="morrison", morrison_cirrus_nucleation="cam6_liu_penner")
    for bad, what in ((dict(morrison_cirrus_mixed_phase_standin="cam6_hetfrz"), "cam6_hetfrz"),
                      (dict(hetfrz_aerosol_file="h.npz"), "hetfrz_aerosol_file")):
        with pytest.raises(ValueError, match=what):
            base._replace(**bad).validate_strict()
    # CMIP6 CAM6 runs CNT freezing under modal activation: neither activation is required (unlike cam6_bulk)
    for act in ("cam6_bulk", "cam6_modal"):
        try:
            base._replace(morrison_cirrus_mixed_phase_standin="cam6_hetfrz", hetfrz_aerosol_file="h.npz",
                          morrison_prognostic_droplet_number=True, morrison_droplet_activation=act).validate_strict()
        except ValueError as e:
            assert "hetfrz" not in str(e) and "standin" not in str(e), (act, e)
