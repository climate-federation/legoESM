"""CAM-FV PPM (ppm2m, kord 4 and 7) flux-form vertical transport on the
hybrid lane: pass tests of results/legoesm/scm/ppm_remap_proposal.md
section 5 that run as unit tests.

Oracle: the unmodified CAM-FV map1_ppm (cam_cesm2_1_rel_60), run offline by
scripts/validate/oracle/cam_fv_ppm2m/make_fixture.py into
tests/grids/oracle_fixtures/cam_fv_ppm2m.npz (12 C1 columns, 12 RF02 states).
Winds: make_wind_fixture.py into cam_fv_ppm2m_wind.npz (columns of a CESM run).
"""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationConfig
from legoesm.grids.vertical import (
    compute_mass_flux_from_cumsum, dp_from_hybrid,
    make_cam6_l32_levels, ppm2m_profile, ppm_flux_tendency,
    ppm_swept_face_values, ppm_tv_lnp_start, ppm_tv_lnp_tendency,
    vertical_advection_hybrid_ppm,
    vertical_advection_tv_hybrid_ppm)

FIXTURE = pathlib.Path(__file__).with_name("oracle_fixtures") / "cam_fv_ppm2m.npz"
DEFAULT_SHARPNESS = MPASPrimitiveEquationConfig._field_defaults["vert_ppm_limiter_sharpness"]
HARD = math.inf


def _kind(name):
    return (1, 4) if name == "theta" else (0, 7)          # (iv, kord)


def _cases():
    d = np.load(FIXTURE)
    meta = json.loads(str(d["meta"]))
    out = []
    for j, c in enumerate(meta["columns"]):
        for nm in c["fields"]:
            out.append(dict(col=j, group=c["group"], name=nm, edges=d[f"col{j}_edges"],
                            F=d[f"col{j}_F"], q=d[f"col{j}_{nm}"],
                            sub=d[f"col{j}_{nm}_sub"], face=d[f"col{j}_{nm}_face"],
                            dt=float(d["dt"])))
    return out


CASES = _cases()


def _profile(c, sharpness):
    iv, kord = _kind(c["name"])
    dp = jnp.asarray(np.diff(c["edges"]))
    return tuple(np.asarray(x[0]) for x in ppm2m_profile(
        jnp.asarray(c["q"])[None], dp, iv=iv, kord=kord, sharpness=sharpness))


def _sub_means(al, ar, a6):
    """Means of each parabola over thirds of its layer (map1_ppm's formula)."""
    out = []
    for k in range(al.size):
        for pl, pr in ((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0)):
            out.append(al[k] + 0.5 * (a6[k] + ar[k] - al[k]) * (pr + pl)
                       - a6[k] / 3.0 * (pr * (pr + pl) + pl ** 2))
    return np.array(out)


def _face_check(c, sharpness):
    """Our swept-mass face values against CAM's remap to edges moved upstream
    by F dt (see make_fixture.py); faces with Courant >= 1e-3 only."""
    e, F, q, dt = c["edges"], c["F"], c["q"], c["dt"]
    dp = np.diff(e)
    al, ar, a6 = _profile(c, sharpness)
    face = np.asarray(ppm_swept_face_values(
        *(jnp.asarray(x)[None] for x in (al, ar, a6)), jnp.asarray(F), jnp.asarray(dp), dt))[0]
    G = np.cumsum(q * dp - c["face"] * (dp - dt * (F[1:] - F[:-1]))) / dt
    ok = np.abs(F[1:-1]) * dt / np.minimum(dp[:-1], dp[1:]) >= 1e-3
    return face[1:-1][ok], G[:-1][ok] / F[1:-1][ok]


def _gaps(c, sharpness):
    scale = np.max(np.abs(c["q"]))
    sub = np.max(np.abs(_sub_means(*_profile(c, sharpness)) - c["sub"])) / scale
    ours, cam = _face_check(c, sharpness)
    return sub, np.max(np.abs(ours - cam)) / scale


def _ids():
    return [f"{c['group']}{c['col']}-{c['name']}" for c in CASES]


# --------------------------------------------------------------- 1. oracle
@pytest.mark.parametrize("c", CASES, ids=_ids())
def test_hard_limit_parabolas_match_cam_fv_ppm2m(c):
    """sharpness = inf: CAM-FV's kord 4 / kord 7 parabolas to 1e-12 of the
    column maximum (proposal 5.1, reconstruction check)."""
    sub, _ = _gaps(c, HARD)
    assert sub <= 1e-12


@pytest.mark.parametrize("c", CASES, ids=_ids())
def test_hard_limit_face_values_match_cam_fv_swept_mass(c):
    """sharpness = inf: the flux-form face values equal CAM's remap of the same
    data over the swept masses, Courant up to 0.05, to 1e-6 relative
    (proposal 5.1, face-value check)."""
    _, face = _gaps(c, HARD)
    assert face <= 1e-6


# --------------------------------------- 1b. the temperature path (te_map)
COLS = sorted({c["col"] for c in CASES})


def _tv_case(j):
    d = np.load(FIXTURE)
    return dict(edges=d[f"col{j}_edges"], F=d[f"col{j}_F"], T=d[f"col{j}_T"],
                q_v=d[f"col{j}_q_v"], tv_star=d[f"col{j}_tv_star"],
                sub=d[f"col{j}_tv_star_sub"], face=d[f"col{j}_tv_star_face"],
                dt=float(d["dt"]))


@pytest.mark.parametrize("j", COLS)
def test_tv_star_is_te_map_pt_times_lagrangian_pkz(j):
    """The temperature the PPM path maps is te_map's: T_v times pkz of the
    Lagrangian edges over pkz of the Eulerian ones (the fixture computes it
    in NumPy, independently)."""
    c = _tv_case(j)
    tvs, _, _ = ppm_tv_lnp_start(jnp.asarray(c["T"]), jnp.asarray(c["q_v"]),
                                 jnp.asarray(c["edges"]), jnp.asarray(c["F"]), c["dt"])
    assert float(jnp.max(jnp.abs(tvs - c["tv_star"]))) <= 1e-14 * float(np.max(c["tv_star"]))


def _oracle_T_tendency(c, dq_v):
    """te_map's temperature step from the map1_ppm output: face fluxes in
    ln p recovered from the remap to upstream-moved edges, then the
    face-minus-cell increment and the division by 1 + zvir q_v of the vapour
    after its step, q_v + dt dq_v."""
    e, F, dt, tvs = c["edges"], c["F"], c["dt"], c["tv_star"]
    x, xt = np.log(e), np.log(e - F * dt)
    dx, dxt = np.diff(x), np.diff(xt)
    G = np.concatenate([[0.0], np.cumsum(tvs * dx - c["face"] * dxt)])   # w * face
    w = x - xt
    incr = -((G[1:] - G[:-1]) - tvs * (w[1:] - w[:-1])) / dx
    zvir = 1.0 / constants.epsilon - 1.0
    return ((tvs + incr) / (1.0 + zvir * (c["q_v"] + dt * dq_v)) - c["T"]) / dt, G, w


@pytest.mark.parametrize("j", COLS)
def test_hard_limit_T_path_parabolas_match_map1_ppm_on_log_pe(j):
    """kord 4, iv 1 parabolas of tv_star over ln pe equal map1_ppm's on log pe
    to 1e-12 of the column maximum."""
    c = _tv_case(j)
    dx = jnp.asarray(np.diff(np.log(c["edges"])))
    al, ar, a6 = (np.asarray(x[0]) for x in ppm2m_profile(
        jnp.asarray(c["tv_star"])[None], dx, iv=1, kord=4, sharpness=HARD))
    err = np.max(np.abs(_sub_means(al, ar, a6) - c["sub"])) / np.max(np.abs(c["tv_star"]))
    assert err <= 1e-12


@pytest.mark.parametrize("moist_step", [False, True])
@pytest.mark.parametrize("j", COLS)
def test_hard_limit_T_path_matches_map1_ppm_on_log_pe(j, moist_step):
    """The model's temperature path at the hard limit against te_map's remap
    of tv_star on log pe (map1_ppm, Courant up to 0.05): face values to 1e-6
    of the column maximum, the whole temperature tendency to 1e-6 of its
    maximum; with and without a vapour tendency in the T_v to T division."""
    c = _tv_case(j)
    dt = c["dt"]
    dq_v = (1e-7 * np.sin(np.arange(c["T"].size)) if moist_step
            else np.zeros(c["T"].shape))
    want, G, w = _oracle_T_tendency(c, dq_v)
    tvs, x, wj = ppm_tv_lnp_start(jnp.asarray(c["T"]), jnp.asarray(c["q_v"]),
                                  jnp.asarray(c["edges"]), jnp.asarray(c["F"]), dt)
    dx = jnp.diff(x)
    al, ar, a6 = ppm2m_profile(tvs[None], dx, iv=1, kord=4, sharpness=HARD)
    face = np.asarray(ppm_swept_face_values(al, ar, a6, wj, dx, 1.0))[0]
    ok = np.abs(w[1:-1]) / np.minimum(np.diff(np.log(c["edges"]))[:-1],
                                      np.diff(np.log(c["edges"]))[1:]) >= 1e-3
    err_face = np.max(np.abs(face[1:-1][ok] - G[1:-1][ok] / w[1:-1][ok])) / np.max(c["tv_star"])
    assert err_face <= 1e-6
    got = np.asarray(ppm_tv_lnp_tendency(
        jnp.asarray(c["T"]), jnp.asarray(c["q_v"]), jnp.asarray(dq_v),
        jnp.asarray(c["F"]), jnp.asarray(c["edges"]), dt, sharpness=HARD,
        flux_smoothing_width=0.0))
    assert np.max(np.abs(got - want)) <= 1e-6 * np.max(np.abs(want))


@pytest.mark.parametrize("j", COLS)
def test_hybrid_lane_T_path_matches_map1_ppm_on_log_pe(j):
    """The hybrid-lane entry the dycore calls (vertical_advection_tv_hybrid_ppm)
    against the same te_map oracle, on a pure-pressure coordinate whose
    edges are the fixture column's: fails if the lane's temperature path is
    the theta form."""
    from legoesm.grids.vertical import create_hybrid_coordinate
    c = _tv_case(j)
    km = c["T"].size
    # A_half in Pa with p_ref = 1, so the coordinate's edges are the
    # fixture's bit for bit (A / p_ref * p_ref is not)
    coord = create_hybrid_coordinate(km, jnp.asarray(c["edges"]), jnp.zeros(km + 1), 1.0)
    dq_v = 1e-7 * np.sin(np.arange(km))
    want, _, _ = _oracle_T_tendency(c, dq_v)
    got = np.asarray(vertical_advection_tv_hybrid_ppm(
        jnp.asarray(c["T"])[None], jnp.asarray(c["q_v"])[None], jnp.asarray(dq_v)[None],
        jnp.asarray(c["F"])[None], jnp.asarray([c["edges"][-1]]), coord, c["dt"],
        sharpness=HARD, flux_smoothing_width=0.0))[0]
    assert np.max(np.abs(got - want)) <= 1e-6 * np.max(np.abs(want))


def test_T_path_step_zero_is_the_limit_of_small_steps():
    """dt = 0 returns the derivative in the step length (method-of-lines
    limit), which a small finite step approaches.  At the default sharpness:
    at the hard limit a limiter branch (kmppm's flat-cell test) can flip
    between the two steps at the RF02 inversion."""
    c = _tv_case(COLS[-1])
    args = (jnp.asarray(c["T"]), jnp.asarray(c["q_v"]), jnp.zeros(c["T"].shape),
            jnp.asarray(c["F"]), jnp.asarray(c["edges"]))
    t0 = ppm_tv_lnp_tendency(*args, 0.0, sharpness=DEFAULT_SHARPNESS)
    t1 = ppm_tv_lnp_tendency(*args, 1e-3, sharpness=DEFAULT_SHARPNESS)
    assert bool(jnp.all(jnp.isfinite(t0)))
    assert float(jnp.max(jnp.abs(t0 - t1))) <= 1e-4 * float(jnp.max(jnp.abs(t0)))


# Measured mismatch to CAM-FV at the default sharpness 1e4, per fixture
# column and field: (parabola sub-layer means, face values), relative to the
# column maximum.  Re-measure when the smooth form or its default changes.
# The largest are columns inside the blend of the steepening's switch, where CAM's
# edge value jumps (rf02 col 14 theta: 0.10 K at the inversion).
GAPS_DEFAULT = [
    (3.2308315287e-13, 6.8580621509e-13),  # c1 col 0 theta
    (1.6050244218e-12, 2.2729308393e-12),  # c1 col 0 q_v
    (5.9566492759e-08, 3.9942375014e-08),  # c1 col 0 q_c
    (1.0033879499e-08, 8.1748476758e-09),  # c1 col 0 q_r
    (7.9575754352e-17, 5.3634058433e-14),  # c1 col 1 theta
    (1.2634720192e-13, 2.7976566773e-13),  # c1 col 1 q_v
    (5.3247683535e-08, 5.0309697522e-08),  # c1 col 1 q_c
    (1.2817264117e-08, 1.3323411390e-08),  # c1 col 1 q_r
    (7.9281944449e-17, 2.4577402779e-14),  # c1 col 2 theta
    (2.3783918957e-13, 4.8665916687e-13),  # c1 col 2 q_v
    (1.9253320787e-14, 3.8720567361e-14),  # c1 col 2 q_c
    (1.0804026749e-08, 8.6919993093e-09),  # c1 col 2 q_r
    (9.7318598600e-12, 2.3970493485e-12),  # c1 col 3 theta
    (8.9280587947e-13, 2.0054533588e-12),  # c1 col 3 q_v
    (2.8047736427e-07, 1.6353281464e-07),  # c1 col 3 q_c
    (8.1695631937e-16, 7.0024827375e-14),  # c1 col 3 q_r
    (1.1195790525e-13, 2.3557645088e-13),  # c1 col 4 theta
    (1.6887997212e-12, 3.9664912927e-12),  # c1 col 4 q_v
    (5.0552876362e-08, 3.3537181737e-08),  # c1 col 4 q_c
    (1.7403270328e-08, 1.2105548883e-08),  # c1 col 4 q_r
    (1.5963453445e-16, 1.0376244740e-14),  # c1 col 5 theta
    (4.3069994194e-13, 9.0493840281e-13),  # c1 col 5 q_v
    (2.0001243122e-07, 3.6263115748e-07),  # c1 col 5 q_c
    (1.3799538572e-15, 3.4038861810e-14),  # c1 col 5 q_r
    (4.5802306421e-13, 9.9106885582e-13),  # c1 col 6 theta
    (4.4146878640e-13, 3.8318386321e-13),  # c1 col 6 q_v
    (3.5786576196e-16, 9.3850296074e-14),  # c1 col 6 q_c
    (3.9313882329e-09, 3.5416454834e-09),  # c1 col 6 q_r
    (7.9311293740e-17, 1.7583313822e-13),  # c1 col 7 theta
    (2.8993981151e-08, 6.1759430688e-08),  # c1 col 7 q_v
    (1.4154510052e-15, 3.1611739117e-14),  # c1 col 7 q_c
    (1.4588308088e-16, 2.3885923110e-14),  # c1 col 7 q_r
    (1.5893416034e-16, 1.9151566321e-14),  # c1 col 8 theta
    (2.6572322392e-12, 5.7028848810e-12),  # c1 col 8 q_v
    (1.1869828739e-15, 3.2932180402e-13),  # c1 col 8 q_c
    (9.7103023266e-10, 1.3907434421e-09),  # c1 col 8 q_r
    (5.9109626545e-13, 1.2569365843e-12),  # c1 col 9 theta
    (1.9313581182e-12, 4.0109654737e-12),  # c1 col 9 q_v
    (1.5539086263e-07, 2.4444810072e-07),  # c1 col 9 q_c
    (7.7513502529e-09, 1.5085086863e-08),  # c1 col 9 q_r
    (1.1923058268e-10, 2.4738205487e-10),  # c1 col 10 theta
    (1.2698110127e-08, 2.5331921732e-08),  # c1 col 10 q_v
    (1.5512203019e-15, 4.4125166586e-13),  # c1 col 10 q_c
    (2.3647979766e-15, 3.4289570661e-14),  # c1 col 10 q_r
    (1.5723563313e-16, 1.0660575926e-13),  # c1 col 11 theta
    (2.1077057740e-12, 4.3363389648e-12),  # c1 col 11 q_v
    (2.3358071437e-15, 6.4113878841e-14),  # c1 col 11 q_c
    (2.0535206216e-15, 6.6611075163e-14),  # c1 col 11 q_r
    (2.0370033780e-10, 2.9945183305e-12),  # rf02 col 12 theta
    (5.4090768603e-14, 1.1895498781e-13),  # rf02 col 12 q_v
    (2.5205761258e-16, 3.0080462452e-13),  # rf02 col 12 q_c
    (1.6356493593e-12, 3.7182451009e-12),  # rf02 col 13 theta
    (7.1317105607e-16, 3.3340746871e-14),  # rf02 col 13 q_v
    (2.2073077968e-16, 3.3349024951e-13),  # rf02 col 13 q_c
    (1.5305937206e-04, 3.2020841751e-04),  # rf02 col 14 theta
    (2.4497675435e-13, 4.3590929004e-13),  # rf02 col 14 q_v
    (4.3282548019e-14, 2.2507962841e-13),  # rf02 col 14 q_c
    (1.4073306303e-10, 2.9661892252e-10),  # rf02 col 15 theta
    (1.6463524130e-13, 3.0224345265e-13),  # rf02 col 15 q_v
    (4.5630463607e-14, 6.8984468279e-13),  # rf02 col 15 q_c
    (1.6531779969e-08, 2.9749505151e-13),  # rf02 col 16 theta
    (5.5380382800e-13, 1.2266126367e-12),  # rf02 col 16 q_v
    (4.3552507975e-15, 1.3728139092e-12),  # rf02 col 16 q_c
    (2.9708768544e-08, 6.1554464197e-08),  # rf02 col 17 theta
    (5.5534468517e-13, 7.7832399057e-14),  # rf02 col 17 q_v
    (2.6866117557e-15, 2.2272636248e-13),  # rf02 col 17 q_c
    (2.0476452659e-08, 4.4955887666e-08),  # rf02 col 18 theta
    (5.5705462010e-13, 1.1059495175e-13),  # rf02 col 18 q_v
    (2.4353145877e-15, 2.1131176786e-13),  # rf02 col 18 q_c
    (1.0010431400e-07, 2.1676178682e-07),  # rf02 col 19 theta
    (5.5826288537e-13, 1.2133089345e-12),  # rf02 col 19 q_v
    (1.2855311955e-16, 1.9450086988e-13),  # rf02 col 19 q_c
    (6.8688788013e-08, 9.9014989872e-12),  # rf02 col 20 theta
    (5.5600600643e-13, 1.9983535974e-13),  # rf02 col 20 q_v
    (4.3556491852e-15, 4.3787085044e-13),  # rf02 col 20 q_c
    (4.0101557878e-10, 8.3250299871e-10),  # rf02 col 21 theta
    (5.5913337067e-13, 8.6992070107e-13),  # rf02 col 21 q_v
    (2.2942883191e-13, 7.2994122380e-13),  # rf02 col 21 q_c
    (5.5035051222e-10, 1.1455917178e-09),  # rf02 col 22 theta
    (5.5946141376e-13, 1.0326191425e-12),  # rf02 col 22 q_v
    (1.7771848880e-09, 3.0575366284e-09),  # rf02 col 22 q_c
    (6.3928845699e-10, 1.4220171229e-09),  # rf02 col 23 theta
    (2.4007063938e-13, 4.4290200998e-13),  # rf02 col 23 q_v
    (4.9207841313e-08, 8.5771818367e-08),  # rf02 col 23 q_c
]


def test_smooth_default_gap_is_the_recorded_one():
    """RULE 5: at the default sharpness, each case's mismatch to CAM-FV equals
    the stored measurement (1e-6 relative, 1e-12 absolute floor)."""
    assert DEFAULT_SHARPNESS == 1.0e4, "default moved: re-measure GAPS_DEFAULT"
    for c, (sub0, face0) in zip(CASES, GAPS_DEFAULT):
        sub, face = _gaps(c, DEFAULT_SHARPNESS)
        for got, ref in ((sub, sub0), (face, face0)):
            assert abs(got - ref) <= max(1e-6 * abs(ref), 1e-12), (c["col"], c["name"], got, ref)


def test_gradient_through_the_smooth_limiter():
    """RULE 5: finite second-order gradients at the default sharpness (check
    against finite differences), and the smooth switch is on the gradient
    path: the derivative differs from the hard limit's on the RF02 column
    whose inversion lies inside the blend of the steepening's switch."""
    c = next(x for x in CASES if x["col"] == 14 and x["name"] == "theta")
    dp, F, q = (jnp.asarray(x) for x in (np.diff(c["edges"]), c["F"], c["q"]))

    def tend(q, s):
        return 1e6 * jnp.sum(ppm_flux_tendency(q, F, dp, c["dt"], kord=4, iv=1, sharpness=s) ** 2)

    check_grads(lambda x: tend(x, DEFAULT_SHARPNESS), (q,), order=2, eps=1e-6, rtol=1e-4)
    g_s = jax.grad(tend)(q, DEFAULT_SHARPNESS)
    g_h = jax.grad(tend)(q, HARD)
    assert bool(jnp.all(jnp.isfinite(g_s))) and float(jnp.max(jnp.abs(g_s))) > 0
    assert float(jnp.max(jnp.abs(g_s - g_h))) > 1e-6 * float(jnp.max(jnp.abs(g_h)))


@pytest.mark.parametrize("iv,kord", [(1, 4), (0, 7)])
def test_small_extreme_next_to_the_ground_is_flat(iv, kord):
    """kmppm's ``dm == 0`` for a layer 0.17 % drier than its neighbours: the smooth
    decision sees the extreme although the blended slope there is not exactly zero."""
    q = jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.99, 7.0]) * 1e-3
    al, ar, a6 = (np.asarray(x[0]) for x in ppm2m_profile(
        q[None], jnp.full(8, 1000.0), iv=iv, kord=kord, sharpness=DEFAULT_SHARPNESS))
    np.testing.assert_allclose([al[6], ar[6]], 5.99e-3, rtol=1e-12)
    assert abs(a6[6]) < 1e-14


@pytest.mark.parametrize("iv,kord", [(1, 4), (0, 7)])
def test_gradient_where_two_neighbours_are_equal(iv, kord):
    """A uniform pair of layers next to the top and to the ground sits exactly between
    the limiter's flat and sloped cells: the derivative is that of a smooth function
    (central difference with a step far inside the blending width)."""
    dp, F = jnp.full(8, 1000.0), jnp.full(9, 0.1).at[0].set(0.0).at[-1].set(0.0)
    q = jnp.asarray([4.0, 3.0, 3.0, 2.0, 1.0, 2.0, 2.0, 3.0]) * 1e-3

    def f(x):
        return 1e7 * ppm_flux_tendency(q + 1e-3 * x, F, dp, 0.0, kord=kord, iv=iv,
                                       sharpness=DEFAULT_SHARPNESS)

    check_grads(f, (jnp.zeros(8),), order=1, modes=("fwd", "rev"), eps=1e-8, rtol=1e-4,
                atol=1e-6)


@pytest.mark.parametrize("sharpness", [1.7, 30.0])
@pytest.mark.parametrize("iv,kord,draw", [
    (1, 4, lambda r: 280.0 + r.integers(0, 4, (2000, 12))),
    (1, 4, lambda r: 1.0 * r.integers(-2, 3, (2000, 12))),
    (0, 7, lambda r: 1.0 * r.integers(0, 5, (2000, 12))),
    (-1, 4, lambda r: 1.0 * r.integers(-3, 4, (2000, 12)))])
def test_derivative_has_no_jump(iv, kord, draw, sharpness):
    """Columns of small integers put many of the limiter's comparisons exactly on
    their switch.  The derivative along a random direction is the same on both sides
    of the tie, also for a sharpness low enough to blend everywhere."""
    r = np.random.default_rng(3)
    q, v = jnp.asarray(draw(r)), jnp.asarray(r.normal(size=(2000, 12)))
    dp = jnp.asarray(np.where(r.random((2000, 1)) < 0.5, 1.0, r.integers(1, 4, (2000, 12))))
    q = q.at[jnp.abs(q).max(1) == 0.0, 0].set(1.0)

    @jax.jit
    @jax.vmap
    def slopes(q, v, dp):
        f = lambda x: jnp.stack([y[0] for y in ppm2m_profile(  # noqa: E731
            (q + x * v)[None], dp, iv=iv, kord=kord, sharpness=sharpness)])
        return jnp.stack([jax.jvp(f, (x,), (1.0,))[1] for x in (-1e-11, 0.0, 1e-11)])

    d = np.asarray(slopes(q, v, dp))
    assert np.isfinite(d).all()
    size = np.maximum(np.abs(d).max((1, 2, 3)), 1.0)
    assert (np.abs(d[:, 2] - d[:, 0]).max((1, 2)) / size).max() < 1e-3


def test_derivative_has_no_jump_at_the_default():
    """The steepening's switch on its tie: a linear profile that doubles its slope."""
    q, dp = jnp.asarray([1.0, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20]), jnp.ones(12)
    d = [jax.jvp(lambda x: ppm2m_profile(q.at[5].add(x)[None], dp, iv=1, kord=4,
                                         sharpness=DEFAULT_SHARPNESS)[0][0], (x,), (1.0,))[1]
         for x in (-1e-12, 1e-12)]
    np.testing.assert_allclose(d[0], d[1], rtol=0, atol=1e-4)


@pytest.mark.parametrize("sharpness", [HARD, DEFAULT_SHARPNESS, 1.7])
def test_a_uniform_wind_stays_uniform_however_weak(sharpness):
    """The outer edge of a wind is compared with zero, inside the blend for winds
    below 1e-3 m/s; the blend must not bend a uniform profile."""
    dp = jnp.asarray(np.linspace(300.0, 900.0, 8))
    for u in (2.0 ** -70, -3e-4, 1e-3, 1.0, -40.0):
        al, ar, a6 = (np.asarray(x[0]) / u for x in ppm2m_profile(
            jnp.full((1, 8), u), dp, iv=-1, kord=4, sharpness=sharpness))
        np.testing.assert_allclose(al, 1.0, rtol=0, atol=1e-13)
        np.testing.assert_allclose(ar, 1.0, rtol=0, atol=1e-13)
        np.testing.assert_allclose(a6, 0.0, atol=1e-12)


def test_no_division_by_zero_at_an_extreme_sharpness():
    """The steepening's denominator stays positive where every decision is a half."""
    big = 2.0 ** 63
    q = jnp.asarray([0.0, 0.0, -big, 0.0, 1.0, 0.0, big, 0.0, 0.0, 0.0, 0.0, 0.0])
    f = lambda x: jnp.stack([y[0] for y in ppm2m_profile(  # noqa: E731
        x[None], jnp.ones(12), iv=-1, kord=4, sharpness=2.0 ** -60)])
    assert bool(jnp.isfinite(f(q)).all()) and bool(jnp.isfinite(jax.jacrev(f)(q)).all())


@pytest.mark.parametrize("dtype, size", [(jnp.float64, 2.0 ** -250), (jnp.float32, 2.0 ** -30)])
def test_hard_limit_does_not_depend_on_the_size_of_the_field(dtype, size):
    """CAM's limiter compares, adds and divides by layer thicknesses only: the same
    column at 1e-76 (float32 1e-9) of its size gives the same parabolas bit for bit."""
    for c in CASES:
        iv, kord = _kind(c["name"])
        q, dp = jnp.asarray(c["q"], dtype), jnp.asarray(np.diff(c["edges"]), dtype)
        prof = lambda x: np.stack([np.asarray(y[0]) for y in ppm2m_profile(  # noqa: E731
            x[None], dp, iv=iv, kord=kord, sharpness=HARD)])  # noqa: B023
        q = jnp.where(jnp.abs(q) > 1e-12 * jnp.abs(q).max(), q, 0.0)      # no subnormals
        np.testing.assert_array_equal(prof(q * dtype(size)) / size, prof(q))


@pytest.mark.parametrize("dtype, decades", [(jnp.float64, 300.0), (jnp.float32, 37.0)])
@pytest.mark.parametrize("iv,kord", [(1, 4), (0, 7)])
def test_gradient_is_finite_for_vanishing_tracers(iv, kord, dtype, decades):
    """Rain falls to 1e-140 kg/kg away from the clouds in real states: the limiter's
    quotients do not overflow in the first or the second derivative."""
    r = np.random.default_rng(0)
    q = 10.0 ** -r.uniform(3.0, decades, (300, 32))
    q[::3] = np.sort(q[::3], axis=1)
    F = jnp.asarray(np.pad(r.normal(0.0, 0.3, 31), 1), dtype)
    dp = jnp.asarray(np.linspace(300.0, 900.0, 32), dtype)
    q[1::3] = np.repeat(q[1::3, ::4], 4, axis=1)                    # equal neighbours

    def tend(x):
        return ppm_flux_tendency(x, F, dp, 0.0, kord=kord, iv=iv, sharpness=DEFAULT_SHARPNESS)

    w = jnp.asarray(r.normal(size=32), dtype)
    for d in (jax.jacrev(tend), jax.hessian(lambda x: jnp.vdot(w, tend(x)))):
        g = jax.vmap(d)(jnp.asarray(q, dtype))
        assert g.dtype == dtype
        assert bool(jnp.isfinite(g).all()), int((~jnp.isfinite(g).all((1, 2))).sum())


@pytest.mark.parametrize("dtype, largest", [(jnp.float64, 1e-70), (jnp.float32, 1e-5)])
@pytest.mark.parametrize("iv,kord", [(1, 4), (0, 7)])
def test_limiter_has_no_jump_in_the_size_of_the_field(iv, kord, dtype, largest):
    """The same profile, ever smaller (steps of 1 %): its scaled parabolas stay the
    same, and change smoothly to the blended form below 1e-77 (float32 3e-10)."""
    size = largest * 0.99 ** np.arange(7000)
    shape = np.array([1.0, 2.0, 3.0, 4.0, 3.5, 6.0, 5.0, 7.0])
    prof = jax.vmap(lambda q: jnp.stack([x[0] for x in ppm2m_profile(
        q[None], jnp.ones(8, dtype), iv=iv, kord=kord, sharpness=DEFAULT_SHARPNESS)]))
    p = np.asarray(prof(jnp.asarray(size[:, None] * shape, dtype))) / size[:, None, None]
    assert np.abs(np.diff(p, axis=0)).max() < 0.1, np.abs(np.diff(p, axis=0)).max()
    # float32 rounding is 1 % of the blending width of the ties in this profile
    np.testing.assert_allclose(p[0], np.asarray(prof(jnp.asarray(shape[None], dtype)))[0],
                               rtol=0, atol=1e-2 if dtype == jnp.float32 else 1e-9)


@pytest.mark.parametrize("iv,kord", [(1, 4), (0, 7), (-1, 4)])
def test_smooth_form_has_no_jump(iv, kord):
    """CAM's limiter jumps along straight lines between profiles (positivity test,
    steepening, sign tests).  At the largest jump of twelve random lines the smooth
    default passes in small steps where the hard form takes the jump in one."""
    r, n = np.random.default_rng(11), 12
    draw = {1: lambda: 280.0 + r.normal(size=n), 0: lambda: r.exponential(size=n),
            -1: lambda: 10.0 * r.normal(size=n)}[iv]
    lines = [(draw(), draw(), r.uniform(0.5, 1.5, n)) for _ in range(12)]

    def steps(line, s, sharpness):
        a, b, dp = (jnp.asarray(x) for x in line)
        edges = jax.vmap(lambda t: jnp.stack([x[0] for x in ppm2m_profile(
            (a + t * (b - a))[None], dp, iv=iv, kord=kord, sharpness=sharpness)[:2]]))
        return np.abs(np.diff(np.asarray(edges(jnp.asarray(s))), axis=0)).max((1, 2))

    s = np.linspace(0.0, 1.0, 20001)
    jump, where, line = max((d.max(), int(d.argmax()), k) for k, d in enumerate(
        steps(x, s, HARD) for x in lines))
    zoom = np.linspace(s[where] - 1e-4, s[where + 1] + 1e-4, 40001)
    assert steps(lines[line], zoom, HARD).max() > 0.5 * jump
    assert steps(lines[line], zoom, DEFAULT_SHARPNESS).max() < 0.02 * jump


def test_gradient_through_the_temperature_path():
    """The heat path (T_v over ln p, kord 4) is differentiable at the default
    sharpness, in T and in the vapour."""
    coord, p_s, F, q = _l32(5, ncol=1)
    T = jnp.asarray(np.linspace(210.0, 295.0, coord.A_full.shape[0]))[None]
    dq = vertical_advection_hybrid_ppm(q, F, p_s, coord, 300.0, kord=7, iv=0,
                                       sharpness=DEFAULT_SHARPNESS)
    f = lambda x, qv: jnp.sum(vertical_advection_tv_hybrid_ppm(  # noqa: E731
        x, qv, dq, F, p_s, coord, 300.0, sharpness=DEFAULT_SHARPNESS) ** 2)
    check_grads(f, (T, q), order=1, eps=1e-7)


def test_temperature_path_refuses_a_zero_pressure_top():
    from legoesm.grids.vertical import create_hybrid_coordinate
    nlev = 8
    coord = create_hybrid_coordinate(nlev, jnp.zeros(nlev + 1),
                                     jnp.linspace(0.0, 1.0, nlev + 1), constants.p_ref)
    p_s = jnp.array([1.0e5])
    z = jnp.zeros((1, nlev))
    with pytest.raises(ValueError, match="model top above zero pressure"):
        vertical_advection_tv_hybrid_ppm(z + 250.0, z, z, jnp.zeros((1, nlev + 1)),
                                         p_s, coord, 300.0, sharpness=HARD)


@pytest.mark.parametrize("iv,kord", [(1, 4), (-1, 4), (0, 7)])
def test_gradient_where_the_vertical_motion_reverses(iv, kord):
    """RULE 5: between two plateaus the donors differ, so the hard choice of donor
    gives the tendency a kink where the mass flux crosses zero.  At the default width
    first and second derivatives match finite differences there; at width 0 the
    one-sided slopes are the two donors'."""
    q = jnp.asarray([1.0] * 5 + [2.0] * 5)
    dp = jnp.full(10, 1.0e3)
    rng = np.random.default_rng(1)
    w = jnp.asarray(rng.standard_normal(10))

    def f(x, width=1e-6):
        F = jnp.zeros(11).at[5].set(1e-6 * x)              # x in units of the width
        return 1e9 * jnp.sum(w * ppm_flux_tendency(
            q, F, dp, 0.0, kord=kord, iv=iv, sharpness=DEFAULT_SHARPNESS,
            flux_smoothing_width=width))

    for x in (0.0, 0.3):
        check_grads(f, (jnp.asarray(x),), order=2, eps=1e-4)
    slope = [float((f(s * 1e-3, 0.0) - f(0.0, 0.0)) / (s * 1e-3)) for s in (1.0, -1.0)]
    assert abs(slope[0] - slope[1]) > 0.1 * max(map(abs, slope))
    np.testing.assert_allclose(jax.grad(f)(0.0), 0.5 * sum(slope), rtol=1e-6)


def test_flux_width_changes_the_upwind_flux_by_at_most_half_the_width():
    """The KNOWN DIFFERENCE of the smooth donor choice: |F_smooth - F_hard| <=
    width / 2 per interface, times the difference of the two donors."""
    coord, p_s, F, q = _l32(2)
    dp = dp_from_hybrid(coord, p_s)
    al, ar, a6 = ppm2m_profile(q[None], dp, iv=0, kord=7, sharpness=HARD)
    hard, smooth = (ppm_swept_face_values(al, ar, a6, F, dp, 0.0, flux_smoothing_width=s)[0]
                    for s in (0.0, 1e-6))
    donors = jnp.abs(ar[0][..., :-1] - al[0][..., 1:])
    gap = jnp.abs(F * (smooth - hard))[..., 1:-1]
    assert bool(jnp.all(gap <= 0.5e-6 * donors * (1 + 1e-9) + 1e-22))
    assert float(jnp.max(gap)) > 0.0


def test_edge_values_are_exact_in_runge_kutta_and_swept_means_are_not():
    """A quadratic profile (which the parabolas hold exactly) in a constant mass
    flux, one SSP-RK3 step: with the edge values (step 0) the interior gives the
    exactly moved profile; means over the mass swept in the step add a F^2 dt^2,
    the change in time that the stages already carry."""
    km, h, F0, dt, a = 24, 1.0e3, 0.5, 300.0, 1.0e-9
    p = h * np.arange(km + 1)
    mean = lambda s: jnp.asarray(  # noqa: E731
        ((p[1:] - s) ** 3 - (p[:-1] - s) ** 3) * a / (3.0 * h))
    q0, dp = mean(-1.0e5), jnp.full(km, h)           # monotone: no limiter acts
    F = jnp.full(km + 1, F0).at[0].set(0.0).at[-1].set(0.0)

    def step(length):
        f = lambda q: ppm_flux_tendency(q, F, dp, length, kord=4, iv=1,  # noqa: E731
                                        sharpness=HARD, flux_smoothing_width=0.0)
        q1 = q0 + dt * f(q0)
        q2 = 0.75 * q0 + 0.25 * (q1 + dt * f(q1))
        return q0 / 3.0 + 2.0 / 3.0 * (q2 + dt * f(q2))

    inner, once = slice(9, -9), a * (F0 * dt) ** 2
    exact = mean(-1.0e5 + F0 * dt)
    assert float(jnp.max(jnp.abs(step(0.0) - exact)[inner])) < 1e-6 * once
    np.testing.assert_allclose((step(dt) - exact)[inner], once, rtol=1e-6)


# ------------------------------------------------- 2. constants, conservation
def _l32(seed, ncol=6):
    """CAM L32 columns with varying p_s and a continuity-built mass flux
    (as tests/unit/test_vertical_advection_hybrid_van_leer.py)."""
    rng = np.random.default_rng(seed)
    coord = make_cam6_l32_levels()
    nlev = coord.A_full.shape[0]
    p_s = jnp.asarray(1.0e5 + 3.0e3 * rng.standard_normal(ncol))
    div = jnp.asarray(1.0e-5 * rng.standard_normal((ncol, nlev)))
    cums = jnp.cumsum(div * dp_from_hybrid(coord, p_s), axis=-1)
    F = compute_mass_flux_from_cumsum(cums, cums[..., -1:], coord)
    q = jnp.asarray(1.0e-2 * np.exp(-0.5 * ((np.arange(nlev) - 24) / 3.0) ** 2)
                    * (1.0 + 0.3 * rng.random((ncol, nlev))))
    return coord, p_s, F, q


@pytest.mark.parametrize("sharpness", [HARD, DEFAULT_SHARPNESS])
@pytest.mark.parametrize("iv,kord", [(1, 4), (0, 7)])
def test_constant_field_stays_constant(iv, kord, sharpness):
    coord, p_s, F, _ = _l32(1)
    c = jnp.full((p_s.shape[0], coord.A_full.shape[0]), 7.3e-3)
    t = vertical_advection_hybrid_ppm(c, F, p_s, coord, 300.0, kord=kord, iv=iv,
                                      sharpness=sharpness)
    rate = float(jnp.max(jnp.abs(F))) * 7.3e-3 / float(jnp.min(dp_from_hybrid(coord, p_s)))
    assert float(jnp.max(jnp.abs(t))) <= 1e-14 * rate


@pytest.mark.parametrize("sharpness", [HARD, DEFAULT_SHARPNESS])
@pytest.mark.parametrize("iv,kord", [(1, 4), (0, 7)])
def test_column_mass_is_conserved(iv, kord, sharpness):
    """sum_k d(q dp)/dt = sum_k (dp dq/dt - q (F_{k+1/2} - F_{k-1/2})) = 0
    to 1e-14 of the interfacial exchange (proposal 5.3)."""
    coord, p_s, F, q = _l32(0)
    dp = dp_from_hybrid(coord, p_s)
    t = vertical_advection_hybrid_ppm(q, F, p_s, coord, 300.0, kord=kord, iv=iv,
                                      sharpness=sharpness)
    col = jnp.sum(dp * t - q * (F[..., 1:] - F[..., :-1]), axis=-1)
    scale = jnp.sum(jnp.abs(F[..., 1:-1] * jnp.diff(q, axis=-1)), axis=-1)
    assert float(jnp.max(jnp.abs(col) / scale)) <= 1e-14


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_kord7_column_stays_in_range_under_steady_transport(sign):
    """A non-negative, non-constant column under steady descent (ascent) for
    2000 forward steps at a face Courant number of 0.4 stays inside its
    starting range: the boundary layers' cubic and constraint are stable
    (the van Leer operator needed donor faces there)."""
    coord = make_cam6_l32_levels()
    nlev = coord.A_full.shape[0]
    p_s = jnp.array([1.0e5])
    dp = dp_from_hybrid(coord, p_s)
    q0 = jnp.asarray(1.13 + 0.86 * np.random.default_rng(3).random((1, nlev)))
    F = jnp.concatenate([jnp.zeros((1, 1)), jnp.full((1, nlev - 1), sign),
                         jnp.zeros((1, 1))], axis=-1)
    dt = 0.4 / float(jnp.max((jnp.abs(F[..., :-1]) + jnp.abs(F[..., 1:])) / dp))
    step = jax.jit(lambda x: x + dt * vertical_advection_hybrid_ppm(
        x, F, p_s, coord, dt, kord=7, iv=0, sharpness=HARD))
    q = q0
    for _ in range(2000):
        q = step(q)
    assert float(jnp.min(q)) >= float(jnp.min(q0)) - 1e-12
    assert float(jnp.max(q)) <= float(jnp.max(q0)) + 1e-12


# -------------------------------------------------------- 4. the MPAS lane
def _mpas_helpers():
    path = pathlib.Path(__file__).parents[1] / "unit" / "test_mpas_atmosphere.py"
    spec = importlib.util.spec_from_file_location("_mpas_atm_helpers_ppm", path)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    return h


def _mpas_state():
    from legoesm.core.field import Field
    h = _mpas_helpers()
    coord = make_cam6_l32_levels()
    nlev = coord.A_full.shape[0]
    mesh = h._make_mesh(level=2)
    state = h._add_perturbation_hydro(h._make_hydrostatic_state(mesh, nlev), mesh, nlev)
    qv = jnp.asarray(np.linspace(1e-6, 1.5e-2, nlev)[None, :].repeat(mesh.nCells, 0))
    tr = {"q_v": Field(data=qv, name="q_v", dims=("nCells", "nlev"), units="kg/kg")}
    return mesh, coord, state._replace(tracers=tr)


def test_mpas_lane_runs_ppm_for_tracers(monkeypatch):
    """Names the symbol the MPAS hybrid lane calls under scheme 'ppm': q_v
    with kord 7, iv 0.  Fails if the lane goes back to the van Leer
    operator.  (Temperature: next test.)"""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pe
    from legoesm.grids import vertical as vt
    mesh, coord, state = _mpas_state()
    calls = []
    real = vt.vertical_advection_hybrid_ppm

    def spy(*a, **k):
        calls.append((k["kord"], k["iv"]))
        return real(*a, **k)

    monkeypatch.setattr(pe, "vertical_advection_hybrid_ppm", spy)
    monkeypatch.setattr(vt, "vertical_advection_hybrid_ppm", spy)
    cfg = pe.MPASPrimitiveEquationConfig(
        nu_del2=1.0e5, vert_advection_scheme="ppm")
    out = pe.mpas_legacy_pe_tendencies(state, mesh, coord, cfg, dt=300.0)
    assert (7, 0) in calls
    assert np.all(np.isfinite(np.asarray(out.tracer_tendencies["q_v"].data)))
    assert np.all(np.isfinite(np.asarray(out.dT_dt.data)))


def test_mpas_lane_temperature_is_the_te_map_path():
    """Under 'ppm' the lane's vertical temperature term (F part of advection
    plus adiabatic term) is exactly the T_v over ln p path that the oracle
    tests pin to map1_ppm, with the vapour's own kord 7 tendency; it fails
    with the theta form restored."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pe
    mesh, coord, state = _mpas_state()
    s = DEFAULT_SHARPNESS
    _, terms = pe.mpas_legacy_pe_tendencies(
        state, mesh, coord, pe.MPASPrimitiveEquationConfig(
            nu_del2=1.0e5, vert_advection_scheme="ppm"), dt=300.0,
        return_thermo_terms=True)
    # the same mass flux the lane builds (continuity of the flux-form div)
    p_s = state.p_s.data
    qv = state.tracers["q_v"].data
    _, terms_sb = pe.mpas_legacy_pe_tendencies(
        state, mesh, coord, pe.MPASPrimitiveEquationConfig(
            nu_del2=1.0e5, vert_advection_scheme="sb"), dt=300.0,
        return_thermo_terms=True)
    F = terms.sigma_dot * jnp.maximum(p_s[:, None], 1.0)
    dqv = vertical_advection_hybrid_ppm(qv, F, p_s, coord, 0.0, kord=7, iv=0, sharpness=s)
    want = vertical_advection_tv_hybrid_ppm(state.T.data, qv, dqv, F, p_s, coord, 0.0,
                                            sharpness=s)
    scale = float(jnp.max(jnp.abs(want)))
    assert float(jnp.max(jnp.abs(terms.vert_adv - want))) <= 1e-12 * scale
    assert float(jnp.max(jnp.abs(terms_sb.vert_adv - want))) > 1e-6 * scale


def test_mpas_lane_ppm_differs_from_sb_only_where_wired():
    """The flag changes the heat and tracer vertical transport and nothing
    else: the momentum and surface pressure tendencies are identical."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pe
    mesh, coord, state = _mpas_state()
    outs = {s: pe.mpas_legacy_pe_tendencies(
        state, mesh, coord, pe.MPASPrimitiveEquationConfig(
            nu_del2=1.0e5, vert_advection_scheme=s), dt=300.0) for s in ("sb", "ppm")}
    a, b = outs["sb"], outs["ppm"]
    assert bool(jnp.array_equal(a.du_dt.data, b.du_dt.data))
    assert bool(jnp.array_equal(a.dp_s_dt.data, b.dp_s_dt.data))
    assert not bool(jnp.array_equal(a.dT_dt.data, b.dT_dt.data))
    assert not bool(jnp.array_equal(a.tracer_tendencies["q_v"].data,
                                    b.tracer_tendencies["q_v"].data))


def test_ppm_is_refused_on_the_sigma_lane():
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pe
    from legoesm.grids.vertical import create_sigma_coordinate
    h = _mpas_helpers()
    mesh = h._make_mesh(level=2)
    state = h._make_hydrostatic_state(mesh, 8)
    sigma = create_sigma_coordinate(8)
    with pytest.raises(ValueError, match="HYBRID lane only"):
        pe.mpas_legacy_pe_tendencies(
            state, mesh, sigma, pe.MPASPrimitiveEquationConfig(vert_advection_scheme="ppm"))


@pytest.mark.parametrize("bad", [dict(kord=5), dict(iv=2), dict(sharpness=0.0)])
def test_unported_options_raise(bad):
    kw = dict(kord=7, iv=0, sharpness=HARD) | bad
    with pytest.raises(ValueError):
        ppm2m_profile(jnp.ones((1, 1, 8)), jnp.ones((1, 8)), **kw)


def test_tv_path_runs_with_a_traced_coordinate():
    import jax
    coord = make_cam6_l32_levels()
    km = coord.A_full.shape[0]
    T = jnp.full((2, km), 250.0)
    q = jnp.zeros((2, km))
    F = jnp.zeros((2, km + 1))
    p_s = jnp.full((2,), 1.0e5)
    f = jax.jit(lambda c: vertical_advection_tv_hybrid_ppm(
        T, q, q, F, p_s, c, 300.0, sharpness=DEFAULT_SHARPNESS))
    assert np.all(np.isfinite(np.asarray(f(coord))))


def _shared(state, mesh, coord, dt=300.0, **kw):
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pe
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_tendencies
    form = kw.pop("form", "as83")
    return mpas_pe_tendencies(state, mesh, coord, pe.MPASPrimitiveEquationConfig(
        nu_del2=1.0e5, **kw), vertical_form=form, dt=dt)


def _moving_state():
    """:func:`_mpas_state` with a divergent wind, so the vertical mass flux is not zero."""
    mesh, coord, state = _mpas_state()
    u = np.asarray(state.u.data)
    kick = 10.0 * np.sin(3.0 * np.asarray(mesh.lonEdge))[:, None] * np.cos(np.linspace(0, 6, u.shape[1]))
    return mesh, coord, state._replace(u=state.u.replace(data=jnp.asarray(u + kick)))


@pytest.mark.parametrize("form", ["as83", "as83_logmean"])
def test_shared_core_ppm_replaces_only_the_vertical_transport(form):
    """as83 + 'ppm': temperature changes by exactly pi * (PPM - centred) theta
    transport, winds and surface pressure not at all, and water runs the same
    PPM as under tracer_vertical_scheme='ppm' alone.  Column theta mass and
    column water are unchanged."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_operators
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pe
    from legoesm.grids import vertical as vt
    mesh, coord, state = _moving_state()
    sb, q_only, both = (_shared(state, mesh, coord, form=form, **k) for k in (
        {}, {"tracer_vertical_scheme": "ppm"}, {"vert_advection_scheme": "ppm"}))
    for f in ("du_dt", "dp_s_dt"):
        for t in (q_only, both):
            np.testing.assert_array_equal(getattr(t, f).data, getattr(sb, f).data)
    np.testing.assert_array_equal(q_only.dT_dt.data, sb.dT_dt.data)
    qv = [np.asarray(t.tracer_tendencies["q_v"].data) for t in (sb, q_only, both)]
    np.testing.assert_array_equal(qv[1], qv[2])
    assert np.abs(qv[1] - qv[0]).max() > 1e-3 * np.abs(qv[0]).max()
    ps, T = state.p_s.data, state.T.data
    gops = mpas_pe_operators(mesh, pe.MPASPrimitiveEquationConfig(), None, 300.0,
                             vertical_form=form)
    dp = vt.dp_from_hybrid(coord, ps)
    cum = jnp.cumsum(gops.grid_ops.divergence(gops.to_face(dp)[0] * state.u.data), axis=-1)
    F = vt.compute_mass_flux_from_cumsum(cum, cum[..., -1:], coord)
    assert np.abs(np.asarray(F)).max() > 1e-3
    P, pi, _ = vt.as83_layer_exner(coord, ps)
    th = T / pi
    d_th = (vt.vertical_advection_hybrid_ppm(th, F, ps, coord, 0.0, kord=4, iv=1,
                                             sharpness=DEFAULT_SHARPNESS)
            - vt.as83_vertical_theta_flux(th, vt.as83_interface_theta(th, P, pi), F) / dp)
    got = np.asarray(both.dT_dt.data - sb.dT_dt.data)
    want = np.asarray(pi * d_th)
    assert np.abs(want).max() > 1e-7
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * np.abs(want).max()
                               + 1e-14 * np.abs(np.asarray(sb.dT_dt.data)).max())
    scale = np.abs(np.asarray(dp * d_th)).sum(-1).max()
    assert np.abs(np.asarray(dp * d_th).sum(-1)).max() < 1e-12 * scale
    w = np.asarray(dp) * (qv[1] - qv[0])
    assert np.abs(w.sum(-1)).max() < 1e-12 * np.abs(w).sum(-1).max()


def test_shared_core_ppm_gradient_matches_finite_difference():
    import jax
    mesh, coord, state = _moving_state()
    rng = np.random.default_rng(3)
    dT = jnp.asarray(rng.standard_normal(state.T.data.shape))
    dq = 1e-4 * jnp.asarray(rng.standard_normal(state.T.data.shape))
    w = jnp.asarray(rng.standard_normal(state.T.data.shape))

    def f(e):
        q = state.tracers["q_v"]
        s = state._replace(T=state.T.replace(data=state.T.data + e * dT),
                           tracers={"q_v": q.replace(data=q.data + e * dq)})
        t = _shared(s, mesh, coord, vert_advection_scheme="ppm")
        return 1e5 * jnp.sum(w * t.dT_dt.data) + 1e8 * jnp.sum(w * t.tracer_tendencies["q_v"].data)

    g = float(jax.grad(f)(0.0))
    h = 1e-6
    fd = float((f(h) - f(-h)) / (2 * h))
    assert np.isfinite(g) and abs(g) > 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-5)


def test_shared_core_ppm_refusals():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    from legoesm.grids.vertical import create_sigma_coordinate
    mesh, coord, state = _mpas_state()
    with pytest.raises(ValueError, match="silently inert"):
        _shared(state, mesh, coord, form="sb81_theta", vert_advection_scheme="ppm")
    with pytest.raises(ValueError, match="requires energy_fixer=True"):
        MPASPrimitiveEquationModel(mesh, coord, MPASPrimitiveEquationConfig(
            vertical_form="as83", vert_advection_scheme="ppm"))
    sigma = create_sigma_coordinate(coord.A_full.shape[0])
    with pytest.raises(ValueError, match="hybrid-only"):
        _shared(state, mesh, sigma, form="sb81_theta", tracer_vertical_scheme="ppm")


# ------------------------------------------------------- winds (kord 4, iv -1)
def _wind_cases():
    d = np.load(FIXTURE.with_name("cam_fv_ppm2m_wind.npz"))
    return [dict(c, dt=float(d["dt"]),
                 **{k: d[f"case{j}_{k}"] for k in ("edges", "F", "q", "sub", "day")})
            for j, c in enumerate(json.loads(str(d["meta"]))["cases"])]


def _wind_parabola_gap(c, sharpness, iv=-1):
    prof = ppm2m_profile(jnp.asarray(c["q"])[None], jnp.asarray(np.diff(c["edges"])),
                         iv=iv, kord=4, sharpness=sharpness)
    gap = _sub_means(*(np.asarray(x[0]) for x in prof)) - c["sub"]
    return np.max(np.abs(gap)) / np.max(np.abs(c["q"]))


def _wind_day_gap(c, tend):
    """rms distance to CAM-FV after one day of steady vertical motion, as a share
    of the rms change CAM-FV makes: SSP-RK54 at 112.5 s against te_map's cycle
    (the layers move for 900 s, then map1_ppm maps them back)."""
    from legoesm.timestepping.ssp_rk54 import ssp_rk54_step_scan
    F, dp, dt = jnp.asarray(c["F"]), jnp.asarray(np.diff(c["edges"])), 112.5
    q, _ = jax.lax.scan(lambda q, _: (ssp_rk54_step_scan(q, lambda x: tend(x, F, dp), dt), None),
                        jnp.asarray(c["q"]), None, length=768)
    return float(np.sqrt(np.mean((np.asarray(q) - c["day"]) ** 2)
                         / np.mean((c["day"] - c["q"]) ** 2)))


def _wind_ppm(q, F, dp):
    return ppm_flux_tendency(q, F, dp, 0.0, kord=4, iv=-1, sharpness=DEFAULT_SHARPNESS)


def _wind_centred(q, F, dp):
    face = jnp.pad(0.5 * (q[1:] + q[:-1]), (1, 1))
    return (-(F[1:] * face[1:] - F[:-1] * face[:-1]) + q * (F[1:] - F[:-1])) / dp


# Measured at the default sharpness 1e4, per case: (parabola gap relative to the
# column maximum, distance to CAM-FV after one day as a share of its change).
WIND_GAPS_DEFAULT = [
    (2.1175091586e-11, 2.4351133022e-03),  # column 0 U, 32 levels
    (3.3150124281e-10, 5.2770214884e-03),  # column 0 V, 32 levels
    (1.7729506618e-12, 9.1930188125e-03),  # column 16 U, 32 levels
    (1.8999159880e-10, 5.0080783402e-03),  # column 16 V, 32 levels
    (8.7479224602e-11, 3.1869580407e-03),  # column 32 U, 32 levels
    (3.1114625208e-10, 5.9910333799e-03),  # column 32 V, 32 levels
    (1.0539059179e-11, 1.6856671807e-03),  # column 48 U, 32 levels
    (7.0079003201e-10, 1.9869078120e-03),  # column 48 V, 32 levels
    (9.9685910733e-11, 2.9017891257e-03),  # column 64 U, 32 levels
    (3.2324553084e-10, 6.3984621517e-03),  # column 64 V, 32 levels
    (2.0933833263e-10, 3.6647865356e-03),  # column 80 U, 32 levels
    (2.2094824229e-10, 2.0285753530e-03),  # column 80 V, 32 levels
    (2.9456567140e-11, 7.5965797347e-03),  # column 96 U, 32 levels
    (3.2359769003e-11, 1.7918156200e-02),  # column 96 V, 32 levels
    (3.0033655791e-11, 1.7397491545e-02),  # column 112 U, 32 levels
    (2.1617505754e-10, 2.1726131103e-02),  # column 112 V, 32 levels
    (2.1175091586e-11, 2.3910896872e-03),  # column 0 U, 40 levels
]


def test_wind_parabolas_match_cam_fv():
    """sharpness = inf: CAM-FV's wind parabolas to 1e-12 of the column maximum, on
    32 levels and on 40 (first-order top edge); the rules for the top and the
    bottom edge both bind in the fixture, where iv = 1 misses it."""
    cases = _wind_cases()
    assert {c["levels"] for c in cases} == {32, 40}
    assert sum(c["top_rule"] for c in cases) > 9 and sum(c["bottom_rule"] for c in cases) > 3
    for c in cases:
        assert _wind_parabola_gap(c, HARD) <= 1e-12, (c["column"], c["wind"])
        if c["top_rule"] or c["bottom_rule"]:
            assert _wind_parabola_gap(c, HARD, iv=1) > 1e-9


def test_wind_default_gaps_are_the_recorded_ones():
    """RULE 5 and the flux form's KNOWN DIFFERENCE: per case, the smooth limiter's
    mismatch and the distance to CAM-FV after one day.  The centred form ends far
    from CAM-FV."""
    cases = _wind_cases()
    assert len(cases) == len(WIND_GAPS_DEFAULT)
    for c, (par0, day0) in zip(cases, WIND_GAPS_DEFAULT):
        par, day = _wind_parabola_gap(c, DEFAULT_SHARPNESS), _wind_day_gap(c, _wind_ppm)
        assert abs(par - par0) <= max(1e-6 * par0, 1e-12), (c["column"], c["wind"], par, par0)
        assert abs(day - day0) <= 1e-6 * day0, (c["column"], c["wind"], day, day0)
        assert _wind_day_gap(c, _wind_centred) > 5.0 * day


def test_gradient_through_the_wind_limiter():
    """RULE 5: second-order gradients at the default sharpness match finite
    differences, through zero-crossing winds."""
    c = next(x for x in _wind_cases() if x["top_rule"] and x["bottom_rule"] and x["levels"] == 32)
    assert c["q"].min() < 0.0 < c["q"].max()
    F, dp = jnp.asarray(c["F"]), jnp.asarray(np.diff(c["edges"]))
    f = lambda q: 1e6 * jnp.sum(_wind_ppm(q, F, dp) ** 2)  # noqa: E731
    q = jnp.asarray(c["q"])
    check_grads(f, (q,), order=2, eps=1e-6)
    g = jax.grad(f)(q)
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.max(jnp.abs(g))) > 0


@pytest.mark.parametrize("k", [0, -1], ids=["top", "bottom"])
def test_gradient_where_an_outer_wind_crosses_zero(k):
    """RULE 5: the outer edge value is held between 0 and the layer mean, a kink where
    that mean crosses zero.  The comparisons with zero carry a width (4e-4 m/s at the
    default), so derivatives through the crossing match finite differences; the hard
    limit has two slopes there."""
    dp = jnp.full(10, 1.0e3)

    def f(x, s=DEFAULT_SHARPNESS):                    # x in 1e-4 m/s
        u = jnp.full(10, -1.0).at[k].set(1e-4 * x)
        al, ar, _ = ppm2m_profile(u[None], dp, iv=-1, kord=4, sharpness=s)
        return 1e4 * (al[0, 0] if k == 0 else ar[0, -1])

    for x in (0.0, 0.7):
        check_grads(f, (jnp.asarray(x),), order=2, eps=1e-3)
    slope = [float((f(s * 1e-3, HARD) - f(0.0, HARD)) / (s * 1e-3)) for s in (1.0, -1.0)]
    assert abs(slope[0] - slope[1]) > 0.5, slope


@pytest.mark.parametrize("form", ["as83", "as83_logmean"])
def test_shared_core_wind_ppm_replaces_only_the_wind_transport(form):
    """wind_vertical_scheme='ppm': of all terms of the core only the vertical
    transport of the wind changes, into the parabolas on the core's own face
    mass flux.  Column momentum stays that of the centred form to round-off, and
    a wind without vertical shear keeps a zero tendency."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as pg
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig)
    from legoesm.grids import vertical as vt
    mesh, coord, state = _moving_state()
    u, ps = state.u.data, state.p_s.data

    def run(scheme):
        ops = pg.mpas_pe_operators(mesh, MPASPrimitiveEquationConfig(
            nu_del2=1.0e5, wind_vertical_scheme=scheme), state.tracers, 300.0,
            vertical_form=form)
        return ops, pg.primitive_equation_tendencies(
            state.T.data, (u,), ps, state.phis.data, coord, ops, tracers=state.tracers)

    ops, ((du0,), dT0, dps0, tr0, c0) = run("form")
    ppm, ((du1,), dT1, dps1, tr1, c1) = run("ppm")
    np.testing.assert_array_equal(dT1, dT0)
    np.testing.assert_array_equal(dps1, dps0)
    np.testing.assert_array_equal(tr1["q_v"].data, tr0["q_v"].data)
    F, pf = ops.to_face(c0["vert_vel"])[0], ops.to_face(ps[:, None])[0][:, 0]
    want = vt.vertical_advection_hybrid_ppm(u, F, pf, coord, 0.0, kord=4, iv=-1,
                                            sharpness=DEFAULT_SHARPNESS)
    np.testing.assert_array_equal(c1["terms"]["vert_mom"][0], want)
    old = vt.vertical_advection_hybrid_sb(u, F, pf, coord)
    np.testing.assert_array_equal(c0["terms"]["vert_mom"][0], old)
    d = np.asarray(want - old)
    assert np.abs(d).max() > 1e-3 * np.abs(np.asarray(old)).max() > 0.0
    np.testing.assert_allclose(np.asarray(du1 - du0), d, rtol=0,
                               atol=1e-13 * np.abs(np.asarray(du0)).max())
    m = np.asarray(c0["dp_face"][0]) * d
    assert np.abs(m.sum(-1)).max() < 1e-12 * np.abs(m).sum(-1).max()
    flat = ppm.vertical_wind(jnp.broadcast_to(u[:, :1], u.shape), F, pf, coord)
    assert np.abs(np.asarray(flat)).max() < 1e-12 * np.abs(d).max()


def test_shared_core_wind_ppm_refusals():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    from legoesm.grids.vertical import create_sigma_coordinate
    mesh, coord, state = _mpas_state()
    sigma = create_sigma_coordinate(coord.A_full.shape[0])
    for match, grid, kw in (
            ("hybrid-only", sigma, dict(form="sb81_theta")),
            ("silently inert", coord, dict(form="legacy")),
            ("unknown wind_vertical_scheme", coord, dict(wind_vertical_scheme="typo"))):
        with pytest.raises(ValueError, match=match):
            _shared(state, mesh, grid, **{"wind_vertical_scheme": "ppm", **kw})
    with pytest.raises(ValueError, match="requires energy_fixer=True"):
        MPASPrimitiveEquationModel(mesh, coord, MPASPrimitiveEquationConfig(
            vertical_form="as83", wind_vertical_scheme="ppm"))
