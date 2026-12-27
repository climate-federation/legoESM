"""``compute_sam_oceflx_fluxes(variant="cice")`` against the COMPILED sea-ice flux
routine of CESM2: CICE 5 ``ice_atmo.F90::atmo_boundary_layer``
(CESM_CICE5 cice5_cesm2_1_1_20231220), unmodified, with the settings of the
CESM2.1 reference run.  1009 synthetic polar states: weak and strong winds, air
25 K colder to 15 K warmer than the skin, deposition, the cold-air outbreak, the
wind floor and the |hol| <= 10 clamp.  Regenerate with
``scripts/validate/oracle/cice_atmo_boundary_layer/{build.sh,make_fixture.py}``.
"""
from __future__ import annotations

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.core.bulk_flux import CICE_NEUTRAL_WIDTH, compute_sam_oceflx_fluxes  # noqa: E402
from legoesm.thermo import saturation_specific_humidity_ice  # noqa: E402
from scripts.validate.oracle.cice_atmo_boundary_layer.make_fixture import HARD, ours  # noqa: E402

_DIR = Path(__file__).parent / "oracle_fixtures"


@pytest.fixture(scope="module")
def d():
    z = np.load(_DIR / "cice_atmo_boundary_layer.npz")
    return {k: z[k] for k in z.files}


def test_fixture_reaches_every_branch(d):
    dt, w = d["in_potT"] - d["in_Tskin"], np.hypot(d["in_uatm"], d["in_vatm"])
    assert (dt < -10.0).sum() > 100 and (dt > 0.0).sum() > 100
    assert (w < 0.5).sum() > 10 and ((w < 0.5) & (dt < -10.0)).sum() >= 1
    assert (d["oracle_lat"] > 0.0).sum() > 50   # deposition: heat down


def test_matches_the_compiled_routine_at_the_hard_limit(d):
    for k, a in ours(d, **HARD).items():
        b = d[f"oracle_{k}"]
        np.testing.assert_array_equal(a[b == 0.0], 0.0, err_msg=k)
        nz = b != 0.0
        assert (np.abs(a[nz] - b[nz]) / np.abs(b[nz])).max() <= 1e-12, k


def test_default_gap_per_state(d):
    """KNOWN DIFFERENCE of the smooth defaults, pinned state by state."""
    stored = np.load(_DIR / "cice_atmo_default_gap.npz")
    soft, hard = ours(d), ours(d, **HARD)
    assert sorted(soft) == sorted(stored.files)
    for k in soft:
        np.testing.assert_allclose(soft[k] - hard[k], stored[k], rtol=1e-6, atol=1e-12, err_msg=k)
    cap, join = ours(d, neutral_width=0.0), ours(d, zeta_cap_width=0.0)
    n_cap, n_join = (int((x["sen"] != hard["sen"]).sum()) for x in (cap, join))
    assert n_cap > 0 and n_join > 0      # both switches are exercised


def _loss(d, i):
    x = {k: jnp.asarray(v[i:i + 1]) for k, v in d.items() if k.startswith(("in_", "oracle_"))}

    def f(ts, u, q):
        out = compute_sam_oceflx_fluxes(
            u, x["in_vatm"], x["in_potT"], q, ts, x["oracle_ssq"], x["in_rhoa"],
            z_bot=x["in_zlvl"], variant="cice")
        return jnp.sum(100.0 * out[0] + out[2] + out[3])
    return f, (x["in_Tskin"], x["in_uatm"], x["in_Qa"])


@pytest.mark.parametrize("state", ["neutral_zero", "cap_stable", "deposition", "outbreak_strong"])
def test_gradients_match_finite_differences_at_the_defaults(d, state):
    f, x = _loss(d, int(np.where(d["labels"] == state)[0][0]))
    check_grads(f, x, order=2, modes=("fwd", "rev"), eps=1e-6, rtol=1e-3)
    assert all(float(jnp.abs(g[0])) > 0.0 for g in jax.grad(f, argnums=(0, 1, 2))(*x))


def test_neutral_blend_is_continuous_and_the_source_is_not(d):
    f = lambda dt, w: ours({k: v[:1] if k.startswith(("in_", "oracle_")) else v for k, v in {  # noqa: E731
        **d, "in_uatm": np.array([5.0]), "in_vatm": np.array([0.0]), "in_Tskin": np.array([260.0]),
        "in_potT": np.array([260.0 + dt]), "in_Qa": np.array([1.2e-3]), "oracle_ssq": np.array([1.2e-3]),
        "in_rhoa": np.array([1.3]), "in_zlvl": np.array([60.0])}.items()}, neutral_width=w)["strx"][0]
    assert abs(f(1e-9, CICE_NEUTRAL_WIDTH) - f(-1e-9, CICE_NEUTRAL_WIDTH)) < 1e-9
    assert abs(f(1e-9, 0.0) - f(-1e-9, 0.0)) > 1e-5


def test_gradients_finite_on_every_state_and_jit_agrees(d):
    J = {k: jnp.asarray(v) for k, v in d.items() if k.startswith(("in_", "oracle_"))}

    def fluxes(u, th, q, ts):
        return compute_sam_oceflx_fluxes(u, J["in_vatm"], th, q, ts, J["oracle_ssq"], J["in_rhoa"],
                                         z_bot=J["in_zlvl"], variant="cice")
    x = (J["in_uatm"], J["in_potT"], J["in_Qa"], J["in_Tskin"])
    for g in jax.grad(lambda *a: sum(jnp.sum(o) for o in fluxes(*a)), argnums=(0, 1, 2, 3))(*x):
        assert np.isfinite(np.asarray(g)).all()
    for a, b in zip(fluxes(*x), jax.jit(fluxes)(*x)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-14)


def test_our_saturation_over_ice_against_the_source_fit(d):
    """KNOWN DIFFERENCE: the ice tile uses the model's saturation over ice, not
    CICE's exponential over the AIR's density; both agree within 1.5 % where air
    and skin differ by less than 2 K."""
    near = np.abs(d["in_potT"] - d["in_Tskin"]) < 2.0
    q = np.asarray(saturation_specific_humidity_ice(jnp.asarray(d["in_Tskin"]), jnp.asarray(d["in_p"])))
    r = (q / d["oracle_ssq"] - 1.0)[near]
    assert near.sum() > 100 and np.abs(r).max() < 0.015


def test_refusals(d):
    f = lambda **k: compute_sam_oceflx_fluxes(*(jnp.ones(1),) * 7, z_bot=10.0, **k)  # noqa: E731
    with pytest.raises(ValueError, match="2 m temperature"):
        f(variant="cice", return_2m=True)
    with pytest.raises(ValueError, match="conductances"):
        f(variant="cice", return_exchange=True)
    with pytest.raises(ValueError, match="Unknown oceflx variant"):
        f(variant="cise")
    with pytest.raises(ValueError, match="neutral_width"):
        f(variant="cice", neutral_width=-1.0)
