"""CAM bulk-aerosol droplet activation (``cam6_ndrop_bam``) vs the cesm-jax translation of
CESM 2.2.2 ``ndrop_bam.F90``, run unmodified with the physprops species properties
(``scripts/validate/oracle/cam6_ndrop_bam/make_fixture.py``; commit in the npz ``meta``).

``ref_lego`` = the translation with legoESM's physical constants (the port's oracle,
rtol 1e-12 with the saturation table at its hard limit); ``ref_cam`` = with CESM's
constants (the recorded constants gap).  x64.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm import constants as C  # noqa: E402
from legoesm.atmosphere.physics.microphysics import cam6_ndrop_bam as B  # noqa: E402
from legoesm.thermo import saturation_specific_humidity_cam_table  # noqa: E402

F = np.load(Path(__file__).resolve().parents[1] / "oracle_fixtures" / "cam6_ndrop_bam.npz")
META = json.loads(str(F["meta"]))
PROPS = B.BulkAerosolProps(tuple(META["names"]), tuple(F["density"]), tuple(F["dispersion"]), tuple(F["hygro"]),
                           tuple(F["num_to_mass"]))
ARGS = [jnp.asarray(F[k]) for k in ("wbar", "tair", "rho")] + [jnp.asarray(F[k].T) for k in ("na", "ma")]


def _rel(a, b):
    den = np.maximum(np.abs(a), np.abs(b))
    return np.where(den > 0, np.abs(a - b) / np.where(den > 0, den, 1.0), 0.0)


def _hard_qs():
    t, rho = ARGS[1], ARGS[2]
    return saturation_specific_humidity_cam_table(t, C.R_d * rho * t, clamp_sharpness=math.inf, cap_sharpness=math.inf)


def test_fixture_covers_the_branches():
    ref = F["ref_lego"]
    assert (ref > 0).sum() > 3000 and ((F["wbar"] <= 0) & (ref == 0)).sum() > 100
    assert (F["na"].sum(1) == 0).sum() > 50 and (F["hygro"] < 1e-9).any() and (F["hygro"] > 0.1).any()
    frac = ref * F["rho"] / np.maximum(F["na"].sum(1), 1e-300)
    assert (frac[ref > 0] < 0.01).any() and (frac > 0.9).any()


def test_saturation_table_hard_limit_is_the_reference_one():
    assert _rel(np.asarray(_hard_qs()), F["qs_lego"]).max() <= 1e-12


def _run_hard():
    return np.asarray(B.ndrop_bam_run(*ARGS, PROPS, qs=_hard_qs()))


def test_hard_limit_matches_reference():
    """Bound of the reference's own test against Fortran: 1e-13 relative plus one erf rounding
    unit (2^-53) of half the total number (1 - erf(x) is exact in those units)."""
    got = _run_hard()
    floor = 2.0 ** -53 * 0.5 * F["na"].sum(1) / F["rho"]
    bad = np.abs(got - F["ref_lego"]) > 1e-13 * np.abs(F["ref_lego"]) + floor
    assert np.isfinite(got).all() and (got >= 0).all() and not bad.any(), (int(bad.sum()), int(np.argmax(bad)))
    well = got * F["rho"] > 0.01 * F["na"].sum(1)
    assert well.sum() > 1000 and _rel(got, F["ref_lego"])[well].max() <= 1e-13


def test_fixture_reaches_the_guards():
    na, ma = F["na"], F["ma"]
    assert ((na > 0) & (ma == 0)).sum() > 100 and ((na == 0) & (ma > 0)).sum() > 100
    mixed = ((na > 0) & (ma > 0)).any(1) & ((na == 0) | (ma == 0)).any(1) & (F["ref_lego"] > 0)
    assert mixed.sum() > 1000          # populated species next to empty ones
    assert (np.asarray(F["hygro"]) <= 1e-10).any() and (np.asarray(F["dispersion"]) < 1.0).any()


def test_empty_species_term_is_load_bearing(monkeypatch):
    """Without the bulk scheme's factor on the empty-species term the oracle is missed."""
    monkeypatch.setattr(B, "_EMPTY_SPECIES_UPDRAFT_FACTOR", 1.0)
    assert _rel(_run_hard(), F["ref_lego"]).max() > 1e-12


def test_default_gap_recorded():
    """Default vs hard limit: only the saturation table's smooth clamp and cap differ (the
    kernel's own switches are the modal port's hard ones).  Stored median and maximum."""
    e = _rel(np.asarray(B.ndrop_bam_run(*ARGS, PROPS)), _run_hard())
    np.testing.assert_allclose([np.median(e), e.max()], META_GAP[2:4], rtol=1e-6, atol=1e-16)


def test_constants_gap_recorded():
    """legoESM vs CESM physical constants, same code: the activated number moves by under 1 %
    in 99 % of the cases (stored: median and maximum)."""
    e = _rel(F["ref_lego"], F["ref_cam"])[F["ref_cam"] > 0]
    np.testing.assert_allclose([np.median(e), e.max()], META_GAP[0:2], rtol=1e-6)


META_GAP = json.loads((Path(__file__).resolve().parents[1] / "oracle_fixtures" / "cam6_ndrop_bam_gap.json").read_text())


def test_activated_number_never_exceeds_the_aerosol_number():
    got = np.asarray(B.ndrop_bam_run(*ARGS, PROPS))
    assert (got * F["rho"] <= F["na"].sum(1) * (1 + 1e-12)).all()


def test_number_and_mass_from_mixing_ratio():
    mmr = jnp.asarray(np.full((len(PROPS.names), 3), 1.0e-9))
    na, ma = B.bulk_number_and_mass(mmr, jnp.asarray([1.0, 0.5, 0.25]), PROPS, 2.0)
    i = PROPS.names.index("SULFATE")
    j = PROPS.names.index("DUST1")
    np.testing.assert_allclose(np.asarray(ma[i]), [1e-9, 0.5e-9, 0.25e-9], rtol=1e-15)
    np.testing.assert_allclose(np.asarray(na[i]), 2.0 * np.asarray(ma[i]) * PROPS.num_to_mass[i], rtol=1e-15)
    np.testing.assert_allclose(np.asarray(na[j]), np.asarray(ma[j]) * PROPS.num_to_mass[j], rtol=1e-15)


def test_gradient_wrt_updraft_and_number():
    k = int(np.argmax((F["ref_lego"] > 0) & (F["wbar"] > 0.1) & (F["wbar"] < 1.0)))
    a = [x[k:k + 1] if x.ndim == 1 else x[:, k:k + 1] for x in ARGS]

    def f(u, v):
        return jnp.sum(B.ndrop_bam_run(a[0] * (1 + u), a[1], a[2], a[3] * (1 + v), a[4] * (1 + v), PROPS)) * 1e-6

    g = jax.grad(f, argnums=(0, 1))(0.0, 0.0)
    assert all(np.isfinite(float(x)) and float(x) != 0.0 for x in g), g
    check_grads(f, (0.0, 0.0), order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-3)
