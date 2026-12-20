"""ICON 2-moment Seifert-Beheng port (whole two_moment_mcrph call) vs the compiled ICON oracle
(gfortran -O0).

Fixtures: ``.physics-validator/icon_oracle/sb2m/banked/fixtures`` (inputs before / outputs
after the oracle calls; see ``banked/MANIFEST.txt``).  Bitwise needs glibc ``exp`` / ``log``
/ ``pow`` / ``tanh`` and no FMA contraction, so that comparison runs in a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``.
"""
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import _icon_2mom as m

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "sb2m"
FIX = PV / "banked" / "fixtures"


SPECIES_Q = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")
SED = (("rain", "prec_r", "qr"), ("ice", "prec_i", "qi"), ("snow", "prec_s", "qs"),
       ("graupel", "prec_g", "qg"), ("hail", "prec_h", "qh"))


def test_icon_2mom_oracle_bitwise():
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm"],
                       env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0 and "ALL BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]


def _fixture_state(fix="mcrph_dt30", **over):
    jax.config.update("jax_enable_x64", True)     # the port is float64-only
    z = np.load(FIX / f"{fix}.npz")
    s = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    s.update(over)
    return s


def test_dtype_and_timestep_shape_raise():
    s = _fixture_state()
    for bad_dt in (np.array([30.0, 60.0]), np.float32(30.0), True):
        with pytest.raises(ValueError, match="float64 scalar"):
            m.icon_2mom(s, m.icon_2mom_constants(), bad_dt)
    s["tk"] = s["tk"].astype(np.float32)
    with pytest.raises(ValueError, match="must be float64"):
        m.icon_2mom(s, m.icon_2mom_constants(), 30.0)


@pytest.mark.parametrize("field", ["limiter_rel_width", "positive_part_rel_width", "comparison_rel_width"])
def test_relative_width_above_one_raises(field):
    widths = dict(m.icon_2mom_widths(), **{field: np.nextafter(1.0, np.inf)})
    with pytest.raises(ValueError, match=field):
        m.icon_2mom(_fixture_state(), m.icon_2mom_constants(), 30.0, widths=widths)


@pytest.mark.parametrize("key", ["nccn", "ninpot", "qgl", "qhl"])
def test_unported_icon_fields_raise(key):
    with pytest.raises(ValueError, match="not ported"):
        m.icon_2mom(_fixture_state(**{key: np.zeros((1, 1))}), m.icon_2mom_constants(), 30.0)


@pytest.mark.parametrize("key", ["qnh", "ninact", "w"])
def test_missing_state_key_raises(key):
    """Every ICON argument is required (vote V79)."""
    s = _fixture_state()
    del s[key]
    with pytest.raises(ValueError, match=f"missing state keys \\['{key}'\\]"):
        m.icon_2mom(s, m.icon_2mom_constants(), 30.0)


def test_qrsflux_passthrough_without_lhn():
    """ldass_lhn = .FALSE. (ICON default) leaves the INOUT qrsflux untouched (vote V73); the LHN
    arm itself is checked bitwise against mcrph_ice_lhn_dt*.npz by the oracle comparison."""
    s = _fixture_state("mcrph_ice_dt30")
    s["qrsflux"] = np.linspace(-1.0, 1.0, s["tk"].size).reshape(s["tk"].shape)
    o = m.icon_2mom(s, m.icon_2mom_constants(), 30.0)
    assert np.array_equal(np.asarray(o["qrsflux"]), s["qrsflux"])
    assert np.any(np.asarray(m.icon_2mom(s, m.icon_2mom_constants(), 30.0, ldass_lhn=True)["qrsflux"])
                  != s["qrsflux"])


@pytest.mark.parametrize("hard", [True, False])
@pytest.mark.parametrize("fix", ["mcrph_dt30", "mcrph_dt60", "mcrph_ice_dt30", "mcrph_ice_dt60"])
def test_column_water_closure(fix, hard):
    """dW = -0.5 dt sum_species (F_now + F_new) per column (ICON's time-centred outflow), x64, W
    (vapour, cloud and all five precipitating species) taken after the entry clipping of negative
    q_r / q_i / q_s / q_g / q_h (at the default the smooth entry clip, vote V87).  Tolerance 1e-12
    of the column water at the hard limit and the smooth default: votes V10 / V78 / V92.  Dropping
    the hail F_now term must break it on the ice fixtures (V93)."""
    jax.config.update("jax_enable_x64", True)
    z = np.load(FIX / f"{fix}.npz")
    dt = float(z["dt"])
    widths = m.ICON_2MOM_HARD_LIMIT if hard else m.icon_2mom_widths()
    o = m.icon_2mom({k[3:]: z[k] for k in z.files if k.startswith("in_")},
                    m.icon_2mom_constants(), dt, widths=widths)
    mass = z["in_rho"] * z["in_dz"]
    sw = m.Switches(widths)
    clip = lambda k, a: a if k in ("qv", "qc") else np.asarray(m._entry_clip(sw, a))   # noqa: E731
    w0 = sum(mass * clip(k, z[f"in_{k}"]) for k in SPECIES_Q).sum(1)       # after entry clipping
    w1 = sum(mass * np.asarray(o[k]) for k in SPECIES_Q).sum(1)
    fnow = sum(np.asarray(o[f"{sp}_flux_now"]) for sp, _, _ in SED)
    fnew = sum(np.asarray(o[p]) for _, p, _ in SED)
    res = w1 - w0 + 0.5 * dt * (fnow + fnew)
    assert fnew.max() > 0.0 and np.any(fnow != fnew) and np.any(w1 < w0)   # non-vacuous
    if "ice" in fix:                          # every species sediments out of some column
        assert all(np.asarray(o[p]).max() > 0.0 for _, p, _ in SED)
    assert np.all(np.abs(res) <= 1e-12 * w0), np.abs(res / w0).max()
    if "ice" in fix:
        no_hail = res - 0.5 * dt * np.asarray(o["hail_flux_now"])
        assert np.any(np.abs(no_hail) > 1e-12 * w0)       # the check sees a missing species
        return
    if not hard:
        return
    assert np.any(z["in_qr"] < 0.0)           # the entry clip is exercised (fixture column 12)
    # against the raw state the entry clip (ICON behaviour) adds exactly the clipped negative rain
    added = (mass * np.maximum(-z["in_qr"], 0.0)).sum(1)
    w0_raw = sum(mass * z[f"in_{k}"] for k in SPECIES_Q).sum(1)
    assert added.max() > 0.0
    assert np.all(np.abs(w1 - w0_raw + 0.5 * dt * (fnow + fnew) - added) <= 1e-12 * w0)


def test_phillips_incf_is_icon_verbatim():
    """The vendored Phillips (2010) tables are ICON's phillips_nucleation_2010.incf byte for
    byte (release-2026.10, vote V25); the oracle comparison covers the parsed values."""
    import hashlib

    from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as t2

    assert hashlib.sha256(t2.PHILLIPS_INCF.read_bytes()).hexdigest() == t2.PHILLIPS_INCF_SHA256
    assert t2.PHILLIPS_INCF_SHA256 == "c382a54704cc3b768c7657bf5efc5baaf00eb1e7084c1f530bcf369e55c6f5be"


def test_dmin_wetgrowth_nc_is_icon_verbatim():
    """The vendored graupel wet-growth D_min table is ICON's release
    dmin_wetgrowth_graupelhail_cosmo5.nc byte for byte (votes V42-V45); the oracle comparison
    (group s2_dmin) covers the resampled ltabdminwgg."""
    import hashlib

    from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as t2

    assert hashlib.sha256(t2.DMIN_NC.read_bytes()).hexdigest() == t2.DMIN_NC_SHA256
    assert t2.DMIN_NC_SHA256 == "94aaa4bdf9af8588badc881f9078b53cd61416a22861ff8a31dd0f52ec2afc32"
    assert t2.DMIN_WG_GRAUPEL["ltable"].shape == (8, 61, 48, 48)
