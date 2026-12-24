"""ICON 2026.10 Kinne aerosol optics: RULE 5 tests of the smooth default, three per switch.

Switches: climatology level and table top (``level_width``), profile integral <= 0
(``overlap_rel_width``), zero optical depth (``tau_width``).

* HARD LIMIT: all widths 0 is bitwise ICON (test_icon_kinne_aerosol_oracle.py).
* GAP: per width field alone and all together, per banked case and column, the largest
  difference from compiled ICON, stored in icon_kinne_smooth_gaps.json
  (``port/smooth_gaps.py --write``, which also requires jitted == un-jitted, bitwise).
* GRADIENT: ``check_grads`` through the whole kernel at the default, at a point inside each
  ramp of the banked case "ramps"; the hard form's derivative is 0 there.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.radiation import icon_kinne_aerosol as kinne

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "kinne_aerosol_optics"
GAPS = json.loads(Path(__file__).with_name("icon_kinne_smooth_gaps.json").read_text())
HARD = kinne.IconKinneConfig(**kinne.ICON_KINNE_HARD_LIMIT)
DEFAULT = kinne.IconKinneConfig()

_spec = importlib.util.spec_from_file_location("icon_kinne_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
BANK = cp.load_bank(PV / "banked")
CHECK = dict(order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-6, atol=1e-6)


def test_default_widths_are_the_recorded_ones():
    assert DEFAULT._asdict() == {"level_width": 0.01, "overlap_rel_width": 0.01, "tau_width": 1e-6}
    assert HARD == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("case", cp.KERNEL_CASES)
@pytest.mark.parametrize("arm", [*kinne.IconKinneConfig._fields, "all_default"])
def test_gap_to_icon_per_column_is_the_recorded_one(icon_gaps, arm, case):
    measured = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked", "--write")[arm][case]
    recorded = GAPS[arm][case]
    assert measured.keys() == recorded.keys()
    assert measured.pop("finite_where_icon_is_nan") == recorded["finite_where_icon_is_nan"]
    for quantity, gap in measured.items():
        icon_gaps.check(gap, recorded[quantity])


def test_every_width_field_has_a_gap_in_the_bank():
    """The table is not a list of zeros: each field alone moves some column of the ramp case."""
    for field in kinne.IconKinneConfig._fields:
        assert any(GAPS[field]["ramps"][k] for k in cp.RESULTS), field


def _arguments(z, dtype=jnp.float64):
    first = int(z["out_state_month_beg"])
    tables = kinne.IconKinneTables(*(jnp.asarray(z[f"out_tab_{f}"], dtype)
                                     for f in kinne.IconKinneTables._fields))
    date = (float(z["out_dz_clim"]), int(z["out_tiw_month1_index"][0]) - first,
            int(z["out_tiw_month2_index"][0]) - first, float(z["out_tiw_weight1"][0]),
            float(z["out_tiw_weight2"][0]))
    return jnp.asarray(z["in_zf"], dtype), jnp.asarray(z["in_dz"], dtype), tables, date


def _run(zf, dz, tables, date, config, from_coupler=False):
    return kinne.set_bc_aeropt_kinne(zf, dz, tables, *date, from_coupler=from_coupler, config=config)


# Each point: column of the case "ramps" and a function of one number u (0 at the banked
# inputs) that moves one switch through its ramp.  The hard form does not depend on u.

def _height(z_m):
    """Optical depth of the layer of column 0 at ``z_m`` when that layer moves by u metres."""
    def build(z):
        zf, dz, tables, date = _arguments(z)
        level = int(np.flatnonzero(z["in_zf"][0] == z_m)[0])
        reversed_level = zf.shape[1] - 1 - level

        def f(u, config):
            return jnp.sum(_run(zf.at[0, level].add(u), dz, tables, date, config).tau_sw_vr[0, reversed_level])
        return f
    return build


def _overlap(z):
    """Column optical depth of column 2 when its lowest layer thickens by the factor 1 + u."""
    zf, dz, tables, date = _arguments(z)

    def f(u, config):
        return jnp.sum(_run(zf, dz.at[2, -1].multiply(1.0 + u), tables, date, config).tau_sw_vr[2])
    return f


def _element(z, col, depth):
    """(level, band) of column ``col`` whose ``depth`` is closest to the middle of the tau ramp."""
    middle = np.abs(depth[0, col] - 0.5 * DEFAULT.tau_width)
    return np.unravel_index(int(np.argmin(middle)), middle.shape)


def _albedo(z):
    """piz of one layer and band of column 3 when both modes' optical depths grow by 1 + u."""
    zf, dz, tables, date = _arguments(z)
    level, band = _element(z, 3, z["out_tau_sw"])

    def f(u, config):
        moved = tables._replace(aod_c_s=tables.aod_c_s.at[3].multiply(1.0 + u),
                                aod_f_s=tables.aod_f_s.at[3].multiply(1.0 + u))
        return _run(zf, dz, moved, date, config).piz_sw_vr[3, level, band]
    return f


def _asymmetry(z):
    """cg of one layer and band of column 4 when both modes' albedos grow by 1 + u."""
    zf, dz, tables, date = _arguments(z)
    level, band = _element(z, 4, z["out_tau_sw"] * z["out_piz_sw"])

    def f(u, config):
        moved = tables._replace(ssa_c_s=tables.ssa_c_s.at[4].multiply(1.0 + u),
                                ssa_f_s=tables.ssa_f_s.at[4].multiply(1.0 + u))
        return _run(zf, dz, moved, date, config).cg_sw_vr[4, level, band]
    return f


POINTS = {"level": _height(3250.5), "table_top": _height(20250.5), "overlap": _overlap,
          "tau_albedo": _albedo, "tau_asymmetry": _asymmetry}


@pytest.mark.parametrize("name", POINTS)
def test_gradient_inside_each_ramp_at_the_default(name):
    f = POINTS[name](BANK["ramps"])
    zero = jnp.asarray(0.0)
    value = float(f(zero, DEFAULT))
    scale = abs(value)
    assert scale > 0.0

    @jax.jit
    def smooth(u):
        return f(u, DEFAULT) / scale

    check_grads(smooth, (zero,), **CHECK)
    slope = float(jax.grad(smooth)(zero))
    hard_slope = float(jax.grad(lambda u: f(u, HARD) / scale)(zero))
    assert abs(slope) > 1e-2
    assert abs(hard_slope) < 1e-12


def test_the_unit_of_the_profiles_cancels():
    """Only the shape of a profile counts (vote 9 F1, F3): a factor 2**14, exact in binary,
    changes no bit, also for the columns inside the profile-integral ramp."""
    zf, dz, tables, date = _arguments(BANK["ramps"])
    scaled = tables._replace(z_km_aer_c_mo=tables.z_km_aer_c_mo * 2.0**14,
                             z_km_aer_f_mo=tables.z_km_aer_f_mo * 2.0**14)
    for a, b in zip(_run(zf, dz, tables, date, DEFAULT), _run(zf, dz, scaled, date, DEFAULT), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("case", cp.KERNEL_CASES)
def test_gradients_are_finite_on_every_banked_case(case, dtype):
    """Including the places where ICON divides 0 by 0 (nan_piz0); float32 inputs stay float32."""
    zf, dz, tables, date = _arguments(BANK[case], dtype)
    from_coupler = int(BANK[case]["set_from_coupler"]) == 1

    @jax.jit
    @jax.value_and_grad
    def total(inputs):
        out = _run(*inputs, date, DEFAULT, from_coupler)
        assert all(x.dtype == dtype for x in out)
        return sum(jnp.sum(x) for x in out)

    value, grad = total((zf, dz, tables))
    assert np.isfinite(float(value))
    for g in jax.tree.leaves(grad):
        assert g.dtype == dtype
        assert np.isfinite(np.asarray(g)).all()


@pytest.mark.parametrize("widths, message", [
    ({"level_width": 1.5}, "at most 1 level"),
    ({"level_width": -0.01}, "level_width must be 0"),
    ({"overlap_rel_width": -1.0}, "overlap_rel_width must be 0"),
    ({"tau_width": float("nan")}, "tau_width must be 0"),
])
def test_illegal_widths_are_refused(widths, message):
    zf, dz, tables, date = _arguments(BANK["ramps"])
    with pytest.raises(ValueError, match=message):
        _run(zf, dz, tables, date, DEFAULT._replace(**widths))
