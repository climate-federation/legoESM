"""ICON's Tegen / CAMS aerosol input to radiation (radiation/icon_tegen_aerosol.py) vs the compiled ICON routines.

Fixtures: ``.physics-validator/icon_oracle/nwp_tegen_aerosol_optics/banked`` (ICON's own code, gfortran 10.2 -O0; what
they do not reach is listed as UNCOVERED in RULES.md there).  The bitwise run is a subprocess with fixed XLA flags and
glibc exp / log / sin hooks, as for the other ICON ports.
"""
import inspect
import os
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.radiation import icon_tegen_aerosol as ita

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_tegen_aerosol_optics"
Config = ita.IconTegenAerosolConfig


def _compare(*args):
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), "--libm", *args],
                          capture_output=True, text=True, env=env, timeout=1800)


def test_every_banked_output_is_bitwise():
    r = _compare()
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert "RESULT port-vs-oracle: 27 cases, 82 arrays, ALL BITWISE" in r.stdout


def test_one_changed_operation_is_seen():
    r = _compare("--mutants")
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert "RESULT mutants: ALL 16 SEEN" in r.stdout


def _column(ncol=2, nlev=6):
    p_ifc = jnp.broadcast_to(jnp.linspace(1.0e4, 1.0e5, nlev + 1), (ncol, nlev + 1))
    pres = 0.5 * (p_ifc[:, 1:] + p_ifc[:, :-1])
    aod = jnp.full((ncol, 5), 0.1)
    return dict(temp=280.0 + 0.0 * pres, pres=pres, pres_ifc=p_ifc, qv=0.0 * pres, aer_mo1=aod, aer_mo2=aod,
                pref_aerdis=p_ifc[:, -1], latitude=jnp.zeros(ncol), dpres_mc=jnp.diff(p_ifc, axis=1), time_weight=0.5,
                k850=jnp.full(ncol, 4))


@pytest.mark.parametrize("field", ["i2daero_dust", "i2daero_seas", "i2daero_anthro", "itype_satpres"])
def test_unknown_option_raises(field):
    with pytest.raises(ValueError, match=field):
        ita.nwp_aerosol_tegen(**_column(), config=Config(**{field: 3}))


@pytest.mark.parametrize("given", [(), ("aerosol",), ("aercl",)])
def test_prognostic_species_needs_both_arrays(given):
    column = _column()
    with pytest.raises(ValueError, match="needs the arguments aerosol and aercl"):
        ita.nwp_aerosol_tegen(**column, **{k: column["aer_mo1"] for k in given}, config=Config(i2daero_dust=1))


def test_options_default_to_icons_namelist():
    """mo_nwp_phy_nml.f90:252, :319-321, mo_nwp_tuning_nml.f90:569; the oracle comparison sets every option itself."""
    config = Config()
    for kernel in (ita.nwp_aerosol_tegen, ita.vinterp_cams, ita.tune_dust):
        assert inspect.signature(kernel).parameters["config"].default == config
    assert (config.i2daero_dust, config.i2daero_seas, config.i2daero_anthro) == (0, 0, 0)
    assert config.itype_satpres == 1 and config.tune_dust_abs == 0.0
    sahara = jnp.asarray([0.3]), jnp.asarray([0.2])
    np.testing.assert_array_equal(ita.tune_dust(*sahara), 1.0)
    assert float(ita.tune_dust(*sahara, config=Config(tune_dust_abs=1.0))[0, 0]) > 5.0


def test_nan_latitude_and_longitude_of_the_dust_factor():
    """gfortran gives the two MINs opposite operand orders: a NaN latitude counts as outside the region, a NaN longitude
    stays NaN.  Measured with the compiled routine (RULES.md, stage D; not in the bank)."""
    lat, lon = jnp.asarray([jnp.nan, 0.3]), jnp.asarray([0.2, jnp.nan])
    for strength in (0.0, 1.0):
        factor = ita.tune_dust(lat, lon, config=Config(tune_dust_abs=strength))
        np.testing.assert_array_equal(factor, np.repeat([[1.0], [np.nan]], 16, axis=1))


def test_climatology_needs_neither_options_nor_inout_arrays():
    column = dict(_column(), aer_mo2=jnp.full((2, 5), 0.3))
    given = {k: jnp.full((2, 5), v) for k, v in (("aerosol", 0.6), ("aercl", 0.7))}
    plain = ita.nwp_aerosol_tegen(**column)
    full = ita.nwp_aerosol_tegen(**column, **given, config=Config(i2daero_dust=0, i2daero_seas=0, i2daero_anthro=0))
    assert plain.aercl is None
    np.testing.assert_allclose(plain.aerosol, 0.2, rtol=1e-6)
    for a, b in zip((plain.aerosol, *plain.zaeq), (full.aerosol, *full.zaeq), strict=True):
        assert float(jnp.max(a)) > 0.0
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(("switch", "species"), [(None, []), ("i2daero_dust", [4]), ("i2daero_seas", [0]),
                                                 ("i2daero_anthro", [1, 2, 3])])
def test_each_inout_array_keeps_its_own_values(switch, species):
    """ICON writes the climatology of a species into one array and leaves the other alone.  The bank holds NaN in both
    arrays where nothing is kept, so it cannot tell which of the two came back."""
    column = _column()
    aerosol, aercl = (jnp.asarray(start + 0.01 * np.arange(10.0).reshape(2, 5)) for start in (0.2, 0.7))
    out = ita.nwp_aerosol_tegen(**column, aerosol=aerosol, aercl=aercl, config=Config(**{switch: 1} if switch else {}))
    on, climatology = np.isin(np.arange(5), species), column["aer_mo1"]         # = aer_mo2
    np.testing.assert_array_equal(np.asarray(out.aerosol), np.where(on, aerosol, climatology), strict=True)
    np.testing.assert_array_equal(np.asarray(out.aercl), np.where(on, climatology, aercl), strict=True)


def test_sum_of_negative_zeros_is_positive_zero():
    """ICON's sums start from 0.0; the bank holds no such column."""
    assert not np.signbit(ita.calc_aod550_kinne(jnp.full((2, 5), -0.0))).any()
    factors = ita.init_aerosol_props_tegen_ecrad(None, jnp.full((14, 3), -0.0), l_rrtm_gas_model=False)
    assert not np.signbit(factors.absorption).any()


@pytest.mark.parametrize("name", ["aer_mo1", "aer_mo2", "aerosol", "aercl"])
def test_wrong_number_of_species_raises(name):
    for n in (4, 6):
        with pytest.raises(ValueError, match=f"{name} must have 5 species"):
            ita.nwp_aerosol_tegen(**dict(_column(), **{name: jnp.full((2, n), 0.1)}))


def test_no_spectrum_gives_no_bands():
    """ecRad with longwave and shortwave off: ICON's arrays have 0 bands (not banked)."""
    assert all(f.shape == (0, 5) for f in ita.init_aerosol_props_tegen_ecrad(l_rrtm_gas_model=False))


def test_unsupported_sizes_raise():
    """ICON stops in the same cases (oracle runs vinterp_61, bands_lw_mismatch, bands_sw_mismatch)."""
    levels = jnp.ones((1, 61))
    with pytest.raises(ValueError, match="61 levels"):
        ita.vinterp_cams(jnp.ones((1, 3)), jnp.ones(1), levels, levels)
    for n_lw, n_sw in ((15, 14), (17, 14), (16, 13), (16, 15), (None, None)):
        with pytest.raises(ValueError, match="16 \\+ 14 bands"):
            ita.init_aerosol_props_tegen_ecrad(l_rrtm_gas_model=True, n_bands_lw=n_lw, n_bands_sw=n_sw)
    for rows in (12, 16):
        with pytest.raises(ValueError, match="mapping_sw must have 14 rows"):
            ita.init_aerosol_props_tegen_ecrad(None, np.ones((rows, 3)), l_rrtm_gas_model=False)
