"""ICON's prognostic 2-D aerosol (atmosphere/physics/microphysics/icon_aerosol_2d.py) vs the compiled ICON oracle.

The bitwise runs are subprocesses with fixed XLA flags, x64 and glibc ``exp`` / ``log`` / ``pow`` hooks on the fixtures
banked in .physics-validator/icon_oracle/nwp_2d_aerosol_sources (RULES.md).
"""
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aerosol_2d as ia  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_2d_aerosol_sources"
FIX = PV / "banked"
N_ARRAYS, N_FILES, N_MUTANTS = 89, 32, 17

_spec = importlib.util.spec_from_file_location("nwp_2d_aerosol_sources_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def _compare(*flags):
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
               JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *flags],
                       capture_output=True, text=True, env=env, timeout=1800)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return r.stdout


@pytest.mark.parametrize("jit", [False, True])
def test_hard_form_is_icon_bitwise(jit):
    out = _compare(*(["--jit"] if jit else []))
    line = f"jit={jit}: {N_ARRAYS} arrays of {N_FILES} files, {N_ARRAYS} BITWISE, 0 differ"
    assert f"RESULT port-vs-oracle hard, {line}" in out, out[-4000:]


def test_mutants_are_caught():
    """The comparison can fail: single changes of the port, each noticed by exactly the files that see it."""
    out = _compare("--mutants")
    assert f"RESULT mutants {N_MUTANTS} of {N_MUTANTS} caught in exactly the expected files" in out, out[-4000:]


def test_every_max_and_min_is_a_recorded_site():
    """The 14 call sites are those of ``compare_port.SITES``, the module has no other call of a MAX, MIN or clip;
    swapping the operands of 11 changes a bank file, the order of the other three is read from ICON's object code."""
    assert "RESULT sites 14 (MAX or MIN calls in the module: 14), of which 11 observable" in _compare("--sites")


DRIVERS = {"dust": "dust2d_edges", "seas": "seas_edges", "anthro": "anthro_fire1"}


def _case(name, dtype=np.float64):
    fx, _ = cp.load(FIX / f"{name}.npz")
    return {k: v.astype(dtype) if v.dtype == np.float64 else v for k, v in fx.items()}


@pytest.mark.parametrize("species", DRIVERS)
def test_a_species_that_is_off_is_unchanged(species):
    """ICON's caller tests the dust and sea-salt switches; the port's drivers do it themselves (vote P7)."""
    fx = _case(DRIVERS[species])
    fx[f"i2daero_{species}"] = np.int32(1)
    assert (np.asarray(cp.port_outputs(DRIVERS[species], fx)["aerosol"]) != fx["aerosol"]).any()
    fx[f"i2daero_{species}"] = np.int32(0)
    assert np.asarray(cp.port_outputs(DRIVERS[species], fx)["aerosol"]).tobytes() == fx["aerosol"].tobytes()


@pytest.mark.parametrize("name", ["dust_random", "ssa_random", "so4_random", "scalars", "anthro_fire1", "anthro_fire2",
                                  "dust2d_random", "seas_random", "diffusion_111"])
def test_float32_state_stays_float32(name):
    """No constant, table or switch promotes a float32 state, although x64 is on: the result is float32, and so is
    every array on the way (the drivers write into a float32 array, which would hide it).  Python's numbers are traced
    as float64 scalars that promote nothing; scalars are not looked at."""
    traced = []

    def record(f):
        def g(*a):
            traced.append(str(jax.make_jaxpr(f)(*a)))
            return f(*a)
        return g
    out = cp.port_outputs(name, _case(name, np.float32), wrap=record)
    kinds = {k: np.asarray(v).dtype for k, v in out.items() if k not in ("idx", "time_weight")}
    assert set(kinds.values()) == {np.dtype(np.float32)}, kinds
    assert traced and all("f32[" in t for t in traced)
    assert not re.findall(r"\w+:f64\[\d+[^ ]*", "\n".join(traced))


def test_a_new_date_needs_no_new_compilation():
    fx = _case("anthro_fire2")
    st = {k: jnp.asarray(fx[k]) for k in fx if k not in cp.STATIC and not k.endswith("fire")}
    st.update({k: st.pop(f"{k}_clim") for k in ("bcfire", "ocfire", "so2fire")})
    cfg = ia.IconAerosol2DConfig(i2daero_anthro=1, i2daero_fire=2)
    traces = []                              # not step._cache_size(): JAX drops entries of its shared cache in a long run

    @jax.jit
    def step(season):
        traces.append(1)
        return ia.prog_aerosol_2d_anthro(cfg, **st, kstart=15, kend=18, season=season)
    march, june = (step(ia.get_time_weights((2023, m, 1, 0, 0, 0, 0), "proleptic gregorian")) for m in (3, 6))
    assert len(traces) == 1
    assert (np.asarray(march) != np.asarray(june)).any()


A = jnp.ones((2, 5))
ONES = [jnp.ones(2)] * 13
DATE = (2023, 3, 1, 0, 0, 0, 0)


def _anthro(kstart=1, kend=3, fire=None, **config):
    column = [jnp.ones((2, 3))] * 3
    return ia.prog_aerosol_2d_anthro(ia.IconAerosol2DConfig(**{"i2daero_anthro": 1, **config}), A, 360.0, 0.05, *column,
                                     *ONES, jnp.ones(2, dtype=bool), kstart, kend, fire, fire, fire)


@pytest.mark.parametrize("call, text", [
    (lambda: ia.init_aerosol_dust_aod_source("GLOBCOVER"), "landuse must be"),
    (lambda: ia.get_time_weights(DATE, "gregorian"), "calendar must be"),
    (lambda: ia.get_time_weights((2023, 2, 29, 0, 0, 0, 0), "proleptic gregorian"), "no such date"),
    (lambda: ia.get_time_weights((2024, 2, 29, 0, 0, 0, 0), "365 day year"), "no such date"),
    (lambda: ia.get_time_weights((2024, 1, 31, 0, 0, 0, 0), "360 day year"), "no such date"),
    (lambda: ia.get_time_weights((2024, 13, 1, 0, 0, 0, 0), "360 day year"), "no such date"),
    (lambda: ia.get_time_weights((2025, 3, 1, 24, 0, 0, 0), "proleptic gregorian"), "no such date"),
    (lambda: ia.get_time_weights((2025, 3, 1, 0, 0, 0, 1000), "proleptic gregorian"), "no such date"),
    (lambda: ia.get_time_weights((2025, 3, 1), "proleptic gregorian"), "no such date"),
    (lambda: _anthro(i2daero_anthro=2), "i2daero_anthro must be"),
    (lambda: _anthro(i2daero_dust=2), "i2daero_dust must be"),
    (lambda: _anthro(i2daero_seas=-1), "i2daero_seas must be"),
    (lambda: _anthro(i2daero_fire=3), "i2daero_fire must be"),
    (lambda: _anthro(i2daero_fire=1), "needs bcfire"),
    (lambda: _anthro(i2daero_fire=2, fire=jnp.ones((2, 3))), "needs bcfire"),
    (lambda: _anthro(i2daero_fire=1, fire=jnp.ones((2, 4))), "needs bcfire"),
    (lambda: _anthro(i2daero_fire=2, fire=jnp.ones((2, 4))), "needs season"),
    (lambda: _anthro(kstart=0), "kstart <= kend"),
    (lambda: _anthro(kstart=3, kend=2), "kstart <= kend"),
    (lambda: _anthro(kend=4), "kstart <= kend"),
    (lambda: _anthro(itype_satpres=3), "itype_satpres"),
    (lambda: ia.aerosol_2d_diffusion(ia.IconAerosol2DConfig(), A[:, :4], None), "aerosol must be"),
])
def test_unknown_settings_raise(call, text):
    with pytest.raises(ValueError, match=text):
        call()
