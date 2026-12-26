"""Dry lat-lon runs are unchanged by moving moisture into the dycore state.

The moist lat-lon lanes now carry their moisture in the C-grid dycore state
(serial compiled, per-step and lat-band SPMD).  A DRY run must not change: this
test compares every native final array (face winds, T, p_s, phis, moisture) of
two small dry decks on every lat-lon driver lane with a stored reference.
The reference is the state whose SHA-256 pins matched main 9d3f5f8039 and the
moisture change bit for bit on one node (2026-12-18).  Hashes of raw bytes
differ between CPU types, so the arrays are compared to 1e-10 of each field's
maximum instead.

Decks (4 steps, 8-degree grid, 8 levels, fp64): pure Held-Suarez (its SPMD run
takes the stateless lane) and gray radiation (its SPMD run takes the
operator-split lane whose moisture wiring changed).  Each serial run must be
advanced by its own loop; each SPMD run must advance every step through its
lat-band kernel on 2 devices, outputs sharded, the state threaded
(``tests/parallel/_spmd_lane_spy.py``).  The SPMD lane needs
``XLA_FLAGS=--xla_force_host_platform_device_count=2``.
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

#: "deck/disc/lane/array name" -> final array, fp64
REFERENCE = Path(__file__).with_name("latlon_dry_default_reference.npz")
#: largest difference allowed, relative to the reference field's maximum
RTOL = 1e-10
#: (deck, disc, lane) of every pinned run; lane "spmd" needs 2 devices
RUNS = tuple((deck, disc, lane)
             for deck in ("hs", "gray")
             for disc in ("latlon_cgrid", "finite_volume")
             for lane in ("compiled", "per_step", "spmd")
             if not (lane == "spmd" and disc != "latlon_cgrid"))
N_STEPS, DT = 4, 300.0


def _cfg(out, deck, disc, lane):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    return ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=8),
        dycore=DycoreConfig(model_type="hydrostatic", discretization=disc,
                            dt=DT, fix_mass=True, energy_fixer=False),
        output=OutputConfig(output_dir=str(out), diag_days=0,
                            checkpoint_days=0),
        days=N_STEPS * DT / 86400.0, held_suarez_forcing=deck == "hs",
        dataset="analytical", radiation="gray" if deck == "gray" else "none",
        convection="none", microphysics="none", turbulence="none",
        gravity_wave_drag="none", precision="fp64", surface_bulk_scheme="none",
        enable_latlon_spmd=lane == "spmd", distributed=False,
        n_devices=2 if lane == "spmd" else 1)


def run_arrays(out, deck, disc, lane, monkeypatch) -> dict[str, np.ndarray]:
    """One run's native final arrays, its run loop and SPMD execution
    checked."""
    from legoesm.driver.model_driver import ModelDriver

    from tests.parallel._spmd_lane_spy import SpmdSpy
    jax.clear_caches()
    loops = []
    for nm in ("_run_compiled", "_run_per_step", "_run_compiled_latlon_spmd"):
        def wrap(self, *a, _f=getattr(ModelDriver, nm), _n=nm, **k):
            loops.append(_n)
            return _f(self, *a, **k)
        monkeypatch.setattr(ModelDriver, nm, wrap)
    spy = SpmdSpy(monkeypatch)
    d = ModelDriver(_cfg(out, deck, disc, lane), output_dir=str(out))
    d.setup()
    assert d.run(compiled=lane != "per_step") == "COMPLETED"
    if lane == "spmd":
        assert loops == ["_run_compiled_latlon_spmd"], loops
        spy.check("opsplit" if deck == "gray" else "stateless", N_STEPS,
                  f"{deck}/{disc}/{lane}")
    else:
        assert lane in ("compiled", "per_step"), lane
        assert loops == [{"compiled": "_run_compiled",
                          "per_step": "_run_per_step"}[lane]], loops
        assert not spy.execs and not spy.builds, (spy.execs, spy.builds)
    st = d.state
    out = {}
    for k in st._fields:
        v = getattr(getattr(st, k), "data", getattr(st, k))
        if hasattr(v, "shape"):
            out[f"{type(st).__name__}.{k}"] = np.asarray(v)
    for k, v in d.tracers.items():
        if v is not None:
            out[f"tracer.{k}"] = np.asarray(v)
    return out


@pytest.mark.parametrize("deck,disc,lane", RUNS,
                         ids=["/".join(r) for r in RUNS])
def test_dry_default_lane_is_unchanged(deck, disc, lane, tmp_path,
                                       monkeypatch, request):
    if lane == "spmd" and jax.device_count() < 2:
        pytest.skip("needs 2 host devices")
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    request.addfinalizer(jax.clear_caches)
    got = run_arrays(tmp_path, deck, disc, lane, monkeypatch)
    # finite_volume names the same core as latlon_cgrid on these lanes
    prefix = f"{deck}/latlon_cgrid/{lane}/"
    with np.load(REFERENCE) as ref:
        want = {k[len(prefix):]: ref[k] for k in ref.files
                if k.startswith(prefix)}
    assert changed(want, got) == []


def changed(want: dict, got: dict) -> list[str]:
    """Fields missing, retyped, reshaped, or off by more than ``RTOL`` of the
    reference maximum; an all-zero reference field must stay exactly zero."""
    bad = [f"{k}: only on one side" for k in sorted(set(want) ^ set(got))]
    for k in sorted(set(want) & set(got)):
        w, g = want[k], got[k]
        if (w.dtype, w.shape) != (g.dtype, g.shape):
            bad.append(f"{k}: {g.dtype}{g.shape}, not {w.dtype}{w.shape}")
            continue
        err, scale = np.max(np.abs(g - w)), np.max(np.abs(w))
        if not err <= RTOL * scale:
            bad.append(f"{k}: max difference {err:.3e}, field max {scale:.3e}")
    return bad


def test_reference_comparison_catches_each_kind_of_change():
    w = {"u": np.array([1.0, -20.0]), "q": np.zeros(2)}
    assert changed(w, {"u": w["u"] * (1 + 1e-14), "q": w["q"]}) == []
    for g in ({"u": w["u"]}, {**w, "u": w["u"].astype(np.float32)},
              {**w, "u": w["u"] + 1e-8}, {**w, "q": np.full(2, 1e-300)},
              {**w, "u": np.array([1.0, np.nan])}):
        assert len(changed(w, g)) == 1


def test_spy_rejects_untracked_fallbacks():
    """The SPMD spy's check fails on a partial run, an unsharded output and
    a broken state chain (the dispatch evidence above cannot pass them)."""
    from tests.parallel._spmd_lane_spy import SpmdSpy
    spy = SpmdSpy.__new__(SpmdSpy)
    spy.n_dev = 2
    spy.builds = [("opsplit", "make_sharded_operator_split_step", 2, {})]
    ok = dict(lane="opsplit", builder="b", steps=1, sharded=True,
              threaded=True)
    spy.execs = [dict(ok) for _ in range(4)]
    spy.check("opsplit", 4)
    for bad, frag in ((dict(steps=0), "advanced 3 of 4"),
                      (dict(sharded=False), "not latitude-banded"),
                      (dict(threaded=False), "other than the previous"),
                      (dict(lane="stateless"), "opsplit")):
        spy.execs = [dict(ok) for _ in range(3)] + [dict(ok, **bad)]
        with pytest.raises(AssertionError, match=frag):
            spy.check("opsplit", 4)


def test_spy_requires_latitude_bands():
    """``_lat_banded`` accepts only a split along axis 0 into equal per-device
    bands: a longitude split and a replicated field are rejected."""
    if jax.device_count() < 2:
        pytest.skip("needs 2 host devices")
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tests.parallel._spmd_lane_spy import _lat_banded
    mesh = Mesh(np.array(jax.devices()[:2]), ("lat",))
    x = jnp.arange(8 * 16 * 4, dtype=jnp.float64).reshape(8, 16, 4)
    put = lambda spec: jax.device_put(x, NamedSharding(mesh, spec))
    assert _lat_banded(put(P("lat")), 2)
    assert not _lat_banded(put(P(None, "lat")), 2)
    assert not _lat_banded(put(P()), 2)
    assert not _lat_banded(x, 2)
    # odd latitude count, replicated (jax cannot place an uneven NamedSharding
    # band split; the divisibility guard is defensive)
    odd = jnp.zeros((7, 16), jnp.float64)
    assert not _lat_banded(jax.device_put(odd, NamedSharding(mesh, P())), 2)
    # a kernel output missing a required field (q_v on a moist kernel, or
    # u) is not banded, whatever the other fields are
    from collections import namedtuple
    from tests.parallel._spmd_lane_spy import _state_lat_banded
    S = namedtuple("S", "T u v p_s q_v")
    f = put(P("lat"))
    assert _state_lat_banded(S(f, f, f, f, f), 2, True)[0]
    assert not _state_lat_banded(S(f, f, f, f, None), 2, True)[0]
    assert _state_lat_banded(S(f, f, f, f, None), 2, False)[0]
    assert not _state_lat_banded(S(f, None, f, f, f), 2, False)[0]
    assert not _state_lat_banded(S(f, f, f, put(P()), f), 2, True)[0]
