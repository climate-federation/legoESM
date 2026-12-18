"""Dry lat-lon runs are unchanged by moving moisture into the dycore state.

The moist lat-lon lanes now carry their moisture in the C-grid dycore state
(serial compiled, per-step and lat-band SPMD).  A DRY run must not change: this
test pins the SHA-256 of every native final array (face winds or cell winds,
T, p_s, phis, moisture) of two small dry decks on every lat-lon driver lane.
The original pins matched the pre-change head (9c20bdc1bb) on 2026-12-14.
Re-pinned after merging main 9d3f5f8039 (2026-12-18): all 80 native-array
hashes match that main revision and the merged moisture-handoff change on
the same node (Python 3.11, jax/jaxlib 0.10.0, CPU/fp64, two host devices).
The 22 changed pins are the 20 face winds plus T and p_s on the Held-Suarez
SPMD lane. The decks, loop/sharding checks and other 58 hashes are unchanged.

Decks (4 steps, 8-degree grid, 8 levels, fp64, CPU): pure Held-Suarez (its
SPMD run takes the stateless lane) and gray radiation (its SPMD run takes the
operator-split lane whose moisture wiring changed).  Each serial run must be
advanced by its own loop; each SPMD run must advance every step through its
lat-band kernel on 2 devices, outputs sharded, the state threaded
(``tests/parallel/_spmd_lane_spy.py``).

Digests are bitwise results of one XLA build: pinned with the jax/jaxlib
versions below; on another version the test SKIPS with a re-pin message
(re-measure on both revisions before re-pinning).  The SPMD lane needs
``XLA_FLAGS=--xla_force_host_platform_device_count=2``.
"""
from __future__ import annotations

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

PINNED_VERSIONS = ("0.10.0", "0.10.0")          # (jax, jaxlib)
#: "deck/disc/lane" -> {array name: sha256(dtype|shape|bytes)[:16]}
PINNED: dict[str, dict[str, str]] = {
    "gray/finite_volume/compiled": {
        "LatLonFaceWindState.T": "190e58475fa979be",
        "LatLonFaceWindState.p_s": "affd0750a6ab1ca8",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "b5b105d9b249bec8",
        "LatLonFaceWindState.v_f": "4bf111d46b4d57c8",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "9ccc3c2d82a68e1a",
    },
    "gray/finite_volume/per_step": {
        "LatLonFaceWindState.T": "2bb3251f9c4777ec",
        "LatLonFaceWindState.p_s": "b09d8da706639cf5",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "47edbd5a58533a92",
        "LatLonFaceWindState.v_f": "0d6772ef240850d7",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "35c0706a1f57f843",
    },
    "gray/latlon_cgrid/compiled": {
        "LatLonFaceWindState.T": "190e58475fa979be",
        "LatLonFaceWindState.p_s": "affd0750a6ab1ca8",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "b5b105d9b249bec8",
        "LatLonFaceWindState.v_f": "4bf111d46b4d57c8",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "9ccc3c2d82a68e1a",
    },
    "gray/latlon_cgrid/per_step": {
        "LatLonFaceWindState.T": "2bb3251f9c4777ec",
        "LatLonFaceWindState.p_s": "b09d8da706639cf5",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "47edbd5a58533a92",
        "LatLonFaceWindState.v_f": "0d6772ef240850d7",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "35c0706a1f57f843",
    },
    "gray/latlon_cgrid/spmd": {
        "LatLonFaceWindState.T": "b5b69b07aeffbe60",
        "LatLonFaceWindState.p_s": "66fe3358f33ad309",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "ee2b30c38c34de31",
        "LatLonFaceWindState.v_f": "8dc16abbd1259951",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "524aa2afcccc390a",
    },
    "hs/finite_volume/compiled": {
        "LatLonFaceWindState.T": "e94b94fa2309a0e2",
        "LatLonFaceWindState.p_s": "38723b13dd6cf562",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "9a18e22ba52fb366",
        "LatLonFaceWindState.v_f": "18867f297b7175a4",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "69432f6fd544e4de",
    },
    "hs/finite_volume/per_step": {
        "LatLonFaceWindState.T": "f08f32995d635688",
        "LatLonFaceWindState.p_s": "1021d46bbf765ec2",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "5c86121eb2bed3ac",
        "LatLonFaceWindState.v_f": "0306f28d0b0df856",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "215f51e5f135c49a",
    },
    "hs/latlon_cgrid/compiled": {
        "LatLonFaceWindState.T": "e94b94fa2309a0e2",
        "LatLonFaceWindState.p_s": "38723b13dd6cf562",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "9a18e22ba52fb366",
        "LatLonFaceWindState.v_f": "18867f297b7175a4",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "69432f6fd544e4de",
    },
    "hs/latlon_cgrid/per_step": {
        "LatLonFaceWindState.T": "f08f32995d635688",
        "LatLonFaceWindState.p_s": "1021d46bbf765ec2",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "5c86121eb2bed3ac",
        "LatLonFaceWindState.v_f": "0306f28d0b0df856",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "215f51e5f135c49a",
    },
    "hs/latlon_cgrid/spmd": {
        "LatLonFaceWindState.T": "5e0080175fc63d8d",
        "LatLonFaceWindState.p_s": "9da4a5228d404e8e",
        "LatLonFaceWindState.phis": "a35f9b33c77d1c9c",
        "LatLonFaceWindState.u_f": "147827eba9a9808b",
        "LatLonFaceWindState.v_f": "0d10312572125a62",
        "tracer.q_c": "fa932e9d3185e3e6",
        "tracer.q_r": "fa932e9d3185e3e6",
        "tracer.q_v": "1802f96fb28c5d04",
    },
}
#: (deck, disc, lane) of every pinned run; lane "spmd" needs 2 devices
RUNS = tuple((deck, disc, lane)
             for deck in ("hs", "gray")
             for disc in ("latlon_cgrid", "finite_volume")
             for lane in ("compiled", "per_step", "spmd")
             if not (lane == "spmd" and disc != "latlon_cgrid"))
N_STEPS, DT = 4, 300.0


def _digest(a) -> str:
    a = np.asarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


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


def run_digests(out, deck, disc, lane, monkeypatch) -> dict[str, str]:
    """Digests of one run's native final arrays, its run loop and SPMD
    execution checked."""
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
            out[f"{type(st).__name__}.{k}"] = _digest(v)
    for k, v in d.tracers.items():
        if v is not None:
            out[f"tracer.{k}"] = _digest(v)
    return out


@pytest.mark.parametrize("deck,disc,lane", RUNS,
                         ids=["/".join(r) for r in RUNS])
def test_dry_default_lane_is_unchanged(deck, disc, lane, tmp_path,
                                       monkeypatch, request):
    import jaxlib
    if (jax.__version__, jaxlib.__version__) != PINNED_VERSIONS:
        pytest.skip(f"digests pinned for jax/jaxlib {PINNED_VERSIONS}, got "
                    f"{(jax.__version__, jaxlib.__version__)}: re-measure on "
                    f"the pre-change revision and this one, then re-pin")
    if jax.default_backend() != "cpu":
        pytest.skip("digests pinned on CPU")
    if lane == "spmd" and jax.device_count() < 2:
        pytest.skip("needs 2 host devices")
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    request.addfinalizer(jax.clear_caches)
    got = run_digests(tmp_path, deck, disc, lane, monkeypatch)
    assert got == PINNED[f"{deck}/{disc}/{lane}"]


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
