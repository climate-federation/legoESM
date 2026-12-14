"""Spy on the lat-band SPMD kernels the ModelDriver runs (test helper).

``SpmdSpy(monkeypatch)`` wraps the four lat-band kernel builders -- the
operator-split step / segment (``sharded_operator_split_step``) and the
stateless step / segment (``sharded_atm_latlon_step``) -- so that every
EXECUTION of a kernel they return is recorded with:

* the steps it advanced (1 per step kernel, ``n_steps`` per segment);
* whether its output state is LATITUDE-partitioned over the 2 devices:
  ``T``, ``u``, ``v``, ``p_s`` (and ``q_v`` on a kernel built with
  ``advect_moisture=True``) all present on EVERY execution, each split
  along axis 0 into ``n_dev`` equal bands at the exact band offsets, all
  other axes whole;
* whether its input state IS the previous execution's output (the run
  threads the kernel's state; a fallback that steps another state, or
  discards a result, breaks the chain).

The driver looks these builders up as module attributes at call time, so
patching the modules intercepts every production dispatch.
"""
from __future__ import annotations


def _state(out):
    """The stepped state of a kernel result (``state`` or ``(state, ...)``)."""
    if isinstance(out, tuple) and not hasattr(out, "_fields"):
        return out[0]
    return out


_PROGNOSTIC = ("T", "u", "v", "p_s")


def _lat_banded(x, n_dev):
    """``x`` split along axis 0 (latitude) into ``n_dev`` equal bands, band i
    on its own device holding rows [i*band, (i+1)*band), every other axis
    whole (a longitude/level split, an uneven split, or a replicated field,
    fails)."""
    import jax
    x = getattr(x, "data", x)
    if not (isinstance(x, jax.Array) and x.ndim >= 1
            and len(x.sharding.device_set) == n_dev
            and x.shape[0] % n_dev == 0):
        return False
    band = x.shape[0] // n_dev
    shards = x.addressable_shards
    if len(shards) != n_dev or len({s.device for s in shards}) != n_dev:
        return False
    spans = sorted((s.index[0].start, s.index[0].stop) for s in shards)
    return (spans == [(i * band, (i + 1) * band) for i in range(n_dev)]
            and all(s.data.shape == (band,) + x.shape[1:] for s in shards))


def _state_lat_banded(st, n_dev, moist):
    """Every required prognostic present and latitude-banded: ``T, u, v,
    p_s`` on every kernel, plus ``q_v`` on a moisture-advecting kernel."""
    need = _PROGNOSTIC + (("q_v",) if moist else ())
    ok = all(getattr(st, f, None) is not None
             and _lat_banded(getattr(st, f), n_dev) for f in need)
    return ok, tuple(f for f in need if getattr(st, f, None) is not None)


class SpmdSpy:
    BUILDERS = (
        ("legoesm.driver.sharded_operator_split_step",
         "make_sharded_operator_split_step", "opsplit"),
        ("legoesm.driver.sharded_operator_split_step",
         "make_sharded_operator_split_segment", "opsplit"),
        ("legoesm.atmosphere.dynamics.gcm.sharded_atm_latlon_step",
         "make_sharded_atm_latlon_step", "stateless"),
        ("legoesm.atmosphere.dynamics.gcm.sharded_atm_latlon_step",
         "make_sharded_atm_latlon_segment", "stateless"),
    )

    def __init__(self, monkeypatch, n_dev: int = 2):
        import importlib
        self.n_dev = n_dev
        self.builds: list[tuple] = []     # (lane, builder, mesh size, kwargs)
        self.execs: list[dict] = []
        self._last = None
        for mod, nm, lane in self.BUILDERS:
            m = importlib.import_module(mod)
            monkeypatch.setattr(m, nm, self._wrap(getattr(m, nm), nm, lane))

    def _wrap(self, build, nm, lane):
        seg_builder_n = nm == "make_sharded_atm_latlon_segment"

        def builder(model, mesh, *a, **k):
            self.builds.append((lane, nm, None if mesh is None
                                else mesh.devices.size, dict(k)))
            kern = build(model, mesh, *a, **k)
            n_fixed = int(a[0]) if seg_builder_n else None

            def counted(*ka, **kk):
                out = kern(*ka, **kk)
                st = _state(out)
                if nm.endswith("_step"):
                    steps = 1
                elif n_fixed is not None:
                    steps = n_fixed
                else:
                    steps = int(ka[2])
                banded, fields = _state_lat_banded(
                    st, self.n_dev, bool(k.get("advect_moisture")))
                self.execs.append(dict(
                    lane=lane, builder=nm, steps=steps,
                    sharded=banded, fields=tuple(fields),
                    threaded=(self._last is None or ka[0] is self._last)))
                self._last = st
                return out
            return counted
        return builder

    def reset(self):
        self.builds.clear()
        self.execs.clear()
        self._last = None

    def check(self, lane: str, n_steps: int, what: str = "") -> None:
        """Assert the run advanced ALL ``n_steps`` through ``lane``'s
        kernels, every output sharded over ``n_dev`` devices, each
        execution stepping the previous execution's output."""
        ex = self.execs
        assert ex, f"{what}: no lat-band SPMD kernel executed"
        assert {e["lane"] for e in ex} == {lane}, (what, ex)
        assert all(b[2] == self.n_dev for b in self.builds), (what, self.builds)
        assert sum(e["steps"] for e in ex) == n_steps, (
            f"{what}: SPMD kernels advanced {sum(e['steps'] for e in ex)} of "
            f"{n_steps} steps")
        assert all(e["sharded"] for e in ex), (
            f"{what}: a kernel output field is not latitude-banded over "
            f"{self.n_dev} devices: {ex}")
        assert all(e["threaded"] for e in ex), (
            f"{what}: a kernel stepped a state other than the previous "
            f"kernel output: {ex}")
