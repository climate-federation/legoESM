"""Spy on the lat-band SPMD kernels the ModelDriver runs (test helper).

``SpmdSpy(monkeypatch)`` wraps the four lat-band kernel builders -- the
operator-split step / segment (``sharded_operator_split_step``) and the
stateless step / segment (``sharded_atm_latlon_step``) -- so that every
EXECUTION of a kernel they return is recorded with:

* the steps it advanced (1 per step kernel, ``n_steps`` per segment);
* whether its output state is sharded over 2 devices (``T`` not fully
  replicated, on a 2-device set);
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


def _sharded_on(x, n_dev):
    import jax
    x = getattr(x, "data", x)
    return (isinstance(x, jax.Array) and len(x.sharding.device_set) == n_dev
            and not x.sharding.is_fully_replicated)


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
                self.execs.append(dict(
                    lane=lane, builder=nm, steps=steps,
                    sharded=_sharded_on(getattr(st, "T", None), self.n_dev),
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
            f"{what}: a kernel output is not sharded over {self.n_dev} "
            f"devices: {ex}")
        assert all(e["threaded"] for e in ex), (
            f"{what}: a kernel stepped a state other than the previous "
            f"kernel output: {ex}")
