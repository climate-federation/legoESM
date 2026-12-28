"""Bound all-g-point gas optics: gradients, misuse and the timing bench.

Their numerics are held to the Fortran oracle in tests/atmosphere/test_rrtmgp_rte_oracle.py.
"""
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import gas_optics
from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP

_SPEC = importlib.util.spec_from_file_location(
    "bench_rrtmgp_solve", Path(__file__).parents[2] / "scripts/bench/bench_rrtmgp_solve.py")
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


def _solver():
    return RRTMGP.from_legoesm_config(RRTMGPConfig(
        overhead_layer=True, use_scan=True, include_clouds=True, gpoint_batch_size=16))


def test_gradient_is_finite_and_nonzero_outside_the_table():
    t, kw = bench.inputs(4, 16)
    t = t - 60.0  # the top layers fall below the table's 160 K
    s = _solver()
    g = jax.grad(lambda x: jnp.sum(s.solve_columns(T=x, sfc_temperature=x[:, -1], **kw).heating_rate))(t)
    assert np.isfinite(g).all() and np.abs(g).max() > 0


@pytest.fixture(scope="module")
def radiation_gradient_probe():
    """One shared trace for the numerical and compile-footprint regressions."""
    t, kw = bench.inputs(2, 3)
    q = kw.pop("q_v")
    solver = RRTMGP.from_legoesm_config(RRTMGPConfig())

    def loss(x):
        temperature = t + x[0]
        out = solver.solve_columns(T=temperature, q_v=q * x[1],
                                   sfc_temperature=temperature[:, -1], **kw)
        return jnp.sum(out.lw_flux_up[:, 0] + out.sw_flux_up[:, 0])

    x = jnp.array([0.0, 1.0], dtype=t.dtype)
    vg = jax.value_and_grad(loss)
    counts = bench.equation_counts(jax.make_jaxpr(vg)(x).jaxpr)
    return x, loss, vg, counts


def test_default_radiation_temperature_and_humidity_gradients_match_fd(radiation_gradient_probe):
    """Both table-interpolation inputs retain their adjoint at CI size."""
    x, loss, vg, counts = radiation_gradient_probe
    assert sum(counts.values()) < 60_000, counts
    compiled = jax.jit(vg).lower(x).compile()
    # The size of the largest fused kernel drives the compile time (#3041): 6541
    # operations and 6 min when the adjoint adds all bands in one chain, now 592 and 17 s.
    kernels = re.findall(r"\n%fused_computation[^\n]*\{\n(.*?)\n\}", compiled.as_text(), re.S)
    assert kernels and max(k.count("\n") + 1 for k in kernels) < 1_500
    value, gradient = compiled(x)
    assert np.isfinite(value) and np.isfinite(gradient).all()
    assert np.all(np.asarray(gradient) != 0)
    evaluate = jax.jit(loss)
    fd = []
    for i, step in enumerate((1e-3, 1e-4)):
        delta = jnp.zeros_like(x).at[i].set(step)
        fd.append((evaluate(x + delta) - evaluate(x - delta)) / (2 * step))
    np.testing.assert_allclose(gradient, fd, rtol=1e-6, atol=1e-8)


def test_fan_out_only_reorders_the_reverse_sum():
    """Values, both AD modes, second order and vmap equal plain reuse of the input."""
    from jax.test_util import check_grads

    def total(copies):
        return sum(w * jnp.sin(c) ** (w - 1) for w, c in zip((2, 3, 5), copies))

    def fanned(y):
        return total(gas_optics._fan_out(y, 3))

    def plain(y):
        return total((y,) * 3)

    cells = jnp.linspace(0.3, 1.1, 24, dtype=jnp.float64)
    for x in (cells.reshape(2, 3, 4), cells[0]):
        for transform in (lambda f: f, lambda f: jax.grad(lambda y: f(y).sum()),
                          lambda f: lambda y: jax.jvp(f, (y,), (jnp.cos(y),))[1]):
            np.testing.assert_allclose(transform(fanned)(x), transform(plain)(x), rtol=1e-14)
        check_grads(fanned, (x,), order=2)
    np.testing.assert_allclose(jax.vmap(jax.grad(fanned))(cells), jax.vmap(jax.grad(plain))(cells),
                               rtol=1e-14)


def test_reading_gas_optics_needs_the_matching_spectrum_bound():
    s = _solver().optics_lib
    x = jnp.full((2, 1, 4), 250.0)
    with pytest.raises(ValueError, match="with_all_gpts"):
        s.compute_lw_optical_properties(x * 200.0, x, x * 1e20, jnp.array(0))
    lw_only = s.with_all_gpts(True, x * 200.0, x, x * 1e20, None)
    with pytest.raises(ValueError, match="with_all_gpts"):
        lw_only.compute_sw_optical_properties(x * 200.0, x, x * 1e20, jnp.array(0))


def test_bench_inputs_have_level_and_layer_shapes():
    t, kw = bench.inputs(4, 8)
    assert t.shape == (4, 8) and kw["p_half"].shape == (4, 9)
    counts = bench.equation_counts(jax.make_jaxpr(lambda x: (x + 1.) * 2.)(t).jaxpr)
    assert sum(counts.values()) == 2, counts
    nested = jax.jit(lambda x: (x + 1.) * 2.)
    counts = bench.equation_counts(jax.make_jaxpr(lambda x: nested(x) + nested(x))(t).jaxpr)
    assert sum(counts.values()) == 7, counts  # two calls, two bodies, one add
    lib = _solver().optics_lib
    widths = bench.gas_group_widths(lib)
    assert sum(widths["lw"]) == lib.n_gpt_lw
    assert sum(widths["sw"]) == lib.n_gpt_sw


@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_row_interpolation_values_and_ad(pressure, dtype, radiation_gradient_probe):
    """Compact radiation retains interpolation values, edges and second-order AD."""
    from jax.test_util import check_grads
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics import optics_utils as ou

    ref = jnp.arange(4, dtype=dtype)
    gpt = jnp.arange(3, dtype=dtype)
    table = (ref[:, None, None, None] + 2 * ref[None, :, None, None]
             + 3 * ref[None, None, :, None] + gpt[None, None, None, :]
             if pressure else ref[:, None, None] + 3 * ref[None, :, None]
             + gpt[None, None, :])

    def interpolate(x):
        t = ou.create_linear_interpolant(x[0], ref)
        p = ou.create_linear_interpolant(x[1], ref)
        # Temperature-dependent mixture: catches accidental t-corner pairing.
        mix = {side: ou.create_linear_interpolant(
            x[1] + getattr(t, side).idx * dtype(0.1), ref)
            for side in gas_optics._SIDES}
        cells = SimpleNamespace(t_interp=t, p_interp=p)
        return (gas_optics._rows_tpm if pressure else gas_optics._rows_te)(table, cells, mix)

    x = jnp.array([[0.37, 1.21], [0.43, 1.17]], dtype=dtype)
    eager, compiled = interpolate(x), jax.jit(interpolate)(x)
    tol = 1e-6 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(compiled, eager, rtol=tol, atol=tol)
    # E[eta] = x[1] + 0.1 E[t_idx] = x[1] + 0.1*x[0].
    expected = (1.3 * x[0] + (5 if pressure else 3) * x[1])[..., None] + gpt
    np.testing.assert_allclose(compiled, expected, rtol=tol, atol=tol)
    check_grads(interpolate, (x,), order=2, atol=tol * 100, rtol=tol * 100,
                eps=1e-2 if dtype == jnp.float32 else 1e-4)

    # Original advanced indexing wraps negative indices and clamps positive
    # overruns. Every endpoint has nonzero weight; scalar weights and indices
    # must broadcast over the same cells as the original per-corner products.
    t = ou.Interpolant(ou.IndexAndWeight(jnp.array(-2), dtype(0.25)),
                       ou.IndexAndWeight(jnp.array(8), dtype(0.75)))
    p = ou.Interpolant(ou.IndexAndWeight(jnp.array([[1], [8]]), dtype(0.4)),
                       ou.IndexAndWeight(jnp.array([[2], [-1]]), dtype(0.6)))
    m = ou.Interpolant(ou.IndexAndWeight(jnp.array([[-1, 0]]), dtype(0.3)),
                       ou.IndexAndWeight(jnp.array([[1, 8]]), dtype(0.7)))
    edge = (gas_optics._rows_tpm if pressure else gas_optics._rows_te)(
        table, SimpleNamespace(t_interp=t, p_interp=p), {s: m for s in gas_optics._SIDES})
    expected = dtype(2.75) + 3 * jnp.array([[1.6, 2.1]], dtype=dtype)
    if pressure:
        expected = expected + 2 * jnp.array([[1.6], [3.0]], dtype=dtype)
    np.testing.assert_allclose(edge, expected[..., None] + gpt, rtol=tol, atol=tol)

    # Match the original table cotangent too: advanced indexing's default
    # gather clamps CPU forward OOB reads but drops OOB transpose updates.
    def original_edge(coefficients):
        total = 0.0
        for ts in gas_optics._SIDES:
            ti = getattr(t, ts)
            for ps in (gas_optics._SIDES if pressure else (None,)):
                pi = getattr(p, ps) if ps is not None else None
                for ms in gas_optics._SIDES:
                    mi = getattr(m, ms)
                    idx = (ti.idx, pi.idx, mi.idx) if pi is not None else (ti.idx, mi.idx)
                    weight = (ti.weight * pi.weight * mi.weight if pi is not None
                              else ti.weight * mi.weight)
                    total = total + coefficients[idx] * weight[..., None]
        return jnp.sum(total)

    def candidate_edge(coefficients):
        return jnp.sum((gas_optics._rows_tpm if pressure else gas_optics._rows_te)(
            coefficients, SimpleNamespace(t_interp=t, p_interp=p),
            {s: m for s in gas_optics._SIDES}))

    np.testing.assert_allclose(jax.grad(candidate_edge)(table), jax.grad(original_edge)(table),
                               rtol=tol, atol=tol)

    # All-scalar advanced indices use JAX's dynamic-slice specialization.
    t = ou.Interpolant(ou.IndexAndWeight(jnp.array(-5), dtype(0.25)),
                       ou.IndexAndWeight(jnp.array(8), dtype(0.75)))
    p = ou.Interpolant(ou.IndexAndWeight(jnp.array(8), dtype(0.4)),
                       ou.IndexAndWeight(jnp.array(-5), dtype(0.6)))
    m = ou.Interpolant(ou.IndexAndWeight(jnp.array(-5), dtype(0.3)),
                       ou.IndexAndWeight(jnp.array(8), dtype(0.7)))
    np.testing.assert_allclose(candidate_edge(table), original_edge(table), rtol=tol, atol=tol)
    np.testing.assert_allclose(jax.grad(candidate_edge)(table), jax.grad(original_edge)(table),
                               rtol=tol, atol=tol)

    counts = radiation_gradient_probe[3]
    assert sum(counts.values()) < 60_000, counts


@pytest.mark.parametrize("start,end", [(-1, 0), (0, 2), (3, 3)])
def test_malformed_minor_band_limits_are_refused(start, end):
    side = dict(n_minor_absrb_lower=2, minor_lower_bnd_start=[start], minor_lower_bnd_end=[end],
                n_minor_absrb_upper=2, minor_upper_bnd_start=[2], minor_upper_bnd_end=[2])
    names = ("kminor_lower", "kminor_upper", "idx_minor_gases_lower", "idx_minor_gases_upper",
             "minor_lower_scales_with_density", "minor_upper_scales_with_density",
             "idx_scaling_gases_lower", "idx_scaling_gases_upper", "lower_scale_by_complement",
             "upper_scale_by_complement", "minor_lower_gpt_shift", "minor_upper_gpt_shift")
    lookup = SimpleNamespace(bnd_lims_gpt=[[0, 1]], idx_h2o=0, **side, **dict.fromkeys(names))
    cells = SimpleNamespace(temperature=jnp.zeros(1), vmr_fields=None, mix=lambda *_: {})
    with pytest.raises(ValueError, match="minor absorber band limits"):
        gas_optics._minor_band(lookup, cells, jnp.ones(1), 0)


@pytest.mark.parametrize("spectrum", ["lw", "sw"])
def test_minor_absorbers_reuse_fixed_gas_vmr(spectrum, monkeypatch):
    """Repeated band evaluation reads each fixed gas VMR only once per state."""
    lib = _solver().optics_lib
    lookup = getattr(lib, f"gas_optics_{spectrum}")
    limits = [(np.asarray(lookup.minor_lower_bnd_start), np.asarray(lookup.minor_lower_bnd_end),
               lookup.n_minor_absrb_lower),
              (np.asarray(lookup.minor_upper_bnd_start), np.asarray(lookup.minor_upper_bnd_end),
               lookup.n_minor_absrb_upper)]
    band = None
    for b in range(len(lookup.bnd_lims_gpt)):
        sizes = [max(0, int(end[b]) - int(start[b]) + 1) if int(start[b]) != n else 0
                 for start, end, n in limits]
        sides = sum(n > 0 for n in sizes)
        if sum(sizes) > sides:
            band = b
            break
    assert band is not None, "table fixture needs multiple absorbers on a band side"
    t, kw = bench.inputs(2, 3)
    t, p = t[:, None, :], kw["p_full"][:, None, :]
    t = t.at[..., 0].set(140.0).at[..., -1].set(370.0)
    p = p.at[..., 0].set(0.01)
    cells = gas_optics._Cells(lookup, lib.vmr_lib, t, p, None)
    cells.mix(band, False)  # exclude dynamic major-species lookups
    calls = []
    original = gas_optics.get_vmr

    def counted(*args):
        gas = np.asarray(args[2])
        assert np.all(gas == gas.flat[0])
        calls.append(int(gas.flat[0]))
        return original(*args)

    uncached = SimpleNamespace(**{k: v for k, v in vars(cells).items() if k != "_corners"},
        mix=cells.mix,
        minor_vmr=lambda gas: original(lookup, lib.vmr_lib,
            gas * jnp.ones_like(cells.tropo_idx), None).astype(t.dtype))
    expected = gas_optics._minor_band(lookup, uncached, jnp.ones_like(t), band)
    monkeypatch.setattr(gas_optics, "get_vmr", counted)
    # Unit molecular column: a call-count control, not a physical atmosphere.
    value = gas_optics._minor_band(lookup, cells, jnp.ones_like(t), band)
    assert value is not None and np.isfinite(value).all() and np.any(np.asarray(value) != 0)
    repeated = gas_optics._minor_band(lookup, cells, jnp.ones_like(t), band)
    np.testing.assert_array_equal(value, repeated)
    assert calls and len(calls) == len(set(calls)), calls
    np.testing.assert_array_equal(value, expected)
    monkeypatch.setattr(gas_optics, "get_vmr", original)

    # Compare cached rows with original indexing across all keys and scalings.
    for b, (first, last) in enumerate(np.asarray(lookup.bnd_lims_gpt)):
        table = lookup.kmajor[..., int(first):int(last) + 1]
        for scale in (False, True):
            mix = cells.mix(b, scale)
            reference = 0.0
            for ts in gas_optics._SIDES:
                ti = getattr(cells.t_interp, ts)
                for ps in gas_optics._SIDES:
                    pi = getattr(cells.p_interp, ps)
                    for ms in gas_optics._SIDES:
                        mi = getattr(mix[ts], ms)
                        reference = reference + table[ti.idx, pi.idx, mi.idx] * (
                            ti.weight * pi.weight * mi.weight)[..., None]
            np.testing.assert_array_equal(gas_optics._rows_tpm(table, cells, mix), reference)
            if spectrum == "sw" and not scale:
                for name in ("rayl_lower", "rayl_upper"):
                    rayleigh = getattr(lookup, name)[..., int(first):int(last) + 1]
                    reference = 0.0
                    for ts in gas_optics._SIDES:
                        ti = getattr(cells.t_interp, ts)
                        for ms in gas_optics._SIDES:
                            mi = getattr(mix[ts], ms)
                            reference = reference + rayleigh[ti.idx, mi.idx] * (
                                ti.weight * mi.weight)[..., None]
                    np.testing.assert_array_equal(gas_optics._rows_te(rayleigh, cells, mix), reference)
    assert cells._corners

