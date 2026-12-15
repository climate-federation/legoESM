"""DECISION 198: the traced O6 redistribution donor loop keeps bits and differentiates.

Under a JAX transform the ``rdgrft_shift`` donor-category loop (``DO jl1``,
icedyn_rdgrft.f90:722-939) runs as one static-trip ``fori_loop``; eager calls
keep the Python loop.  On the O6 unit-test fixture both paths are pinned to the
parent program's digest (b17f14b73c), and the compiled reverse pass must match
central finite differences of the same compiled forward on smooth elements.
"""

from __future__ import annotations

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tests.ice.unit.test_si3_o6_rdgrft_cor as o6
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ice.ridging import SI3RdgrftState, si3_ice_dyn_rdgrft

# sha256 over (path, dtype, shape, bytes) of every SI3RdgrftResult leaf for
# o6._inputs(), measured at b17f14b73c under jax.jit and jax.disable_jit
# (both gave this digest).
PARENT_DIGEST = "961587bdc9948e28eadad1b8ea7e226cca630b88a70b61efc5ec234ab51de01e"


@pytest.fixture(autouse=True)
def _libm_cpu():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64(transcendentals="libm"))
    with jax.default_device(jax.devices("cpu")[0]):
        yield
    set_policy(previous)


def _fixture():
    s, divu, delta, sst, sss = o6._inputs()
    return ({k: jnp.asarray(s[k]) for k in SI3RdgrftState._fields},
            jnp.asarray(divu), jnp.asarray(delta), jnp.asarray(sst), jnp.asarray(sss))


def _run(x):
    st, divu, delta, sst, sss = x
    return si3_ice_dyn_rdgrft(SI3RdgrftState(**st), divu_i=divu, delta_i=delta, sst_m=sst, sss_m=sss,
                              hi_max=o6.HI_MAX, nn_hls=o6.NN_HLS, config=o6.RDG_CFG)


def _digest(tree) -> str:
    sha = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        leaf = np.ascontiguousarray(np.asarray(leaf))
        sha.update(f"{jax.tree_util.keystr(path)}|{leaf.dtype}|{leaf.shape}|".encode())
        sha.update(leaf.tobytes())
    return sha.hexdigest()


def test_traced_rdgrft_keeps_parent_forward_bits():
    x = _fixture()
    with jax.disable_jit():  # concrete inputs: the eager Python donor loop, op by op
        eager = _run(x)
    compiled = jax.jit(_run)(x)  # traced inputs: the donor fori_loop
    assert int(eager.n_passes) >= 2 and int(np.asarray(eager.selected).sum()) == 19
    assert (_digest(eager), _digest(compiled)) == (PARENT_DIGEST, PARENT_DIGEST)


# (state leaf, index, relative step): area, thickness, snow, enthalpy, pond and
# heat-content elements of ridging cells; central differences at relative
# steps 1e-4 and 1e-5 agree to 1e-6.  Each case is judged by its own relative
# error |AD - FD| / max(|AD|, |FD|).  The quotient's rounding noise,
# eps |f| / (2 h) with |f| ~ 9.2e2, is at most 9.1e-8 of |AD| (the pond case).
# Measured: 1.4e-9, 7.5e-10, 1.3e-10, 2.1e-10, 1.7e-8, 1.3e-10.
FD_CASES = (
    ("a_i", (6, 4, 4), 1.0e-4),
    ("v_i", (6, 4, 4), 1.0e-4),
    ("v_s", (6, 4, 4), 1.0e-4),
    ("e_i", (5, 3, 0, 2), 1.0e-4),
    ("v_ip", (6, 4, 4), 1.0e-4),
    ("oa_i", (5, 3, 2), 1.0e-4),
)


def test_traced_rdgrft_reverse_mode_matches_central_differences():
    x = _fixture()
    weights = [1.0 / (1.0 + float(np.max(np.abs(np.asarray(o))))) for o in jax.jit(lambda y: list(_run(y).state))(x)]

    def objective(y):
        return sum(jnp.sum(o) * w for o, w in zip(_run(y).state, weights))

    value, grad = jax.jit(jax.value_and_grad(objective)).lower(x).compile()(x)
    assert np.isfinite(float(value))
    assert all(np.isfinite(np.asarray(g)).all() for g in jax.tree_util.tree_leaves(grad))
    forward = jax.jit(objective)

    def perturbed(name, index, v):
        st = dict(x[0])
        st[name] = st[name].at[index].set(v)
        return (st,) + x[1:]

    failures = []
    for name, index, rel in FD_CASES:
        x0 = float(x[0][name][index])
        g = float(grad[0][name][index])
        h = rel * abs(x0)
        fd = (float(forward(perturbed(name, index, x0 + h)))
              - float(forward(perturbed(name, index, x0 - h)))) / (2.0 * h)
        relative = abs(g - fd) / max(abs(g), abs(fd))
        if g == 0.0 or not relative <= 1.0e-6:
            failures.append((name, index, g, fd, relative))
    assert failures == []


def _shift_inputs():
    from legoesm.ice import ridging as rdg

    s, divu, delta, sst, sss = o6._inputs()
    st = {k: jnp.asarray(v, jnp.float64) for k, v in s.items()}
    zdivu, zdelt = jnp.asarray(divu), jnp.asarray(delta)
    cn = 0.5 * 0.5 * (zdelt - jnp.abs(zdivu)) - jnp.minimum(zdivu, 0.0)
    prep = rdg._rdgrft_prep(st["a_i"], st["v_i"], st["ato_i"], cn, cn + zdivu, o6.RDG_CFG)
    cells = jnp.ones((o6.JPI, o6.JPJ), bool).at[:o6.NN_HLS].set(False).at[:, :o6.NN_HLS].set(False)
    return st, cells, tuple(prep), jnp.asarray(sst), jnp.asarray(sss), jnp.asarray(o6.HI_MAX)


def test_traced_shift_skips_the_donor_loop_only_when_no_cell_donates():
    from legoesm.ice import ridging as rdg

    def shift(st, cells, prep, sst, sss, hi_max):
        return rdg._rdgrft_shift(st, cells, prep, sst, sss, hi_max, o6.RDG_CFG)

    x0 = _shift_inputs()
    closed = jax.make_jaxpr(shift)(*x0)
    top = closed.jaxpr.eqns
    loops = ("scan", "while")  # a static-trip fori_loop traces to scan
    assert not [e for e in top if e.primitive.name in loops]
    # lax.cond(pred, run, skip) traces with branches[0] = skip (empty), branches[1] = run.
    guarded = [n for n, e in enumerate(top) if e.primitive.name == "cond"
               and [len(b.jaxpr.eqns) == 0 for b in e.params["branches"]] == [True, False]
               and any(q.primitive.name in loops for q in e.params["branches"][1].jaxpr.eqns)]
    assert len(guarded) == 1
    branch_index = closed.jaxpr.replace(eqns=top[:guarded[0]], outvars=[top[guarded[0]].invars[0]])

    st, cells, prep, sst, sss, hi_max = x0
    apartf, cg = prep[0], prep[8]
    jpl = st["a_i"].shape[-1]
    i, j = (int(v) for v in np.argwhere(np.asarray(
        cells & (cg > 0.0) & (apartf[..., 1:] > 0.0).all(axis=-1)))[0])
    open_only = jnp.zeros_like(apartf).at[..., 0].set(1.0)
    cg_all = jnp.full_like(cg, 1.0e-4)

    def case(cells_=cells, apartf_=apartf, cg_=cg):
        p = list(prep)
        p[0], p[8] = apartf_, cg_
        return st, cells_, tuple(p), sst, sss, hi_max

    # Each skip case removes exactly one factor of the donor mask; "disjoint" has
    # every factor somewhere but never all three in one cell (cell 0,0 is halo).
    cases = [("donors", case(), True),
             ("no closing", case(cg_=jnp.zeros_like(cg).at[i, j].set(-0.0)), False),
             ("only open water", case(apartf_=open_only, cg_=cg_all), False),
             ("no cells", case(cells_=jnp.zeros_like(cells), cg_=cg_all), False),
             ("disjoint", case(apartf_=open_only.at[0, 0, 1:].set(0.2).at[i, j, 1:].set(0.2),
                               cg_=jnp.zeros_like(cg).at[0, 0].set(1.0e-4).at[i, j + 1].set(1.0e-4)),
              False)]
    cases += [(f"only category {jl1}",
               case(apartf_=jnp.zeros_like(apartf).at[i, j, jl1 + 1].set(apartf[i, j, jl1 + 1]),
                    cg_=jnp.zeros_like(cg).at[i, j].set(cg[i, j])), True)
              for jl1 in range(jpl)]

    jitted = jax.jit(shift)
    for label, x, runs in cases:
        taken = jax.core.eval_jaxpr(branch_index, closed.consts, *jax.tree_util.tree_leaves(x))[0]
        assert int(taken) == int(runs), label
        with jax.disable_jit():  # eager: the Python donor loop always runs
            eager = shift(*x)
        compiled = jitted(*x)
        assert bool((eager["a_i"] != x[0]["a_i"]).any()) == runs, label
        for k in eager:
            np.testing.assert_array_equal(np.asarray(compiled[k]).view(np.uint64),
                                          np.asarray(eager[k]).view(np.uint64), err_msg=f"{label}: {k}")
