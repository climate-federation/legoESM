"""The ocean-only ``DuoSWBoundary`` and the ``fori`` arm of
``advance_duo_outer_step`` (fv3_duo_stepper) leave the certified step
untouched: an all-wet boundary carrying the context's own ``hs6`` is
bit-identical to ``boundary=None``, and the fori arm reproduces the Python
loop's cadence (incl. the beta PG off-centering carry)."""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.core.fv3_duo_stepper import (  # noqa: E402
    SW_CFG_CASE8, DuoSWBoundary, advance_duo_outer_step, states_to_jax,
)
from legoesm.core.fv3_native_duo_stepper import w2_six_face_state  # noqa: E402
from legoesm.grids.factory import create_fv3_duo_grid  # noqa: E402


@pytest.fixture(scope="module")
def duo():
    b = create_fv3_duo_grid(8)
    st = states_to_jax(w2_six_face_state(b.ctx_np))
    return b.ctx_jax, st


def _all_wet(ctx):
    m = ctx.m_a
    cx = jnp.ones((6, m + 1, m))
    cy = jnp.ones((6, m, m + 1))
    return DuoSWBoundary(hs6=ctx.hs6, wet6=jnp.ones((6, m, m)), cmask_x=cx,
                         cmask_y=cy, dmask_u=cy, dmask_v=cx)


def test_all_wet_boundary_is_bit_identical(duo):
    ctx, st = duo
    kw = dict(d_ext=0.0, sw_cfg=SW_CFG_CASE8, beta=0.4)
    a = advance_duo_outer_step(ctx, st, 600.0, 2, **kw)
    b = advance_duo_outer_step(ctx, st, 600.0, 2, boundary=_all_wet(ctx),
                               **kw)
    for k in ("delp", "pt", "u", "v"):
        assert bool(jnp.all(a[k] == b[k])), k


@pytest.mark.parametrize("beta", [0.0, 0.4])
def test_fori_arm_matches_python_loop(duo, beta):
    ctx, st = duo
    kw = dict(d_ext=0.0, sw_cfg=SW_CFG_CASE8, beta=beta)
    a = advance_duo_outer_step(ctx, st, 900.0, 3, **kw)
    b = advance_duo_outer_step(ctx, st, 900.0, 3, fori=True, **kw)
    for k in ("delp", "pt", "u", "v"):
        np.testing.assert_allclose(np.asarray(b[k]), np.asarray(a[k]),
                                   rtol=1e-12, atol=1e-12 * float(
                                       jnp.max(jnp.abs(a[k]))))
