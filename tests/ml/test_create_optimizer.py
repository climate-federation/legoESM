"""Direct unit test for ``legoesm.ml.training.create_optimizer`` schedule guard.

``create_optimizer`` builds an ``optax.warmup_cosine_decay_schedule`` whose cosine
leg is ``decay_steps - warmup_steps``; ``optax.cosine_decay_schedule`` raises
``requires positive decay_steps`` when that is <= 0.  A tiny-steps smoke run (e.g.
the carbon calibration launched with ``--steps 6`` under the sbatch default
``WARMUP=10``, or a 1-step unit smoke) would otherwise crash at optimizer
construction.  The guard clamps ``total_steps>=1`` and
``warmup_steps<=total_steps-1`` so the cosine leg is always >=1 step.

These build only the optax schedule/optimizer (no model, no compile) and run in a
fraction of a second.
"""
from __future__ import annotations

import optax
import pytest

from legoesm.ml.training import TrainingConfig, create_optimizer


@pytest.mark.parametrize(
    "total_steps,warmup_steps",
    [
        (1, 1),      # the mandated tiny case: warmup == total
        (6, 10),     # the real sbatch scenario: --steps 6, default WARMUP=10
        (1, 1000),   # warmup hugely exceeds a 1-step run
        (2, 2),      # warmup == total, > 1
    ],
)
def test_tiny_steps_does_not_crash(total_steps, warmup_steps):
    """warmup_steps >= total_steps must NOT raise (pre-guard: negative cosine leg)."""
    opt = create_optimizer(
        TrainingConfig(lr=1e-3, warmup_steps=warmup_steps,
                       total_steps=total_steps, optimizer="adam"))
    # A real optax transformation with an init/update pair.
    assert isinstance(opt, optax.GradientTransformation)
    # Exercise it on a trivial scalar-leaf pytree so the (guarded) schedule is
    # actually evaluated inside the update, proving it produces finite values.
    import jax.numpy as jnp
    params = {"w": jnp.ones((2, 2)), "b": jnp.zeros((2,))}
    state = opt.init(params)
    grads = {"w": jnp.ones((2, 2)), "b": jnp.ones((2,))}
    updates, _ = opt.update(grads, state, params)
    assert jnp.all(jnp.isfinite(updates["w"]))
    assert jnp.all(jnp.isfinite(updates["b"]))


def test_zero_total_steps_is_clamped():
    """Defensive: total_steps=0 clamps to 1 (>=1 cosine step) rather than crash."""
    opt = create_optimizer(
        TrainingConfig(lr=1e-3, warmup_steps=0, total_steps=0, optimizer="adamw"))
    assert isinstance(opt, optax.GradientTransformation)


def test_normal_schedule_still_builds():
    """A well-posed (warmup < total) config is unaffected by the guard."""
    opt = create_optimizer(
        TrainingConfig(lr=5e-4, warmup_steps=10, total_steps=100, optimizer="adam"))
    assert isinstance(opt, optax.GradientTransformation)


def _head_is_loud():
    """A physics gradient of size 5 beside a near-surface head's of size 200."""
    import jax.numpy as jnp
    return {"core": {"a": jnp.array([3.0, 4.0]), "b": jnp.zeros(1), "frozen": None},
            "head": jnp.full(4, 100.0)}


def test_each_part_is_cut_by_itself():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from legoesm.ml.training import clip_by_part_norm, part_norms

    grad = _head_is_loud()
    assert [float(v) for v in part_norms(grad).values()] == [5.0, 200.0]
    together, apart = optax.clip_by_global_norm(0.7), clip_by_part_norm(0.7)
    cut = apart.update(grad, apart.init(grad))[0]
    assert jax.tree.structure(cut) == jax.tree.structure(grad)
    for part in grad:           # each as if it were the whole gradient
        jax.tree.map(np.testing.assert_array_equal, cut[part],
                     together.update(grad[part], together.init(None))[0])
    np.testing.assert_allclose([float(v) for v in part_norms(cut).values()], 0.7, rtol=1e-6)
    # Cut together, the physics would take a step 40 times smaller.
    slowed = together.update(grad, together.init(grad))[0]
    assert float(optax.global_norm(slowed["core"])) < 0.02
    small = {**grad, "core": {"a": jnp.array([0.3, 0.4]), "b": jnp.zeros(1), "frozen": None}}
    np.testing.assert_array_equal(apart.update(small, None)[0]["core"]["a"], small["core"]["a"])


def test_a_loose_cut_changes_nothing_whatever_the_names():
    """``.a`` and ``a`` are two parts: merged, their leaves would come back swapped."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from legoesm.ml.training import clip_by_part_norm

    for grad in ({".a": jnp.ones(2), "Z": jnp.full(2, 2.0), "a": jnp.full(2, 3.0)},
                 (jnp.ones(2), None, {"x": jnp.zeros(1)}), jnp.arange(3.0)):
        cut = clip_by_part_norm(jnp.inf).update(grad, None)[0]
        assert jax.tree.structure(cut) == jax.tree.structure(grad)
        jax.tree.map(np.testing.assert_array_equal, cut, grad)


def test_the_optimizer_cuts_per_part_and_still_passes_the_gate():
    import jax
    import numpy as np

    from legoesm.ml.training import clip_by_part_norm
    from legoesm.training.inert_params import _adamw_chain_problem

    grad = _head_is_loud()
    tc = TrainingConfig(lr=1e-3, warmup_steps=0, total_steps=10, grad_clip_norm=0.7)
    opt = create_optimizer(tc._replace(grad_clip_per_part=True))
    state = opt.init(grad)
    assert _adamw_chain_problem(state) is None
    got = opt.update(grad, state, grad)[0]
    # A gradient already cut per part passes a common cut to 1 untouched.
    plain = create_optimizer(tc._replace(grad_clip_norm=1.0))
    want = plain.update(clip_by_part_norm(0.7).update(grad, None)[0], plain.init(grad), grad)[0]
    jax.tree.map(np.testing.assert_array_equal, got, want)
