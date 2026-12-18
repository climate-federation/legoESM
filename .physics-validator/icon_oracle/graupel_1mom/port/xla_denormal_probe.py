"""XLA CPU subnormal probe: does jit flush subnormal inputs/results (DAZ/FTZ)?"""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
x = np.array([5e-324, 5.4e-323, 3.177e-321, 2.3e-309, 3.9627400931901983e-308])
for name, f in (("x*1.0", lambda v: v * 1.0), ("x*0.5", lambda v: v * 0.5), ("x+0", lambda v: v + 0.0)):
    got = np.asarray(jax.jit(f)(x))
    print(f"RESULT {name} jit vs numpy: {int((got == f(x)).sum())}/{x.size} equal; jit={got.tolist()}")
