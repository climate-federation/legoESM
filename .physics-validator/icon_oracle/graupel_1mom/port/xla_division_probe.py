"""XLA reassociation probe: q/(0.5*zdt/dz) under jit vs numpy (RESULT line).
Run with and without --xla_disable_hlo_passes=algsimp in XLA_FLAGS."""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
q, dz = rng.random(100000), rng.random(100000) * 700 + 100
ref = q / (0.5 * 30.0 / dz)
got = np.asarray(jax.jit(lambda q, z, d: q / (0.5 * z / d))(q, 30.0, dz))
print("RESULT a/(b/c) jit vs numpy:", int((got == ref).sum()), "/", q.size)
