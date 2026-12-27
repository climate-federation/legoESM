"""Bitwise probe of the JAX/XLA primitives the ICON graupel port relies on (x64, CPU, jit).

Reference = glibc libm through ctypes (what gfortran -O0 calls for EXP/LOG/SQRT/pow)
and plain IEEE arithmetic in numpy.  Prints one RESULT line per primitive.
"""
import ctypes
import sys

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

libm = ctypes.CDLL("libm.so.6")
for f in ("exp", "log", "sqrt", "pow", "tgamma"):
    getattr(libm, f).restype = ctypes.c_double
libm.exp.argtypes = libm.log.argtypes = libm.sqrt.argtypes = libm.tgamma.argtypes = [ctypes.c_double]
libm.pow.argtypes = [ctypes.c_double, ctypes.c_double]

rng = np.random.default_rng(1)
n = 200000
xs_exp = np.concatenate([rng.uniform(-60, 60, n), rng.uniform(-1, 1, n), rng.uniform(-745, 709, n)])
xs_log = np.concatenate([10.0 ** rng.uniform(-30, 10, n), rng.uniform(0.5, 2.0, n)])


def ref(fn, xs):
    return np.array([fn(float(x)) for x in xs])


def cmp(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    bad = np.count_nonzero(a.view(np.int64) != b.view(np.int64))
    ulp = np.max(np.abs(a.view(np.int64) - b.view(np.int64))) if bad else 0
    print(f"RESULT {name}: {a.size - bad}/{a.size} bitwise equal, max ulp {ulp}")
    return bad == 0


ok = True
print("jax", jax.__version__, "backend", jax.default_backend(), file=sys.stderr)
ok &= cmp("exp jit vs libm", jax.jit(jnp.exp)(xs_exp), ref(libm.exp, xs_exp))
ok &= cmp("exp eager vs libm", jnp.exp(xs_exp), ref(libm.exp, xs_exp))
ok &= cmp("log jit vs libm", jax.jit(jnp.log)(xs_log), ref(libm.log, xs_log))
ok &= cmp("sqrt jit vs libm", jax.jit(jnp.sqrt)(xs_log), ref(libm.sqrt, xs_log))
# scalar-shaped (inside a scan body the ops are on (ncol,) vectors; check size-1 too)
ok &= cmp("exp jit size1 vs libm", np.array([jax.jit(jnp.exp)(np.array([x]))[0] for x in xs_exp[:2000]]),
          ref(libm.exp, xs_exp[:2000]))
# division by a literal constant (XLA may rewrite A/C -> A*(1/C))
a = rng.uniform(1e-3, 1e5, n)
ok &= cmp("x/3.7 jit vs numpy", jax.jit(lambda x: x / 3.7)(a), a / 3.7)
ok &= cmp("x/6.0 jit vs numpy", jax.jit(lambda x: x / 6.0)(a), a / 6.0)
ok &= cmp("3.7/x jit vs numpy", jax.jit(lambda x: 3.7 / x)(a), 3.7 / a)
# mul-add contraction (FMA) and reassociation
b, c = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
ok &= cmp("a*b+c jit vs numpy", jax.jit(lambda a, b, c: a * b + c)(a, b, c), a * b + c)
ok &= cmp("(a+b)+c jit vs numpy", jax.jit(lambda a, b, c: (a + b) + c)(a, b, c), (a + b) + c)
ok &= cmp("a*b*c*d jit vs numpy", jax.jit(lambda a, b, c: a * b * c * a)(a, b, c), a * b * c * a)
# scan body (the port's structure) -- exp/log inside lax.scan under vmap
def body(carry, x):
    return carry, jnp.exp(0.3 * jnp.log(x)) / x
_, ys = jax.jit(lambda xs: jax.lax.scan(body, 0.0, xs))(xs_log[:5000])
ok &= cmp("exp(0.3*log(x))/x in scan vs libm", ys, np.array([libm.exp(0.3 * libm.log(x)) / x for x in xs_log[:5000]]))
# x+0.0 and x*1.0 with signed zero
z = np.array([-0.0, 0.0, 1.0])
ok &= cmp("x+0.0 jit (signed zero)", jax.jit(lambda x: x + 0.0)(z), z + 0.0)
print(f"RESULT primitives: {'ALL BITWISE' if ok else 'SOME DIFFER'}")
