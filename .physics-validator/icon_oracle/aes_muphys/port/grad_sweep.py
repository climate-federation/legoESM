"""FD step sweep of check_grads' VJP cotangent projection for a smoothed ICON
graupel port's gradient test (AES or NWP), with the SAME tangent and cotangent
check_grads(order=1, modes=["rev"]) draws (jax public_test_util.check_vjp:
np.random.RandomState(0), tangent first, then cotangent).  Prints
<t, VJP(c)> and <FD_eps(t), c> for eps 1e-2 .. 1e-12, x64.  No verdict.

    python grad_sweep.py REPO {aes|nwp} FIELD
REPO = checkout whose tests/atmosphere/microphysics/unit provides the test module.
"""
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

repo, which, field = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, str(repo / "tests" / "atmosphere" / "microphysics" / "unit"))
if which == "aes":
    import test_icon_aes_graupel_smooth as ts  # noqa: E402
    f, shp = ts._relative_fn(ts._cols(field), ts.DEFAULTS)
    u = jnp.zeros((len(ts.STATE),) + shp)
else:
    import test_icon_graupel_smooth as ts  # noqa: E402
    cols = ts._cols(field)
    arrays, init, opts = ts.CASES["base"]
    f = ts._relative_state_fn(ts._sub(arrays, cols), init, opts, ts.DEFAULTS)
    u = jnp.zeros((len(ts.STATE),) + arrays["t"][np.asarray(cols)].shape)
f = jax.jit(f)
rng = np.random.RandomState(0)
y, vjp = jax.vjp(f, u)
t = np.asarray(rng.randn(*u.shape), dtype=np.float64)
c = np.asarray(rng.randn(*np.shape(y)), dtype=np.float64)
ip_vjp = float(np.dot(t.ravel(), np.asarray(vjp(jnp.asarray(c))[0]).ravel()))
ip_jvp = float(np.dot(np.asarray(jax.jvp(f, (u,), (jnp.asarray(t),))[1]).ravel(), c.ravel()))
print(f"SWEEP {which} {field} cols {ts._cols(field)}: <t,VJP(c)> = {ip_vjp:.10e}   <JVP(t),c> = {ip_jvp:.10e}")
for k in range(2, 13):
    e = 10.0 ** -k
    fd = (np.asarray(f(u + e * t)) - np.asarray(f(u - e * t))) / (2 * e)
    ip = float(np.dot(fd.ravel(), c.ravel()))
    print(f"SWEEP {which} {field} eps 1e-{k:02d}  <FD(t),c> = {ip:.10e}  rel diff vs VJP {abs(ip - ip_vjp) / abs(ip_vjp):.3e}")
