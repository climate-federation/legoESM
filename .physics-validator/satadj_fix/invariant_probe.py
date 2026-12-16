"""Edge cases of saturation_adjustment_gsam's no-condensation invariant (review r1), x64
enabled; arrays built in the dtype under test.  Measures and prints; asserts nothing.

(a) q_v = S q_sat(T, p) at the ACTUAL temperature, S in [0, 1] with S = 1 exact, half the
    cells cloudy (q_c up to 1e-3): cells with q_c_new > q_c and the largest such gain.
(b) q_t = q_sat(T_l, p) exactly (saturated total water), cloudy and clear: same counts.
(c) gradient d q_c_new / d q_v just above saturation (T 280/300 K, 1000 hPa, clear cell,
    q_v = q_sat (1 + k/s)), fp32 vs fp64: where the fp32 gradient is exactly 0.
Smooth (defaults) and hard forms; fp64 and fp32.

    python invariant_probe.py
"""
import math

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig  # noqa: E402
from legoesm.thermo import saturation_specific_humidity  # noqa: E402

D = MorrisonConfig._field_defaults
SMOOTH = dict(excess_sharpness=D["gsam_satadj_excess_sharpness"],
              qc_floor_sharpness=D["gsam_satadj_qc_floor_sharpness"],
              p_min_width_pa=D["gsam_satadj_p_min_width_pa"])
HARD = dict(excess_sharpness=math.inf, qc_floor_sharpness=math.inf, p_min_width_pa=0.0)
FAC = constants.L_v / constants.c_pd
rng = np.random.default_rng(3)
n = 20000
T = rng.uniform(200.0, 310.0, n)
p = rng.uniform(5.0e3, 1.0e5, n)
S = rng.uniform(0.0, 1.0, n)
S[: n // 10] = 1.0
q_c = np.where(np.arange(n) % 2 == 0, 0.0, rng.uniform(0.0, 1.0e-3, n))


def report(tag, T_, qv_, qc_, p_, dt):
    for name, kw in (("smooth", SMOOTH), ("hard", HARD)):
        a = [jnp.asarray(x, dt) for x in (T_, qv_, qc_, p_)]
        Tn, qvn, qcn = (np.asarray(x, np.float64) for x in saturation_adjustment_gsam(*a, **kw))
        gain = qcn - np.asarray(a[2], np.float64)
        bad = gain > 0
        print(f"{tag:28s} {np.dtype(dt).name:7s} {name:6s} cells gaining cloud {bad.sum():6d}/{len(gain)}"
              f"  max gain {gain.max():.3e} kg/kg  (clear {bad[qc_ == 0].sum()}, cloudy {bad[qc_ > 0].sum()})"
              f"  min q_v {qvn.min():.3e}")
        if bad.any():
            qs0 = np.asarray(saturation_specific_humidity(jnp.asarray(T_, np.float64), jnp.asarray(p_, np.float64)))
            print(f"    gaining cells: T {T_[bad].min():.1f}-{T_[bad].max():.1f} K, p {p_[bad].min():.0f}-"
                  f"{p_[bad].max():.0f} Pa, q_sat(T) {qs0[bad].min():.3e}-{qs0[bad].max():.3e}; "
                  f"all cells with q_sat(T) < 0.05: {(bad & (qs0 < 0.05)).sum()} gain, max "
                  f"{np.where(qs0 < 0.05, gain, 0).max():.3e} kg/kg "
                  f"({FAC * np.where(qs0 < 0.05, gain, 0).max():.3e} K)")


for dt in (np.float64, np.float32):
    qs_T = np.asarray(saturation_specific_humidity(jnp.asarray(T, dt), jnp.asarray(p, dt)), np.float64)
    report("(a) q_v = S q_sat(T)", T, S * qs_T, q_c, p, dt)
    T_l = T - FAC * q_c
    qs_l = np.asarray(saturation_specific_humidity(jnp.asarray(T_l, dt), jnp.asarray(p, dt)), np.float64)
    q_t = qs_l
    report("(b) q_t = q_sat(T_l)", T, q_t - q_c, q_c, p, dt)

print("(c) d q_c_new / d q_v, clear cell, 1000 hPa, q_v = q_sat (1 + k/s), smooth defaults")
s = SMOOTH["excess_sharpness"]
for T0 in (280.0, 300.0):
    for k in (1e-3, 1e-2, 3e-2, 0.1, 0.2, 0.5, 1.0, 2.0):
        row = []
        for dt in (np.float64, np.float32):
            Tj, pj = jnp.asarray(T0, dt), jnp.asarray(1.0e5, dt)
            qs = saturation_specific_humidity(Tj, pj)
            qv = qs * (1 + jnp.asarray(k / s, dt))
            f = lambda q: saturation_adjustment_gsam(Tj, q, jnp.asarray(0.0, dt), pj, **SMOOTH)[2]
            row.append((float(f(qv)), float(jax.grad(f)(qv))))
        print(f"  T {T0:.0f} k {k:7.3f}: fp64 q_c {row[0][0]:.3e} grad {row[0][1]:.4e} | "
              f"fp32 q_c {row[1][0]:.3e} grad {row[1][1]:.4e}")

print("(d) worst cloud-gaining cell of (a), fp64 hard: state, adjusted state, residual q_v1 - q_sat(T1)")
dt = np.float64
qs_T = np.asarray(saturation_specific_humidity(jnp.asarray(T), jnp.asarray(p)))
a = [jnp.asarray(x, dt) for x in (T, S * qs_T, q_c, p)]
Tn, qvn, qcn = (np.asarray(x) for x in saturation_adjustment_gsam(*a, **HARD))
i = int(np.argmax(qcn - q_c))
qs1 = float(saturation_specific_humidity(jnp.asarray(Tn[i]), jnp.asarray(p[i])))
print(f"  T {T[i]:.4f} p {p[i]:.1f} q_v {S[i] * qs_T[i]:.6e} (S {S[i]:.6f}) q_c {q_c[i]:.6e} q_sat(T) {qs_T[i]:.6e}")
print(f"  T1 {Tn[i]:.4f} q_v1 {qvn[i]:.6e} q_c1 {qcn[i]:.6e} q_sat(T1) {qs1:.6e} residual {qvn[i] - qs1:.3e}")
Tl = T[i] - FAC * q_c[i]
for TT in np.linspace(Tl, Tn[i] + 0.5, 6):
    print(f"   q_sat({TT:.3f}) = {float(saturation_specific_humidity(jnp.asarray(TT), jnp.asarray(p[i]))):.6e}")
