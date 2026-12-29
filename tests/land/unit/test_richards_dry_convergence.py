"""Richards solve on a dry top layer: damped Picard must not spike or create water.

The inputs are two columns recorded from a production AMIP run (res6, 16 ranks)
whose top layer sat near residual water content over an even drier layer.  The
former solver (10 undamped Picard iterations, last iterate accepted) cycled
there without converging and returned a top-layer head of 3e4-6e4 m, theta
1.5-2.6 (theta_sat 0.39), creating 4-7 mm of water in one step.  On current
code the post-solve water take-back removes that water again (from the layers
below).  Stepping in theta with the hydrostatic ceiling removes the spike too.
"""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.richards import solve_richards
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid, make_soil_grid_custom
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig, psi_from_theta

jax.config.update("jax_enable_x64", True)

_DZ = (0.002932551319648094, 0.005865102639296188, 0.011730205278592375,
       0.02346041055718475, 0.0469208211143695, 0.093841642228739,
       0.187683284457478, 0.375366568914956, 0.750733137829912,
       1.501466275659824)
_DT = 1800.0
_HYDRO = SoilHydraulicsConfig(theta_r=0.1, theta_sat=0.39, alpha_vg=5.9,
                              n_vg=1.48, K_sat=3.64e-06)
# The unconverged-column path is exercised by capping the Picard iterations;
# ``converged`` is asserted False as the control.
_N_UNCONVERGED = 2

# Converges in 15 damped iterations.
_COL_A = dict(
    psi=(-1190.830374891806, -7434.677586492803, -16.72747592215601,
         -14.064492098361354, -12.981365525264948, -12.485005320140518,
         -12.252760277349012, -12.149435847713908, -12.111269156561526,
         -12.102406103065592),
    theta=(0.10413029235019079, 0.10171468041080506, 0.13198784932670155,
           0.13476050520469096, 0.13612153939565944, 0.13680271434149063,
           0.1371353329629957, 0.13728632108270036, 0.13734257452072104,
           0.13735567513146188),
    sink=(2.463134078244782e-07, 1.0775864896513396e-07, 1.4289199498113514e-07,
          7.344946600651468e-08, 3.5631536538164284e-08, 1.6116858149498773e-08,
          6.466715411091555e-09, 2.0621221735817986e-09, 4.174522097210489e-10,
          3.4151887205668944e-11),
    flux_top=3.6051497751560144e-08)

# Still unconverged after 30 damped iterations (one of 3 in 35 recorded calls).
_COL_B = dict(
    psi=(-50180.852144268676, -166815.96556999325, -90466.11470037345,
         -274.3104863149544, -156.05141289151027, -121.65363612642861,
         -108.58429633100523, -103.45945035408037, -101.81028584714205,
         -101.50857957100571),
    theta=(0.1006856946734424, 0.10038522545570469, 0.10051674440281187,
           0.10835661064178011, 0.11095505985578148, 0.11234583967673872,
           0.11303800002813953, 0.11334408300076443, 0.11344739506243932,
           0.11346656373919044),
    sink=(3.1719428122855497e-07, 1.5379225337504824e-07, 7.630247767140311e-08,
          5.8054338899618824e-08, 3.034774441452275e-08, 1.3959169579515043e-08,
          5.422390465448492e-09, 1.5690190452716896e-09, 2.576998416938422e-10,
          1.3805199577403907e-11),
    flux_top=2.772393189929857e-08)


def _solve(col, richards_config, hydro=_HYDRO):
    grid = make_soil_grid_custom(_DZ)
    out = solve_richards(
        jnp.asarray([col["psi"]]), jnp.asarray([col["theta"]]), grid, hydro,
        richards_config, jnp.asarray([col["flux_top"]]), jnp.asarray([col["sink"]]),
        _DT, surface_water=jnp.zeros(1))
    dz = np.asarray(_DZ)
    residual = (np.asarray(out.theta_new[0]) @ dz - np.asarray(col["theta"]) @ dz
                - col["flux_top"] * _DT + np.asarray(col["sink"]) @ dz * _DT
                + float(out.surface_water[0])
                + (float(out.runoff_surface[0]) + float(out.runoff_subsurface[0]))
                / constants.rho_water * _DT
                - float(out.refill[0]))
    return out, residual


def _former():
    # Former iteration settings (10 undamped iterations) on the current
    # theta-stepping core: not the historical solver.
    return MultiLayerLandConfig().richards._replace(max_iter=10, max_dse_per_iter=1e9)


def test_production_config_converges_and_conserves_on_dry_top_layer():
    out, residual = _solve(_COL_A, MultiLayerLandConfig().richards)
    assert bool(out.converged[0])
    assert float(out.n_iter[0]) < MultiLayerLandConfig().richards.max_iter
    assert float(out.theta_new[0, 0]) <= 0.39
    assert abs(residual) < 1e-7  # m of water


def test_formerly_unconverged_column_now_converges_without_a_spike():
    """Column B stayed unconverged for 30 damped psi iterations; with the
    update applied in theta (richards.py) it converges, with no spike and a
    closed budget."""
    out, residual = _solve(_COL_B, MultiLayerLandConfig().richards)
    assert bool(out.converged[0])
    assert float(out.theta_new[0, 0]) <= 0.39
    assert float(out.psi_new[0, 0]) < 0.0
    assert abs(residual) < 1e-12  # m
    assert abs(float(out.water_created[0])) < 1e-12


def test_former_undamped_ten_iterations_no_longer_spike_on_these_columns():
    """The recorded columns bit the psi-stepping solver: 10 undamped
    iterations returned a top-layer head of 3e4-6e4 m and theta 1.5-2.6
    against theta_sat 0.39 (the take-back closed the budget by draining the
    layers below, the spike itself remained).  Stepping in theta with the
    hydrostatic ceiling removes the spike at the former settings too: the
    top layer stays below saturation and under no positive head.
    """
    for col in (_COL_A, _COL_B):
        out, _ = _solve(col, _former())
        assert float(out.theta_new[0, 0]) <= 0.39
        assert float(out.psi_new[0, 0]) < 0.0


def test_float32_gradient_finite_through_converged_frozen_columns():
    """A column at rest has a zero trial change; the damping factor must not
    divide by a tiny floor there (its float32 VJP overflows to 0 * inf = NaN)."""
    hc = SoilHydraulicsConfig()
    grid = jax.tree.map(lambda x: x.astype(jnp.float32) if hasattr(x, "astype") else x,
                        make_soil_grid(SoilGridConfig(n_layers=8)))
    theta = jnp.full((3, 8), 0.25, dtype=jnp.float32)
    psi = psi_from_theta(theta, hc).astype(jnp.float32)
    sink = jnp.zeros((3, 8), dtype=jnp.float32)
    rc = MultiLayerLandConfig().richards

    def loss(flux_top):
        out = solve_richards(psi, theta, grid, hc, rc, flux_top, sink, _DT)
        assert out.psi_new.dtype == jnp.float32  # the solve itself runs in float32
        return jnp.sum(out.theta_new)

    g = jax.grad(loss)(jnp.zeros(3, dtype=jnp.float32))
    assert g.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(g)))


# In a process of its own: XLA reads its flags once.
_SLOPES_OF_1024_COLUMNS = """
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_disable_jit", False)
from legoesm.land import richards
from legoesm.land.soil_grid import make_soil_grid
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig, theta_from_psi
draw, grid, soil = np.random.default_rng(0), make_soil_grid(), SoilHydraulicsConfig()
psi = jnp.asarray(-np.exp(draw.uniform(-1.2, 3.4, (1024, 1))) * np.ones(len(grid.dz)))
sink = jnp.asarray(draw.uniform(0.0, 3e-8, psi.shape))

def water(flux_top):
    out = richards.solve_richards(psi, theta_from_psi(psi, soil), grid, soil,
                                  richards.RichardsConfig(), flux_top, sink, 3600.0)
    return jnp.sum(out.theta_new ** 2)

slope = jax.jit(jax.grad(water))(jnp.asarray(draw.uniform(-1e-7, 3e-7, 1024)))
print(richards.__file__, int(jnp.sum(~jnp.isfinite(slope))))
"""


def test_gradient_does_not_hang_on_how_the_compiler_rounds():
    """The damping looks for the largest change over the layers.  The slope of ``jnp.max``
    divides by the number of layers equal to that maximum.  XLA's light build rounds a change
    differently in the two places it computes it, so no layer was equal in 46 of these columns
    (0 / 0); the default build rounds both alike."""
    light = "--xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true"
    run = subprocess.run([sys.executable, "-c", _SLOPES_OF_1024_COLUMNS], capture_output=True,
                         text=True, env={**os.environ, "XLA_FLAGS": light, "JAX_PLATFORMS": "cpu"})
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.split() == [sys.modules[solve_richards.__module__].__file__, "0"]


def test_float32_gradient_finite_with_no_room_below_saturation():
    """Clapp-Hornberger layers on their saturated plateau (psi < 0, theta =
    theta_sat) leave the post-solve give-back no room; its fraction must not
    divide by a tiny floor (float32 VJP -num/den^2 overflows to NaN)."""
    hc = SoilHydraulicsConfig(retention_curve="clapp_hornberger")
    grid = jax.tree.map(lambda x: x.astype(jnp.float32) if hasattr(x, "astype") else x,
                        make_soil_grid(SoilGridConfig(n_layers=8)))
    theta = jnp.full((2, 8), hc.theta_sat, dtype=jnp.float32)
    psi = jnp.full((2, 8), 0.5 * float(np.max(hc.psi_sat)), dtype=jnp.float32)
    sink = jnp.zeros((2, 8), dtype=jnp.float32)
    rc = MultiLayerLandConfig().richards

    def loss(flux_top):
        out = solve_richards(psi, theta, grid, hc, rc, flux_top, sink, _DT)
        return jnp.sum(out.theta_new) + 1e-6 * jnp.sum(out.psi_new)

    g = jax.grad(loss)(jnp.zeros(2, dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(g)))


# Ponded, saturated column recorded from the same production day (rank 9): the
# last unconverged iterate lost 7.8 mm, the unsaturated room took back 3.7 mm,
# and the remaining 4.15 mm was left unbooked in water_created.
_COL_C = dict(
    psi=(0.0023566209578574585, -3.2026816784060446e-05, -3.2026816784060446e-05,
         -3.2026816784060446e-05, -3.2026816784060446e-05, 0.0067904783601186874,
         0.02089967221276129, 0.049126764102415066, 0.011893385860325506,
         -3.2026816784060446e-05),
    theta=(0.3900000919082174, 0.39, 0.39, 0.39, 0.39, 0.3900002648286561,
           0.3900008150872163, 0.3900019159438, 0.39000046384204856, 0.39),
    sink=(5.250675370930875e-08, 2.6025238833471116e-08, 1.2787446511059473e-08,
          6.174361291360322e-09, 2.878978695216838e-09, 1.251875879574599e-09,
          4.734094347261932e-10, 1.3539984859767316e-10, 2.215188632460956e-11,
          1.1858391396658656e-12),
    flux_top=-9.869970764942571e-09,
    pond=0.004164217237920083)


def _solve_ponded(col, rc, hydro=_HYDRO):
    # Recorded water content; on another curve the head is that curve's own
    # (psi_from_theta inverts the elastic branch above theta_sat too).
    theta = np.asarray(col["theta"])
    psi = (np.asarray(col["psi"]) if hydro is _HYDRO
           else np.asarray(psi_from_theta(jnp.asarray(theta), hydro)))
    out = solve_richards(
        jnp.asarray([psi]), jnp.asarray([theta]), make_soil_grid_custom(_DZ),
        hydro, rc, jnp.asarray([col["flux_top"]]), jnp.asarray([col["sink"]]), _DT,
        surface_water=jnp.asarray([col["pond"]]))
    dz = np.asarray(_DZ)
    # in - out - d(storage) over soil + pond, drainage and overland runoff [m],
    # from the outputs alone (independent of the solver's own water_created).
    residual = (np.asarray(out.theta_new[0]) @ dz - theta @ dz
                + float(out.surface_water[0]) - col["pond"]
                - (col["flux_top"] - np.asarray(col["sink"]) @ dz) * _DT
                + (float(out.runoff_surface[0]) + float(out.runoff_subsurface[0]))
                / constants.rho_water * _DT
                - float(out.refill[0]))
    return out, residual


def test_unconverged_ponded_column_closes_its_budget_on_the_theta_path():
    """Main's theta-stepping update conserves every iterate (its excess cascade
    moves water into the pond iterate), so an unconverged column closes without
    the post-solve deficit return (measured: the return is <= 3e-17 m here)."""
    rc = MultiLayerLandConfig().richards._replace(max_iter=_N_UNCONVERGED)
    out, residual = _solve_ponded(_COL_C, rc)
    assert not bool(out.converged[0])
    assert abs(residual) < 1e-12
    assert abs(float(out.water_created[0])) < 1e-12


# PDI keeps the psi update (approximate inverse, no per-iterate cascade): there an
# unconverged ponded column loses ~0.8 mm that only the post-solve deficit return
# puts back.  Removing the return or counting it twice moves the residual by that
# amount, so these tests fail on either.
_PDI = _HYDRO._replace(retention_curve="pdi")


def test_unreturnable_deficit_goes_back_to_the_pond():
    rc = MultiLayerLandConfig().richards._replace(max_iter=_N_UNCONVERGED)
    out, residual = _solve_ponded(_COL_C, rc, _PDI)
    assert not bool(out.converged[0])
    assert abs(residual) < 1e-12
    assert abs(float(out.water_created[0])) < 1e-12
    assert 0.0 < float(out.surface_water[0]) <= rc.pond_max


def test_returned_deficit_above_pond_max_spills_to_runoff():
    # Measured: the pond ends at 3.33 mm without the return and 4.15 mm with it,
    # so a 4 mm cap spills only because of the returned deficit.
    rc = MultiLayerLandConfig().richards._replace(max_iter=_N_UNCONVERGED, pond_max=0.004)
    out, residual = _solve_ponded(_COL_C, rc, _PDI)
    assert not bool(out.converged[0])
    assert abs(float(out.surface_water[0]) - rc.pond_max) < 1e-15   # pond held at the cap
    assert float(out.runoff_surface[0]) > 0.0
    assert abs(residual) < 1e-12
    assert abs(float(out.water_created[0])) < 1e-12
