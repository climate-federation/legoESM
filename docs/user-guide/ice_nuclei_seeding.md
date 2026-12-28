# Seeding a cloud with ice nuclei

`microphysics: thompson_aerosol` is the aerosol-aware Thompson scheme of WRF
v4.8.0 (`mp_physics=28`). Besides water it carries three numbers, all per kg of
moist air: cloud droplets (`N_c`), water-friendly aerosols (`nwfa`, they form
droplets) and ice-friendly aerosols (`nifa`, dust, they form ice). Clouds use
them up and give them back; the model transports them. The scheme runs in the
single column and on the hydrostatic MPAS lane; every other lane refuses it.

## A seeding run

In a deck for `scripts/run/run_amip.py --config`:

```yaml
grid_type: mpas
microphysics: thompson_aerosol
thompson_aerosol:
  nifa_layer_source: 5000.0         # 1/(kg s), per kg of moist air
  nifa_layer_p_top_pa: 82000.0      # the seeded layer, Pa
  nifa_layer_p_bottom_pa: 90000.0
```

or `--thompson-aerosol '{"nifa_layer_source": 5000.0, ...}'` on the command line.
The source is constant in time. It gives each column
`rate * (p_bottom - p_top) / g` particles per m² and second, whatever the
vertical grid: here 5000 × 8000 / 9.81 = 4.1e6 per m² and second, 1.5e10 per m²
and hour. A part of the layer below the ground or above the model top gets
nothing. `nifa_surface_source` [1/(kg s)] enters the lowest layer instead and
gives `rate * dp / g` with that layer's `dp`.

| option | default | meaning |
|---|---|---|
| `nwfa_init_scale`, `nifa_init_scale` | 1 | start value, times WRF's default profile; `nwfa_init_scale` also scales WRF's emission |
| `nwfa_surface_source` [1/(kg s)] | WRF's emission | source in the lowest layer |
| `nifa_surface_source` [1/(kg s)] | 0 | source in the lowest layer |
| `nifa_layer_source` [1/(kg s)] | 0 | source between the two pressures |
| `aer_init_opt` | 0 | WRF's switch: 0 or 1 bound the aerosols on both sides, 2 only keeps them positive |
| `smoothing` | `smooth` | `smooth`: differentiable; `wrf`: WRF's own switches, bit for bit; or a block with widths of `ThompsonSmoothing` |

`SingleColumnModel.create(..., number_profiles={"nifa": ..., "nwfa": ..., "N_c": ...})`
starts from your own profiles [1/kg]. WRF's monthly aerosol climatology
(`QNWFA_QNIFA_SIGMA_MONTHLY.dat`, about 60 MB) is a possible input; legoESM does
not read it yet.

## The gradient with respect to the seeding

The strengths can be traced values. With the column of
`scripts/plot/plot_thompson_aerosol_column.py` (run from the repository root with
`JAX_ENABLE_X64=1`):

```python
import jax
from legoesm.atmosphere.physics.microphysics.config import ThompsonAerosolConfig
from legoesm.core.param_overrides import apply_param_overrides
from scripts.plot.plot_thompson_aerosol_column import SEEDING, run, supercooled_column

def liquid_water_path(rate, **how):
    config = apply_param_overrides(ThompsonAerosolConfig(**SEEDING), {"nifa_layer_source": rate})
    paths, _ = run(supercooled_column(config), nsteps=20, **how)
    return paths["liquid"][-1]                      # kg/m2 after 20 minutes

# a few strengths: forward mode, one minute to compile
path, slope = jax.jit(lambda r: jax.jvp(liquid_water_path, (r,), (1.0,)))(5000.0)
# many strengths at once: reverse mode, stepped in Python (0.4 GB per step)
slope = jax.grad(lambda r: liquid_water_path(r, scan=False))(5000.0)
```

Both give the same slope; the block takes a few minutes on a CPU. A compiled
reverse mode of the whole loop also agrees, but its compilation takes about ten
minutes and 45 GB of memory.

## Smooth form and WRF's own

WRF reads its tables with whole-number indices and starts ice nucleation at
thresholds, so its derivatives with respect to the aerosols are zero almost
everywhere. The default interpolates the tables and turns the thresholds into
narrow smooth steps. `smoothing: wrf` returns the compiled WRF scheme to
round-off, but use it for comparison only: its gradients miss the jumps. The
difference of the two forms is stored for every test column in
`tests/atmosphere/microphysics/oracle_fixtures/thompson_wrf_aerosol_smooth_gaps.json`.

A known limit of the smooth form: in a thin, clean, shrinking cloud it
counts the evaporating droplets with a continuous size distribution instead of
WRF's table in whole micrometres. After 20 minutes this left 7 % of WRF's droplets
and 9 instead of 17 g/m² of cloud water.

## What to know

- WRF's ice nucleation counts at least 0.5 dust particles per cm³. In cleaner
  air neither the number nor its gradient has any effect until the seeding
  passes that value.
- Warmer than -20 °C dust acts only through the tables for the freezing of
  drops, so the original scheme responds weakly to seeding there.
- With `aer_init_opt` 0 or 1 the scheme keeps `nifa` ≥ 5e3 and `nwfa` ≥ 1.11e7
  per kg of dry air, as WRF does: where clouds remove more, it creates particles. In the
  test columns one 300 s step adds up to 8.9 % (`nwfa`, a warm rain shower) and
  2.1 % (`nifa`, cirrus) of a column's number; with `aer_init_opt: 2` at most 3e-6.
  A run without dust (`nifa_init_scale: 0`) starts from that lower bound.
- WRF makes water where rain meets snow or cloud ice (up to 2.8 kg per m² in one
  step of a deep test column,
  [issue 3217](https://github.com/climate-federation/legoESM/issues/3217)) and a
  little where rain falls. The default form closes the column water to round-off;
  `smoothing: wrf` keeps WRF's errors.
- WRF v4.8.0 reads its rain-graupel tables at the wrong place
  ([issue 3218](https://github.com/climate-federation/legoESM/issues/3218)). The
  default reads the right one, which changes the rain at the ground by up to 10 %
  per 300 s step where rain and graupel meet; `smoothing: wrf`, or the block
  `smoothing: {own_graupel_entry: false}`, keeps WRF's reading.
- In a run turbulence does not mix `nwfa`, `nifa` or the droplet number with this
  scheme: only the resolved wind carries them, so a surface source stays in the
  lowest layer of a calm column. Put the source into the cloud layer. CLUBB could
  mix the two aerosols (`clubb_hydrometeor_mixing: cam6`), but the driver accepts
  that option only with `clubb_liquid_partition`, which it refuses for this scheme.
  WRF mixes them in its MYNN scheme (`bl_mynn_mixaerosols`).
- Droplets form with the model's resolved vertical velocity (at least 0.01 m/s),
  so a coarse mesh forms few of them.
- A restart needs a checkpoint written with this scheme; the numbers come from it.
  `nwfa_init_scale` still scales WRF's emission and must stay above 0.
- Radiation (`rrtmgp`) reads the droplet and crystal numbers, so seeding also
  changes the particle sizes it sees. The sizes follow the size distributions of
  the Morrison scheme, not WRF's own radii for this scheme. Snow and graupel are
  invisible to it: ice that grows into snow leaves the radiation.
- Not included: black carbon, the hail variant (`mp_physics=38`), and scattering
  or absorption of light by the aerosols themselves.
