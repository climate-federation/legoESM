# legoESM 1.0

**A differentiable Earth System Model in JAX.**

legoESM is a from-scratch Earth System Model built so that the *entire* simulation
— atmosphere, ocean, land, sea ice, and their coupling — is a pure JAX program you
can differentiate end to end with `jax.grad`. That makes data assimilation,
parameter estimation, and hybrid AI–physics modelling first-class rather than
bolted on.

It is assembled from interchangeable **bricks**: dynamical cores, physics schemes,
grids, vertical coordinates, time integrators, and model complexity are all swappable
independently — so the same codebase runs anything from a single-column RCE column to
a fully coupled centennial spin-up.

```{note}
**Requirements:** Python ≥ 3.11 and JAX ≥ 0.7.2. The whole model is JIT-compiled,
so the same code runs on CPU, GPU, TPU, and Apple Silicon, and scales to MPI clusters
via `mpi4jax`. Apple Silicon users who want the spectral solver must set
`JAX_PLATFORMS=cpu` (the Metal backend has no `float64`).
```

## Installation

Install from a clone. legoESM is a uv workspace of independently-installable
members that are not published on PyPI, so a bare `pip install -e .` cannot
resolve them; use `uv` or the bundled helper:

```bash
git clone https://github.com/climate-federation/legoESM.git
cd legoESM
python -m venv .venv
source .venv/bin/activate
uv sync --extra dev                                                  # with uv
# ...or pip-only:
python scripts/experiment/install_federation.py --all --extras dev
```

Optional extras (`ml`, `mesh`, `viz`, `data`, `mpi`, `docs`, `all`) go through the
same route, e.g. `uv sync --extra ml --extra mesh`. For a working MPI stack use the
pinned combination in `requirements_mpi.txt`.

Sanity check:

```bash
.venv/bin/python -c "import legoesm, jax; print('jax', jax.__version__, 'backend', jax.default_backend())"
```

See [Getting started](user-guide/getting_started.md) for the full top-to-bottom walkthrough.

## Quick start

One grid feeds every component; pick a complexity and run:

```python
from legoesm.grids.factory import create_grid

# One grid, any component. Global cubed-sphere at C48:
grid = create_grid("cubed_sphere", 48)

# Refined: a Schmidt-stretched cube telescoped over a target region ...
fine = create_grid("cubed_sphere", 48, stretch_fac=3.0, target_lat=0.7, do_cube_transform=True)

# ... or a variable-resolution MPAS mesh, finer where density is high:
import numpy as np
mpas = create_grid("mpas", 4, density_fn=lambda lat, lon: 1.0 + 5.0 * np.exp(-(lat**2) / 0.2))
```

From the command line:

```bash
legoesm run config.yaml                            # run a resolved config (e.g. one written by init_experiment.py)
legoesm reproduce <manifest> --check               # bit-identical reproducibility gate
python scripts/matrix/run_atmosphere_test_matrix.py --only sw --grid cubed_sphere --test williamson2 --quick
```

The last line runs Williamson test case 2 through the atmosphere test matrix.
The former `legoesm test` command drove the retired legacy cubed-sphere core and has been removed.
The Held–Suarez template (`config/templates/3d_idealized/held_suarez.yaml`)
runs on the MPAS icosahedral core (level 5); see the README's Getting started
section.

## The three Lego axes

Everything is assembled from interchangeable bricks along three independent axes:

| Axis | What varies | Where it lives |
|------|-------------|----------------|
| **Complexity** | fixed-SST → slab → multilayer → full-3-D ocean; shallow-water → hydrostatic → nonhydrostatic atmosphere; … | `legoesm.components.complexity` |
| **Bricks** | run a component standalone **or** fully coupled | `legoesm.components` (component protocols); `legoesm.driver.component_factory` builds the components |
| **Extent** | global, regional (limited-area), or idealized; uniform or **refined** | `legoesm.grids.factory` |

Grids are shared between components: lat-lon FV, spectral Gaussian, cubed-sphere
(FV3 duo-grid for the atmosphere), MPAS/Voronoi (TRiSK), and SFNO all feed both the
atmosphere and the ocean.

See [Composability & architecture](architecture/composability.md) for how to instantiate each
axis (grids, regional/idealized extent, the SCM/LES/CRM/shallow-water/3-D complexity
ladder), a high-level tour of the packages, and the research → operational
(AMIP/OMIP/CMIP) progression.

## Reproducibility

Runs launched by `legoesm run` and the production drivers write a manifest
(resolved config + RNG seeds + state digest); for `legoesm run` and AMIP runs the
`legoesm reproduce <manifest> --check` gate re-runs into a fresh directory and
asserts a bit-identical result.

## Citation

See `CITATION.cff` (GitHub "Cite this repository") and `.zenodo.json` — a
Zenodo-linked release mints the DOI. Full details on the [References](references.md) page.

```{toctree}
:hidden:
:caption: Getting started

Home <self>
user-guide/getting_started
user-guide/choosing_options
user-guide/wizard
architecture/composability
```

```{toctree}
:hidden:
:caption: Examples

user-guide/scm
user-guide/ice_nuclei_seeding
user-guide/amip
user-guide/rcemip1_crm
science/ml_physics_parameterization
```

```{toctree}
:hidden:
:caption: Validation & performance

validation/dycore_validation_catalog
validation/PHYSICS_PARAMETERIZATION_TESTS
validation/cmip_readiness
validation/TESTING
performance/REAL_HARDWARE_SCALING
```

```{toctree}
:hidden:
:caption: Architecture & development

architecture/DISTRIBUTED_ARCHITECTURE
architecture/reproducibility
user-guide/developers
user-guide/api
```

```{toctree}
:hidden:
:caption: Reference

references
```
