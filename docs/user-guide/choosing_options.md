# Choosing your options

legoESM is a set of bricks. For every run you choose a kind of run, a grid with
its dynamical core, and one scheme for each physical process. This page shows the
choices as pictures, then tells you what to type.

New here? Do the README's
[Getting started](../../README.md#getting-started-about-one-hour) first; it takes
you to a finished run without any choice to make.

## 1. Which kind of run?

```mermaid
flowchart TD
    Q{"What do you want to look at?"}
    Q -->|"just try the model"| T["Template run<br/>no data needed"]
    Q -->|"physics of one air column"| S["Single column"]
    Q -->|"clouds or turbulence in a box"| L["LES or cloud-resolving run<br/>on a periodic plane"]
    Q -->|"climate with observed sea surface"| A["AMIP<br/>atmosphere and land"]
    Q -->|"all components together"| C["Coupled run"]
    Q -->|"ocean only"| O["Ocean tests or OMIP"]
    Q -->|"land only"| D["Offline land"]

    T --> T1["init_experiment.py, then run.sh"]
    S --> S1["SingleColumnModel or<br/>run_scm_test_matrix.py"]
    L --> L1["run_rcemip_plane.py,<br/>run_rico_les.py, ..."]
    A --> A1["run_amip.py --config"]
    C --> C1["run_coupled.py --preset"]
    O --> O1["run_ocean_test_matrix.py<br/>or run_omip.py"]
    D --> D1["run_lmip.py"]
```

| Kind of run | Start here | Guide |
|---|---|---|
| Template run | `scripts/experiment/init_experiment.py` | [README](../../README.md#getting-started-about-one-hour) |
| Single column | `scripts/matrix/run_scm_test_matrix.py rce` | [scm.md](scm.md) |
| Plane LES / cloud-resolving | `scripts/run/run_rcemip_plane.py` | [rcemip1_crm.md](rcemip1_crm.md) |
| AMIP | `scripts/run/run_amip.py --config config/amip/amip_production.yaml` | [amip.md](amip.md) |
| Coupled | `scripts/run/run_coupled.py --preset slab_simple` | [getting_started.md](getting_started.md) |
| Ocean | `scripts/matrix/run_ocean_test_matrix.py`, `scripts/run/run_omip.py` | [getting_started.md](getting_started.md) |
| Offline land | `scripts/run/run_lmip.py` | [getting_started.md](getting_started.md) |

Prefer to be asked? `legoesm wizard` puts these questions one by one and writes the
run folder ([wizard.md](wizard.md); needs the `wizard` extra).

## 2. Which grid and core?

Each global grid has its own dynamical core. The grid also decides how much
physics can run with it.

```mermaid
flowchart LR
    M["mpas<br/>icosahedral mesh"] --> M1["MPAS core"]
    X["latlon"] --> X1["lat-lon C-grid core"]
    G["gaussian"] --> G1["spectral core<br/>needs 64 bit"]
    K["cubed_sphere"] --> K1["FV3 duo-grid core"]

    M1 -->|"hydrostatic"| F["all column physics<br/>production AMIP runs here"]
    X1 --> P["most column physics"]
    G1 --> P
    K1 -->|"main lane"| H["dry, or one of these alone:<br/>Held-Suarez, Kessler,<br/>ICON two-moment"]
    K1 -->|"dycore.column_lane: true"| F2["full column physics<br/>without thompson_aerosol"]
```

Start with `mpas` when you want full physics, and with `latlon` when you want a
quick look on a regular grid. A combination that is not supported stops at the
start with a message that names the reason. It never falls back to something else.

## 3. Which physics?

You choose one scheme per process. Normally all of them read the same state, and
what they change is added:

```mermaid
flowchart LR
    ST["state of<br/>the atmosphere"] --> R["radiation"]
    ST --> V["convection"]
    ST --> B["turbulence"]
    ST --> I["microphysics"]
    ST --> W["gravity-wave drag"]
    R --> SUM(("sum"))
    V --> SUM
    B --> SUM
    I --> SUM
    W --> SUM
    SUM --> N["new state"]
```

`none` switches a process off. A few choices bring their own order instead: with
`cld_macmic_num_steps` of 2 or more (production AMIP uses 3) the processes follow
one another as in CAM, and turbulence and microphysics alternate; `ifs_cloudsc`,
the `icon_koe` cloud cover and `tofd_beljaars` run after the processes they need.

| Process | YAML run file (`legoesm run`) | AMIP deck and flag | Names |
|---|---|---|---|
| Radiation | `physics.radiation` | `radiation`, `--radiation` | `gray`, `rrtmgp` (`rrtmg` is the same scheme), `ecrad_ifs` (MPAS column lane) |
| Convection | `physics.convection` | `convection`, `--convection` | `sbm`, `dca`, `kuo`, `mass_flux`, `edmf`, `zhang_mcfarlane`, `kain_fritsch`, `emanuel`, `tiedtke`, `bechtold` |
| Microphysics | `physics.microphysics` | `microphysics`, `--microphysics` | next section |
| Turbulence | `physics.turbulence` | `turbulence`, `--turbulence` | `smagorinsky`, `louis`, `tke`, `mynn25`, `clubb_lite`, `clubb`, `holtslag_boville`, `ysu`, `edmf`, `ifs_vdf`, `icon_turb`, `icon_vdiff`, `icon_tmx` |
| Cloud fraction | `physics.clouds` | `clouds`, `--clouds` | `sundqvist`, `xu_randall`, `resolved`, `cam6_clubb`, `icon_koe` |
| Gravity-wave drag | `physics.gravity_wave_drag` | `gravity_wave_drag`, `--gravity-wave-drag` | `rayleigh`, `lindzen`, `mcfarlane`, `cam6_ridge`, `hines`, `prognostic_spectral`, `e3sm_cam`, `ifs_wms`, `icon_wms`; join two with `+` |

The lists the model checks against are at the top of
`packages/coupler/legoesm/driver/config.py` (`VALID_...`).

## 4. Which microphysics?

```mermaid
flowchart TD
    Q{"What do you need?"}
    Q -->|"no clouds, dry test"| N["none"]
    Q -->|"cheap: warm rain only"| K["kessler"]
    Q -->|"cheap: large-scale condensation"| SU["sundqvist"]
    Q -->|"full clouds with ice"| Q2{"which family?"}
    Q2 -->|"CAM6, production AMIP"| MO["morrison"]
    Q2 -->|"WRF Thompson"| Q3{"do aerosols matter?"}
    Q3 -->|"no"| TH["thompson<br/>WRF mp_physics=8"]
    Q3 -->|"yes: seeding, dust, CCN"| TA["thompson_aerosol<br/>WRF mp_physics=28"]
    Q2 -->|"one free ice category"| P3["p3"]
    Q2 -->|"ECMWF IFS"| IF["ifs_cloudsc"]
    Q2 -->|"ICON"| IC["icon_graupel, icon_cloudice,<br/>icon_cloudice2mom, icon_aes_graupel"]
    Q -->|"droplets resolved by size"| Q4{"how?"}
    Q4 -->|"particles"| SD["sdm"]
    Q4 -->|"size bins"| FB["fast_sbm"]
```

| Name | Carries | Where it runs |
|---|---|---|
| `kessler` | cloud water, rain | every lane but the nonhydrostatic main lane of the cubed sphere |
| `sundqvist` | cloud condensate | global lanes, single column, compressible plane; the spectral LES refuses it |
| `seifert_beheng` | rain with number | global lanes, single column, LES |
| `morrison` | cloud, rain, ice, snow, graupel; numbers of cloud, rain, ice | global lanes, single column, LES |
| `thompson` | cloud, rain, ice, snow, graupel; numbers of rain and ice | global lanes, single column, LES |
| `thompson_aerosol` | as `thompson`, and droplet number, `nwfa` (water-friendly), `nifa` (dust) | single column and hydrostatic MPAS |
| `p3` | cloud, rain, one ice category with free properties | global lanes, single column, LES |
| `ifs_cloudsc` | cloud fraction, liquid, ice, rain, snow | MPAS or a `column_lane` deck, with Bechtold convection |

"Global lanes" leaves out the main lane of the cubed sphere, which takes, in its
hydrostatic form, Kessler or an ICON two-moment scheme alone, and on the Gaussian grid Thompson needs pure
sigma levels or `dycore.column_lane: true`. `ml_emulator` is a learned scheme and needs a
trained model.

### Thompson in three lines

Every way of starting a run knows both names. The scheme computes in 64 bit, so ask
for it; without it the run stops and says so. (If your machine profile is 64 bit
already, as for a MacBook, leave the `precision` line out: `init_experiment.py`
refuses an `-o` that changes nothing.)

```bash
# template run
python scripts/experiment/init_experiment.py 3d_idealized/hydrostatic_gray_1yr \
    --name thompson --output-dir runs/thompson \
    -o grid.resolution=3 -o time.duration_hours=24 \
    -o hardware.precision.mode=fp64 \
    -o physics.microphysics=thompson
```

```yaml
# deck for run_amip.py --config (or: --microphysics thompson_aerosol)
grid_type: mpas
precision: fp64
microphysics: thompson_aerosol
```

```python
# single column, started with JAX_ENABLE_X64=1
from legoesm.atmosphere.physics import MicrophysicsConfig
MicrophysicsConfig(scheme="thompson")
```

The options go into a block with the scheme's name, `thompson:` or
`thompson_aerosol:`: under `physics:` in a `legoesm run` file, at the top level of an
AMIP deck. (Of the other schemes, a `legoesm run` file takes a block only for the
`icon_koe` cloud cover; an AMIP deck has flat keys such as `morrison_...`.)

```mermaid
flowchart LR
    T["thompson or<br/>thompson_aerosol"] --> S{"smoothing"}
    S -->|"smooth (default)"| A["water budget closes,<br/>gradients work"]
    S -->|"wrf"| B["WRF v4.8.0 with<br/>its hard switches"]
    A --> U1["use it for climate,<br/>training, sensitivities"]
    B --> U2["use it to compare<br/>with WRF"]
```

```yaml
physics:
  microphysics: thompson_aerosol
  thompson_aerosol:
    smoothing: smooth               # or wrf
    nifa_layer_source: 5000.0       # dust added to a layer, 1/(kg s)
    nifa_layer_p_top_pa: 82000.0
    nifa_layer_p_bottom_pa: 90000.0
```

WRF's own form creates water where rain meets snow or cloud ice below 0 °C and
reads its rain-graupel tables at a wrong row; the default form does neither. In both
forms cloud water that settles out of the lowest level counts as rain, which WRF
leaves out: for WRF's own rain also set `cloud_sedimentation_to_precip: false`.
All seeding options and limits are in
[ice_nuclei_seeding.md](ice_nuclei_seeding.md).

## 5. From your choice to a result

```mermaid
flowchart LR
    T["template<br/>config/templates/"] --> I["init_experiment.py"]
    O["your changes<br/>-o key=value"] --> I
    I --> Y["config.yaml<br/>run.sh"]
    Y --> C{"is this<br/>supported?"}
    C -->|"no"| E["stops and says why"]
    C -->|"yes"| R["compile, then step"]
    R --> F["time series, fields,<br/>run_manifest.json"]
    F --> P["plot_amip.py"]
    F --> RE["legoesm reproduce"]
```

`init_experiment.py` checks your choice before it writes anything, and refuses an
`-o` that changes nothing, so a typo cannot run unnoticed.

## See also

- [composability.md](../architecture/composability.md): every axis in detail, with code.
- [legoesm_scientific_guide.pdf](../science/legoesm_scientific_guide.pdf): equations and references of each scheme.
